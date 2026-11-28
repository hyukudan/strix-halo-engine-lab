#pragma once
// ERNIE 5.5 Flash Preview pair session protocol (host only; no device and no transport dependency).
// A request header and prompt IDs open a shared layer pipeline prefill, followed by the shared serial decode.
// The last stage owns the logits. Sampling streams the logits to the lead, which chooses the next input token.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <memory>
#include <vector>

#include "strix/pair/layer_pipeline.hpp"

namespace strix::ernie::pair {

inline constexpr unsigned kLayers = 43U, kCut = 22U;      // rank 0 = [0, kCut), rank 1 = [kCut, kLayers) + head
inline constexpr unsigned kMaxRows = 8192U;               // rows of one prompt window (and of one device step)
inline constexpr unsigned kAttentionPiece = 128U;         // rows of one attention sub-piece (AttentionLayer::kMaxRows)
inline constexpr unsigned kDefaultWindow = 2048U;         // prompt window rows (--prefill-window)
inline constexpr unsigned kFlatFloats = 4U * 4096U;       // one row: 4 hyper-connection streams of 4,096 FP32
inline constexpr std::uint16_t kDefaultPort = 47731;
// Positions one request may occupy (--ctx): both ranks size their attention caches, rope tables and selection buffers by
// it at load. kContextLimit is the default, kContextMax the model maximum context. A prompt of this length or more is
// refused as "context"; a reply is cut at it. The prompt runs as windows of the requested width (a multiple of
// kAttentionPiece, so every row meets the attention pieces it always met), the head only on the last window.
inline constexpr unsigned kContextLimit = 16384U;
inline constexpr unsigned kContextMax = 1048576U;
inline constexpr unsigned kDefaultMaxTokens = 64U;        // default reply cap of the service (the native rank: --generate)
inline constexpr std::size_t kLogitFrameFloats = 16384;   // logits move in 64 KiB frames, as the shared pair slices

struct RequestHeader {
    std::uint32_t protocol;     // the framing used after the shared prompt pipeline
    std::uint32_t rows;         // prompt length, 0 ends the run
    std::uint32_t tokens;       // adjusted generation limit, including the pick from prefill
    std::uint32_t chat;
    std::uint32_t sample;       // 1 requests the logits on the lead
    std::uint32_t window;
};
inline constexpr std::uint32_t kRequestProtocol = 0x31524345U;
static_assert(sizeof(RequestHeader) == 24);

struct StepInfo {
    unsigned chat = 0, position = 0, rows = 0;
    bool first = false;      // first step of the request (the first prompt window)
};

// The host rule of score_next_token: the first maximum.
[[nodiscard]] inline std::uint32_t first_argmax(std::span<const float> logits) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < logits.size(); ++i)
        if (logits[i] > logits[best]) best = i;
    return static_cast<std::uint32_t>(best);
}

// ---- one option parser and one resolver (native rank and service) ----------------------------------------------------
struct Settings {
    unsigned rank = 2;                       // --rank 0|1 (2 = not given)
    std::string model;                       // --model DIR: this rank's checkpoint copy (weights, tokenizer.json)
    std::uint16_t port = kDefaultPort;       // --port P (tcp transport)
    std::uint32_t context = kContextLimit;   // --ctx N: positions per request (cache size), at most kContextMax
    bool context_given = false;
    std::uint32_t window = kDefaultWindow;   // --prefill-window N: prompt window rows (the lead's choice, sent to rank 1)
};

// Consumes args[i] (and its value) when it is a pair option; returns false for any other argument. Throws
// std::invalid_argument on a missing or malformed value.
[[nodiscard]] inline bool take_pair_option(std::span<const std::string> args, std::size_t& i, Settings& settings) {
    const std::string& a = args[i];
    const auto value = [&]() -> const std::string& {
        if (i + 1 >= args.size()) throw std::invalid_argument(a + " needs a value");
        return args[++i];
    };
    const auto number = [&](const std::string& text) -> unsigned long {
        std::size_t used = 0;
        unsigned long v = 0;
        try { v = std::stoul(text, &used); } catch (const std::exception&) { used = 0; }
        if (text.empty() || used != text.size() || text[0] == '-')
            throw std::invalid_argument(a + " needs a non-negative integer, got '" + text + "'");
        return v;
    };
    if (a == "--rank") {
        const auto v = number(value());
        if (v > 1UL) throw std::invalid_argument("--rank must be 0 or 1");
        settings.rank = static_cast<unsigned>(v);
    } else if (a == "--model") settings.model = value();
    else if (a == "--port") {
        const auto v = number(value());
        if (v == 0UL || v > 65535UL) throw std::invalid_argument("--port must be 1..65535");
        settings.port = static_cast<std::uint16_t>(v);
    } else if (a == "--ctx") {
        const auto v = number(value());
        if (v < 2UL || v > kContextMax)
            throw std::invalid_argument("--ctx must be 2.." + std::to_string(kContextMax) + " (model maximum context)");
        settings.context = static_cast<std::uint32_t>(v);
        settings.context_given = true;
    } else if (a == "--prefill-window") {
        const auto v = number(value());
        if (v == 0UL || v > kMaxRows || v % kAttentionPiece != 0UL)
            throw std::invalid_argument("--prefill-window must be a multiple of " + std::to_string(kAttentionPiece) +
                                        ", at most " + std::to_string(kMaxRows));
        settings.window = static_cast<std::uint32_t>(v);
    } else return false;
    return true;
}

// The single validation: a rank, its checkpoint copy.
inline void resolve_settings(const Settings& settings) {
    if (settings.rank > 1U) throw std::invalid_argument("--rank 0|1 is required");
    if (settings.model.empty()) throw std::invalid_argument("--model DIR (this rank's checkpoint copy) is required");
}

// ---- the request loops ------------------------------------------------------------------------------------------------
// Both devices: reset(); stage_ops(chat) -> layers::StageOps of the rank for the prompt windows (rank 0 embeds the
// window's ids, rank 1 runs the head on the last row of the last window); make_staging(bytes) -> the seam staging of the
// pipe (a null pointer: the frame keeps host bytes).
// Lead device: lead_rows(ids, info) runs layers [0, kCut) on the embedded ids of a decode step and returns the stream
// rows [rows][kFlatFloats] on the host (valid until the next call).
// Follow device: follow_rows(info, seam, logits) runs layers [kCut, kLayers) + head on a decode row and fills the
// logits of the last row (vocabulary floats); head_logits() returns the logits of the last prompt row once the prompt
// pipeline ran (it waits for the device).
using SampleFn = std::function<std::uint32_t(std::span<const float> logits, std::uint64_t position)>;
using PublishFn = std::function<bool(std::span<const std::uint32_t>)>;  // false: the request was cancelled

struct LeadRequest {
    std::span<const std::uint32_t> prompt;
    std::uint32_t max_tokens = 0;
    std::span<const std::uint32_t> stops;
    unsigned chat = 0;
    std::uint32_t context = kContextLimit;
    SampleFn sample;         // empty: greedy EXACT (the follower's id)
    PublishFn publish;
    // Prompt window rows: an input of the caller (--prefill-window, or layers::two_stage_window_rows over window costs
    // measured on the deployment). Rank 1 learns it from the request header.
    std::uint32_t window = kDefaultWindow;
};
struct LeadResult {
    std::uint32_t generated = 0;
    double ttft_ms = 0, total_ms = 0;
    std::string finish = "length";   // length | stop | context | cancelled
};

template <class Link>
void send_value(Link& link, const auto& value) { link.send(std::as_bytes(std::span(&value, 1))); }
template <class Link>
void receive_value(Link& link, auto& value) { link.receive(std::as_writable_bytes(std::span(&value, 1))); }

inline void check_window(std::uint32_t window) {
    if (window == 0U || window > kMaxRows || window % kAttentionPiece != 0U)
        throw std::invalid_argument("ernie pair: the prompt window must be a multiple of " + std::to_string(kAttentionPiece) +
                                    " rows, at most " + std::to_string(kMaxRows));
}

// The identity word of one prompt's pipeline (model, plan, window width, prompt): both ranks derive it and the consumer
// refuses a seam frame of another prompt or plan.
[[nodiscard]] inline std::uint64_t prompt_identity(std::span<const std::uint32_t> prompt, std::uint32_t window) {
    namespace layers = ::strix::pair::layers;
    const std::uint32_t cuts[] = {0U, kCut, kLayers};
    const auto plan = layers::fnv(
        layers::fnv(14695981039346656037ULL, "ernie55|" + std::to_string(kLayers) + "|" + std::to_string(window)),
        std::span<const std::uint32_t>(cuts));
    return layers::fnv(plan, prompt);
}

// The prompt on this rank: the shared flow shop over one pair::Pipe on the link. The pipe is gone (its threads joined)
// when this returns, so the link serves the session messages again.
template <class Device, class Link>
::strix::pair::layers::PrefillStats prefill_prompt(Device& device, Link& link, unsigned rank,
                                                    std::span<const std::uint32_t> prompt, std::uint32_t window, unsigned chat) {
    namespace layers = ::strix::pair::layers;
    const layers::Placement place{{0U, kCut, kLayers}, rank};
    const auto identity = prompt_identity(prompt, window);
    const auto count = layers::windows(prompt.size(), window).size();
    const auto ops = device.stage_ops(chat);
    ::strix::pair::PipeOptions options;
    options.validate = layers::validator(identity, count, kCut, window, ops.row_bytes);
    options.profile_label = "ernie-pair-profile";
    const auto pipe = std::make_unique<::strix::pair::Pipe>(
        rank == 0U ? 0U : 1U, count, [&link](std::span<const std::byte> d) { link.send(d); },
        [&link](std::span<std::byte> d) { link.receive(d); },
        [&link] {
            if constexpr (requires { link.abort(std::string{}); }) link.abort("ernie pair prefill stopped");
        },
        std::move(options), [&] { return device.make_staging(std::size_t{window} * ops.row_bytes); });
    return layers::prefill(place, prompt, window, identity, rank == 0U ? nullptr : pipe.get(), rank == 0U ? pipe.get() : nullptr, ops);
}

template <class Link>
::strix::pair::layers::Link layer_link(Link& link) {
    return {[&link](std::span<const std::byte> bytes) { link.send(bytes); },
            [&link](std::span<std::byte> bytes) { link.receive(bytes); }};
}

// One request on the lead: per-request position reset (position 0, fresh attention caches on both ranks).
template <class Device, class Link>
LeadResult lead_generate(Device& device, Link& link, const LeadRequest& request) {
    namespace layers = ::strix::pair::layers;
    using Clock = std::chrono::steady_clock;
    LeadResult result;
    const std::size_t context = std::min<std::size_t>(request.context, kContextMax);
    if (request.prompt.empty() || request.prompt.size() >= context || request.max_tokens == 0U) {
        result.finish = "context";
        return result;
    }
    const auto length = static_cast<std::uint32_t>(std::min<std::size_t>(request.max_tokens, context - request.prompt.size()));
    if (length < request.max_tokens) result.finish = "context";
    check_window(request.window);
    device.reset();
    const auto start = Clock::now();
    const auto elapsed = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    const auto prompt_rows = static_cast<std::uint32_t>(request.prompt.size());
    send_value(link, RequestHeader{kRequestProtocol, prompt_rows, length, request.chat,
                                   request.sample ? 1U : 0U, request.window});
    link.send(std::as_bytes(request.prompt));
    (void)prefill_prompt(device, link, 0U, request.prompt, request.window, request.chat);

    const auto channel = layer_link(link);
    const layers::Placement place{{0U, kCut, kLayers}, 0U};
    std::span<const float> seam;
    std::vector<float> logits;
    layers::DecodeOps ops;
    ops.row_bytes = kFlatFloats * sizeof(float);
    ops.allow_early_stop = true;
    ops.forward = [&](std::uint32_t token, bool) {
        const StepInfo info{request.chat, prompt_rows + result.generated - 1U, 1U, false};
        seam = device.lead_rows(std::span(&token, 1), info);
        if (seam.size() != kFlatFloats) throw std::logic_error("ernie pair: wrong seam size");
    };
    ops.export_row = [&](std::span<std::byte> bytes) { std::memcpy(bytes.data(), seam.data(), bytes.size()); };
    ops.visit_token = [&](std::uint32_t& id) {
        if (request.sample) {
            std::uint32_t vocab = 0;
            receive_value(link, vocab);
            if (vocab == 0U) throw std::runtime_error("ernie pair: the follower returned no logits");
            logits.resize(vocab);
            layers::receive_chunked(channel, std::as_writable_bytes(std::span(logits)), kLogitFrameFloats * sizeof(float));
            id = request.sample(logits, std::uint64_t{prompt_rows} + result.generated);
        }
        if (result.generated++ == 0U) result.ttft_ms = elapsed();
        const bool stop = std::ranges::find(request.stops, id) != request.stops.end();
        if (request.publish && !request.publish(std::span<const std::uint32_t>(&id, 1))) {
            result.finish = "cancelled";
            return false;
        }
        if (stop) result.finish = "stop";
        return !stop;
    };
    (void)layers::decode(place, 0U, length, nullptr, &channel, ops);
    result.total_ms = elapsed();
    return result;
}

template <class Link>
void lead_done(Link& link) { send_value(link, RequestHeader{kRequestProtocol, 0U, 0U, 0U, 0U, 0U}); }

// The follower serves whole requests over the same link until the lead marks the run done.
template <class Device, class Link>
std::uint64_t follow(Device& device, Link& link) {
    namespace layers = ::strix::pair::layers;
    const auto channel = layer_link(link);
    const layers::Placement place{{0U, kCut, kLayers}, 1U};
    std::vector<float> seam(kFlatFloats), logits;
    std::vector<std::uint32_t> prompt;
    std::uint64_t steps = 0;
    for (;;) {
        RequestHeader h{};
        receive_value(link, h);
        if (h.protocol != kRequestProtocol) throw std::runtime_error("ernie pair: request protocol mismatch");
        if (h.rows == 0U) break;
        check_window(h.window);
        if (h.rows >= kContextMax || h.tokens == 0U || h.tokens > kContextMax - h.rows || h.sample > 1U)
            throw std::runtime_error("ernie pair: invalid request shape");
        prompt.resize(h.rows);
        link.receive(std::as_writable_bytes(std::span(prompt)));
        device.reset();
        (void)prefill_prompt(device, link, 1U, std::span<const std::uint32_t>(prompt), h.window, h.chat);
        std::span<const float> scores = device.head_logits();

        layers::DecodeOps ops;
        ops.row_bytes = kFlatFloats * sizeof(float);
        ops.allow_early_stop = true;
        unsigned position = h.rows;
        ops.import_row = [&](std::span<const std::byte> bytes) { std::memcpy(seam.data(), bytes.data(), bytes.size()); };
        ops.forward = [&](std::uint32_t, bool) {
            device.follow_rows(StepInfo{h.chat, position++, 1U, false}, seam, logits);
            scores = logits;
        };
        ops.top = [&] { return first_argmax(scores); };
        if (h.sample != 0U) {
            ops.visit_token = [&](std::uint32_t&) {
                send_value(link, static_cast<std::uint32_t>(scores.size()));
                layers::send_chunked(channel, std::as_bytes(scores), kLogitFrameFloats * sizeof(float));
                return true;
            };
        }
        steps += layers::decode(place, ops.top(), h.tokens, &channel, nullptr, ops).ids.size();
        device.reset();
    }
    return steps;
}

}  // namespace strix::ernie::pair
