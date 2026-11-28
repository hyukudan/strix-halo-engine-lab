#pragma once
// ERNIE 5.5 Flash Preview pair session protocol (host only; no device and no transport dependency).
// A request header and prompt IDs open a shared layer pipeline prefill, followed by the shared serial decode.
// The last stage owns the logits. Sampling streams the logits to the lead, which chooses the next input token.
#include <algorithm>
#include <array>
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

#include "strix/ernie/draft.hpp"
#include "strix/env_flags.hpp"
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
    std::uint32_t flags;        // sampling or a speculative request
    std::uint32_t window;
};
inline constexpr std::uint32_t kRequestProtocol = 0x32524345U;
static_assert(sizeof(RequestHeader) == 24);
inline constexpr std::uint32_t kSample = 1U, kSpeculate = 2U, kModel = 4U;
inline constexpr auto kVerifyRows = dspark_declaration.max_k + 1U;
static_assert(std::size(draft_data::speculation::verify_prior_ms) == kVerifyRows);
inline constexpr auto kPoolRows = model::narrow<std::uint32_t>(draft_data::attention::compress_ratios[0]);

// HCA compressor carries rows in a position-modulo ring. Within one pool group a rejected
// row cannot overwrite the committed rows of that group; crossing a group would need a snapshot.
[[nodiscard]] inline constexpr std::uint32_t verify_room(std::uint32_t position) {
    return std::min(kVerifyRows, kPoolRows - position % kPoolRows);
}

enum class WindowOp : std::uint32_t { end, verify, commit, propose };
struct WindowCommand {
    WindowOp op;
    std::uint32_t rows;
    std::uint32_t anchor = 0;
};
static_assert(sizeof(WindowCommand) == 12);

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
    std::string draft{draft_data::speculation::default_arm};
    bool draft_given = false;
    std::uint32_t window = kDefaultWindow;   // --prefill-window N: prompt window rows (the lead's choice, sent to rank 1)
    // --window-costs R:MS[,R:MS...]: measured half-window (one stage, one window) ms per window width on this deployment;
    // when given, each prompt takes layers::two_stage_window_rows over them (prompt_window), else `window`.
    std::vector<::strix::pair::layers::WindowCost> window_costs;
};

// The prompt window of one request: the shared two-stage selector over the measured costs, else the fixed width.
[[nodiscard]] inline std::uint32_t prompt_window(const Settings& settings, std::size_t prompt) {
    const auto w = ::strix::pair::layers::two_stage_window_rows(prompt, settings.window_costs);
    return w != 0U ? w : settings.window;
}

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
    } else if (a == "--draft") {
        settings.draft = value();
        if (settings.draft != "off" && settings.draft != "auto" &&
            std::ranges::find(draft_data::speculation::arms, settings.draft) == std::end(draft_data::speculation::arms))
            throw std::invalid_argument("--draft expects off, auto, lookup or dspark");
        settings.draft_given = true;
    } else if (a == "--prefill-window") {
        const auto v = number(value());
        if (v == 0UL || v > kMaxRows || v % kAttentionPiece != 0UL)
            throw std::invalid_argument("--prefill-window must be a multiple of " + std::to_string(kAttentionPiece) +
                                        ", at most " + std::to_string(kMaxRows));
        settings.window = static_cast<std::uint32_t>(v);
    } else if (a == "--window-costs") {
        const std::string list = value();
        std::vector<::strix::pair::layers::WindowCost> costs;
        for (std::size_t at = 0; at <= list.size();) {
            const auto end = std::min(list.find(',', at), list.size());
            const auto item = list.substr(at, end - at);
            const auto colon = item.find(':');
            if (colon == std::string::npos) throw std::invalid_argument("--window-costs takes ROWS:MS[,ROWS:MS...]");
            const auto rows = number(item.substr(0, colon));
            const double ms = std::stod(item.substr(colon + 1U));
            if (rows == 0UL || rows > kMaxRows || rows % kAttentionPiece != 0UL || !(ms > 0.0))
                throw std::invalid_argument("--window-costs: rows a multiple of " + std::to_string(kAttentionPiece) + " up to " +
                                            std::to_string(kMaxRows) + ", ms > 0");
            costs.push_back({static_cast<std::uint32_t>(rows), ms});
            at = end + 1U;
        }
        settings.window_costs = std::move(costs);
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
// Follow device: follow_rows(info, seam, logits) runs layers [kCut, kLayers) + head on the step's rows (one decode row, or
// a verify window in one call) and fills the logits of every row ([rows][vocabulary] floats); head_logits() returns the logits of the last prompt row once the prompt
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
    std::uint64_t cycles = 0;
    std::string speculation{};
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
    options.profile = ::strix::env_flag_default_off("STRIX_ERNIE_PAIR_PROFILE");  // per-window transfer ms on stderr
    const auto pipe = std::make_unique<::strix::pair::Pipe>(
        rank == 0U ? 0U : 1U, count, [&link](std::span<const std::byte> d) { link.send(d); },
        [&link](std::span<std::byte> d) { link.receive(d); },
        [&link] {
            if constexpr (requires { link.abort(std::string{}); }) link.abort("ernie pair prefill stopped");
        },
        std::move(options), [&] { return device.make_staging(std::size_t{window} * ops.row_bytes); });
    auto stats = layers::prefill(place, prompt, window, identity, rank == 0U ? nullptr : pipe.get(), rank == 0U ? pipe.get() : nullptr, ops);
    if constexpr (requires { device.observe_prefill(stats); }) device.observe_prefill(stats);  // probes (native rank)
    return stats;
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
                                   request.sample ? kSample : 0U, request.window});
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
    result.cycles = result.generated;
    result.total_ms = elapsed();
    return result;
}

template <class Link>
void lead_done(Link& link) { send_value(link, RequestHeader{kRequestProtocol, 0U, 0U, 0U, 0U, 0U}); }

// Target-state hooks for the rank that owns the model drafter.
struct FollowerDraft {
    std::function<bool(std::uint32_t)> start;
    std::function<void(std::uint32_t, std::uint32_t)> keep;
    std::function<void(std::span<const float>, std::uint32_t, std::uint32_t, std::span<std::uint32_t>)> propose;
};

// A follow device that returns only the greedy ids of a step (follow_ids: same ids as follow_rows + first_argmax, e.g.
// through an EXACT screened head). Devices without it keep follow_rows + first_argmax.
template <class Device>
concept GreedyIdsDevice = requires(Device& d, const StepInfo& info, std::span<const float> seam,
                                   std::span<std::uint32_t> ids) { d.follow_ids(info, seam, ids); };

template <class Device, class Link>
std::uint64_t follow_windows(Device& device, Link& link, const RequestHeader& request, const FollowerDraft& draft,
                             bool model) {
    send_value(link, first_argmax(device.head_logits()));
    if ((request.flags & kModel) != 0U) send_value(link, std::uint32_t{model});
    std::uint32_t position = request.rows, staged = 0;
    bool need_noise = true;
    std::vector<float> seam(kFlatFloats), logits;
    std::array<std::uint32_t, kVerifyRows> ids{};
    for (;;) {
        WindowCommand command{};
        receive_value(link, command);
        const auto rows = command.rows;
        switch (command.op) {
        case WindowOp::end:
            if (staged || rows != 0U) throw std::runtime_error("ernie pair: invalid verify end");
            return position - request.rows + 1U;
        case WindowOp::verify:
            if (staged || rows == 0U || rows > verify_room(position) || rows > request.rows + request.tokens - 1U - position)
                throw std::runtime_error("ernie pair: invalid verify window");
            {  // the window in one call: the forward and the head are batch invariant (bits of every row = one-row calls)
                seam.resize(std::size_t{rows} * kFlatFloats);
                link.receive(std::as_writable_bytes(std::span(seam)));
                const StepInfo info{request.chat, position, rows, false};
                if constexpr (GreedyIdsDevice<Device>) {
                    device.follow_ids(info, seam, std::span(ids).first(rows));
                } else {
                    device.follow_rows(info, seam, logits);
                    const std::size_t vocab = logits.size() / rows;
                    for (std::uint32_t row = 0; row < rows; ++row)
                        ids[row] = first_argmax(std::span<const float>(logits).subspan(std::size_t{row} * vocab, vocab));
                }
                seam.resize(kFlatFloats);
            }
            link.send(std::as_bytes(std::span(ids).first(rows)));
            staged = rows;
            break;
        case WindowOp::commit:
            if (!staged || rows > staged) throw std::runtime_error("ernie pair: invalid verify commit");
            if (rows < staged) device.rewind(position + rows);
            if (model) draft.keep(position, rows);
            position += rows;
            staged = 0;
            break;
        case WindowOp::propose: {
            if (staged || !model || rows == 0U || rows > dspark_declaration.max_k ||
                position + dspark_declaration.block > draft_data::speculation::context_positions)
                throw std::runtime_error("ernie pair: invalid draft request");
            const auto hidden = static_cast<std::size_t>(draft_data::dims::hidden);
            std::vector<float> embedding(hidden * (need_noise ? 2U : 1U));
            link.receive(std::as_writable_bytes(std::span(embedding)));
            need_noise = false;
            draft.propose(embedding, command.anchor, position, std::span(ids).first(rows));
            link.send(std::as_bytes(std::span(ids).first(rows)));
            break;
        }
        default:
            throw std::runtime_error("ernie pair: unknown verify command");
        }
    }
}

// The follower serves whole requests over the same link until the lead marks the run done.
template <class Device, class Link>
std::uint64_t follow(Device& device, Link& link, const FollowerDraft& draft = {}) {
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
        if (h.rows >= kContextMax || h.tokens == 0U || h.tokens > kContextMax - h.rows || (h.flags != 0U && h.flags != kSample &&
             h.flags != kSpeculate && h.flags != (kSpeculate | kModel)))
            throw std::runtime_error("ernie pair: invalid request shape");
        prompt.resize(h.rows);
        link.receive(std::as_writable_bytes(std::span(prompt)));
        device.reset();
        const bool model = (h.flags & kModel) != 0U && draft.start && draft.start(h.rows);
        (void)prefill_prompt(device, link, 1U, std::span<const std::uint32_t>(prompt), h.window, h.chat);
        if ((h.flags & kSpeculate) != 0U) {
            if (model) draft.keep(0U, h.rows);
            steps += follow_windows(device, link, h, draft, model);
            if (model) (void)draft.start(0U);
            device.reset();
            continue;
        }
        std::span<const float> scores = device.head_logits();

        layers::DecodeOps ops;
        ops.row_bytes = kFlatFloats * sizeof(float);
        ops.allow_early_stop = true;
        unsigned position = h.rows;
        ops.import_row = [&](std::span<const std::byte> bytes) { std::memcpy(seam.data(), bytes.data(), bytes.size()); };
        // Greedy requests take only the id of each step (follow_ids); sampled ones the logits.
        const bool sampled = (h.flags & kSample) != 0U;
        std::array<std::uint32_t, 1> greedy{first_argmax(scores)};
        ops.forward = [&](std::uint32_t, bool) {
            const StepInfo info{h.chat, position++, 1U, false};
            if constexpr (GreedyIdsDevice<Device>) {
                if (!sampled) {
                    device.follow_ids(info, seam, greedy);
                    return;
                }
            }
            device.follow_rows(info, seam, logits);
            scores = logits;
        };
        ops.top = [&] {
            if constexpr (GreedyIdsDevice<Device>) {
                if (!sampled) return greedy[0];
            }
            return first_argmax(scores);
        };
        if ((h.flags & kSample) != 0U) {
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
