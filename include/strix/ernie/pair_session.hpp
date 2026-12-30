#pragma once
// ERNIE 5.5 Flash Preview pair session protocol (host only; no device and no transport dependency).
// A request header and prompt IDs open a shared layer pipeline prefill, followed by the shared serial decode.
// The last stage owns the logits. Sampling streams the logits to the lead, which chooses the next input token.
#include <algorithm>
#include <array>
#include <charconv>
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
#include <optional>
#include <ostream>
#include <vector>

#include "strix/ernie/draft.hpp"
#include "strix/exec/program.hpp"
#include "strix/core/head_readback.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/rank_layout.hpp"
#include "strix/pair/cohort_layers.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/profiles/ernie.hpp"
#include "strix/token_sampling.hpp"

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
inline constexpr std::uint32_t kLegacyServeSlots = 16U;
inline constexpr std::uint32_t kServeSlots = 32U;
[[nodiscard]] constexpr std::uint32_t serve_verify_rows(std::uint32_t slots) {
    return std::max(kLegacyServeSlots, slots) + kVerifyRows - 1U;
}
static_assert(std::size(draft_data::drafter::policy::verify_prior_ms) == kVerifyRows);
inline constexpr auto kPoolRows = model::narrow<std::uint32_t>(draft_data::attention::compress_ratios[0]);

// HCA compressor carries rows in a position-modulo ring. Within one pool group a rejected
// row cannot overwrite the committed rows of that group; crossing a group would need a snapshot.
[[nodiscard]] inline constexpr std::uint32_t verify_room(std::uint32_t position) {
    return std::min(kVerifyRows, kPoolRows - position % kPoolRows);
}

// live: rows = 1 keeps the model drafter fed, rows = 0 retires it for the request (the lead's selector left the arm).
enum class WindowOp : std::uint32_t { end, verify, commit, propose, live };
struct WindowCommand {
    WindowOp op;
    std::uint32_t rows;
    std::uint32_t anchor = 0;  // proposal anchor, or 1 to return every scored verify row
};
static_assert(sizeof(WindowCommand) == 12);

// The HTTP pair can interleave requests at window/commit boundaries. Both ranks are
// started together with the same slot plan. The native CLI keeps the original wire.
// resume: open a lane on the rows both ranks still hold from the lane's previous request (prefix reuse of the layer
// pair, negotiated in agree_cohort). The lead sends ResumeHeader, the RequestHeader of the WHOLE prompt and only the
// suffix tokens; both ranks rewind the lane to ResumeHeader::retained and run the suffix through the prompt pipeline at
// that position (prefill_prompt `base`).
enum class CohortOp : std::uint32_t { open = 0x33435245U, window, done, decode_round, verify_round, commit_round,
                                      propose_round, resume };
struct CohortCommand {
    CohortOp op;
    std::uint32_t lane;  // slot ID, or number of slots for decode_round / verify_round / propose_round
};
static_assert(sizeof(CohortCommand) == 8);
struct ResumeHeader {
    std::uint32_t retained;  // rows kept from the lane's previous request: > 0, a multiple of kPoolRows, < prompt rows
    std::uint32_t reserved = 0U;
};
static_assert(sizeof(ResumeHeader) == 8);
// One lane of a propose_round (draft_lanes): the lane's WindowOp::propose fields. noise = 1: the noise row follows the
// anchor row of this lane in the embedding payload (the lane's first proposal of the request).
struct ProposeLane {
    std::uint32_t lane, rows, anchor, noise;
};
static_assert(sizeof(ProposeLane) == 16);

struct ServeGroup {
    session::SlotRows extent;
    std::uint32_t scores = 0;
};
static_assert(sizeof(ServeGroup) == 12U);

struct ServeReply {
    std::vector<std::uint32_t> ids;
    std::vector<std::vector<float>> scores;

    // A group index is local to one pass. Keep capacity, never the contents
    // of a scored lane that previously occupied an ID-only group's index.
    void reset(std::size_t groups) {
        ids.clear();
        scores.resize(groups);
        for (auto& row : scores) row.clear();
    }
};

struct StepInfo {
    unsigned chat = 0, position = 0, rows = 0;
    exec::Phase phase = exec::Phase::decode;
    [[nodiscard]] bool first() const { return phase == exec::Phase::prefill && position == 0U; }
};

using ::strix::core::first_argmax;

// Decode and verify use every index head. Older ranks gated all sparse rows,
// so even an otherwise default pair must negotiate a different arithmetic word.
inline constexpr char kIndexPolicy[] = "mla-index-phase-v2";
inline constexpr std::uint32_t kDenseIndexRows =
    draft_data::attention::indexer::index_topk + draft_data::attention::sliding_window;

// ---- one option parser and one resolver (native rank and service) ----------------------------------------------------
struct ExactSchedule {
    bool hca_group_sweep = false;
    bool compact_head = false;
};

struct Settings {
    unsigned rank = 2;                       // --rank 0|1 (2 = not given)
    std::string model;                       // --model DIR: this rank's checkpoint copy (weights, tokenizer.json)
    std::uint16_t port = kDefaultPort;       // --port P (tcp transport)
    std::uint32_t context = kContextLimit;   // --ctx N: positions per request (cache size), at most kContextMax
    bool context_given = false;
    std::string draft{draft_data::drafter::policy::default_arm};
    bool draft_given = false;
    bool no_mtp = false;
    std::uint32_t draft_depth = kVerifyRows - 1U;
    bool decoded_tile = false;
    bool prompt_e4m3_f16 = false;
    bool index_bf16 = false;                 // BF16 tensor index scores on flash prefill launches (needs decoded_tile)
    bool expert_grouping = true;
    bool greedy_id_only = true;
    ExactSchedule schedule;
    bool window_given = false;
    std::string expert_pack;
    PrefillIu4 prefill_iu4;                  // STRIX_MOE_EXPERT_GEMM=w4a4 (fast/turbo): routed layers on the grouped W4A4 prefill, by the a4 policy
    profile::Resolution product;

    // index_bf16 changes rows only under decoded_tile (the flash attend), so it adds no case here.
    [[nodiscard]] bool approximate_prefill() const noexcept { return decoded_tile || prompt_e4m3_f16 || prefill_iu4.any(); }
    std::uint32_t window = kDefaultWindow;   // --prefill-window N: prompt window rows (the lead's choice, sent to rank 1)
    // --window-costs R:MS[,R:MS...]: measured half-window (one stage, one window) ms per window width on this deployment;
    // when given, each prompt takes layers::two_stage_window_rows over them (prompt_window), else `window`.
    std::vector<::strix::pair::layers::WindowCost> window_costs;
};

// Profile switches are collected by the shared resolver before parsing the remaining rank or service arguments.
inline void resolve_profile(std::vector<std::string>& args, Settings& settings, profile::Lookup env = {}) {
    profile::Inputs inputs;
    inputs.backend = "hip";
    inputs.env = std::move(env);
    profile::take_options(kProfileEngine, args, inputs);
    if (!inputs.profile) inputs.profile = kDefaultProfile;
    settings.product = profile::resolve(kProfileEngine, inputs);
    const auto& window = *settings.product.find("prefill_window");
    const auto& draft = *settings.product.find("draft");
    const auto& depth = *settings.product.find("draft_depth");
    const auto boolean = [&](std::string_view name) {
        const auto& value = settings.product.find(name)->value;
        if (value != "0" && value != "1")
            throw std::invalid_argument(std::string(name) + " expects 0 or 1");
        return value == "1";
    };
    const auto number = [](const profile::Entry& entry) {
        std::uint32_t n = 0;
        const auto* end = entry.value.data() + entry.value.size();
        const auto [ptr, ec] = std::from_chars(entry.value.data(), end, n);
        if (ec != std::errc{} || ptr != end)
            throw std::invalid_argument(std::string(entry.lever->option) + " needs a non-negative integer");
        return n;
    };
    settings.window = number(window);
    if (settings.window == 0U || settings.window > kMaxRows || settings.window % kAttentionPiece != 0U)
        throw std::invalid_argument("--prefill-window must be a multiple of " + std::to_string(kAttentionPiece) +
                                    ", at most " + std::to_string(kMaxRows));
    settings.window_given = window.status == profile::Status::explicit_cli;
    settings.draft = draft.value;
    if (settings.draft != "off" && settings.draft != "auto" &&
        std::ranges::find(draft_data::drafter::arms, settings.draft) == std::end(draft_data::drafter::arms))
        throw std::invalid_argument("--draft expects off, auto, lookup or dspark");
    settings.draft_given = draft.status == profile::Status::explicit_cli || draft.status == profile::Status::off;
    settings.draft_depth = number(depth);
    if (settings.draft_depth >= kVerifyRows)
        throw std::invalid_argument("--draft-depth must be 0.." + std::to_string(kVerifyRows - 1U));
    settings.decoded_tile = boolean("decoded_tile");
    settings.prompt_e4m3_f16 = boolean("prompt_e4m3_f16");
    settings.index_bf16 = boolean("index_bf16");
    settings.expert_grouping = boolean("expert_grouping");
    if (settings.decoded_tile && settings.product.profile != profile::Name::fast && !settings.product.is_turbo())
        throw std::invalid_argument("decoded_tile requires --profile fast or turbo");
    if (settings.prompt_e4m3_f16 && settings.product.profile != profile::Name::fast && !settings.product.is_turbo())
        throw std::invalid_argument("prompt_e4m3_f16 requires --profile fast or turbo");
    if (settings.index_bf16 && settings.product.profile != profile::Name::fast && !settings.product.is_turbo())
        throw std::invalid_argument("index_bf16 requires --profile fast or turbo");
    settings.greedy_id_only = boolean("greedy_id_only");
    settings.schedule = {boolean("hca_group_sweep"), boolean("compact_head")};
    settings.product.weights.require_honoured();
    static_assert(kDefaultWindow == 2048U && kVerifyRows == 8U);  // ERNIE profile builtin values
}

// The FAST / TURBO prefill tiles a column selected ahead of qualification (profile::Status::provisional) run on the
// routes that keep no incumbent-row contract. A route that needs the incumbent rows (exact KV retention on one node,
// the tensor-parallel pair) declines them by name and runs the checkpoint-order arithmetic. An explicit setting
// (option or environment) and an --allow-pending run are the operator's choice and are never declined here.
// Returns whether any cell was declined; every decline is one strix-decline/v1 record of the resolution.
inline bool decline_provisional_prefill(Settings& settings, std::string_view reason, std::ostream& log) {
    if (settings.product.allow_pending) return false;
    bool declined = false;
    const auto drop = [&](std::string_view name, bool& flag) {
        const auto* entry = settings.product.find(name);
        if (!flag || entry == nullptr || entry->lever == nullptr || entry->status != profile::Status::provisional) return;
        flag = false;
        declined = true;
        settings.product.decline({std::string(entry->lever->env), entry->value, std::string(entry->lever->builtin),
                                  profile::DeclineOrigin::backend, {}, std::string(reason)}, log);
    };
    drop("decoded_tile", settings.decoded_tile);
    drop("prompt_e4m3_f16", settings.prompt_e4m3_f16);
    drop("index_bf16", settings.index_bf16);
    return declined;
}

// Diagnostic notice when --profile fast|turbo falls back from provisional fast prefill tiles because the profile
// ladder has no timing receipts covering this regime. Empty for exact, --allow-pending, explicit overrides of all
// provisional tiles, or once ladder receipts admit them.
[[nodiscard]] inline std::string prefill_ladder_fallback_notice(const Settings& settings) {
    const auto tier = settings.product.profile;
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return {};
    if (settings.product.allow_pending) return {};
    std::string lowered;
    std::string explicit_flags;
    bool decoded_tile_lowered = false;
    for (const auto& entry : settings.product.entries) {
        if (entry.lever == nullptr || !entry.ladder_lowered || entry.status != profile::Status::pending) continue;
        if (!lowered.empty()) lowered += ", ";
        lowered += entry.lever->name;
        if (!entry.lever->option.empty()) {
            if (!explicit_flags.empty()) explicit_flags += ' ';
            explicit_flags += std::string(entry.lever->option) + " 1";
        }
        if (entry.lever->name == "decoded_tile") decoded_tile_lowered = true;
    }
    if (lowered.empty()) return {};
    const bool empty_ladder = settings.product.engine != nullptr && settings.product.engine->ladder.empty();
    std::string line = "ernie: notice: --profile " + std::string(profile::name(tier)) + " fell back to " +
                       (settings.approximate_prefill() ? "incumbent prefill for unmeasured tiles"
                                                       : "checkpoint-order prefill sweeps") +
                       " (provisional " + lowered +
                       (decoded_tile_lowered ? "; grouped MXFP4 inactive without decoded_tile" : "") +
                       (empty_ladder ? "; empty profile ladder, no timing receipts registered"
                                     : "; unmeasured regime in profile ladder") +
                       "); pass --allow-pending (or STRIX_ERNIE_PROFILE_ALLOW_PENDING=1)";
    if (!explicit_flags.empty()) line += " or explicit " + explicit_flags;
    line += " to enable";
    return line;
}

// Call after consuming pair options so inspection and execution validate the same expert storage.
inline void resolve_prefill_iu4(Settings& settings) {
    const char* layer = envcfg::text("STRIX_ERNIE_PREFILL_IU4_LAYER");
    settings.prefill_iu4 = prefill_iu4_layers(settings.product.profile, moe_core::expert_gemm::override_from_env(),
                                             layer != nullptr ? layer : "");
    if (settings.prefill_iu4.any() && !settings.expert_pack.empty())
        throw std::invalid_argument("the W4A4 routed prefill (STRIX_MOE_EXPERT_GEMM=w4a4) requires checkpoint experts without a sidecar");
}

[[nodiscard]] inline std::string profile_json(const Settings& settings) {
    auto json = settings.product.json();
    json.pop_back();
    json += std::string(R"(,"index_policy":")") + kIndexPolicy + "\"";
    if (settings.prefill_iu4.any()) {
        json += ",\"prefill_iu4_layers\":" + std::to_string(settings.prefill_iu4.gate_up);
        json += ",\"prefill_iu4_down_layers\":" + std::to_string(settings.prefill_iu4.down);
    }
    json += settings.expert_pack.empty() ? R"(,"expert_storage":"checkpoint"})" :
                                           R"(,"expert_storage":"sp2-explicit","expert_pack_qualification":"pending"})";
    return json;
}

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
    const auto equal = a.find('=');
    const auto key = std::string_view(a).substr(0, equal);
    if (std::ranges::any_of(kProfileRows, [key](const auto& row) { return row.option == key; })) {
        if (equal == std::string::npos) (void)value();
        return true;
    }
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
    } else if (session::speculation_opt_out_argument(a)) settings.no_mtp = true;
    else if (a == "--expert-pack") {
        settings.expert_pack = value();
        if (settings.expert_pack.empty()) throw std::invalid_argument("--expert-pack requires a sidecar path");
        if (!permits_expert_sidecar(settings.product.profile))
            throw std::invalid_argument("--expert-pack requires --profile turbo");
    } else if (a == "--window-costs") {
        settings.window_costs = ::strix::pair::layers::parse_window_costs(value(), kMaxRows, kAttentionPiece);
    } else return false;
    return true;
}

[[nodiscard]] inline session::SpeculationDecision draft_decision(const Settings& settings, const char* environment) {
    return session::resolve_speculation_default({"ERNIE", true, true, true},
        {.cli_opt_out = settings.no_mtp, .environment = environment});
}

[[nodiscard]] inline std::string_view draft_mode(const Settings& settings,
        const char* environment = envcfg::lookup_unrecorded(session::speculation_environment)) {
    return draft_decision(settings, environment).enabled ? std::string_view(settings.draft) : "off";
}

// The single validation: a rank, its checkpoint copy.
inline void resolve_settings(const Settings& settings) {
    if (settings.rank > 1U) throw std::invalid_argument("--rank 0|1 is required");
    if (settings.model.empty()) throw std::invalid_argument("--model DIR (this rank's checkpoint copy) is required");
}

using ::strix::pair::RankLayout;
using ::strix::pair::RankOptions;
using ::strix::pair::rank_layout_name;
using ::strix::pair::resolve_rank_layout;

// CLI ranks agree the explicit E4M3 and W4A4 arithmetic in the layout hello. The HTTP layer pair
// uses the same word in agree_cohort. Legacy decoded_tile admission stays with the layout resolver; the hello carries
// pair_arithmetic below, which adds the tiles and the rot-lut pack to this word.
[[nodiscard]] inline std::uint64_t prompt_program(const Settings& settings) {
    std::string identity;
    if (settings.prompt_e4m3_f16) {
        const auto* entry = settings.product.find("prompt_e4m3_f16");
        if (entry != nullptr && entry->lever != nullptr)
            for (const auto& declared : entry->lever->identity)
                if (declared.value == "1") identity = declared.identity;
        if (identity.empty()) throw std::logic_error("prompt_e4m3_f16 has no declared identity");
    }
    if (settings.prefill_iu4.any())
        identity += "+w4a4-r128-g32-v1:" + std::to_string(settings.prefill_iu4.gate_up) +
                    ":" + std::to_string(settings.prefill_iu4.down);
    return identity.empty() ? 0U : ::strix::pair::prompt_program_word(identity);
}

// The arithmetic word both ranks agree before either loads a prompt: the prompt program above, the resolved
// decoded_tile and index_bf16 cells (index_bf16 only acts under decoded_tile) and the tag of a bound rot-lut pack
// (rot_lut_family::Binding::summary.tag: identity '@' content digest; empty: no pack). A mismatched index policy,
// resolved cell or pack is refused by agree_rank_layout / agree_cohort.
[[nodiscard]] inline std::uint64_t pair_arithmetic(const Settings& settings, std::string_view rot_lut_tag = {}) {
    const auto program = prompt_program(settings);
    const bool index_bf16 = settings.decoded_tile && settings.index_bf16;
    std::string identity = std::string(kIndexPolicy) + "|program=" + std::to_string(program);
    if (settings.decoded_tile) identity += "|decoded_tile";
    if (index_bf16) identity += "|index_bf16";
    if (!rot_lut_tag.empty()) identity += "|rot-lut=" + std::string(rot_lut_tag);
    return ::strix::pair::prompt_program_word(identity);
}

// Default STRIX_TP_CHANNEL is on for host-only transports and off when a direct DeviceExchange (usb4gpu) is open,
// so opting into usb4gpu routes via DeviceExchange without requiring STRIX_TP_CHANNEL=0, while explicit 1/0 overrides.
[[nodiscard]] inline bool tp_channel_requested(bool direct_available, const char* raw) noexcept {
    return envcfg::parse_flag(raw, !direct_available);
}
[[nodiscard]] inline bool tp_channel_requested(bool direct_available) {
    return envcfg::flag("STRIX_TP_CHANNEL", !direct_available);
}

template <class Link>
RankOptions agree_rank_layout(Link& link, unsigned rank, const RankOptions& options) {
    constexpr std::uint32_t kNativeRankProtocol = 0x45525031U;  // ERNIE rank startup v1
    return ::strix::pair::agree_rank_layout(link, rank, options, kNativeRankProtocol, kContextMax);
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
    // Speculative verify carries the scores of each window's last row (and of the prompt's last row) to the lead, so a
    // sampled lane of the served cohort can decide its token (read_slot_logits). Implied by `sample`.
    bool final_logits = false;
    TokenSamplingPolicy sampling;
};
struct LeadResult {
    std::uint32_t generated = 0;
    double ttft_ms = 0, total_ms = 0;
    std::string finish = "length";   // length | stop | context | cancelled
    std::uint64_t cycles = 0;
    std::string speculation{};
};

using ::strix::pair::layers::receive_value;
using ::strix::pair::layers::send_value;

// Both peers must allocate the same number of histories, enforce the same
// context ceiling and run the same arithmetic (pair_arithmetic: prompt program,
// prefill tiles and rot-lut pack; folded into the protocol word, so a pair at
// the incumbent arithmetic sends the same bytes).
// Check the plan before either peer accepts a prompt.
// draft_lanes: drafted rounds whose proposals of a round travel as one propose_round (a third word, so a peer built
// without the command refuses the hello instead of failing in a round).
// prefix_resume: both ranks keep each lane's rows between requests and accept CohortOp::resume. Off sends the incumbent
// protocol word; a launch where only one rank has it on is refused here.
template <class Link>
void agree_cohort(Link& link, unsigned rank, std::uint32_t slots, std::uint32_t context,
                  bool grouped = false, bool drafted_rounds = false, std::uint64_t program = 0U,
                  bool draft_lanes = false, bool prefix_resume = false) {
    constexpr auto packed_protocol = 0x34524345U;
    constexpr auto drafted_protocol = 0x35524345U;
    constexpr auto lanes_protocol = 0x00010000U;
    constexpr auto resume_bit = 0x00400000U;
    const auto protocol = (drafted_rounds ? drafted_protocol + (grouped ? 0x01000000U : 0U) + (draft_lanes ? lanes_protocol : 0U)
                                          : grouped ? packed_protocol : kRequestProtocol) ^
                          (prefix_resume ? resume_bit : 0U);
    const auto program_fold = static_cast<std::uint32_t>(program ^ (program >> 32U));
    const std::array local{protocol ^ program_fold, slots, context};
    std::array<std::uint32_t, 3> peer{};
    if (rank == 0U) {
        send_value(link, local);
        receive_value(link, peer);
    } else {
        receive_value(link, peer);
        send_value(link, local);
    }
    if (local != peer) throw std::runtime_error("ernie pair: serve protocol (packed rounds, drafted rounds, draft_lanes, "
                                                "--prefix-cache), pair arithmetic (prompt program, decoded_tile, "
                                                "index_bf16 or rot-lut pack), slots or context differ between ranks");
}

inline void check_window(std::uint32_t window) {
    if (window == 0U || window > kMaxRows || window % kAttentionPiece != 0U)
        throw std::invalid_argument("ernie pair: the prompt window must be a multiple of " + std::to_string(kAttentionPiece) +
                                    " rows, at most " + std::to_string(kMaxRows));
}

// ERNIE's specification data for the shared two-stage pipeline: the cut, the layer count and the identity tag.
[[nodiscard]] inline ::strix::pair::layers::Placement placement(unsigned rank) { return {{0U, kCut, kLayers}, rank}; }
[[nodiscard]] inline std::uint64_t prompt_identity(std::span<const std::uint32_t> prompt, std::uint32_t window) {
    const std::uint32_t cuts[] = {0U, kCut, kLayers};
    return ::strix::pair::layers::pipeline_identity("ernie55|" + std::to_string(kLayers) + "|" + std::to_string(window),
                                                    cuts, prompt);
}

// A compact prompt pick has the same winner as the complete score row.
// Devices without it always materialize logits and use the host rule.
template <class Device>
concept PromptPickDevice = requires(Device& d) { d.stage_ops(0U, false, 0U); d.prompt_token(); };

struct PromptPick {
    std::uint32_t token;
    std::span<const float> scores;
};

template <class Device>
PromptPick prompt_pick(Device& device, bool need_scores) {
    if constexpr (PromptPickDevice<Device>)
        if (!need_scores) return {device.prompt_token(), {}};
    const auto scores = device.head_logits();
    if (scores.empty()) throw std::logic_error("ernie pair: missing prompt logits");
    return {first_argmax(scores), scores};
}

// The prompt on this rank: the shared two-stage prefill over the link (pipe joined on return). base: the position of the
// first row of `prompt` (a resumed lane runs only its suffix). base is a multiple of kPoolRows (= the attention piece), so
// every attention piece and compressor group of the suffix keeps the absolute alignment of the cold prompt. A device
// without stage_ops(chat, need_scores, base) or stage_ops(chat, base) runs whole prompts only.
template <class Device>
::strix::pair::layers::StageOps prompt_stage_ops(Device& device, unsigned chat, std::uint32_t base, bool need_scores) {
    if constexpr (PromptPickDevice<Device>) {
        return device.stage_ops(chat, need_scores, base);
    } else if constexpr (requires { device.stage_ops(chat, base); }) {
        return device.stage_ops(chat, base);
    } else {
        if (base != 0U) throw std::logic_error("ernie pair: this device runs whole prompts only (no resume)");
        return device.stage_ops(chat);
    }
}
template <class Device, class Link>
::strix::pair::layers::PrefillStats prefill_prompt(Device& device, Link& link, unsigned rank,
                                                    std::span<const std::uint32_t> prompt, std::uint32_t window, unsigned chat,
                                                    std::uint32_t base = 0U, bool need_scores = false) {
    if (base % kPoolRows != 0U) throw std::logic_error("ernie pair: a resumed prompt starts on a compressor group");
    const auto ops = prompt_stage_ops(device, chat, base, need_scores);
    ::strix::pair::PipeOptions options;
    options.profile_label = "ernie-pair-profile";
    options.profile = ::strix::env_flag_default_off("STRIX_ERNIE_PAIR_PROFILE");  // per-window transfer ms on stderr
    auto stats = ::strix::pair::layers::prefill_two_stage(
        placement(rank), prompt, window, prompt_identity(prompt, window), link, ops, std::move(options),
        [&] { return device.make_staging(std::size_t{window} * ops.row_bytes); }, "ernie pair prefill stopped");
    if constexpr (requires { device.observe_prefill(stats); }) device.observe_prefill(stats);  // probes (native rank)
    return stats;
}

template <class Link>
::strix::pair::layers::Link layer_link(Link& link) { return ::strix::pair::layers::link_of(link); }

// The scores of one row to the lead: the width, then the floats in the shared logit frames.
template <class Link>
void send_scores(Link& link, std::span<const float> scores) {
    send_value(link, static_cast<std::uint32_t>(scores.size()));
    ::strix::pair::layers::send_chunked(layer_link(link), std::as_bytes(scores), kLogitFrameFloats * sizeof(float));
}
template <class Link>
void receive_scores(Link& link, std::vector<float>& scores) {
    std::uint32_t vocab = 0;
    receive_value(link, vocab);
    if (vocab == 0U) throw std::runtime_error("ernie pair: the follower returned no logits");
    scores.resize(vocab);
    ::strix::pair::layers::receive_chunked(layer_link(link), std::as_writable_bytes(std::span(scores)),
                                           kLogitFrameFloats * sizeof(float));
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
    const auto place = placement(0U);
    std::span<const float> seam;
    std::vector<float> logits;
    layers::DecodeOps ops;
    ops.row_bytes = kFlatFloats * sizeof(float);
    ops.allow_early_stop = true;
    ops.forward = [&](std::uint32_t token, bool) {
        const StepInfo info{request.chat, prompt_rows + result.generated - 1U, 1U, exec::Phase::decode};
        seam = device.lead_rows(std::span(&token, 1), info);
        if (seam.size() != kFlatFloats) throw std::logic_error("ernie pair: wrong seam size");
    };
    ops.export_row = [&](std::span<std::byte> bytes) { std::memcpy(bytes.data(), seam.data(), bytes.size()); };
    ops.visit_token = [&](std::uint32_t& id) {
        if (request.sample) {
            receive_scores(link, logits);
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

// TP has the whole prompt on both ranks. Keep the same lead-only prompt contract as the layer pipeline.
template <class Link>
void send_tp_prompt(Link& link, unsigned chat, std::span<const std::uint32_t> prompt, unsigned generate) {
    send_value(link, RequestHeader{kRequestProtocol, static_cast<std::uint32_t>(prompt.size()), generate, chat, 0U, 0U});
    link.send(std::as_bytes(prompt));
}

template <class Link>
bool receive_tp_prompt(Link& link, unsigned chat, unsigned context, std::vector<std::uint32_t>& prompt, unsigned& generate) {
    RequestHeader h{};
    receive_value(link, h);
    if (h.protocol != kRequestProtocol || h.flags != 0U || h.window != 0U)
        throw std::runtime_error("ERNIE TP: invalid prompt header");
    if (h.rows == 0U && h.tokens == 0U && h.chat == 0U) return false;
    if (h.chat != chat || h.rows == 0U || h.rows >= context || h.tokens == 0U ||
        h.tokens > context - h.rows)
        throw std::runtime_error("ERNIE TP: invalid prompt extent");
    prompt.resize(h.rows);
    link.receive(std::as_writable_bytes(std::span(prompt)));
    generate = h.tokens;
    return true;
}


// Target-state hooks for the rank that owns the model drafter.
struct FollowerDraft {
    std::function<bool(std::uint32_t)> start;
    std::function<void(std::uint32_t, std::uint32_t)> keep;
    std::function<void(std::span<const float>, std::uint32_t, std::uint32_t, std::span<std::uint32_t>)> propose;
    std::function<void(bool)> live;  // optional: false retires the model drafter for the request (DsparkBinding::set_live)
    // optional: start(rows) for a lane resumed at `base` (only the suffix rows run through the forward). False, or absent:
    // the request runs without the model drafter (its draft context would miss rows the forward does not revisit).
    std::function<bool(std::uint32_t rows, std::uint32_t base)> resume;
};
// One lane of a multi-lane proposal (draft_lanes): the arguments FollowerDraft::propose of that lane receives.
struct DraftLane {
    std::uint32_t lane = 0;
    std::span<const float> embedding;  // the anchor row (+ the noise row on the lane's first proposal)
    std::uint32_t anchor = 0, position = 0;
    std::span<std::uint32_t> ids;      // out: one proposal per element
};
// The proposals of several lanes in shared drafter passes (empty: every lane proposes through its own hook). The ids
// of each lane equal what its FollowerDraft::propose would write.
using FollowerDraftLanes = std::function<void(std::span<const DraftLane>)>;
// One lane of a lead's multi-lane proposal (PairDraft::propose_round): `depth` proposals after `anchor` into *out.
struct LaneProposal {
    std::uint32_t lane = 0, anchor = 0, depth = 0;
    std::vector<std::uint32_t>* out = nullptr;
};

// A follow device that returns only the greedy ids of a step (follow_ids: same ids as follow_rows + first_argmax, e.g.
// through an EXACT screened head). Devices without it keep follow_rows + first_argmax.
template <class Device>
concept GreedyIdsDevice = requires(Device& d, const StepInfo& info, std::span<const float> seam,
                                   std::span<std::uint32_t> ids) { d.follow_ids(info, seam, ids); };

// Return the exact ids of the whole window and just the score rows the
// leader consumes. Older devices supply the complete matrix in either case.
template <class Device>
std::span<const float> follow_scored_window(Device& device, const StepInfo& info, std::span<const float> seam,
                                            std::span<std::uint32_t> ids, bool all, std::vector<float>& logits) {
    if constexpr (requires { device.follow_final(info, seam, ids, logits); }) {
        if (!all && info.rows > 1U) {
            device.follow_final(info, seam, ids, logits);
            if (logits.empty()) throw std::logic_error("ernie pair: missing final scores");
            return logits;
        }
    }
    device.follow_rows(info, seam, logits);
    if (logits.empty() || logits.size() % info.rows) throw std::logic_error("ernie pair: malformed verify scores");
    const auto vocab = logits.size() / info.rows;
    const auto payload = std::span<const float>(logits);
    for (std::size_t row = 0; row < ids.size(); ++row)
        ids[row] = first_argmax(payload.subspan(row * vocab, vocab));
    return all ? payload : payload.last(vocab);
}

struct FollowerWindowState {
    RequestHeader request;
    std::uint32_t position;
    bool model;
    std::uint32_t staged = 0;
    bool need_noise = true;
    bool live = model;
};

template <class Device, class Link>
void announce_window(Device& device, Link& link, const FollowerWindowState& state) {
    const auto pick = prompt_pick(device, (state.request.flags & kSample) != 0U);
    send_value(link, pick.token);
    if ((state.request.flags & kModel) != 0U) send_value(link, std::uint32_t{state.model});
    if ((state.request.flags & kSample) != 0U) send_scores(link, pick.scores);
}

template <class Device, class Link>
bool follow_window(Device& device, Link& link, FollowerWindowState& state, const FollowerDraft& draft,
                   const WindowCommand& command, std::span<float> seam, std::vector<float>& logits) {
    auto& [request, position, model, staged, need_noise, live] = state;
    const bool scores = (request.flags & kSample) != 0U;
    std::array<std::uint32_t, kVerifyRows> ids{};
    const auto rows = command.rows;
    switch (command.op) {
    case WindowOp::end:
        if (staged || rows != 0U) throw std::runtime_error("ernie pair: invalid verify end");
        return true;
    case WindowOp::verify:
        if (staged || rows == 0U || rows > verify_room(position) || rows > request.rows + request.tokens - 1U - position)
            throw std::runtime_error("ernie pair: invalid verify window");
    {
        if (command.anchor > 1U || (command.anchor != 0U && !scores))
            throw std::runtime_error("ernie pair: invalid verify score policy");
        // The window in ONE receive and ONE forward of k rows (the lead's single seam send); greedy picks on the
        // device (follow_ids), a sampled request can read the entire verify window.
        const auto window = seam.first(std::size_t{rows} * kFlatFloats);
        link.receive(std::as_writable_bytes(window));
        const StepInfo info{request.chat, position, rows, exec::Phase::verify};
        const auto picks = std::span(ids).first(rows);
        std::span<const float> payload;
        if (scores) payload = follow_scored_window(device, info, window, picks, command.anchor != 0U, logits);
        else device.follow_ids(info, window, picks);
        link.send(std::as_bytes(picks));
        if (scores) send_scores(link, payload);
    }
        staged = rows;
        break;
    case WindowOp::commit:
        if (!staged || rows > staged) throw std::runtime_error("ernie pair: invalid verify commit");
        if (rows < staged) device.rewind(position + rows);
        if (model && live) draft.keep(position, rows);
        position += rows;
        staged = 0;
        break;
    case WindowOp::propose: {
        if (staged || !model || !live || rows == 0U || rows > dspark_declaration.max_k ||
            position + dspark_declaration.block > draft_data::drafter::policy::context_positions)
            throw std::runtime_error("ernie pair: invalid draft request");
        const auto hidden = static_cast<std::size_t>(draft_data::dims::hidden);
        std::vector<float> embedding(hidden * (need_noise ? 2U : 1U));
        link.receive(std::as_writable_bytes(std::span(embedding)));
        need_noise = false;
        draft.propose(embedding, command.anchor, position, std::span(ids).first(rows));
        link.send(std::as_bytes(std::span(ids).first(rows)));
        break;
    }
    case WindowOp::live:
        if (staged || rows > 1U || (rows == 1U && !live)) throw std::runtime_error("ernie pair: invalid live command");
        if (rows == 0U && live) {
            live = false;
            if (draft.live) draft.live(false);
        }
        break;
    default:
        throw std::runtime_error("ernie pair: unknown verify command");
    }
    return false;
}

inline void check_request(const RequestHeader& h) {
    if (h.protocol != kRequestProtocol) throw std::runtime_error("ernie pair: request protocol mismatch");
    check_window(h.window);
    if (h.rows == 0U || h.rows >= kContextMax || h.tokens == 0U || h.tokens > kContextMax - h.rows ||
        (h.flags != 0U && h.flags != kSample && (h.flags & kSpeculate) == 0U) ||
        (h.flags & ~(kSample | kSpeculate | kModel)) != 0U ||
        ((h.flags & kModel) != 0U && (h.flags & kSpeculate) == 0U))
        throw std::runtime_error("ernie pair: invalid request shape");
}

template <class Device, class Link>
std::uint64_t follow_windows(Device& device, Link& link, const RequestHeader& request, const FollowerDraft& draft,
                             bool model) {
    FollowerWindowState state{request, request.rows, model};
    announce_window(device, link, state);
    std::vector<float> seam(std::size_t{kVerifyRows} * kFlatFloats), logits;
    for (;;) {
        WindowCommand command{};
        receive_value(link, command);
        if (follow_window(device, link, state, draft, command, seam, logits))
            return state.position - request.rows + 1U;
    }
}

// Each open lane owns its position and target history. Solo/speculative
// windows retain their wire contract. A decode round advances one row in
// each listed lane, in one packed forward with independent positions.
// draft_lanes (drafted rounds only; agree_cohort with draft_lanes on both ranks): a propose_round carries the proposals
// of several lanes, served in one call of the hook with the same checks and ids as each lane's WindowOp::propose.
template <class Device, class Link>
std::uint64_t follow_cohort(Device& device, Link& link, std::uint32_t slots, const FollowerDraft& draft = {},
                            std::uint32_t context = kContextLimit, bool grouped = false,
                            bool drafted_rounds = false, std::span<const FollowerDraft> slot_drafts = {},
                            const FollowerDraftLanes& draft_lanes = {}, bool prefix_resume = false) {
    const FollowerDraft empty;
    const auto draft_for = [&](std::uint32_t lane) -> const FollowerDraft& {
        if (lane < slot_drafts.size()) return slot_drafts[lane];
        return lane == 0U && slot_drafts.empty() ? draft : empty;
    };
    std::vector<std::optional<FollowerWindowState>> lanes(slots);
    // Rows each closed lane still holds in its attention caches (prefix_resume): the frontier its last request ended at;
    // 0 while the lane is open and after a fresh open. A resume keeps at most these rows.
    std::vector<std::uint32_t> retained(slots, 0U);
    std::vector<float> seam(std::size_t{kVerifyRows} * kFlatFloats), logits;
    std::vector<std::uint32_t> prompt;
    std::vector<std::uint32_t> members;
    std::vector<ServeGroup> groups;
    std::vector<float> packed;
    ServeReply reply;
    ::strix::pair::layers::LayerDecodeRound round(slots, context);
    session::SlotBook windows;
    if (drafted_rounds) windows.configure(slots, context, serve_verify_rows(slots));
    std::vector<session::SlotRows> extents;
    std::vector<std::uint32_t> keep;
    std::vector<ProposeLane> proposals;
    std::vector<DraftLane> drafting;
    std::vector<float> embeddings;
    std::vector<std::uint32_t> proposed;
    const bool verified = [&] {
        if constexpr (requires { link.verifies_delivery(); }) return link.verifies_delivery();
        return false;
    }();
    ::strix::pair::layers::CohortLayers payload(layer_link(link), verified);
    std::uint64_t steps = 0;
    for (;;) {
        CohortCommand command{};
        receive_value(link, command);
        if (!windows.pending().empty()) {
            if (command.op != CohortOp::commit_round || command.lane != windows.pending().size())
                throw std::runtime_error("ernie pair: expected commit for grouped verify");
            keep.resize(command.lane);
            link.receive(std::as_writable_bytes(std::span(keep)));
            windows.check_accept(keep);
            for (std::size_t i = 0; i < keep.size(); ++i) {
                const auto& group = windows.pending()[i];
                auto& state = *lanes[group.slot];
                if (keep[i] < group.rows) {
                    device.select_slot(group.slot);
                    device.rewind(group.pos0 + keep[i]);
                }
                if (state.live) draft_for(group.slot).keep(group.pos0, keep[i]);
                state.position += keep[i];
            }
            windows.commit(keep);
            continue;
        }
        if (command.op == CohortOp::done) return steps;
        if (command.op == CohortOp::propose_round) {
            if (!drafted_rounds || !draft_lanes || command.lane == 0U || command.lane > slots)
                throw std::runtime_error("ernie pair: invalid draft round width");
            proposals.resize(command.lane);
            link.receive(std::as_writable_bytes(std::span(proposals)));
            const auto hidden = static_cast<std::size_t>(draft_data::dims::hidden);
            std::size_t floats = 0, rows = 0;
            for (std::size_t i = 0; i < proposals.size(); ++i) {
                const auto& p = proposals[i];
                if (p.lane >= slots || !lanes[p.lane]) throw std::runtime_error("ernie pair: draft for unopened lane");
                for (std::size_t j = 0; j < i; ++j)
                    if (proposals[j].lane == p.lane) throw std::runtime_error("ernie pair: one draft per lane and round");
                const auto& state = *lanes[p.lane];
                if (state.staged || !state.model || !state.live || p.rows == 0U || p.rows > dspark_declaration.max_k ||
                    p.noise != static_cast<std::uint32_t>(state.need_noise) ||
                    state.position + dspark_declaration.block > draft_data::drafter::policy::context_positions)
                    throw std::runtime_error("ernie pair: invalid draft request");
                floats += hidden * (p.noise != 0U ? 2U : 1U);
                rows += p.rows;
            }
            embeddings.resize(floats);
            link.receive(std::as_writable_bytes(std::span(embeddings)));
            proposed.assign(rows, 0U);
            drafting.clear();
            floats = rows = 0;
            for (const auto& p : proposals) {
                auto& state = *lanes[p.lane];
                const auto width = hidden * (p.noise != 0U ? 2U : 1U);
                drafting.push_back({p.lane, std::span<const float>(embeddings).subspan(floats, width), p.anchor,
                                    state.position, std::span(proposed).subspan(rows, p.rows)});
                state.need_noise = false;
                floats += width;
                rows += p.rows;
            }
            draft_lanes(std::span<const DraftLane>(drafting));
            link.send(std::as_bytes(std::span(proposed)));
            continue;
        }
        if (command.op == CohortOp::verify_round) {
            if (!drafted_rounds || command.lane == 0U || command.lane > slots)
                throw std::runtime_error("ernie pair: invalid grouped verify width");
            if constexpr (requires(std::span<const session::SlotBook::Group> plan) {
                device.follow_group(plan, groups, packed, reply);
            }) {
                extents.resize(command.lane);
                link.receive(std::as_writable_bytes(std::span(extents)));
                groups.clear();
                for (const auto& extent : extents) {
                    if (extent.slot >= slots || !lanes[extent.slot])
                        throw std::runtime_error("ernie pair: verify for unopened lane");
                    const auto& state = *lanes[extent.slot];
                    const auto end = state.request.rows + state.request.tokens - 1U;
                    if (state.staged || state.position >= end || extent.rows > verify_room(state.position) ||
                        extent.rows > end - state.position)
                        throw std::runtime_error("ernie pair: grouped verify exceeds lane frontier");
                    windows.set_committed(extent.slot, state.position);
                    groups.push_back({extent, (state.request.flags & kSample) != 0U});
                }
                const auto& plan = windows.plan(extents);
                packed.resize(std::size_t{windows.planned_rows()} * kFlatFloats);
                payload.receive(std::as_writable_bytes(std::span(packed)));
                device.follow_group(plan, groups, packed, reply);
                if (reply.ids.size() != windows.planned_rows())
                    throw std::logic_error("ernie pair: wrong grouped verify pick count");
                windows.finish(false);
                payload.send(std::as_bytes(std::span(reply.ids)));
                for (std::size_t i = 0; i < groups.size(); ++i)
                    if (groups[i].scores != 0U) send_scores(link, reply.scores.at(i));
                continue;
            }
            throw std::runtime_error("ernie pair: follower has no grouped verify");
        }
        if (command.op == CohortOp::decode_round) {
            if (!grouped) throw std::runtime_error("ernie pair: grouped decode was not negotiated");
            if constexpr (requires(std::span<const session::SlotBook::Group> plan) {
                device.follow_group(plan, groups, packed, reply);
            }) {
                if (command.lane < 2U || command.lane > slots)
                    throw std::runtime_error("ernie pair: invalid decode round width");
                members.resize(command.lane);
                link.receive(std::as_writable_bytes(std::span(members)));
                const auto plan = round.plan(members, [&](std::uint32_t member) {
                    const auto& state = lanes[member];
                    if (!state || state->staged || state->position >= state->request.rows + state->request.tokens - 1U)
                        throw std::runtime_error("ernie pair: decode round exceeds a lane's frontier");
                    return state->position;
                });
                groups.clear();
                for (const auto lane : members)
                    groups.push_back({{lane, 1U}, (lanes[lane]->request.flags & kSample) != 0U});
                packed.resize(members.size() * kFlatFloats);
                payload.receive(std::as_writable_bytes(std::span(packed)));
                device.follow_group(plan, groups, packed, reply);
                if (reply.ids.size() != members.size())
                    throw std::logic_error("ernie pair: wrong decode round pick count");
                for (const auto lane : members) {
                    auto& state = *lanes[lane];
                    if (state.live) draft_for(lane).keep(state.position, 1U);
                    ++state.position;
                }
                payload.send(std::as_bytes(std::span(reply.ids)));
                for (std::size_t i = 0; i < groups.size(); ++i)
                    if (groups[i].scores != 0U) send_scores(link, reply.scores.at(i));
                continue;
            }
            throw std::runtime_error("ernie pair: follower has no grouped decode");
        }
        if (command.lane >= lanes.size()) throw std::runtime_error("ernie pair: invalid cohort lane");
        auto& lane = lanes[command.lane];
        const auto& lane_draft = draft_for(command.lane);
        device.select_slot(command.lane);
        if ((command.op == CohortOp::open || command.op == CohortOp::resume) && !lane) {
            const bool resume = command.op == CohortOp::resume;
            if (resume && !prefix_resume) throw std::runtime_error("ernie pair: prefix resume was not negotiated");
            ResumeHeader r{};
            if (resume) receive_value(link, r);
            RequestHeader h{};
            receive_value(link, h);
            check_request(h);
            if (!(h.flags & kSpeculate) || (!drafted_rounds && command.lane != 0U && (h.flags & kModel)))
                throw std::runtime_error("ernie pair: invalid cohort request");
            const std::uint32_t base = resume ? r.retained : 0U;
            if (resume && (base == 0U || base % kPoolRows != 0U || base >= h.rows || base > retained[command.lane] ||
                           r.reserved != 0U))
                throw std::runtime_error("ernie pair: resume past the rows this lane retained");
            retained[command.lane] = 0U;
            prompt.resize(h.rows - base);
            link.receive(std::as_writable_bytes(std::span(prompt)));
            if (resume) device.rewind(base);
            else device.reset();
            const bool model = (h.flags & kModel) != 0U &&
                (resume ? lane_draft.resume && lane_draft.resume(h.rows, base) : lane_draft.start && lane_draft.start(h.rows));
            (void)prefill_prompt(device, link, 1U, std::span<const std::uint32_t>(prompt), h.window, h.chat, base,
                                 (h.flags & kSample) != 0U);
            if (model) lane_draft.keep(base, h.rows - base);
            lane.emplace(FollowerWindowState{h, h.rows, model});
            announce_window(device, link, *lane);
        } else if (command.op == CohortOp::window && lane) {
            WindowCommand window{};
            receive_value(link, window);
            if (follow_window(device, link, *lane, lane_draft, window, seam, logits)) {
                steps += lane->position - lane->request.rows + 1U;
                if (lane->model) (void)lane_draft.start(0U);
                if (prefix_resume) retained[command.lane] = lane->position;
                lane.reset();
            }
        } else {
            throw std::runtime_error("ernie pair: invalid cohort command");
        }
    }
}

// The follower serves whole requests over the same link until the lead marks the run done.
template <class Device, class Link>
std::uint64_t follow(Device& device, Link& link, const FollowerDraft& draft = {}) {
    namespace layers = ::strix::pair::layers;
    const auto channel = layer_link(link);
    const auto place = placement(1U);
    std::vector<float> seam(kFlatFloats), logits;
    std::vector<std::uint32_t> prompt;
    std::uint64_t steps = 0;
    for (;;) {
        RequestHeader h{};
        receive_value(link, h);
        if (h.protocol != kRequestProtocol) throw std::runtime_error("ernie pair: request protocol mismatch");
        if (h.rows == 0U) break;
        check_request(h);
        prompt.resize(h.rows);
        link.receive(std::as_writable_bytes(std::span(prompt)));
        device.reset();
        const bool model = (h.flags & kModel) != 0U && draft.start && draft.start(h.rows);
        (void)prefill_prompt(device, link, 1U, std::span<const std::uint32_t>(prompt), h.window, h.chat, 0U,
                             (h.flags & kSample) != 0U);
        if ((h.flags & kSpeculate) != 0U) {
            if (model) draft.keep(0U, h.rows);
            steps += follow_windows(device, link, h, draft, model);
            if (model) (void)draft.start(0U);
            device.reset();
            continue;
        }
        const bool sampled = (h.flags & kSample) != 0U;
        const auto initial = prompt_pick(device, sampled);
        auto scores = initial.scores;

        layers::DecodeOps ops;
        ops.row_bytes = kFlatFloats * sizeof(float);
        ops.allow_early_stop = true;
        unsigned position = h.rows;
        ops.import_row = [&](std::span<const std::byte> bytes) { std::memcpy(seam.data(), bytes.data(), bytes.size()); };
        // Greedy requests take only the id of each step (follow_ids); sampled ones the logits.
        std::array<std::uint32_t, 1> greedy{initial.token};
        ops.forward = [&](std::uint32_t, bool) {
            const StepInfo info{h.chat, position++, 1U, exec::Phase::decode};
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
                send_scores(link, scores);
                return true;
            };
        }
        steps += layers::decode(place, initial.token, h.tokens, &channel, nullptr, ops).ids.size();
        device.reset();
    }
    return steps;
}

}  // namespace strix::ernie::pair
