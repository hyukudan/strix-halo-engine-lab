#pragma once

#include "inkling2_mini_resident_route.hpp"
#include "inkling2_mini_schedule.hpp"
#include "inkling2_mini_weight_options.hpp"
#include "strix/exec/cohort_programs.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/resident_decode_step.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace strix::inkling2 {

struct MiniServeOptions {
    std::string checkpoint;
    std::string tokenizer;
    std::string devices_path;
    std::string device_id;
    std::string device_profile;
    unsigned context = 8192;
    // Prefill chunk rows (resolve: --prefill-rows, else the route's chunk, clamped to the context).
    unsigned prefill_rows = 128;
    unsigned slots = 0;
    std::uint64_t conversation_cache_bytes = 0;
    unsigned queue_depth = 0;  // automatic when omitted
    serve::QueueSelection admission = serve::QueueSelection::short_first;
    double admission_max_wait_ms = 0.0;
    // Served route lever (kMiniServedCliRoute): requested by the profile resolution, and admitted by the backend (HIP;
    // a CUDA server declines). Only the admitted route reads the three fields below it.
    bool served_route_requested = false;
    bool served_cli_route = false;
    bool co_forward_requested = false;
    bool sliced_prefill = false;
    bool fp8_attention = false;
    // Tail capacity of the admitted route (the command line's tail rule).
    unsigned prefill_tail = 0;
    // Physical offer and expected concurrency of the automatic packed service.
    unsigned lane_rows = 0;
    unsigned lane_target = 0;
    // Held-back route: rows the decoder load retries at when the implicit chunk's device workspaces are refused
    // (mini_served_prefill_fallback_rows, serve::load_with_chunk_ladder); 0 = no retry.
    unsigned prefill_fallback_rows = 0;
    // Admitted explicit decode form, resolved before native loading.
    bool packed_decode_flag = false;
    bool grouped_decode_flag = false;
    bool wide_grouped_moe = false;
    bool cuda_fixed_grouped_moe = false;
    bool cuda_fixed_grouped_bound = false;  // the switch (1, or the regime) bound the fixed image: policy fact
    bool hip_register_moe = false;
    bool hip_moe_fp16 = false;
    bool block_scaled_moe_decode = false;
    bool route_ksplit = false;  // kMiniRouteKsplit (HIP fused router K-split projection)
    bool block_scaled_moe_column = false;  // selected by the TURBO column (declines instead of refusing)
    bool expert_gemm_turbo = false;        // mini_expert_gemm_turbo: the TURBO tier of the shared expert body table
    serve::ResidentDecodeStepPlan decode_step;
    unsigned prefill_rows_decoding = 0;
    std::optional<double> prefill_gap_ms;
    std::optional<double> prompt_share;
    std::uint64_t kv_bytes = 0;
    MiniWeightOptions weight_options;
    MiniIntegerSelection integer_projection{};
    bool route_prune = false;
    profile::Name tier = profile::Name::standard;
    session::kv_precision::Resolution kv;
    std::optional<serve::ResidentKvMode> kv_capacity;
    unsigned kv_host_tail_rows = 0U;
    bool kv_paged = false;
    // Resolved operand class of the FAST W4A4 expert lever (mini_moe_w4a4_class; bf16 = off): the served prefill runs
    // the class the profile line reports, as the CLI and the gate do.
    moe_core::grouped_w4a4::Activations moe_w4a4 = moe_core::grouped_w4a4::Activations::bf16;
    // Resolved prepared-attention round fold (mini_prepared_round_fold), the CLI's setting from the same resolution.
    bool prepared_round_fold = false;
    // Resolved narrow expert image lever (mini_experts_nvfp4): the MXFP8 expert layers load as NVFP4.
    bool experts_nvfp4 = false, experts_sp3 = false, expert_width_trial = false;
    std::filesystem::path expert_affine4_dir;
    weight::microscaled::Nvfp4ScaleSearch expert_nvfp4_policy = weight::microscaled::Nvfp4ScaleSearch::mse_radius2;
    // Resolved exact down-image lever (mini_combine_image): the HIP resident prefill stores the BF16 down image where the
    // target is qualified.
    bool combine_image = false;
    // Resolved projected-bias attention lever (mini_attn_projected_bias), the value the CLI and the gate read.
    bool attn_projected_bias = false;
    // Resolved verify rows level (mini_verify_rows), the value the CLI and the gate read. A served lane decodes one row
    // per step (no verify window), so level 1 runs the same steps; level 2 also lets greedy cohorts whose groups declare
    // no score read pick through the lanes screened head (same tokens, distinct identity).
    unsigned verify_rows = 0U;
    bool controller_one_plane = false;
    // Resolved screened-head lever (mini_screened_head), the value the CLI and the gate read.
    bool screened_head = false;
    // Speculation (kMiniSpeculation, or an explicit --speculation off|auto): requested, and admitted. An admitted
    // speculation runs the shared lone-lane speculator on either backend (mini_served_lane_speculation: the command
    // line's speculator step while one lane is live, the model's DSpark sidecar on slot 0's taps).
    std::string dflash, dspark;
    bool dflash_off = false, dspark_off = false;
    bool speculation_requested = false;
    bool speculation = false;
    // The resolved backend's [drafter.policy.probe_loss] row (mini_probe_loss), the command line's value for that backend.
    double probe_loss = 0.0;
    MiniSpeculationPolicy speculation_policy{};  // the resolved rule (mini_speculation_line)
    // SCL as the command line resolves it (quality::scl::resolve over mini_scl_defaults); the served cohort declines it.
    quality::scl::Params scl{};
    // Resolved A4W4 dense lever (mini_dense_a4w4 role bits, 0 = off): the served prefill runs what the CLI runs.
    unsigned dense_a4w4 = 0U;
};

// strix-serve binds the startup rows through the shared helper (mini_bind_hip_startup_device, weight options).
inline profile::Resolution mini_bind_hip_startup_device(MiniServeOptions& opt, std::string_view arch, std::ostream& log) {
    const bool overrides = opt.grouped_decode_flag || opt.route_prune ||
                           opt.integer_projection.decode_moe != MiniIntegerMode::off;
    return mini_bind_hip_startup_device(opt.weight_options, arch,
                                        opt.wide_grouped_moe, overrides, log);
}

// The served speculation field of the startup and model lines: off, auto, or declined (requested, not admitted).
inline const char* mini_served_speculation_name(const MiniServeOptions& opt) noexcept {
    return opt.speculation ? "auto" : opt.speculation_requested ? "declined" : "off";
}

inline serve::CohortGeometry mini_serve_geometry(const MiniServeOptions& opt) noexcept {
    const auto offered = opt.lane_rows ? opt.lane_rows : opt.served_cli_route ? kMiniServeLaneRows : opt.prefill_rows;
    return serve::resolve_cohort_geometry(offered, opt.slots, opt.lane_target);
}

inline unsigned mini_serve_lane_rows(const MiniServeOptions& opt) noexcept {
    return mini_serve_geometry(opt).slot_cap;
}

inline unsigned mini_serve_slot_offer(const MiniServeOptions& opt) {
    const auto limits = serve::resolve_cohort_step_limits(serve::unified_token_budget_enabled());
    return limits.slots(mini_serve_lane_rows(opt));
}

inline exec::CohortDecodeCapacity mini_cuda_cohort_capacity(const MiniServeOptions& opt, bool packed_decode) {
    const auto requested = mini_serve_slot_offer(opt);
    const bool split_reservation = packed_decode && opt.slots != 0U;
    const bool wide = serve::wide_cohort_enabled();
    const auto max_slots = wide ? serve::kWideCohortServingSlots : serve::kCohortServingSlots;
    if (const auto rows = exec::cuda_cohort_row_override(); rows != 0U) {
        const auto cap = wide ? max_slots : 512U;
        return exec::cohort_decode_capacity(std::min(requested, cap), std::min(rows, cap), split_reservation);
    }
    // A packed cohort runs as one forward up to the cohort table's row cap (exec::cuda_cohort_default_rows); a
    // non-packed decode keeps the 32-row step.
    return exec::cohort_decode_capacity(std::min(requested, max_slots),
        exec::cuda_cohort_default_rows(packed_decode), split_reservation);
}

inline exec::CohortDecodeCapacity mini_hip_cohort_capacity(const MiniServeOptions& opt) {
    const auto offered = mini_serve_slot_offer(opt);
    const auto slots = serve::wide_cohort_enabled() ? std::min(offered, serve::kWideCohortServingSlots) : offered;
    return {slots, slots};
}

inline weight::WeightLoadExtent mini_serve_weight_extent(const MiniServeOptions& opt, unsigned slot_cap) noexcept {
    return {opt.context, opt.slots || slot_cap == 1U ? slot_cap : 0U};
}

// The served request route resolves the SP4 head column in its measured compact decode leg (one lane): the CLI
// prefill route with one slot, explicit slots above one or the automatic slot target, in FAST or TURBO.
[[nodiscard]] inline bool mini_serve_compact_head_leg(const MiniServeOptions& opt, unsigned extent_lanes) noexcept {
    const bool cohort_route = opt.lane_target != 0U || (opt.slots > 1U && !opt.grouped_decode_flag);
    return opt.served_cli_route && (extent_lanes == 1U || cohort_route) && opt.tier != profile::Name::standard;
}

// On HIP that leg is resolved as a resident cohort: zero-flag FAST binds the SP4 attention + head instance
// (sp4t-attn, one-lane leg) with 1 or 64 slots, TURBO inherits it; every decode and verify width reads that one SP4
// image (fixed K order), so ids do not depend on the live width; prompts read the BF16 image.
inline profile::Entry mini_serve_decode_weights(MiniWeightOptions& options, std::string_view device,
                                                weight::WeightLoadExtent extent, const MiniPromptExecution& run,
                                                bool hip, bool compact_leg) {
    const auto configured = extent;  // the preset gate band reads the configured slots, not the one-lane leg
    if (hip && compact_leg) extent.lanes = 1U;
    auto cell = mini_decode_lowbit_head(options, device, extent, run, hip, kMiniProfileWithoutSerialGate, hip);
    mini_preset_gate_admission(options, cell, device, configured);
    if (hip && options.qualify == &weight::kAttentionHeadSP4TPolicy &&
        !serve::admit_resident_sp4_capacity(cell, kMiniLadder, device, extent.context)) {
        options.qualify = nullptr;
        options.qualify_decode_only = false;
        options.governed_sp4 = false;
    }
    return cell;
}

// The served_route field of the startup and inspection lines: off, declined (requested, the backend does not run it)
// or on, which states its qualification (the lever row is not qualified in any profile column) and its route.
// `effective_tail`: the tail capacity the constructed decoder admitted (startup line); without a decoder (inspection)
// the field states the offered capacity as prefill_tail_offered.
inline std::string mini_served_route_startup_field(const MiniServeOptions& opt,
                                                   std::optional<unsigned> effective_tail = std::nullopt) {
    if (!opt.served_cli_route) return mini_down_image_name(false, opt.served_route_requested);
    // The decode form the lever's decoder runs: the CUDA flags (HIP takes none: the default packed form).
    const bool packed = mini_packed_decode(opt.packed_decode_flag, opt.grouped_decode_flag);
    return "on qualification qualified moe_decode " + std::string(mini_decode_form_name(packed)) +
           " prefill_chunk " + std::to_string(opt.prefill_rows) +
           (effective_tail ? " prefill_tail " + std::to_string(*effective_tail)
                           : " prefill_tail_offered " + std::to_string(opt.prefill_tail)) +
           " first_id prefill";
}

// The prepared_round_fold field of the served startup line: the requested bit from the options and what the decoder's backend
// admitted of it (MiniDecoderLevers::prepared_round_fold), so a fold the backend declines reads "declined", never "on".
inline const char* mini_round_fold_startup_field(const MiniServeOptions& opt, const MiniDecoderLevers& levers) {
    return mini_round_fold_name(levers.prepared_round_fold, opt.prepared_round_fold);
}

struct MiniServeCohort {
    std::unique_ptr<serve::CohortBackend> backend;
    weight::WeightLoadPlan weights;
    // With the projected-bias lever selected: the decoder's projected-bias submissions so far (the counter the command
    // line reports), read once when the server stops (mini_projected_bias_dispatches_line). Empty: lever off.
    std::function<std::uint64_t()> projected_bias_dispatches;
    // The prompt chunk the load admitted (serve::load_with_chunk_ladder; 0 = MiniServeOptions::prefill_rows): the
    // cohort's prompt slice.
    unsigned prefill_rows = 0;
    // Prompt pieces beside decoding lanes (shared mixed-service data, mini_serve_pieces).
    serve::MixedServicePieces mixed_service = serve::kMixedServiceShortPieces;
    // The served route lever as the load admitted it: the chunk ladder's first candidate runs the command line's route,
    // a smaller candidate (slot capacity) the held-back route.
    bool served_route = false;
    serve::ServedLanePolicy lane_policy{};
    std::optional<session::kv_precision::Resolution> kv{};
    std::shared_ptr<const serve::LaneDepthCalibration> scalar_depth_calibration{};
};

// On the HIP CLI route a server reservation only sizes the resident workspaces.
inline MiniPromptExecution mini_served_prompt_execution(MiniPromptExecution resident, bool hip_cli_route,
                                                        std::uint64_t tokens, std::uint64_t positions) {
    return hip_cli_route && positions != 0U ? mini_request_prompt_execution(resident, tokens, positions) : resident;
}

// Grouped prompt service policy: waiting whole prompts of up to one admitted chunk share a group work of at most
// kMiniGroupPasses chunks of rows (the decoder's capacity decides where it may run: the EXACT BF16 tile rows of the served
// route, serve::PrefillGroupCapacity). On by default; STRIX_SERVE_PREFILL_GROUP=0 serves every prompt alone again,
// _MEMBERS / _ROWS tighten the limits. `env(name)` returns the value or an empty string.
template <class Env>
inline serve::PrefillGroupPolicy mini_serve_prompt_group(unsigned chunk, Env env, unsigned sliced_members = 0U) {
    using Policy = serve::PrefillGroupPolicy;
    const bool sliced = sliced_members >= 2U;
    const auto policy = Policy::from_env(env, Policy::Mode::automatic, chunk + 1U,
                                         sliced ? sliced_members : Policy::kDefaultMaxMembers);
    return policy.sized_to_pass(chunk, sliced ? std::min(policy.max_members, sliced_members) : kMiniGroupPasses);
}
inline serve::PrefillGroupPolicy mini_serve_prompt_group(unsigned chunk, unsigned sliced_members = 0U) {
    return mini_serve_prompt_group(chunk, [](const char* name) -> std::string {
        const char* value = ::strix::envcfg::text(name);
        return value ? std::string(value) : std::string();
    }, sliced_members);
}

// The served cohort's prompt service: alone, a prompt runs the admitted chunk per call (prompt_slice); beside a
// decoding lane, pieces of kMiniServeDecodingRows (the incumbent 128-row mixed-service bound) cut inside those chunks
// where the decoder's piece rule keeps the bits (CohortBackend::prompt_piece_rule: the HIP command line's route, the
// CUDA held-back route, whose pieces are the shared long pieces); a decoder without a rule runs whole chunks.
inline serve::CohortConfig mini_serve_scheduling(unsigned chunk, serve::PromptPieceRule rule,
                                                 serve::MixedServicePieces pieces = serve::kMixedServiceShortPieces,
                                                 unsigned sliced_members = 0U) {
    serve::CohortConfig config;
    config.context_draft = false;
    config.max_draft = 0;
    config.prompt_slice = chunk;
    config.prompt_group = mini_serve_prompt_group(chunk, sliced_members);
    serve::bind_mixed_service(config, pieces, rule, chunk);
    return config;
}

// A request can use the shared lane speculator at every admitted cohort size, with the model's per-regime row cap.
inline serve::CohortConfig::LaneSpeculation mini_served_lane_speculation(bool windows, double probe_loss,
                                                                      std::uint32_t lanes,
                                                                      std::uint32_t window_rows = kMiniMaxVerifyRows,
                                                                      bool mixed_rounds = false,
                                                                      const spec::DepthByLiveChoice* depth = nullptr) {
    if (!windows) return {};
    auto draft_by_live = mini_served_draft_by_live(mixed_rounds, depth);
    if (window_rows > kMiniMaxVerifyRows && !draft_by_live.empty())
        draft_by_live.front() = window_rows - 1U;
    serve::CohortConfig::LaneSpeculation out{true, lanes, window_rows, probe_loss, true, std::move(draft_by_live)};
    // The shared decoder measures the verified draft round against the plain
    // decode round for each live width.
    out.select_by_live = lanes > 1U;
    return out;
}

MiniServeCohort make_mini_hip_cohort(const MiniServeOptions&);
MiniServeCohort make_mini_cuda_cohort(const MiniServeOptions&);

} // namespace strix::inkling2
