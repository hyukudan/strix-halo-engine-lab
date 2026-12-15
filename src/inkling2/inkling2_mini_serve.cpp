#include "strix/option_value.hpp"
#include "strix/serve/resident_arithmetic.hpp"
#include "inkling2_mini_serve.hpp"
#include "inkling2_mini_drafters.hpp"
#include "inkling2_mini_serve_preset.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "inkling2_mini_config.hpp"
#include "inkling2_mini_schedule.hpp"

#include "core/gemv_rows.hpp"
#include "serve/resident_attention_layout.hpp"
#include "strix/model_data/inkling2_small.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/startup_phases.hpp"
#include "strix/serve/conversation_lane_cache.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/inkling2_chat.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/model_sampling.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>

namespace strix::inkling2 {
namespace {

double nonnegative(std::string_view name, std::string_view input) {
    const auto value = core::parse_number<double>(input);
    if (!value || !std::isfinite(*value) || *value < 0.0)
        throw std::invalid_argument("Inkling " + std::string(name) + " requires a finite nonnegative number");
    return *value;
}

struct ResolvedService {
    MiniServeOptions options;
    std::string_view backend;
};

// The static spelling of a backend word, so ResolvedService::backend never views a request string.
std::string_view mini_serve_backend_word(std::string_view value) {
    if (value == "hip") return "hip";
    if (value == "cuda") return "cuda";
    throw std::invalid_argument("Inkling --backend requires hip or cuda");
}

ResolvedService resolve(const serve::ServiceSelection& selection, const MiniServeBackends& backends) {
    if (selection.model.name == model_data::inkling2_small::name)
        throw std::invalid_argument("Inkling 2 Small provides host inspection and planning only");
    ResolvedService resolved;
    auto& out = resolved.options;
    const auto& args = selection.arguments;
    session::kv_precision::Request kv_request;
    std::optional<unsigned> explicit_rows;  // --prefill-rows
    std::optional<bool> explicit_speculation;  // --speculation off|auto
    bool no_mtp = false;
    bool decode_by_slots = false;             // --decode-by-slots
    std::string scl_text;                      // --scl off|on|on:key=value,...
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view name = args[i];
        const auto next = cli::value_after(args, i, cli::MissingValue::missing);
        if (session::kv_precision::take(name, next, kv_request)) continue;
        if (parse_mini_weight_option(out.weight_options, name, next, true)) continue;
        if (session::speculation_opt_out_argument(name)) {
            no_mtp = true;
            continue;
        }
        if (name == "--no-vision") {
            out.vision = false;
            continue;
        }
        if (name == "--decode-by-slots") {
            decode_by_slots = true;
            continue;
        }
        if (name == "--packed-decode" || name == "--expert-batch-decode") {
            (name == "--packed-decode" ? out.packed_decode_flag : out.expert_batch_decode_flag) = true;
            continue;
        }
        if (name == "--screened-head" || name == profile::kIdentityVariantOption) {
            const auto token = name == profile::kIdentityVariantOption ? std::string_view(next()) : name;
            profile::request_variant(kMiniProfile, out.weight_options.tier, token, profile::VariantOrigin::serve);
            continue;
        }
        const auto& value = next();
        if (name == "--checkpoint") out.checkpoint = value;
        else if (name == "--tokenizer") out.tokenizer = value;
        else if (name == "--backend") {
            const auto chosen = mini_serve_backend_word(value);
            if (!resolved.backend.empty() && resolved.backend != chosen)
                throw std::invalid_argument("Inkling --backend " + std::string(resolved.backend) +
                                            " contradicts --backend " + std::string(chosen));
            resolved.backend = chosen;
        } else if (name == "--devices") out.devices_path = value;
        else if (name == "--device-id") out.device_id = value;
        else if (name == "--device-profile") out.device_profile = value;
        else if (name == "--context") out.context = cli::positive_option<unsigned>(name, value, kMaxContext);
        else if (name == "--prefill-rows" || name == "--prefill-chunk")
            explicit_rows = cli::positive_option<unsigned>(name, value, 65535U);
        else if (name == "--prefill-rows-decoding")
            out.prefill_rows_decoding = cli::positive_option<unsigned>(name, value, 65535U);
        else if (name == "--prefill-gap-ms") out.prefill_gap_ms = nonnegative(name, value);
        else if (name == "--prompt-share") out.prompt_share = nonnegative(name, value);
        else if (name == "--slots" || name == "--parallel")
            out.slots = cli::positive_option<unsigned>(name, value, 65535U);
        else if (name == "--conversation-cache-bytes")
            out.conversation_cache_bytes = value == "0" ? 0U : cli::positive_option<std::uint64_t>(name, value);
        else if (name == "--queue-depth") out.queue_depth = cli::positive_option<unsigned>(name, value, 65535U);
        else if (name == "--admission") {
            if (value == "fifo") out.admission = serve::QueueSelection::fifo;
            else if (value == "shortest") out.admission = serve::QueueSelection::short_first;
            else if (value == "longest") out.admission = serve::QueueSelection::long_first;
            else throw std::invalid_argument("Inkling --admission requires fifo, shortest or longest");
        } else if (name == "--admission-max-wait-ms") {
            out.admission_max_wait_ms = static_cast<double>(cli::positive_option(name, value));
        } else if (name == "--kv-bytes") out.kv_bytes = cli::positive_option<std::uint64_t>(name, value);
        else if (name == "--kv-host-tail")
            out.kv_host_tail_rows = value == "0" ? 0U : cli::positive_option<unsigned>(name, value, kMaxContext);
        else if (name == "--dflash") {
            out.dflash_off = spec::drafter_option_off(name, value);
            out.dflash = out.dflash_off ? std::string{} : value;
        } else if (name == dflash_rot_lut::kPackOption) {
            dflash_rot_lut::take_pack_option(out.dflash_rot_lut, value);
        } else if (name == "--dspark") {
            out.dspark_off = spec::drafter_option_off(name, value);
            out.dspark = out.dspark_off ? std::string{} : value;
        } else if (name == "--speculation") {
            if (value != "off" && value != "auto") throw std::invalid_argument("Inkling --speculation must be off or auto");
            explicit_speculation = value == "auto";
        } else if (name == "--scl") scl_text = value;
        else throw std::invalid_argument("unknown Inkling argument " + std::string(name));
    }
    // The shell's --backend (strix-serve consumes it before `--`) arrives typed in the selection. It selects exactly
    // as the family option does and must agree with one given after `--`.
    if (!selection.backend.empty()) {
        const auto shell = mini_serve_backend_word(selection.backend);
        if (!resolved.backend.empty() && resolved.backend != shell)
            throw std::invalid_argument("Inkling --backend " + std::string(resolved.backend) +
                                        " contradicts the server's --backend " + std::string(shell));
        resolved.backend = shell;
    }
    if (resolved.backend.empty()) resolved.backend = backends.hip ? "hip" : "cuda";
    // A requested backend this build does not contain is refused here, before any preset, checkpoint or weight work:
    // it never falls back to the other one.
    if (!(resolved.backend == "hip" ? backends.hip : backends.cuda))
        throw std::invalid_argument("Inkling backend " + std::string(resolved.backend) + " is not built");
    out.weight_options.tier.backend = resolved.backend;
    // STRIX_SERVE_PRESET: the one dispatcher (same calls as the command line). Option stage, before anything reads
    // the switches: fast-wide / turbo-wide bind here (and their tier when none was requested); unknown names refuse here.
    const bool preset_spec_off =
        no_mtp || explicit_speculation == std::optional<bool>(false) || session::speculation_environment_requested_off();
    const auto preset_options = bind_mini_serve_preset_options(resolved.backend, out.weight_options.tier.profile,
        out.dflash_off, preset_spec_off, &std::cerr, out.weight_options.tier.env,
        mini_serve_preset::export_preset_switch, &kv_request, mini_explicit_weight_arm(out.weight_options));
    out.weight_options.preset_gate = preset_options.preset_gate;
    if (!out.weight_options.tier.profile) {
        out.weight_options.tier.profile = profile::parse(model_data::inkling2_mini::presets::default_);
        if (preset_options.kind == MiniServePreset::none &&
            profile::serve_preset::requested(out.weight_options.tier.env).empty())
            out.weight_options.preset_gate |= bind_mini_serve_preset_options(resolved.backend,
                out.weight_options.tier.profile, out.dflash_off, preset_spec_off, &std::cerr,
                out.weight_options.tier.env, mini_serve_preset::export_preset_switch, &kv_request,
                mini_explicit_weight_arm(out.weight_options)).preset_gate;
    }
    // The configured lanes (--slots, else the lane rows): a startup fact, the ceiling the cohort may reach.
    const unsigned configured_lanes =
        out.slots != 0U ? out.slots : std::min(explicit_rows.value_or(kMiniServeLaneRows), out.context);
    // STRIX_SERVE_FIXED_ROUND: bound with the backend fact and the MoE regime at the configured lanes BEFORE the step
    // plan, whose defaults it composes. The selected service reports whether it admitted wide verify.
    const auto requested_tier = *out.weight_options.tier.profile;
    const bool fixed_round_regime = serve::ResidentArithmeticPolicy::fixed_round_grouped_regime(configured_lanes);
    // The named fixed depth band this process binds (explicit STRIX_SERVE_FIXED_DEPTH, else the member the wide preset
    // binds at the tier stage below): a band over every configured lane already holds the shape arm's depth.
    const auto fixed_depth_text = [&]() -> const char* {
        if (const char* text = profile::environment(out.weight_options.tier.env, serve::FixedServeDepth::control))
            return text;
        if (requested_tier != profile::Name::turbo ||
            mini_serve_preset_requested(out.weight_options.tier.env) != MiniServePreset::wide)
            return nullptr;
        for (const auto& member : kMiniServePresetTurboMembers)
            if (member.env == serve::FixedServeDepth::control && profile::switch_set::applies(member, resolved.backend))
                return member.value.data();
        return nullptr;
    }();
    const auto fixed_round = serve::FixedSpecRound::bind(requested_tier, resolved.backend == "hip", nullptr,
        fixed_round_regime, configured_lanes, serve::FixedServeDepth::setting_band(fixed_depth_text));
    const bool shaped_round = fixed_round.arm == serve::FixedRoundArm::shape;
    out.decode_step = serve::ResidentDecodeStepPlan::resolve(requested_tier, resolved.backend == "cuda",
        out.weight_options.tier.env, fixed_round.arm == serve::FixedRoundArm::composed);
    const bool named_packed = std::ranges::any_of(out.weight_options.tier.variants, [](const auto& variant) {
        return variant.id == kMiniPackedVariant;
    });
    if (decode_by_slots && !out.packed_decode_flag && !out.expert_batch_decode_flag && !named_packed) {
        out.packed_decode_flag =
            shaped_round ||
            out.decode_step.packed_decode(mini_packed_decode_for_slots(resolved.backend == "hip", configured_lanes));
        out.expert_batch_decode_flag = !out.packed_decode_flag;
    }
    if (resolved.backend == "hip" && out.packed_decode_flag && !named_packed) {
        profile::request_variant(kMiniProfile, out.weight_options.tier, kMiniPackedVariant, profile::VariantOrigin::serve);
    }
    out.weight_options.tier.env = out.decode_step.bind(std::move(out.weight_options.tier.env),
        kMiniDecodeStepSettings, &std::cerr);
    // STRIX_SERVE_PRESET tier stage: wide binds here as one switch set (FAST or TURBO; explicit values win).
    const bool serve_preset =
        bind_mini_serve_preset(requested_tier, resolved.backend, out.weight_options.tier.env, &std::cerr);
    if (shaped_round) {
        // The shape arm's head: INT8 for its wide programs, the tier's own head on narrow passes
        // (serve::FixedSpecRound::head_all_rows_value).
        out.weight_options.tier.env = [source = std::move(out.weight_options.tier.env),
                                       head_rows = serve::FixedSpecRound::head_all_rows_value(requested_tier)](
                                          const char* key) {
            if (const char* value = profile::environment(source, key)) return value;
            const std::string_view name(key);
            if (name == kMiniDecodeStepSettings.head) return "1";
            if (name == profile::kCudaTensorHeadAllRows) return head_rows;
            return static_cast<const char*>(nullptr);
        };
    }
    auto resolution = resolve_mini_profile(out.weight_options, true);
    out.packed_decode_flag = out.packed_decode_flag || resolution.selected(kMiniPackedVariant);
    out.tier = resolution.profile;
    // A resolution that moved the tier re-binds the round for the resolved tier (its step defaults stay as resolved).
    if (out.tier != requested_tier)
        (void)serve::FixedSpecRound::bind(out.tier, resolved.backend == "hip", nullptr,
                                         fixed_round_regime, configured_lanes,
                                         serve::FixedServeDepth::setting_band(fixed_depth_text));
    const auto arithmetic = serve::ResidentArithmeticPolicy::from_env(out.tier, resolved.backend == "hip");
    {
        profile::Regime co_forward_regime{};
        co_forward_regime.backend = resolved.backend;
        out.co_forward_requested = mini_co_forward_requested(out.tier, out.weight_options.tier.env, co_forward_regime);
    }
    out.integer_projection = mini_integer_selection(resolution);
    if (out.conversation_cache_bytes != 0U && out.tier != profile::Name::standard)
        throw std::invalid_argument("Inkling conversation cache requires --profile exact: FAST/TURBO prefill arithmetic "
                                    "can vary by request, but checkpoint keys contain no arithmetic identity (even with --kv native)");
    out.kv_paged = mini_preset_kv_paged(serve_preset, resolved.backend, out.tier, out.kv_host_tail_rows, kv_request,
                                        out.decode_step.paged_default(kv_request));
    out.kv = resolve_mini_kv(out.tier, kv_request, resolved.backend, out.kv_paged);
    out.decode_step.bind_kv(out.kv, out.kv_paged);
    (void)bind_mini_kv_writer(out.kv);
    out.kv_capacity = mini_kv_capacity_candidate(resolved.backend, out.tier, kv_request);
    require_mini_kv_host_tail(out.kv_host_tail_rows, resolved.backend);
    if (out.kv_host_tail_rows >= out.context)
        throw std::invalid_argument("Inkling --kv-host-tail must be smaller than --context");
    out.route_prune = mini_route_prune(resolution);
    out.route_ksplit = mini_route_ksplit(resolution, resolved.backend);
    // STRIX_CUDA_FAST_GROUPED_MOE=1, or unset in a winning regime (CUDA FAST): the resolution holds `all` from here on
    // (receipts, fingerprint, the cohort binding); the command line rewrites its resolution with the same function.
    // The regime is the startup speculation decision (the same pure rule as below; the low-bit head arm, explicit
    // only, may still decline speculation later: then the bound image stays, a receipt says so) and the lanes.
    const bool regime_speculation =
        !no_mtp && !session::speculation_environment_requested_off() &&
        mini_speculation_policy(explicit_speculation.value_or(mini_speculation(resolution)),
                                explicit_speculation.has_value()).admitted;
    out.cuda_fixed_grouped_bound = mini_bind_cuda_fixed_grouped(resolution, resolved.backend == "cuda",
        out.expert_batch_decode_flag, {.speculation = regime_speculation, .lanes = configured_lanes}, std::cerr);
    out.wide_grouped_moe = mini_wide_grouped_moe(resolution);
    out.cuda_fixed_grouped_moe = mini_cuda_fixed_grouped_moe(resolution);
    if (out.cuda_fixed_grouped_moe && resolved.backend != "cuda")
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE=all requires CUDA SM120");
    out.hip_register_moe = mini_hip_register_grouped_moe(resolution);
    out.hip_moe_fp16 = lowprec::request_hip_grouped_fp16(resolution, resolved.backend, std::cerr);
    lowprec::request_hip_prefill_moe_wide(resolution, resolved.backend, out.hip_moe_fp16, std::cerr);
    if (out.hip_register_moe && resolved.backend != "hip")
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE=wmma requires HIP gfx1151");
    out.block_scaled_moe_decode = mini_block_scaled_moe_decode(resolution, resolved.backend);
    out.block_scaled_moe_column = out.block_scaled_moe_decode && mini_block_scaled_moe_from_column(resolution);
    out.expert_gemm_turbo = out.block_scaled_moe_decode && mini_expert_gemm_turbo(resolution);
    if (out.wide_grouped_moe && (out.expert_batch_decode_flag || out.route_prune ||
                                out.integer_projection.decode_moe != MiniIntegerMode::off))
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires packed decode without route or MoE overrides");
    if (out.hip_register_moe) out.packed_decode_flag = true;
    // STRIX_INK_LOWBIT_HEAD=sp4t|sp4t-attn (FAST / TURBO, explicit): the SP4 head or attention + head decode arm through the same
    // resolver and weight load as the command line (BF16 image prefills, the SP4 copies decode; needs
    // STRIX_LOWBIT_PACK, else the shared loader declines to the incumbent weights with its receipt line).
    apply_mini_lowbit_head(out.weight_options, resolution,
                           resolved.backend.empty() ? static_cast<bool>(backends.hip) : resolved.backend == "hip");
    if (out.weight_options.qualify != nullptr && out.weight_options.qualify_decode_only)
        std::cerr << "STRIX_INK_LOWBIT_HEAD: served decode-only arm " << out.weight_options.qualify->id.name
                  << " (served speed receipt pending)\n";
    out.prepared_round_fold = mini_prepared_round_fold(resolution);
    if (const auto policy = mini_expert_nvfp4_policy(resolution)) {
        out.experts_nvfp4 = true;
        out.expert_width_trial = mini_expert_width_trial(resolution);
        out.expert_nvfp4_policy = *policy;
    }
    out.experts_sp3 = mini_experts_sp3(resolution);
    out.combine_image = mini_combine_image(resolution);
    out.attn_projected_bias = mini_attn_projected_bias(resolution);
    out.screened_head = resolution.selected(kMiniScreenedVariant) || mini_screened_head(resolution);
    out.controller_one_plane = mini_controller_one_plane(resolution);
    out.dense_a4w4 = mini_dense_a4w4(resolution);
    out.checkpoint = weight::resolve_local_checkpoint(out.checkpoint, kMiniCheckpointLayout, selection.root).string();
    if (out.tokenizer.empty())
        out.tokenizer = (std::filesystem::path(out.checkpoint).parent_path() / "tokenizer.json").string();
    if (out.context < 3U) throw std::invalid_argument("Inkling context must hold a prompt and a reply");
    if (out.weight_options.qualify_decode_only && resolved.backend != "hip")
        throw std::invalid_argument("STRIX_INK_LOWBIT_HEAD: the SP4 decode arms are qualified on HIP only");
    // One speculation rule for the command line and the server (mini_speculation_policy: an explicit --speculation
    // wins over the row). Admitted served speculation is the
    // shared lone-lane speculator on either backend (mini_served_lane_speculation, with the backend's probe loss as the
    // command line's). The admitted windows take the verify rows body; a run that does not speculate keeps the row's level.
    // SCL: the command line's resolver over the same model row (mini_scl_defaults; --scl, else STRIX_SCL, else off). The
    // served cohort binds no SCL epilogue (its lanes decode one picked row per step), so a request for it declines.
    out.scl = quality::scl::resolve(scl_text, mini_scl_defaults());
    if (out.scl.on)
        std::cerr << "strix-scl/v1 requested on effective off (the served cohort binds no SCL epilogue; the command "
                     "line's serial decode does)\n";
    if (no_mtp || session::speculation_environment_requested_off()) explicit_speculation = false;
    out.speculation_policy = mini_speculation_policy(explicit_speculation.value_or(mini_speculation(resolution)),
                                                     explicit_speculation.has_value());
    out.speculation_requested = out.speculation_policy.requested;
    out.speculation = out.speculation_policy.admitted;
    using GroupedMode = serve::ResidentArithmeticPolicy::CudaFixedGroupedMode;
    if (resolved.backend == "cuda" && profile::includes_fast(out.tier) && out.speculation != regime_speculation &&
        serve::ResidentArithmeticPolicy::cuda_fixed_grouped_mode() == GroupedMode::regime)
        std::cerr << "strix-cuda-grouped-moe/v1 note: the MoE image was chosen for speculation="
                  << (regime_speculation ? "on" : "off") << ", admitted speculation=" << (out.speculation ? "on" : "off")
                  << " (the image stays: one identity per process)\n";
    out.probe_loss = mini_probe_loss(resolved.backend == "hip");
    mini_record_verify_rows_idle(mini_verify_rows(resolution), out.speculation, std::cerr);
    out.verify_rows = mini_speculation_verify_rows(mini_verify_rows(resolution), out.speculation);
    // The W4A4 class is admitted for the resolved backend (HIP refuses a selected class instead of running BF16).
    out.moe_w4a4 = admit_mini_moe_w4a4(resolution, resolved.backend);
    out.sliced_prefill = arithmetic.allow_width_dependent_trial(mini_prompt_batch(resolution), kMiniPromptBatch, std::cerr);
    out.fp8_attention = mini_prompt_fp8_attention(resolution);
    if (auto env = arithmetic.bind_trial_environment(out.weight_options.tier.env, resolution.find(kMiniPromptFp8), std::cerr)) {
        out.weight_options.tier.env = std::move(*env);
        const auto prompt = resolve_mini_weight_profile(out.weight_options, out.weight_options.tier);
        out.moe_w4a4 = admit_mini_moe_w4a4(prompt, resolved.backend);
        out.fp8_attention = mini_prompt_fp8_attention(prompt);
    }
    // Admission of the served route lever (kMiniServedCliRoute): a server of either backend runs the command line's
    // route (mini_served_prefill_emits_first; the receipt carries requested / admitted, mini_served_route_startup_field).
    const bool hip = resolved.backend == "hip";
    require_mini_expert_consumer(resolution, true, hip);
    out.expert_affine4_dir = mini_expert_affine4_dir(resolution, out.checkpoint);
    out.served_route_requested = resolution.selected(kMiniServedPrefillVariant) || mini_served_route_request(resolution);
    out.served_cli_route = mini_served_prefill_emits_first(hip, out.served_route_requested);
    require_mini_route_prune_decode(out.route_prune,
        mini_served_packed_decode(hip, out.served_cli_route, out.packed_decode_flag, out.expert_batch_decode_flag));
    // The prompt chunk: --prefill-rows, else the route's from the command line's schedule resolver (the held-back
    // route: the command line's chunk where the backend's prefill is chunk-invariant (CUDA), else 128 rows; the lever:
    // the command line's chunk and tail rule), clamped to the context. Lanes: mini_serve_lane_rows.
    auto schedule = mini_served_prefill_schedule_from_env(hip, out.served_cli_route, out.tier);
    out.prefill_rows = std::min(explicit_rows.value_or(schedule.chunk), out.context);
    if (!out.served_cli_route) {
        // Held-back route: the lane cap stays the incumbent one (an explicit --prefill-rows, else 128 rows, clamped),
        // whatever chunk the schedule took; an implicit chunk retries at the command line's fallback rows when its
        // device workspaces are refused (serve::load_with_chunk_ladder).
        out.lane_rows = std::min(explicit_rows.value_or(kMiniServeLaneRows), out.context);
    } else {
        if (out.prefill_rows == 0U) throw std::invalid_argument("--prefill-rows must be positive");
        // An explicit chunk without --slots also caps the lanes (the clamped chunk), as on the incumbent route.
        if (explicit_rows) out.lane_rows = out.prefill_rows;
        out.prefill_tail = mini_prefill_tail_capacity(out.prefill_rows, schedule.tail_divisor, out.context);
    }
    if (hip && out.served_cli_route && !out.expert_batch_decode_flag && out.slots == 0U && !explicit_rows) {
        // Size the offer for one exact decode pass. The resident memory check
        // sets the actual slots. Eight slots cover the expected busy cohort.
        out.lane_rows = core::gemv_rows::max_rows;
        out.lane_target = 8U;
    }
    // An implicit chunk retries at the fallback rows when its slots fall short (serve::load_with_chunk_ladder): the
    // command line's fallback rows on a chunk-invariant backend (CUDA), the held-back 128 rows on HIP; with the lever
    // those smaller candidates run the held-back route.
    out.prefill_fallback_rows = explicit_rows ? 0U : mini_served_prefill_fallback_rows(hip, out.tier);
    return resolved;
}

serve::CohortConfig scheduling(const MiniServeOptions& opt, const MiniServeCohort& device) {
    const serve::CohortBackend& backend = *device.backend;
    // The chunk the load admitted (the chunk ladder may keep a smaller one), never the requested one.
    const auto sliced_members = opt.sliced_prefill && device.served_route ? backend.lanes() : 0U;
    auto config = mini_serve_scheduling(device.prefill_rows != 0U ? device.prefill_rows : opt.prefill_rows,
                                        backend.prompt_piece_rule(), device.mixed_service, sliced_members,
                                        opt.prefill_rows_decoding);
    config.prompt_group_one_pass = opt.weight_options.tier.backend == "hip" && sliced_members < 2U;
    if (opt.prefill_gap_ms) {
        if (*opt.prefill_gap_ms > 0.0 && config.prompt_slice_decoding == 0U)
            std::cerr << "Inkling --prefill-gap-ms " << *opt.prefill_gap_ms << " cannot be honored at the admitted "
                      << config.prompt_slice << "-row chunk\n";
        else config.prompt_gap_ms = *opt.prefill_gap_ms;
    }
    if (opt.prompt_share) config.prompt_share = *opt.prompt_share;
    config.admission = opt.admission;
    config.admission_max_wait_ms = opt.admission_max_wait_ms;
    const bool windows = opt.speculation && backend.max_window(0U) > 1U;
    const bool native_drafts = backend.device_drafts();
    const auto& lane_policy = device.lane_policy;
    const bool mixed_rounds = windows && lane_policy.max_live > 1U;
    const bool native_block_round = mixed_rounds && lane_policy.native_block_round;
    const auto spec_lanes = mixed_rounds ? lane_policy.max_live : 1U;
    const bool hip = opt.weight_options.tier.backend == "hip";
    const bool full_round_depth = mixed_rounds && (!hip || native_block_round);
    const auto depth_by_live = mini_depth_by_live(opt.tier);  // the command line's table (spec::depth_by_live_line)
    config.lane_speculation = mini_served_lane_speculation(windows, opt.probe_loss, spec_lanes,
                                                         backend.max_window(0U), full_round_depth, &depth_by_live);
    spec::bind_served_chain_arm_pricing(config.lane_speculation.arm_selector,
        hip && windows && profile::includes_fast(opt.tier), kMiniProbeDrafts);
    config.lane_speculation.adaptive_draft = device.adaptive_draft;
    config.lane_speculation.batch_verify = mixed_rounds;
    // TURBO nests FAST: without the depth prices and the startup calibration the lane selector loses its priced plain
    // arm and steady probes (spec::LaneSpeculator::build_arms), so TURBO C1 drafted below FAST on the same target.
    const bool fast_family = profile::includes_fast(opt.tier);
    serve::bind_lane_depth_costs(config.lane_speculation,
        windows && fast_family && (!mixed_rounds || native_drafts || device.scalar_depth_calibration),
        hip ? &config.prior : nullptr);
    if (fast_family)
        config.lane_speculation.startup_depth_calibration = device.scalar_depth_calibration;
    config.lane_speculation.verify_pass = serve::mixed_verify_pass(
        hip && !(serve::wide_cohort_enabled() && backend.lanes() > serve::kCohortServingSlots) && !native_block_round,
        serve::cheap_mixed_verify(opt.tier));
    config.resident_drafts_with_lookup = native_block_round;
    config.batch_coupled_drafts_only = native_block_round;
    config.adaptive_draft_depth = native_block_round && spec::served_block_adaptive_width_enabled();
    // FAST/TURBO: speculation ON at every width, a priced plain drafts at the floor under the live loss guard. CUDA
    // binds the floor and drops the fixed cohort plan only with its wide verify implementation (graphed verify passes
    // above the verify rows on the padded ladder + the tensor head at every row count): the 12-04 CUDA losses (floor
    // C64 -53 %, no plan C32 -33 %) were eager wide verify passes and per-row-count captures, not the drafts.
    const bool cuda_wide_verify = !hip && serve::wide_mixed_graphs_enabled();
    config.speculation_floor = mini_served_speculation_floor(hip || cuda_wide_verify, windows, opt.tier);
    config.fixed_cohort_plan = !hip && !cuda_wide_verify;
    // CUDA FAST/TURBO batched rounds: the fixed served depth inside the model's band, the price above it.
    config.fixed_depth_rows = mini_served_fixed_depth_rows(hip, mixed_rounds && cuda_wide_verify, opt.tier);
    if (mixed_rounds) std::cerr << serve::FixedServeDepth::band_receipt(config.fixed_depth_rows) << '\n';
    config.lane_speculation.model_only = windows && lane_policy.model_only;
    config.lane_speculation.cost_policy = lane_policy.cost_policy;
    config.lane_speculation.round_proposer = lane_policy.round_proposer;
    config.exact_schedule = opt.tier == profile::Name::standard;
    config.width_dependent_mixed_arithmetic = serve::ResidentArithmeticPolicy::served(opt.tier, hip).width_dependent_mixed_kind();
    config.deterministic_mixed_rounds = mixed_rounds && fast_family;
    config.admission_first_drafts = lane_policy.admission_first;
    config.calibrated_round_work = hip && config.deterministic_mixed_rounds;
    const bool wide_verify = backend.wide_verify_plan().rows != 0U;
    if (wide_verify) config.wide_verify_calibration = device.scalar_depth_calibration;
    if (mixed_rounds && (wide_verify || serve::ResidentArithmeticPolicy::served(opt.tier, hip).cuda_fixed_family()))
        config.round_calibration_vocabulary = kVocabulary;
    if (mixed_rounds) {
        config.context_draft = native_drafts;
        config.price_mixed_rows = serve::mixed_row_cost_enabled();
        config.max_draft_by_live = mini_served_draft_by_live(full_round_depth, &depth_by_live);
        config.max_draft = backend.max_window(0U) - 1U;
    }
    config.qualified_schedules.emplace();
    return config;
}

class MiniService final : public serve::SessionService {
public:
    MiniService(const serve::ServiceSelection& selection, const MiniServeOptions& opt, MiniServeCohort device,
                std::shared_ptr<const serve::BpeTokenizer> tokenizer, MiniChat chat)
        : tokenizer_(std::move(tokenizer)), device_(std::move(device)),
          queue_depth_(opt.queue_depth), queue_(queue_depth_ ? queue_depth_ : std::max(64U, device_.backend->lanes())),
          cohort_(queue_, *device_.backend, [&] {
              auto config = scheduling(opt, device_);
              if (serve::ConversationLaneCache::uses_lane_checkpoint(*device_.backend, opt.conversation_cache_bytes)) {
                  conversation_.emplace(*device_.backend, opt.conversation_cache_bytes, config.prompt_slice);
                  config.lane_home = &*conversation_;
              }
              return config;
          }(), [&] {
              serve::CohortSessionHooks hooks;
              hooks.embed_rows = device_.media && device_.backend->supports_embed_rows();
              // The image placeholder is one reserved vocabulary token. An image request never submits it: the shared
              // media layer replaces every placeholder with the virtual ids of its rows before the job is queued. A
              // prompt that still holds it is literal request text (a text-only request, where no media check runs),
              // which the HTTP render would frame as an image without rows, so it is refused.
              const auto image_token = tokenizer_->find(device_.media ? device_.media->adapter().placeholder()
                                                                      : std::string(serve::kInkling2ImagePlaceholder));
              hooks.validate = [image_token](const serve::GenerationJob& job) {
                  if (std::ranges::find(job.prompt, image_token) != job.prompt.end())
                      throw std::invalid_argument("Inkling prompt text holds the reserved image placeholder");
                  if (job.copy_rows) throw std::invalid_argument("Inkling serving does not support copy_rows");
                  if (job.window_rows) throw std::invalid_argument("Inkling serving does not support window_rows");
                  if (job.prompt.size() < 2 ||
                      std::ranges::any_of(job.prompt, [](auto id) { return id >= kVocabulary && !session::is_embed_id(id); }))
                      throw std::invalid_argument("invalid Inkling prompt");
                  if (job.embeds) {
                      job.embeds->validate(job.prompt);
                      (void)session::resolve_embed_run(job.prompt, job.embeds, {kHiddenWidth});
                      if (session::is_embed_id(job.prompt.back()))
                          throw std::invalid_argument("Inkling image prompt requires a final text token");
                  } else if (std::ranges::any_of(job.prompt, session::is_embed_id)) {
                      throw std::invalid_argument("Inkling virtual prompt IDs require embedding rows");
                  }
              };
              hooks.prepare = [sampler = selection.sampler_options](const serve::GenerationJob& job, serve::CohortRequest& request) {
                  request.sampler_options = sampler;
                  request.embeds = job.embeds;
              };
              return hooks;
          }()),
          api_(api_config(selection, opt, std::move(chat)), tokenizer_, queue_, device_.backend->max_positions(),
               device_.backend->supports_final_logits()) {}

    serve::SessionRuntime& runtime() override { return cohort_.runtime(); }
    void configure_listener(serve::HttpServerConfig& config) const override {
        const auto lanes = device_.backend->lanes();
        config.max_connections = std::max(config.max_connections, lanes + (queue_depth_ ? queue_depth_ : lanes));
    }
    void listening(const serve::HttpServerConfig& config, std::uint16_t port) override {
        std::cerr << "Inkling listening " << config.bind_address << ':' << port << '\n';
    }
    void handle(const serve::HttpRequest& request, serve::HttpResponseWriter& writer) override {
        api_.handle(request, writer);
    }
    // The command line's projected-bias observation, once the owner has stopped: what the served requests submitted.
    void stopped() override {
        if (device_.projected_bias_dispatches)
            std::cerr << mini_projected_bias_dispatches_line(device_.projected_bias_dispatches()) << std::endl;
    }

private:
    serve::ApiConfig api_config(const serve::ServiceSelection& selection, const MiniServeOptions& opt, MiniChat chat) {
        serve::ApiConfig config;
        cohort_.configure_api(config);
        if (std::error_code missing; std::filesystem::exists(opt.checkpoint, missing)) {
            // Replica router admission (serve::bind_worker_execution_identity): the checkpoint content (persistent
            // digest cache), the tier and the published values that change tokens. Memory-sized budgets (prefix and
            // conversation bytes) are left out: equal workers on different nodes must admit each other.
            auto values = serve::Json::object();
            values.set("kv", serve::parse_json(device_.kv.value_or(opt.kv).json()));
            values.set("served_route", serve::Json(opt.served_route_requested && device_.served_route));
            values.set("speculation", serve::Json(std::string(mini_served_speculation_name(opt))));
            values.set("weights", serve::Json(std::string(device_.weights.storage.name) + "." +
                std::to_string(static_cast<std::uint64_t>(device_.weights.storage.revision)) + "/" + std::string(device_.weights.head_storage.name)));
            // The bound STRIX_ROT_LUT_PACK head computes other logits than the checkpoint's own: workers with
            // different packs, or pack against none, are not equal. Absent without a pack (that identity is unchanged).
            if (!device_.rot_lut_head.empty()) values.set("rot_lut_head", serve::Json(device_.rot_lut_head));
            const auto text = values.dump();
            serve::bind_worker_execution_identity(config.deployment, "inkling2",
                model_content_identity_hex(pack_content_identity(opt.checkpoint)), mini_profile_name(opt.tier),
                "cfg=" + model_content_identity_hex(sha256_bytes_fast(std::as_bytes(std::span(text)))));
        }
        serve::apply_filter_temperature(config, serve::FilterTemperature::infer);
        config.capabilities_extra = [cohort = std::move(config.capabilities_extra), tier = opt.tier,
                                     requested = opt.served_route_requested, admitted = device_.served_route,
                                     co_forward = device_.backend->forward_prompt_rows().co_forward_rows,
                                     weights = device_.weights, conversation_bytes = opt.conversation_cache_bytes,
                                     kv = serve::parse_json(device_.kv.value_or(opt.kv).json()),
                                     page_rows = device_.backend->paged_kv_block_rows(),
                                     prefix_bytes = serve::paged_prefix_enabled() ? device_.backend->paged_prefix_budget() : 0U,
                                     speculation = std::string(mini_served_speculation_name(opt))](serve::Json& value) {
            cohort(value);
            value.set("profile", serve::Json(mini_profile_name(tier)));
            value.set("kv", kv);
            value.set("kv_layout", serve::Json(serve::resident_kv_layout(page_rows)));
            if (page_rows != 0U) value.set("paged_prefix_bytes", serve::Json(prefix_bytes));
            value.set("co_forward_tokens", serve::Json(static_cast<std::uint64_t>(co_forward)));
            if (conversation_bytes != 0U) value.set("conversation_cache_bytes", serve::Json(conversation_bytes));
            // The served route lever, only when requested (absent: the held-back route): what was requested, what this
            // backend admitted, and the qualification of the admitted route (the lever row's receipts, q44 / q45).
            if (requested)
                value.set("served_route", serve::Json(serve::Json::Object{
                    {"requested", serve::Json(true)},
                    {"admitted", serve::Json(admitted)},
                    {"qualification", serve::Json(admitted ? "qualified" : "n/a")},
                }));
            value.set("weight_load", serve::Json(serve::Json::Object{
                {"storage", serve::Json(weights.storage.name)},
                {"revision", serve::Json(static_cast<std::uint64_t>(weights.storage.revision))},
                {"head_storage", serve::Json(weights.head_storage.name)},
                {"status", serve::Json(profile::status_name(weights.status))},
                {"reason", serve::Json(weights.reason)},
            }));
            value.set("speculation", serve::Json(speculation));
        };
        config.model_id = selection.model.name;
        if (device_.media && device_.backend->supports_embed_rows()) {
            config.vision.adapters.emplace_back(device_.media, &device_.media->adapter());
            // Image requests never retain virtual IDs in runtime caches; in-flight requests hold their own leases.
            config.vision.on_epoch = [](std::uint64_t) {};
        }
        if (device_.backend->supports_final_logits())
            serve::apply_model_sampling_defaults(config, selection.description);
        config.default_thinking = false;
        config.default_max_tokens = 256;
        config.stop_tokens = {kMiniEosToken};
        config.responses = false;
        config.ollama_api = false;
        const std::string image_refusal = !opt.vision ? "Inkling image input is disabled (--no-vision)"
            : !device_.backend->supports_embed_rows() ? "Inkling backend does not support image embedding rows"
            : !device_.media ? "Inkling image input requires loaded vision weights and projector" : "";
        config.prepare_chat = [tokenizer = tokenizer_, render = std::move(chat), image_refusal](const serve::Json& body) {
            for (const char* field : {"dspark", "speculation"}) {
                if (const auto* value = body.find(field); value && !value->is_null())
                    throw serve::ChatTemplateError(std::string("Inkling serving does not support ") + field);
            }
            if (const auto* tools = body.find("tools"); tools && tools->size())
                throw serve::ChatTemplateError("Inkling serving supports text messages");
            const auto* messages = body.find("messages");
            if (!messages || !messages->is_array() || messages->as_array().empty())
                throw serve::ChatTemplateError("messages must be a nonempty array");
            for (const auto& message : messages->as_array()) {
                if (!image_refusal.empty()) {
                    const auto* content = message.find("content");
                    if (content && content->is_array()) {
                        for (const auto& part : content->as_array()) {
                            const auto* type = part.find("type");
                            if (type && type->is_string() && (type->as_string() == "image" ||
                                type->as_string() == "input_image" || type->as_string() == "image_url"))
                                throw serve::ChatTemplateError(image_refusal);
                        }
                    }
                }
                const auto* role = message.find("role");
                const auto* calls = message.find("tool_calls");
                if ((role && role->is_string() && role->as_string() == "tool") || (calls && calls->size()))
                    throw serve::ChatTemplateError("Inkling serving supports text messages");
            }
            // The command line's resolver (request field, else the model's chat default); served: level 0 only
            // ("none", 0, 0.0: the template's own alias table and numeric rule; an invalid effort throws its error).
            const auto effort = serve::inkling2_reasoning_effort(body.find("reasoning_effort"));
            if (!serve::inkling2_effort_is_none(effort))
                throw serve::ChatTemplateError("Inkling serving supports reasoning_effort none");
            serve::ApiChatPrompt prompt;
            prompt.tokens = tokenizer->encode(render(*messages, {}, effort), true);
            return prompt;
        };
        // The model frames its own reply (thinking frame, text frame, stop): split it on token ids for streaming and
        // non-streaming chat; /v1/completions keeps raw token decoding.
        serve::bind_inkling2_chat(config, tokenizer_, {kMiniEosToken});
        return config;
    }

    std::shared_ptr<const serve::BpeTokenizer> tokenizer_;
    MiniServeCohort device_;
    unsigned queue_depth_;
    serve::GenerationQueue queue_;
    std::optional<serve::ConversationLaneCache> conversation_;
    serve::CohortSession cohort_;
    serve::ApiService api_;
};

} // namespace

void install_mini_service(serve::ServiceFactories& factories, MiniServeBackends backends) {
    install_mini_service(factories, std::move(backends), [](const std::string& path) {
        return serve::BpeTokenizer::load_hf_json(path, serve::inkling2_mini_tokenizer_identity);
    }, [](const serve::Json& messages, const serve::Json& tools, const serve::Json& reasoning_effort) {
        return serve::render_inkling2_http_chat(messages, tools, reasoning_effort);
    });
}

void install_mini_service(serve::ServiceFactories& factories, MiniServeBackends backends,
                          MiniServeTokenizer tokenizer, MiniChat chat) {
    const bool serves_cuda = static_cast<bool>(backends.cuda);
    serve::ServiceFactory factory{
        [backends](const auto& selection) { (void)resolve(selection, backends); },
        [backends](const auto& selection, std::ostream& out) {
            const auto resolved = resolve(selection, backends);
            const auto& opt = resolved.options;
            if (opt.decode_step.enabled) {
                const auto tier = resolve_mini_weight_profile(opt.weight_options, opt.weight_options.tier);
                auto tensors = mini_tensor_weights(tier, false, opt.weight_options.tier.env);
                const auto form = mini_kv_form(opt.kv);
                const bool tail = opt.kv_host_tail_rows != 0U;
                const bool row_split = serve::resident_cuda_row_split_kv(form, opt.kv_paged, tail,
                                                                       opt.decode_step.attention);
                const auto attention = serve::resolve_resident_cuda_decode_attention(opt.tier, row_split,
                    opt.weight_options.tier.env, opt.decode_step.attention, &out);
                const auto* experts = tier.find(kMiniExpertsNvfp4);
                const auto controller = serve::controller_fusion_enabled()
                    ? opt.decode_step.controller_band(serve::resident_cuda_controller_band())
                    : serve::ResidentCudaControllerBand::off;
                const bool graphs = opt.decode_step.target_graphs(exec::resolve_cohort_programs().enabled &&
                    serve::forward_graphs_enabled() && !tail && (!opt.kv_paged || serve::resident_kv_windows_supported(form, true, false)));
                const bool advance = opt.decode_step.async_output(serve::decode_advance_enabled() && !tail &&
                    (!opt.kv_paged || serve::extended_decode_advance_enabled()));
                opt.decode_step.report(out, {tensors, form, attention.identity(), opt.experts_nvfp4 && experts
                        ? std::string_view(experts->value) : "checkpoint", controller, opt.kv_paged, tail,
                    opt.packed_decode_flag, opt.block_scaled_moe_decode,
                    opt.wide_grouped_moe ? lowprec::expert_batch_decode_capability(lowprec::capabilities(lowprec::Device::sm_120),
                        opt.cuda_fixed_grouped_moe)
                        : lowprec::ExpertBatchDecodeCapability{}, graphs, advance, opt.speculation,
                    mini_expert_gemm_identity(opt.expert_gemm_turbo)}, "config");
            }
            out << opt.kv.receipt() << '\n';
            out << "kv_layout=" << serve::resident_kv_layout(serve::resident_page_rows(opt.kv_paged, mini_kv_form(opt.kv), true)) << '\n';
            if (opt.kv_host_tail_rows != 0U)
                out << "kv_placement=device+mapped-host host_tail_rows=" << opt.kv_host_tail_rows << '\n';
            out << "backend " << resolved.backend << " context " << opt.context << " prefill_rows " << opt.prefill_rows
                << " served_route " << mini_served_route_startup_field(opt)
                << " slot_cap " << mini_serve_lane_rows(opt) << " slot_target " << opt.lane_target
                << " chunk_slot_floor " << mini_serve_geometry(opt).chunk_slot_floor
                << " queue_depth " << opt.queue_depth << " kv_budget_bytes " << opt.kv_bytes
                << " profile " << mini_profile_name(opt.tier) << " speculation " << mini_served_speculation_name(opt)
                << " vision " << (opt.vision ? "auto" : "off")
                << " checkpoint " << opt.checkpoint;
            if (opt.conversation_cache_bytes != 0U)
                out << " conversation_cache_bytes " << opt.conversation_cache_bytes;
            const auto backend = resolved.backend == "hip" ? weight::Backend::hip : weight::Backend::cuda;
            // Without a device the plan is exact unless a full row (gate + gain) of this backend could select for this
            // instance's extent there (the same extent make_mini_device_cohort resolves with).
            const auto of_backend = [backend](const weight::WeightLoadDecision& row) { return row.scope.backend == backend; };
            const auto capacity = backend == weight::Backend::cuda
                ? mini_cuda_cohort_capacity(opt, mini_served_packed_decode(
                    false, opt.served_cli_route, opt.packed_decode_flag, opt.expert_batch_decode_flag))
                : mini_hip_cohort_capacity(opt);
            if (backend == weight::Backend::cuda)
                out << " physical_rows_offer " << capacity.rows << " cuda_slot_cap " << capacity.slots
                    << " wide_moe_requested " << (opt.cuda_fixed_grouped_moe ? lowprec::kCudaFixedGroupedBf16DecodeIdentity
                                                  : opt.wide_grouped_moe ? std::string_view("on") : std::string_view("off"));
            if (opt.hip_moe_fp16 != lowprec::HipGroupedFp16::off)
                out << " hip_moe_requested " << lowprec::hip_grouped_fp16_identity(opt.hip_moe_fp16);
            if (opt.hip_register_moe)
                out << " wide_moe_requested " << lowprec::kHipGroupedBf16DecodeIdentity << " wide_moe_schedule_requested histogram";
            const auto extent = mini_serve_weight_extent(opt, capacity.slots);
            const bool sp4_pending = backend == weight::Backend::hip && std::ranges::any_of(kMiniLadder, [&](const auto& row) {
                if (row.lever != kMiniLowBitHead) return false;
                auto weights = opt.weight_options;
                // The native load checks the actual product and pack for applicable cohort receipts.
                (void)mini_serve_decode_weights(weights, row.device, {opt.context, capacity.slots},
                                               {row.device, opt.context, opt.prefill_rows, "hip"}, true,
                                               mini_serve_compact_head_leg(opt, extent.lanes));
                return weights.governed_sp4 || weights.governed_head;
            });
            const bool device_dependent = opt.tier != profile::Name::standard && !opt.weight_options.disable_q8 &&
                (sp4_pending || (opt.weight_options.qualify != nullptr && !opt.weight_options.qualify_q8) ||
                 std::ranges::any_of(kMiniWeightLoadDecisions, [&](const weight::WeightLoadDecision& row) {
                     return of_backend(row) && weight::weight_load_gain_selects(row, extent);
                 }));
            if (!device_dependent) {
                const weight::WeightLoadScope scope{backend, {}, {}, {}, {}, {}};
                const auto plan = resolve_mini_resident_weight_load(opt.tier, opt.weight_options, scope, extent);
                out << " weight_storage " << plan.storage.name << '@' << plan.storage.revision
                    << (plan.head_storage != plan.storage ? " weight_head_storage " : "")
                    << (plan.head_storage != plan.storage ? plan.head_storage.name : "")
                    << " weight_status " << profile::status_name(plan.status);
            } else {
                out << " weight_status pending-device";
            }
            if (std::ranges::any_of(kMiniWeightLoadDecisions, of_backend))
                out << " weight_rows " << weight::registered_regime_rows(kMiniWeightLoadPolicy, backend,
                                                                         kMiniWeightLoadRegimes, kMiniWeightLoadDecisions);
            out << '\n';
        },
        [backends = std::move(backends), tokenizer = std::move(tokenizer), chat = std::move(chat)]
            (const auto& selection) {
            const auto resolved = resolve(selection, backends);
            const auto& backend = resolved.backend == "hip" ? backends.hip : backends.cuda;
            if (!resolved.options.kv_capacity) session::kv_precision::emit_receipt(resolved.options.kv);
            auto [tokens, device] = serve::load_startup_assets(
                [&] { return serve::measure_startup("tokenizer", [&] { return tokenizer(resolved.options.tokenizer); }); },
                [&] { return serve::measure_startup("backend", [&] { return backend(resolved.options); }); });
            if (!resolved.options.vision) device.media.reset();
            if (resolved.options.kv_capacity)
                session::kv_precision::emit_receipt(device.kv.value_or(resolved.options.kv));
            return serve::measure_startup("session_setup", [&] {
                return std::make_unique<MiniService>(selection, resolved.options, std::move(device), std::move(tokens), chat);
            });
        }
    };
    factory.asset_option = "--checkpoint";
    factory.serves_cuda = serves_cuda;  // the CUDA backend runs in process, not through the shell launcher
    factories.install("inkling2", std::move(factory));
}

} // namespace strix::inkling2
