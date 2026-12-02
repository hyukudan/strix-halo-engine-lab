#include "inkling2_mini_serve.hpp"
#include "strix/session/speculation_default.hpp"
#include "inkling2_mini_config.hpp"
#include "inkling2_mini_schedule.hpp"

#include "core/gemv_rows.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/startup_phases.hpp"
#include "strix/serve/conversation_lane_cache.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/inkling2_chat.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/model_sampling.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <ostream>
#include <string_view>

namespace strix::inkling2 {
namespace {

std::uint64_t number(std::string_view name, std::string_view input, std::uint64_t max) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), parsed);
    if (error != std::errc{} || end != input.data() + input.size() || parsed == 0 || parsed > max)
        throw std::invalid_argument("invalid " + std::string(name));
    return parsed;
}

double nonnegative(std::string_view name, std::string_view input) {
    double value = 0.0;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    if (error != std::errc{} || end != input.data() + input.size() || !std::isfinite(value) || value < 0.0)
        throw std::invalid_argument("Inkling " + std::string(name) + " requires a finite nonnegative number");
    return value;
}

struct ResolvedService {
    MiniServeOptions options;
    std::string_view backend;
};

ResolvedService resolve(const serve::ServiceSelection& selection, const MiniServeBackends& backends) {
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
        if (name == "--dspark") throw std::invalid_argument("Inkling serving does not support --dspark");
        const auto next = [&]() -> const std::string& {
            if (++i == args.size()) throw std::invalid_argument("missing value for " + std::string(name));
            return args[i];
        };
        if (session::kv_precision::take(name, next, kv_request)) continue;
        if (parse_mini_weight_option(out.weight_options, name, next, true)) continue;
        if (session::speculation_opt_out_argument(name)) {
            no_mtp = true;
            continue;
        }
        if (name == "--decode-by-slots") {
            decode_by_slots = true;
            continue;
        }
        if (name == "--packed-decode" || name == "--grouped-decode") {
            (name == "--packed-decode" ? out.packed_decode_flag : out.grouped_decode_flag) = true;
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
            if (value == "hip") resolved.backend = "hip";
            else if (value == "cuda") resolved.backend = "cuda";
            else throw std::invalid_argument("Inkling --backend requires hip or cuda");
        } else if (name == "--devices") out.devices_path = value;
        else if (name == "--device-id") out.device_id = value;
        else if (name == "--device-profile") out.device_profile = value;
        else if (name == "--context") out.context = static_cast<unsigned>(number(name, value, kMaxContext));
        else if (name == "--prefill-rows" || name == "--prefill-chunk")
            explicit_rows = static_cast<unsigned>(number(name, value, 65535U));
        else if (name == "--prefill-rows-decoding")
            out.prefill_rows_decoding = static_cast<unsigned>(number(name, value, 65535U));
        else if (name == "--prefill-gap-ms") out.prefill_gap_ms = nonnegative(name, value);
        else if (name == "--prompt-share") out.prompt_share = nonnegative(name, value);
        else if (name == "--slots" || name == "--parallel")
            out.slots = static_cast<unsigned>(number(name, value, 65535U));
        else if (name == "--conversation-cache-bytes")
            out.conversation_cache_bytes = value == "0" ? 0U : number(name, value, UINT64_MAX);
        else if (name == "--queue-depth") out.queue_depth = static_cast<unsigned>(number(name, value, 65535U));
        else if (name == "--admission") {
            if (value == "fifo") out.admission = serve::QueueSelection::fifo;
            else if (value == "shortest") out.admission = serve::QueueSelection::short_first;
            else if (value == "longest") out.admission = serve::QueueSelection::long_first;
            else throw std::invalid_argument("Inkling --admission requires fifo, shortest or longest");
        } else if (name == "--admission-max-wait-ms") {
            out.admission_max_wait_ms = static_cast<double>(number(name, value, UINT32_MAX));
        } else if (name == "--kv-bytes") out.kv_bytes = number(name, value, UINT64_MAX);
        else if (name == "--kv-host-tail")
            out.kv_host_tail_rows = value == "0" ? 0U : static_cast<unsigned>(number(name, value, kMaxContext));
        else if (name == "--dflash") {
            if (value.empty()) throw std::invalid_argument("Inkling --dflash requires a directory");
            out.dflash = value;
        } else if (name == "--speculation") {
            if (value != "off" && value != "auto") throw std::invalid_argument("Inkling --speculation must be off or auto");
            explicit_speculation = value == "auto";
        } else if (name == "--scl") scl_text = value;
        else throw std::invalid_argument("unknown Inkling argument " + std::string(name));
    }
    if (resolved.backend.empty()) resolved.backend = backends.hip ? "hip" : "cuda";
    const bool named_packed = std::ranges::any_of(out.weight_options.tier.variants, [](const auto& variant) {
        return variant.id == kMiniPackedVariant;
    });
    if (decode_by_slots && !out.packed_decode_flag && !out.grouped_decode_flag && !named_packed) {
        const auto slots = out.slots != 0U ? out.slots : std::min(explicit_rows.value_or(kMiniServeLaneRows), out.context);
        out.packed_decode_flag = mini_packed_decode_for_slots(resolved.backend == "hip", slots);
        out.grouped_decode_flag = !out.packed_decode_flag;
    }
    if (resolved.backend == "hip" && out.packed_decode_flag && !named_packed) {
        profile::request_variant(kMiniProfile, out.weight_options.tier, kMiniPackedVariant, profile::VariantOrigin::serve);
    }
    out.weight_options.tier.backend = resolved.backend;
    if (!out.weight_options.tier.profile)
        out.weight_options.tier.profile = profile::parse(model_data::inkling2_mini::presets::default_);
    const auto resolution = resolve_mini_profile(out.weight_options, true);
    out.packed_decode_flag = out.packed_decode_flag || resolution.selected(kMiniPackedVariant);
    out.tier = resolution.profile;
    out.sp4_cohort = serve::sp4_batch_dense_policy(resolution,
        resolved.backend.empty() ? static_cast<bool>(backends.hip) : resolved.backend == "hip");
    out.co_forward_requested = mini_co_forward_requested(out.tier, out.weight_options.tier.env);
    out.integer_projection = mini_integer_selection(resolution);
    if (out.conversation_cache_bytes != 0U && out.tier != profile::Name::standard)
        throw std::invalid_argument("Inkling conversation cache requires --profile exact");
    out.kv_paged = mini_kv_paged(resolved.backend, out.tier, out.kv_host_tail_rows, kv_request);
    out.kv = resolve_mini_kv(out.tier, kv_request, resolved.backend, out.kv_paged);
    out.kv_capacity = mini_kv_capacity_candidate(resolved.backend, out.tier, kv_request);
    require_mini_kv_host_tail(out.kv_host_tail_rows, resolved.backend);
    if (out.kv_host_tail_rows >= out.context)
        throw std::invalid_argument("Inkling --kv-host-tail must be smaller than --context");
    out.route_prune = mini_route_prune(resolution);
    out.wide_grouped_moe = mini_wide_grouped_moe(resolution);
    out.hip_register_moe = mini_hip_register_grouped_moe(resolution);
    if (out.hip_register_moe && resolved.backend != "hip")
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE=wmma requires HIP gfx1151");
    out.block_scaled_moe_decode = mini_block_scaled_moe_decode(resolution, resolved.backend);
    if (out.wide_grouped_moe && (out.grouped_decode_flag || out.route_prune ||
                                out.integer_projection.decode_moe != MiniIntegerMode::off))
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires packed decode without route or MoE overrides");
    if (out.hip_register_moe) out.packed_decode_flag = true;
    out.weight_options.lowbit_turbo = mini_lowbit_turbo(resolution);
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
    if (out.checkpoint.empty()) throw std::invalid_argument("Inkling requires --checkpoint FILE");
    if (out.tokenizer.empty())
        out.tokenizer = (std::filesystem::path(out.checkpoint).parent_path() / "tokenizer.json").string();
    if (out.context < 3U) throw std::invalid_argument("Inkling context must hold a prompt and a reply");
    if (!(resolved.backend == "hip" ? backends.hip : backends.cuda))
        throw std::invalid_argument("Inkling backend " + std::string(resolved.backend) + " is not built");
    if (out.weight_options.qualify_decode_only && resolved.backend != "hip")
        throw std::invalid_argument("STRIX_INK_LOWBIT_HEAD: the SP4 decode arms are qualified on HIP only");
    // One speculation rule for the command line and the server (mini_speculation_policy: an explicit --speculation
    // wins over the row; speculation and a requested low-bit row never share a run). Admitted served speculation is the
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
                                                     explicit_speculation.has_value(), out.weight_options.lowbit_turbo);
    out.weight_options.lowbit_turbo = out.speculation_policy.lowbit;
    out.speculation_requested = out.speculation_policy.requested;
    out.speculation = out.speculation_policy.admitted;
    out.probe_loss = mini_probe_loss(resolved.backend == "hip");
    mini_record_verify_rows_idle(mini_verify_rows(resolution), out.speculation, std::cerr);
    out.verify_rows = mini_speculation_verify_rows(mini_verify_rows(resolution), out.speculation);
    // The W4A4 class is admitted for the resolved backend (HIP refuses a selected class instead of running BF16).
    out.moe_w4a4 = admit_mini_moe_w4a4(resolution, resolved.backend);
    out.sliced_prefill = mini_prompt_batch(resolution);
    out.fp8_attention = mini_prompt_fp8_attention(resolution);
    // Admission of the served route lever (kMiniServedCliRoute): a server of either backend runs the command line's
    // route (mini_served_prefill_emits_first; the receipt carries requested / admitted, mini_served_route_startup_field).
    const bool hip = resolved.backend == "hip";
    require_mini_expert_consumer(resolution, true, hip);
    out.expert_affine4_dir = mini_expert_affine4_dir(resolution, out.checkpoint);
    out.served_route_requested = resolution.selected(kMiniServedPrefillVariant) || mini_served_route_request(resolution);
    out.served_cli_route = mini_served_prefill_emits_first(hip, out.served_route_requested);
    require_mini_route_prune_decode(out.route_prune,
        mini_served_packed_decode(hip, out.served_cli_route, out.packed_decode_flag, out.grouped_decode_flag));
    // The prompt chunk: --prefill-rows, else the route's from the command line's schedule resolver (the held-back
    // route: the command line's chunk where the backend's prefill is chunk-invariant (CUDA), else 128 rows; the lever:
    // the command line's chunk and tail rule), clamped to the context. Lanes: mini_serve_lane_rows.
    auto schedule = mini_served_prefill_schedule_from_env(hip, out.served_cli_route, out.tier);
    // Explicit HIP option (STRIX_INK_HIP_SERVED_TALL_CHUNK=1, off by default; mini_served_tall_chunk_admitted: FAST and TURBO
    // that run the BF16 expert tile; not bitwise, so never an EXACT lever): the held-back BF16 route tries
    // the command line's chunk although HIP is not declared chunk-invariant (a distinct identity); the shared chunk
    // ladder keeps it only where its whole load keeps the 128-row chunk's slot capacity, else the incumbent 128 rows.
    const bool tall_requested = env_flag_default_off("STRIX_INK_HIP_SERVED_TALL_CHUNK");
    const bool hip_tall_chunk = mini_served_tall_chunk_admitted(
        hip, out.tier, out.served_cli_route, explicit_rows.has_value(), out.context,
        out.moe_w4a4 == moe_core::grouped_w4a4::Activations::bf16, out.experts_nvfp4 || out.experts_sp3 ||
            !out.expert_affine4_dir.empty(),
        out.weight_options.qualify != nullptr && out.weight_options.qualify_decode_only,
        tall_requested);
    // One record with --all-on: an exported tall chunk this server does not run says so (all_on_engaged.hpp).
    if (tall_requested)
        (void)profile::all_on::engaged("STRIX_INK_HIP_SERVED_TALL_CHUNK", hip_tall_chunk,
                                       out.served_cli_route ? "the served command line route already runs its own chunk"
                                       : out.tier == profile::Name::standard ? "EXACT: the tall chunk changes decode ids"
                                                                             : "not admitted for this route, tile or context",
                                       std::cerr);
    out.hip_explicit_tall_chunk = hip_tall_chunk;
    if (hip_tall_chunk) schedule.chunk = mini_prefill_schedule(hip, out.tier).chunk;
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
    if (hip && out.served_cli_route && !out.grouped_decode_flag && out.slots == 0U && !explicit_rows) {
        // Size the offer for one exact decode pass. The resident memory check
        // sets the actual slots. Eight slots cover the expected busy cohort.
        out.lane_rows = core::gemv_rows::max_rows;
        out.lane_target = 8U;
    }
    // An implicit chunk retries at the fallback rows when its slots fall short (serve::load_with_chunk_ladder): the
    // command line's fallback rows on a chunk-invariant backend (CUDA), the held-back 128 rows on HIP; with the lever
    // those smaller candidates run the held-back route. The explicit HIP tall-chunk option falls back to the same 128 rows.
    out.prefill_fallback_rows = explicit_rows    ? 0U
                                : hip_tall_chunk ? kMiniServedHeldBackChunk
                                                 : mini_served_prefill_fallback_rows(hip, out.tier);
    return resolved;
}

serve::CohortConfig scheduling(const MiniServeOptions& opt, const MiniServeCohort& device) {
    const serve::CohortBackend& backend = *device.backend;
    // The chunk the load admitted (the chunk ladder may keep a smaller one), never the requested one.
    const auto sliced_members = opt.sliced_prefill && device.served_route ? backend.lanes() : 0U;
    auto config = mini_serve_scheduling(device.prefill_rows != 0U ? device.prefill_rows : opt.prefill_rows,
                                        backend.prompt_piece_rule(), device.mixed_service, sliced_members);
    config.prompt_group_one_pass = opt.weight_options.tier.backend == "hip" && sliced_members < 2U;
    if (opt.prefill_rows_decoding != 0U) {
        config.prompt_slice_decoding = opt.prefill_rows_decoding;
        serve::validate_prompt_pieces(config, backend.prompt_piece_rule(), config.prompt_slice);
    }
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
    config.lane_speculation = mini_served_lane_speculation(windows, opt.probe_loss, spec_lanes,
                                                         backend.max_window(0U), full_round_depth);
    config.lane_speculation.batch_verify = mixed_rounds;
    config.lane_speculation.verify_pass = serve::mixed_verify_pass(
        hip && !(serve::wide_cohort_enabled() && backend.lanes() > serve::kCohortServingSlots) && !native_block_round,
        serve::cheap_mixed_verify(opt.tier));
    config.resident_drafts_with_lookup = native_block_round;
    config.batch_coupled_drafts_only = native_block_round;
    config.adaptive_draft_depth = native_block_round && spec::served_block_adaptive_width_enabled();
    config.lane_speculation.model_only = windows && lane_policy.model_only;
    config.lane_speculation.cost_policy = lane_policy.cost_policy;
    config.exact_schedule = opt.tier == profile::Name::standard;
    config.deterministic_mixed_rounds = mixed_rounds && opt.tier == profile::Name::fast;
    if (mixed_rounds) {
        config.context_draft = native_drafts;
        config.price_mixed_rows = serve::mixed_row_cost_enabled();
        config.max_draft_by_live = mini_served_draft_by_live(full_round_depth);
        config.max_draft = backend.max_window(0U) - 1U;
    }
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
              hooks.validate = [](const serve::GenerationJob& job) {
                  if (job.copy_rows) throw std::invalid_argument("Inkling serving does not support copy_rows");
                  if (job.window_rows) throw std::invalid_argument("Inkling serving does not support window_rows");
                  if (job.prompt.size() < 2 ||
                      std::ranges::any_of(job.prompt, [](auto id) { return id >= kVocabulary; }))
                      throw std::invalid_argument("invalid Inkling prompt");
              };
              hooks.prepare = [sampler = selection.sampler_options](const serve::GenerationJob&, serve::CohortRequest& request) {
                  request.sampler_options = sampler;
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
        config.infer_filter_temperature = true;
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
        if (device_.backend->supports_final_logits())
            serve::apply_model_sampling_defaults(config, selection.description);
        config.default_thinking = false;
        config.default_max_tokens = 256;
        config.stop_tokens = {kMiniEosToken};
        config.responses = false;
        config.ollama_api = false;
        config.prepare_chat = [tokenizer = tokenizer_, render = std::move(chat)](const serve::Json& body) {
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
                const auto* role = message.find("role");
                const auto* calls = message.find("tool_calls");
                if ((role && role->is_string() && role->as_string() == "tool") || (calls && calls->size()))
                    throw serve::ChatTemplateError("Inkling serving supports text messages");
            }
            // The command line's resolver (request field, else the model's chat default); served: "none" only.
            const auto effort = serve::inkling2_reasoning_effort(body.find("reasoning_effort"));
            if (!effort.is_string() || effort.as_string() != "none")
                throw serve::ChatTemplateError("Inkling serving supports reasoning_effort none");
            serve::ApiChatPrompt prompt;
            prompt.tokens = tokenizer->encode(render(*messages, {}, effort), true);
            return prompt;
        };
        config.output_parser = [](const std::string& text, bool, const serve::Json&) {
            serve::AssistantOutput out;
            out.content = text;
            return out;
        };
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
        return serve::render_inkling2_chat(messages, tools, reasoning_effort);  // HTTP: text only, image parts refused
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
            out << opt.kv.receipt() << '\n';
            out << "kv_layout=" << serve::resident_kv_layout(serve::resident_page_rows(opt.kv_paged, mini_kv_form(opt.kv), true)) << '\n';
            if (opt.kv_host_tail_rows != 0U)
                out << "kv_placement=device+mapped-host host_tail_rows=" << opt.kv_host_tail_rows << '\n';
            out << "backend " << resolved.backend << " context " << opt.context << " prefill_rows " << opt.prefill_rows
                << " served_route " << mini_served_route_startup_field(opt)
                << " slot_cap " << mini_serve_lane_rows(opt) << " slot_target " << opt.lane_target
                << " chunk_slot_floor " << mini_serve_geometry(opt).chunk_slot_floor
                << " queue_depth " << opt.queue_depth << " kv_budget_bytes " << opt.kv_bytes
                << " profile " << mini_profile_name(opt.tier) << " speculation " << mini_served_speculation_name(opt);
            if (opt.conversation_cache_bytes != 0U)
                out << " conversation_cache_bytes " << opt.conversation_cache_bytes;
            const auto backend = resolved.backend == "hip" ? weight::Backend::hip : weight::Backend::cuda;
            // Without a device the plan is exact unless a full row (gate + gain) of this backend could select for this
            // instance's extent there (the same extent make_mini_device_cohort resolves with).
            const auto of_backend = [backend](const weight::WeightLoadDecision& row) { return row.scope.backend == backend; };
            const auto capacity = backend == weight::Backend::cuda
                ? mini_cuda_cohort_capacity(opt, mini_served_packed_decode(
                    false, opt.served_cli_route, opt.packed_decode_flag, opt.grouped_decode_flag))
                : mini_hip_cohort_capacity(opt);
            if (backend == weight::Backend::cuda)
                out << " physical_rows_offer " << capacity.rows << " cuda_slot_cap " << capacity.slots
                    << " wide_moe_requested " << (opt.wide_grouped_moe ? "on" : "off");
            if (opt.hip_register_moe)
                out << " wide_moe_requested " << lowprec::kHipRegisterDecodeIdentity;
            const auto extent = mini_serve_weight_extent(opt, capacity.slots);
            const bool sp4_pending = backend == weight::Backend::hip && std::ranges::any_of(kMiniLadder, [&](const auto& row) {
                if (row.lever != kMiniLowBitHead) return false;
                const auto sp4_extent = mini_serve_weight_extent(opt, mini_serve_lane_rows(opt));
                // A hypothetical listed device can make inspection pending. The native load checks the actual product
                // and pack before it reports an applied image.
                return mini_serve_decode_weights(opt, row.device, sp4_extent,
                           {row.device, opt.context, opt.prefill_rows, "hip"}, true,
                           serve::request_weight_routing_enabled()).options.governed_sp4;
            });
            const bool device_dependent = opt.tier != profile::Name::standard && !opt.weight_options.disable_q8 &&
                (sp4_pending || (opt.weight_options.qualify != nullptr && !opt.weight_options.qualify_q8) ||
                 mini_may_load_lowbit_row(opt.tier, opt.weight_options, backend, extent) ||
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
            if (resolved.options.kv_capacity)
                session::kv_precision::emit_receipt(device.kv.value_or(resolved.options.kv));
            return serve::measure_startup("session_setup", [&] {
                return std::make_unique<MiniService>(selection, resolved.options, std::move(device), std::move(tokens), chat);
            });
        }
    };
    factory.serves_cuda = serves_cuda;  // the CUDA backend runs in process, not through the shell launcher
    factories.install("inkling2", std::move(factory));
}

} // namespace strix::inkling2
