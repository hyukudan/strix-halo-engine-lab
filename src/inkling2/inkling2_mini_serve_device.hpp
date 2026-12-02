#pragma once

#include "inkling2_mini_drafters.hpp"
#include "inkling2_mini_resident_cohort.hpp"
#include "inkling2_mini_serve_lanes.hpp"
#include "inkling2_mini_serve_options.hpp"
#include "inkling2_mini_weight_device.hpp"
#if defined(__HIPCC__)
#include "moe_core/hip_grouped_round_receipt.hpp"
#endif
#include "strix/device/gate.hpp"
#include "strix/profile/admission.hpp"
#include "strix/serve/prefill_chunk_fallback.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/serve/paged_prefix.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/drafter_source.hpp"

#include <functional>
#include <stdexcept>
#include <string>
#include <iostream>

namespace strix::inkling2 {

inline device::Request mini_serve_device_request(const MiniServeOptions& opt) {
    device::Request request;
    request.select = opt.device_id;
    request.profile = opt.device_profile;
    return request;
}

#if defined(__HIPCC__)
inline constexpr bool kServeHip = true;
#else
inline constexpr bool kServeHip = false;
#endif

inline MiniServeCohort make_mini_device_cohort(
    const MiniServeOptions& opt, const device::MemoryBudget& budget, std::string_view backend,
    unsigned cold_layers = 0U,
    lowprec::GroupedDecodeCapability wide_grouped_moe = {}) {
    // Packed rows preserve the same arithmetic when a logical round is divided into different passes.
    const bool packed_decode =
        mini_served_packed_decode(kServeHip, opt.served_cli_route, opt.packed_decode_flag, opt.grouped_decode_flag);
    if (opt.block_scaled_moe_decode && cold_layers != 0U)
        throw std::invalid_argument("block-scaled decode requires resident expert banks");
    const auto geometry = mini_serve_geometry(opt);
    const auto requested = geometry.slot_cap;
    const auto capacity = kServeHip ? mini_hip_cohort_capacity(opt)
        : mini_cuda_cohort_capacity(opt, packed_decode);
    const auto [rows, slot_cap] = capacity;
    // The physical row cap of a CUDA pass: the explicit STRIX_CUDA_COHORT_ROWS override, else the cohort table cap.
    const auto cohort_override = exec::cuda_cohort_row_override();
    const auto row_limit = cohort_override != 0U ? cohort_override : exec::kCohortTableMaxRows;
    const bool wide_rows = packed_decode && serve::wide_cohort_rows_enabled(wide_grouped_moe.register_wmma);
    // Bind the same resolved sidecars as the CLI before sizing the verify rows.
    const auto block_arm = mini_block_arm(opt.tier);
    MiniDrafters drafters;
    if (opt.speculation) {
        drafters = mini_resolve_drafters(
            {.dflash = opt.dflash, .dspark_off = !opt.dflash.empty(), .speculating = true,
             .block_by_default = mini_block_by_default(opt.tier, kServeHip)}, opt.checkpoint, mini_dflash_asset_problem,
            [](const std::filesystem::path& file) { return MiniDSparkDeviceWeights::sidecar_problem(file.string()); });
    }
    const auto lane_policy = serve::resolve_served_lane_policy(kServeHip, drafters.block, slot_cap,
                                                              serve::wide_cohort_enabled(),
                                                              opt.tier == profile::Name::standard);
    const bool wide_dflash = lane_policy.wide_named_block;
    const auto spec_limit = lane_policy.limit(packed_decode, slot_cap);
    const bool mixed_requested = spec_limit > 1U;
    const auto step_limits = serve::resolve_cohort_step_limits(serve::unified_token_budget_enabled());
    const auto row_plan = serve::plan_cohort_rows({
        .decode_rows = rows,
        .short_verify_rows = MiniResidentDecoder::kMixedVerifyPassLimit,
        .native_verify_rows = std::min(row_limit, MiniResidentDecoder::kMixedVerifyWidePassLimit),
        .split_decode_rows = kServeHip ? MiniResidentDecoder::kMixedVerifyPassLimit : 0U,
        .slots = slot_cap,
        .packed = packed_decode,
        .wide_rows = wide_rows,
        .wide_cohort_enabled = serve::wide_cohort_enabled(),
    }, step_limits, opt.speculation && mixed_requested, "STRIX_INKLING_MIXED_VERIFY_ROWS");
    const bool wide = row_plan.wide_cohort;
    const serve::ResidentKvBudget slot_budget{budget.device_bytes, opt.kv_bytes, slot_cap};
    // A split round can stage packed windows across physical passes.
    const bool split_spec_default = (packed_decode && mixed_requested) ||
                                    (!kServeHip && opt.tier != profile::Name::standard);
    const bool spec_blocked = !serve::windows_in_split_round(row_plan.verify_pass, slot_cap, split_spec_default);
    if (!spec_blocked && drafters.block.source == spec::DrafterSource::explicit_file) {
        if (auto problem = mini_dflash_asset_problem(drafters.block.path); !problem.empty())
            throw std::invalid_argument("--dflash " + drafters.block.path + ": " + problem);
    }
    const auto extent = mini_serve_weight_extent(opt, slot_cap);
    const auto probe = mini_weight_scope(opt.checkpoint, opt.tier, opt.weight_options, extent);
    const auto promotion = profile::promotion_scope(mini_tensor_promotion_key_wanted() ||
        (!kServeHip && !kMiniCudaSp4Bands.empty()), probe.cost_device, opt.checkpoint, "serve", 1U);
    const MiniPromptExecution decode_run{probe.cost_device, opt.context, opt.prefill_rows, kMiniBuildBackend, &promotion};
    auto weight_selection = mini_serve_decode_weights(opt, probe.device_class, extent, decode_run, kServeHip,
                                                     serve::request_weight_routing_enabled());
    auto& weight_options = weight_selection.options;
    const auto& lowbit_head = weight_selection.instance;
    if constexpr (kServeHip)
        weight_options.require_decode_pack |= weight_options.qualify_decode_only && mini_lowbit_head_explicit(lowbit_head);
    const auto integer = opt.integer_projection;
    const bool live_experts = opt.expert_width_trial;
    if (live_experts && (!kServeHip || probe.device_class != kMiniCodaWidthBand.device || integer.active()))
        throw std::invalid_argument("NVFP4 decode width trial requires gfx1151 without integer projection overrides");
    if (weight_selection.per_request && weight_selection.residency.resident) {
        std::cerr << weight_selection.residency.reason << '\n';
    } else {
        if (!lowbit_head.ladder.empty()) std::cerr << lowbit_head.ladder << '\n';
        if constexpr (kServeHip) {
            if (auto decline = mini_lowbit_head_decline(opt.weight_options, lowbit_head, probe.device_class, extent, decode_run))
                profile::record_decline(std::move(*decline), std::cerr);
        }
    }
    // Any served route admits the calibrated row: its decoder serves prompts emits-first (mini_served_prompt_emits_first),
    // so the final prompt token stays a BF16 prefill row. Outside the row's measured regime the incumbent loads.
    if (const auto decline = mini_lowbit_row_decline(opt.tier, weight_options, kMiniWeightBackend, extent);
        !decline.empty()) {
        const auto requested_tier = profile::resolve(kMiniProfile, opt.weight_options.tier);
        profile::decline_admission(
            profile::Decline{std::string(kMiniLowBitTurbo), "1", "0", profile::DeclineOrigin::load,
                             profile::decline_regime("decode", extent.context, extent.lanes), decline},
            requested_tier.find(kMiniLowBitTurbo), std::cerr);
        std::cerr << "strix-lowbit-pack/v2 declined (" << decline << "); using incumbent weights\n";
    }
    const auto scope = mini_weight_scope(opt.checkpoint, opt.tier, weight_options, extent);
    auto weights = resolve_mini_resident_weight_load(opt.tier, weight_options, scope.view(), extent);
    if (!(scope.checkpoint == weight::Digest256{})) std::cerr << weight::weight_load_scope_receipt(scope.view()) << '\n';
    std::uint64_t slot_host_kv_bytes = 0;
    unsigned lanes = 0;
    MiniDecoderLevers levers;
    bool windows = false;
    std::string_view windows_declined = "decoder declined verify windows";
    std::function<std::uint64_t()> projected_bias_dispatches;
#if !defined(__HIPCC__)
    exec::CohortProgramPolicy programs;
#endif
    auto& drafter = drafters.dspark;
    const bool draft_taps = opt.speculation && !spec_blocked && envcfg::flag("STRIX_INKLING_SERVE_DRAFT_TAPS", true) &&
                            (drafter.enabled() || drafters.block.enabled());
    unsigned round_tap_rows = 0U;
    bool lanes_bound = false, resident_block = false;
    std::string lanes_name = "lookup";  // the bound drafters (MiniServeLaneBinding::drafters_name)
    const bool wants_programs = mini_window_programs_requested();
    // The admitted prompt chunk (serve::load_with_chunk_ladder) and the free device bytes the slot plan read.
    unsigned chunk_rows = opt.prefill_rows;
    unsigned chunk_slot_floor = 0;
    std::uint64_t admission_free = 0;
    serve::ResidentSlotFootprint admitted_footprint{};
    serve::ResidentDensePolicy dense_policy;
    serve::ResidentKvMode selected_kv{opt.kv, opt.kv_paged};
    auto cohort = load_mini_weights(opt.checkpoint, weights, opt.tier, weight_options, scope.view(), extent, "serve", [&](MiniLowBitRows lowbit) {
        selected_kv = {opt.kv, opt.kv_paged};
        const bool calibrated = lowbit.admitted != nullptr;
        const bool automatic_weights = weight_selection.per_request && geometry.chunk_slot_floor != 0U;
        const bool decode_only_pack = lowbit.decode_only;
        using Cohort = serve::FixedKvCohort<MiniResidentDecoder>;
        using Admission = serve::ChunkAdmission<std::unique_ptr<Cohort>>;
        // The served route is admitted before constructing the decoder. ONE load transaction per candidate chunk builds
        // the decoder, checks capacity and allocates the slots before publishing the cohort. The automatic target lets
        // more memory go to the CLI chunk once useful concurrency fits. Explicit slots keep the incumbent-capacity rule.
        // A smaller candidate uses held-back prefill while keeping the requested decode form.
        std::uint64_t incumbent_free = 0, incumbent_resident = 0, incumbent_plane = 0;
        const auto ladder = mini_served_chunk_ladder(opt.prefill_rows, opt.prefill_fallback_rows,
                                                      mini_prefill_chunk_intermediate(kServeHip, opt.tier));
        const auto load = [&](const serve::ResidentKvMode& mode, bool capacity_probe, std::uint32_t chunk, bool last) {
            const auto kv_form = mini_kv_form(mode.precision);
            const bool route = opt.served_cli_route && chunk == ladder.rows[0];
            if (calibrated && weight_selection.per_request && !route)
                throw std::runtime_error("request weight residency requires the admitted CLI prefill route");
            const bool wants_windows = opt.speculation && !spec_blocked;
            const bool kv_windows = serve::resident_draft_graph_kv_supported(kv_form, mode.paged,
                                                                            opt.kv_host_tail_rows != 0U, !kServeHip);
            const bool served_block = lane_policy.served_block;
            const bool resident_draft = wants_windows && draft_taps && cold_layers == 0U && kv_windows &&
                exec::resident_draft_verify_requested(served_block || mini_resident_sampling_tier(opt.tier));
            const bool step_graphs = MiniForwardBackend::resolve_step_graphs(
                resident_draft && exec::resident_draft_verify_requested(), kv_form, mode.paged && kv_windows);

            // CUDA: slot 0 binds the command line's verify window tape (the constructor's verify rows, as the command
            // line's load.verify_rows) when windows may be served: a staged window is then taped, so it replays its
            // window program and a partial commit rebuilds by copies. Without it (q63) every served window ran eagerly
            // and every partial commit replayed its kept rows: served code 100.9 tok/s vs 180.6 on the command line.
#if defined(__HIPCC__)
            const unsigned tape_rows = resident_draft ? mini_verify_limit(packed_decode) : 0U;
#else
            const unsigned tape_rows = wants_windows && envcfg::flag("STRIX_INKLING_SERVE_TAPES", true)
                ? mini_verify_limit(packed_decode) : 0U;
#endif
            const auto mixed_verify_rows = wants_windows
                ? row_plan.mixed_rows(chunk, spec_limit, kMiniMaxVerifyRows) : 0U;
            const MiniPromptExecution tensor_run{scope.cost_device, opt.context, chunk, kMiniBuildBackend, &promotion};
            const auto tensor_formats = mini_tensor_weights(opt.weight_options, kServeHip, scope.device_class,
                                                            extent, tensor_run);
            if (tensor_formats.attention() && (integer.active() || opt.dense_a4w4 != 0U))
                throw std::invalid_argument("choose one attention projection format");
            auto decoder = std::make_unique<MiniResidentDecoder>(opt.checkpoint, opt.context, chunk,
                packed_decode, step_graphs,
                weights.roles(), tape_rows, draft_taps, rows, route ? opt.prefill_tail : 0U,
                opt.experts_nvfp4, opt.controller_one_plane, route, lowbit, slot_cap,
                wants_windows && mini_verify_limit(packed_decode) == kMiniWideVerifyRows,
                kServeHip && packed_decode, kv_form, opt.kv_host_tail_rows, opt.experts_sp3,
                cold_layers, mixed_verify_rows, mode.paged, tensor_formats, opt.expert_nvfp4_policy,
                opt.expert_affine4_dir, resident_draft, wide, live_experts);
            decoder->set_sampling_profile(opt.tier);
            decoder->bind_mixed_verify_profile(opt.tier);
            decoder->set_integer_projection(integer, opt.tier);
            dense_policy = decoder->bind_dense_profile(opt.tier, kMiniCudaDenseBands, scope.cost_device);
#if defined(__HIPCC__)
            decoder->step_program_backend().bind_hip_attention_profile(opt.tier);
#endif
            decoder->set_wide_served_rows(wide_rows);
            decoder->set_wide_grouped_decode(wide_grouped_moe);
            if (!mini_decode_only_pack_route_ok(calibrated, decode_only_pack, decoder->prefill_emits_first())) {
                if (weight_selection.per_request)
                    throw std::runtime_error("request weight residency requires the admitted emits-first route");
                throw std::logic_error("calibrated decode image on the held-back served prompt route");
            }
            // Held-back route: every prompt row on the prefill form whatever chunk or piece cuts it (CUDA; HIP no-op).
            if (!route) decoder->keep_prefill_grouped();
#if defined(__HIPCC__)
            // A TURBO load whose prompts may select the rotated integer class builds its images now, not in the first
            // prompt.
            if (mini_prompt_moe_may_select(weight_options, scope.device_class,
                                           moe_core::grouped_w4a4::Activations::iu4_rot,
                                           MiniPromptExecution{scope.cost_device, opt.context, chunk}))
                decoder->set_moe_w4a4(moe_core::grouped_w4a4::Activations::iu4_rot);
#endif
            const auto draft_verify_rows = spec::served_block_verify_rows(opt.verify_rows, kServeHip && resident_draft,
                served_block, opt.tier != profile::Name::standard);
            levers = configure_mini_decoder(*decoder, opt.moe_w4a4, opt.combine_image, opt.prepared_round_fold,
                                            opt.attn_projected_bias, opt.screened_head, draft_verify_rows,
                                            opt.route_prune, opt.dense_a4w4, opt.fp8_attention,
                                            opt.block_scaled_moe_decode);
            // Admitted speculation: one-lane verify windows on any slot (per-slot tapes count in the slot's bytes). The
            // decoder declines windows on a calibrated low-bit target (mini_speculation_policy never requests both).
            windows = decoder->set_slot_windows(wants_windows);
            if (windows) decoder->reserve_mixed_window_scores();
            windows_declined = "decoder declined verify windows";

            const bool model_round = !integer.active() && windows && spec_limit > 1U && draft_taps &&
                                     decoder->max_mixed_round_rows() > spec_limit;
            const bool mixed_dspark = model_round && drafter.enabled() &&
                                     envcfg::flag("STRIX_INKLING_MIXED_DSPARK", true);
            const bool mixed_dflash = model_round && drafters.block.enabled();
            round_tap_rows = mixed_dflash || mixed_dspark ? opt.context : 0U;
            decoder->set_window_programs(windows && wants_programs);
            // The drafter's device weights and context exist before the slots read the free memory.
            std::unique_ptr<MiniServeLaneBinding> binding;
            if (windows && draft_taps)
                binding = serve::measure_startup("drafter_load", [&] {
                    return std::make_unique<MiniServeLaneBinding>(*decoder, opt.context, drafter.path, drafters.block.path,
                        block_arm.wins_ties, opt.tier, slot_cap, mixed_dspark, mixed_dflash, served_block);
                });
            if (spec_blocked && opt.speculation) windows_declined = "split round uses one row per lane";
            auto memory = mini_gpu::memory_info();
            const auto footprint = [&] {
                if (wide) return decoder->slot_footprint(windows && packed_decode);
                const auto bytes = decoder->slot_bytes();
                return serve::ResidentSlotFootprint{bytes, mode.paged ? 0U : bytes};
            };
            round_tap_rows = serve::admit_resident_tap_rows(round_tap_rows, MiniDSparkCheckpoint::context_window,
                !(wide_dflash && mixed_dflash), [&] {
                    return slot_budget.plan(memory.free, memory.total, footprint(), decoder->screen_device_bytes());
                }, [&](unsigned tap_rows) {
                    decoder->set_cohort_draft_taps(tap_rows, tap_rows == 0U ? 0U : binding->round_bytes_per_slot(tap_rows));
                });
            const auto admit_slots = [&] {
                admitted_footprint = footprint();
                return serve::admit_resident_kv_slots(*decoder, memory, mini_gpu::memory_info, slot_budget,
                                                     admitted_footprint);
            };
            slot_host_kv_bytes = decoder->slot_host_kv_bytes();
            lanes = admit_slots();
            if (!capacity_probe && calibrated && weight_selection.per_request && opt.speculation &&
                (!windows || (!automatic_weights && lanes < slot_cap)))
                throw std::runtime_error("request weight residency cannot retain the speculative slot");
            const bool keep_wide_dflash = wide_dflash && mixed_dflash && round_tap_rows != 0U;
            if (windows && slot_budget.retry_without_windows(lanes, opt.slots != 0U, keep_wide_dflash)) {
                // The windows' tapes and scratch would cost a configured slot: the slots win, the lanes decode one row.
                binding.reset();
                round_tap_rows = 0U;
                decoder->set_cohort_draft_taps(0U);
                windows = decoder->set_slot_windows(false);
                windows_declined = "slot capacity";
                decoder->set_window_programs(false);
                memory = mini_gpu::memory_info();
                lanes = admit_slots();
            }
            admission_free = memory.free;
            if (last) {
                incumbent_free = memory.free;
                incumbent_resident = admitted_footprint.first_resident;
                incumbent_plane = decoder->screen_device_bytes();
            } else if (lanes == 0U) {
                return Admission{};  // a larger candidate holds no slot: the ladder declines it
            }
            if (lanes == 0U && capacity_probe)
                return Admission{};
            if (lanes == 0U)
                throw std::runtime_error("Inkling KV budget holds no session slots (prefill chunk " +
                                         std::to_string(chunk) + " rows, KV and history bytes per slot " +
                                         std::to_string(admitted_footprint.bytes) + ", free device bytes " +
                                         std::to_string(memory.free) + ")");
            if (!capacity_probe && (last || lanes >= slot_cap))
                require_mini_weight_slot_capacity(lanes, slot_cap, calibrated && !automatic_weights);
            if constexpr (kServeHip) {
                const auto group_spec_limit = round_tap_rows == 0U
                    ? lane_policy.limit(packed_decode, lanes) : 1U;
                decoder->set_group_refuse_draft_taps(mini_serve_group_refuses_draft_taps(group_spec_limit));
            }
            levers.head = decoder->head();
#if !defined(__HIPCC__)
            programs = decoder->cohort_programs();
#endif
            // The cohort owns the decoder while the server observes its projected-bias dispatches.
            auto* observed = decoder.get();
            Cohort::PrefillPolicy policy;
            if (!kMiniProfile.ladder.empty()) {
                const auto select_prompt = [options = weight_options, device = scope.device_class,
                                            product = scope.cost_device, context = opt.context, chunk, route](
                                               std::uint64_t tokens, std::uint64_t positions, bool receipt,
                                               profile::Resolution* selected) {
                    const auto run = mini_served_prompt_execution({product, context, chunk}, kServeHip && route,
                                                                  tokens, positions);
                    return mini_prompt_moe(options, device, tokens, receipt, selected, run);
                };
                // Resolve the request's MoE arithmetic class and explicit A4W4 projection selection together.
                policy = [select_prompt](MiniResidentDecoder& resident, const serve::CohortPrefillScope& request,
                                         bool first) {
                    profile::Resolution selected;
                    resident.set_moe_w4a4(select_prompt(request.prompt_rows, request.positions, first, &selected));
                    resident.set_prompt_fp8_attention(mini_prompt_fp8_attention(selected));
                    static_cast<void>(resident.set_dense_a4w4(mini_dense_a4w4(selected)));
                };
                // Route classification and execution resolve the same request. Integer prompts keep their solo pass.
                decoder->set_prompt_integer_rows([select_prompt](std::uint64_t tokens, std::uint64_t positions) {
                    profile::Resolution selected;
                    const auto activations = select_prompt(tokens, positions, false, &selected);
                    return activations != moe_core::grouped_w4a4::Activations::bf16 ||
                           mini_prompt_fp8_attention(selected) || (kServeHip && mini_dense_a4w4(selected) != 0U);
                });
                if (opt.sliced_prefill && route) {
                    decoder->set_sliced_prefill_group(true, [select_prompt](std::uint64_t tokens, std::uint64_t positions) {
                        profile::Resolution selected;
                        const auto experts = select_prompt(tokens, positions, false, &selected);
                        return static_cast<std::uint32_t>(experts) | (mini_dense_a4w4(selected) << 8U) |
                               (static_cast<std::uint32_t>(mini_prompt_fp8_attention(selected)) << 16U);
                    });
                }
            }
#if !defined(__HIPCC__)
            decoder->set_packed_paged_attention_split(mode.paged &&
                serve::packed_paged_attention_split_candidate(opt.tier, opt.weight_options.tier.env));
            decoder->step_program_backend().set_step_attention_split(!mode.paged && kv_form == kv::Form::bf16 &&
                serve::step_attention_split_candidate(opt.tier, opt.weight_options.tier.env));
#endif
            const bool co_forward = mini_co_forward_requested(opt.tier, opt.weight_options.tier.env,
                {profile::Phase::prefill, opt.context, lanes, scope.device_class});
            decoder->set_co_forward(co_forward && route && !calibrated && cold_layers == 0U &&
                                    opt.prefill_rows_decoding == 0U && opt.prefill_gap_ms.value_or(0.0) == 0.0 &&
                                    wide_grouped_moe.shares_prefill_program());
            // HIP packed decode splits a wide round over the resident pass limit. The slot count still
            // sizes the decoder's logical row images. A lone verify window has its own forward budget.
            const auto forward_rows = std::max({row_plan.decode_pass, windows ? decoder->max_slot_window() : 1U,
                                                decoder->max_mixed_rows()});
            const auto offered_round = std::max({forward_rows, lanes, decoder->max_mixed_round_rows()});
            const auto round_rows = row_plan.round_rows(offered_round);
            const bool request_weights = weight_selection.per_request && calibrated;
            const auto sp4_cohort = serve::bind_sp4_batch_dense_policy(opt.sp4_cohort, request_weights,
                decode_only_pack, packed_decode, tensor_formats.attention(),
                integer.dense(MiniAppendKind::decode) != MiniIntegerMode::off, lanes);
            // The governed HIP pack changes only decode. Bind its ordinary
            // BF16 prompt identity when no alternate prompt arithmetic is selected.
            if (kServeHip && (live_experts || (request_weights && decode_only_pack)) &&
                opt.moe_w4a4 == moe_core::grouped_w4a4::Activations::bf16 && !integer.active() &&
                !opt.fp8_attention && opt.dense_a4w4 == 0U && !opt.sliced_prefill && !tensor_formats.attention())
                decoder->bind_decode_only_weight_routes();
            auto candidate =
                std::make_unique<Cohort>(std::move(decoder), opt.context, forward_rows, lanes, std::move(policy),
                                         round_rows);
#if defined(__HIPCC__)
            if (moe_core::hip_moe_round_trace_enabled()) {
                moe_core::HipGroupedRoundReceipt trace(wide_grouped_moe, packed_decode);
                const auto& resident_weights = observed->step_program_weights();
                for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer) {
                    trace.bind_format(resident_weights.expert_format(layer));
                    if (resident_weights.has_alternate_experts())
                        trace.bind_format(resident_weights.expert_format(layer, true));
                }
                candidate->bind_decode_round_trace(trace);
            }
#endif
            candidate->bind_request_weights(
                [request_weights, live_experts, tier = opt.tier, governed_sp4 = weight_options.governed_sp4, calibrated, lanes,
                 cuda_sp4 = !kServeHip && mini_cuda_sp4_qualification(weight_options), options = opt.weight_options,
                 device = scope.device_class, sp4_cohort,
                 product = scope.cost_device, chunk](MiniResidentDecoder& resident,
                                                      const serve::CohortPrefillScope& request) {
                    const bool coda = live_experts && kMiniCodaWidthBand.admits(tier, device, request.live_lanes, true);
                    if (live_experts) resident.set_request_expert_weights(coda);
                    if (!request_weights) {
                        if (live_experts) return coda ? "nvfp4-coda" : "incumbent";
                        if (!calibrated) return "incumbent";
                        if (cuda_sp4) return kMiniCudaSp4Identity.data();
                        if (governed_sp4) return "sp4t-attn";
                        return lanes == 1U ? "resident-pack" : "resident-pack-by-width";
                    }
                    const auto compact = mini_serve_request_compact(options, device, {product, 0U, chunk},
                                                                    request, kServeHip, sp4_cohort);
                    resident.set_request_compact_weights(compact);
                    if (coda) return compact == serve::ResidentCompactWeights::all ? "nvfp4-coda+sp4t-attn" : "nvfp4-coda";
                    return serve::sp4_request_weight_name(compact);
                }, live_experts || (request_weights && (automatic_weights || lanes > 1U)), sp4_cohort.batched);
            lanes_bound = binding != nullptr;
            resident_block = lanes_bound && resident_draft;
            if (binding) lanes_name = binding->drafters_name();
            if (binding) candidate->bind_lanes(std::move(binding));
            projected_bias_dispatches = nullptr;
            if (opt.attn_projected_bias)
                projected_bias_dispatches = [observed] { return observed->projected_attention_dispatches(); };
            return Admission{std::move(candidate), lanes};
        };
        // A candidate's slots cannot exceed the incumbent's budget with its slot 0 returned and the candidate's own
        // slot 0 taken (its row-scaled workspaces are never smaller than the incumbent's): host arithmetic only. An
        // implicit CUDA chunk (and the explicit HIP tall-chunk option) has more than one candidate; the bound leaves
        // verify tapes out, so it can only over-estimate and the candidate's own load decides.
        const auto bound = [&](const serve::ResidentKvMode& mode, std::uint32_t chunk) -> std::uint32_t {
            const auto memory = mini_gpu::memory_info();
            auto slot = MiniResidentDecoder::held_back_slot_footprint(opt.context, chunk, wide ? 1U : rows,
                mini_kv_form(mode.precision), opt.kv_host_tail_rows, mode.paged, wide);
            if (!wide) slot.first_resident = mode.paged ? 0U : slot.bytes;
            return slot_budget.replacement_slots(incumbent_free, memory.total, incumbent_resident, slot, incumbent_plane);
        };
        chunk_slot_floor = calibrated && !automatic_weights ? 0U : geometry.chunk_slot_floor;
        auto admitted = serve::load_resident_kv_regime(selected_kv, opt.kv_capacity, slot_cap, opt.context,
            [&](const serve::ResidentKvMode& mode, bool capacity_probe) {
                return serve::load_with_chunk_ladder(ladder.view(), slot_cap, std::cerr,
                    [&](std::uint32_t chunk, bool last) { return load(mode, capacity_probe, chunk, last); },
                    [&](std::uint32_t chunk) { return bound(mode, chunk); }, chunk_slot_floor);
            });
        if (opt.kv_capacity) {
            if (calibrated && weight_selection.per_request && opt.speculation && !windows)
                throw std::runtime_error("request weight residency cannot retain the speculative slot");
            require_mini_weight_slot_capacity(lanes, slot_cap, calibrated && !automatic_weights);
        }
        chunk_rows = admitted.chunk;
        return std::move(admitted.service);
    });
    // The served route lever as admitted: at the command line's chunk only (a smaller candidate runs held-back).
    const bool served_route = opt.served_cli_route && chunk_rows == opt.prefill_rows;
    const auto admitted_lane_policy = serve::admit_served_lane_policy(lane_policy, *cohort, packed_decode, resident_block);
    auto shown = opt;
    shown.served_cli_route = served_route;
    if (opt.served_cli_route && !served_route)
        std::cerr << "Inkling served_route declined: the command line's chunk " << opt.prefill_rows
                  << " rows could not keep the slot target; held-back route at chunk " << chunk_rows << " rows\n";
    std::cerr << "kv_layout=" << serve::resident_kv_layout(cohort->paged_kv_block_rows()) << '\n';
    if (selected_kv.paged || selected_kv.precision.changes_output() || opt.kv_host_tail_rows != 0U)
        std::cerr << "Inkling KV schedule=eager-resident\n";
    if (opt.kv_host_tail_rows != 0U)
        std::cerr << "kv_placement=device+mapped-host host_tail_rows=" << opt.kv_host_tail_rows
                  << " host_kv_bytes_per_slot=" << slot_host_kv_bytes
                  << " total_host_kv_bytes=" << slot_host_kv_bytes * lanes << '\n';
    auto ready_memory = mini_gpu::memory_info();
    const auto slot_bytes = admitted_footprint.bytes;
    serve::measure_startup("prefix_cache_budget", [&] {
        cohort->set_paged_prefix_budget(serve::resident_prefix_budget(
            opt.tier == profile::Name::standard || cohort->supports_decode_independent_prompt_kv(),
            cohort->paged_kv_block_rows(), ready_memory.free, ready_memory.total,
            slot_budget.device_limit, slot_budget.kv_limit, slot_bytes, lanes, opt.conversation_cache_bytes));
    });
    const auto window_programs = windows && wants_programs
        ? cohort->prepare_window_programs(slot_budget, admission_free, admitted_footprint, ready_memory,
                                          mini_gpu::memory_info)
        : serve::ResidentWindowPreparation{};
    std::cerr << "Inkling " << backend << " slots " << lanes << " context " << opt.context
              << " slots_requested " << requested << " slot_cap " << slot_cap << " slot_target " << opt.lane_target
              << " chunk_slot_floor " << chunk_slot_floor
              << " weight_routing " << (cohort->live_decode_weight_routes() ? "live-width" : "instance")
              << " physical_rows " << cohort->rows_per_forward() << " round_rows " << cohort->rows_per_round()
              << " wide_reservation " << (wide ? "on" : "off")
              << " verify_rows " << cohort->max_batch_verify_rows()
              << " wide_cohort " << ((wide_rows || !kServeHip) && cohort->rows_per_forward() > exec::kStepMaskRows ? "on" : "off")
              << " slot_limit " << (lanes < slot_cap ? "resident-memory" : slot_cap < requested ? "geometry" : "requested")
              << " prefill_chunk " << chunk_rows
              << " co_forward_requested " << ((opt.co_forward_requested || cohort->forward_prompt_rows().enabled()) ? "on" : "off")
              << " co_forward_tokens " << cohort->forward_prompt_rows().co_forward_rows
              << " moe_decode " << mini_decode_form_name(packed_decode)
              << " wide_dense_gemm " << (dense_policy.cuda_candidate()
                    ? serve::ResidentDensePolicy::cuda_candidate_identity : "off")
              << " wide_dense_candidate " << (dense_policy.candidate ? serve::ResidentDensePolicy::candidate_identity : "off")
              << " cuda_router_mma " << (dense_policy.cuda_router != serve::ResidentCudaRouterBand::off
                    ? serve::ResidentDensePolicy::cuda_router_identity : "off")
              << " cuda_controller_split_k " << (serve::controller_fusion_enabled() &&
                    dense_policy.cuda_controller != serve::ResidentCudaControllerBand::off
                    ? serve::kCudaControllerIdentity : "off")
              << " wide_moe " << (wide_grouped_moe.register_wmma ? lowprec::kHipRegisterDecodeIdentity :
                  wide_grouped_moe.min_rows != 0U && std::min(rows, lanes) >= wide_grouped_moe.min_rows
                  ? lowprec::kGroupedBf16DecodeIdentity : std::string_view("off"))
              << " " << selected_kv.precision.identity()
              << " KV and history bytes per slot " << slot_bytes
              << " slot budget free bytes " << admission_free
              << " resident_ready_bytes " << ready_memory.total - ready_memory.free
              << " resident_slot_bytes " << slot_bytes * lanes
              << " paged_prefix_bytes " << (serve::paged_prefix_enabled() ? cohort->paged_prefix_budget() : 0U)
              << " profile " << mini_profile_name(opt.tier)
              << " moe_prefill " << moe_core::grouped_w4a4::identity(opt.moe_w4a4)
              << (opt.fp8_attention ? " prefill_attention qkvr-wo-row-e4m3@1" : "")
              << (opt.sliced_prefill ? " prefill_batch " : "")
              << (opt.sliced_prefill ? cohort->prompt_group_capacity().reason : "")
              << (opt.route_prune ? " route_prune " : "") << (opt.route_prune ? kMiniRoutePrune : std::string_view{})
              << " served_route " << mini_served_route_startup_field(shown, cohort->prompt_tail_rows())
              << " prepared_round_fold " << mini_round_fold_startup_field(opt, levers)
              << " verify_rows "
              << mini_verify_rows_name(mini_served_verify_rows(levers.verify_rows, lanes), opt.verify_rows)
              << " down_image " << mini_down_image_name(levers.down_image, opt.combine_image)
              << " dense_a4w4 " << (levers.dense_a4w4 ? opt.dense_a4w4 : 0U)
              << " head " << mini_head_field(levers.head)
              << " experts " << (!opt.expert_affine4_dir.empty() ? "affine4" : opt.experts_sp3 ? "sp3" : live_experts ? "nvfp4-coda+checkpoint" : opt.experts_nvfp4 ? "nvfp4" : "checkpoint")
              << " speculation " << (windows ? "auto" : opt.speculation_requested ? "declined" : "off")
              << " verify_window_rows " << cohort->max_window(0U)
              << " prefill_route " << (cohort->prefill_emits_first() ? "emits-first" : "plain")
              << " weight_storage " << weights.storage.name << '@' << weights.storage.revision
              << (weights.head_storage != weights.storage ? " weight_head_storage " : "")
              << (weights.head_storage != weights.storage ? weights.head_storage.name : "")
#if !defined(__HIPCC__)
              << " cohort_programs " << (programs.enabled ? "on" : "off")
              << " widths " << exec::cohort_widths_name(programs.widths)
              << " graph_output " << (programs.capture_output ? "requested" : "off")
#endif
              << " weight_status " << profile::status_name(weights.status) << " (" << weights.reason << ")"
              << (weights.turbo_quality.empty() ? "" : " turbo_quality ") << weights.turbo_quality << '\n'
              << weight::weight_load_regime_receipt(weights) << '\n';
    // The command line's speculation line (mini_speculation_line), with the decoder's admission.
    auto speculation = opt.speculation_policy;
    if (speculation.admitted && !windows) speculation.reason = windows_declined;
    speculation.admitted = windows;
    std::cerr << mini_speculation_line(speculation, opt.verify_rows) << '\n';
    if (windows) {
        // Learned arms use slot 0's tap plane. Each other lane has its own lookup context.
        for (auto* found : {&drafter, &drafters.block})
            if (!lanes_bound && found->enabled()) *found = spec::decline_drafter(*found, "verify windows declined");
        std::cerr << spec::drafter_receipt("served", drafter) << '\n';
        std::cerr << spec::drafter_receipt("served-block", drafters.block) << '\n';
        if (round_tap_rows != 0U)
            std::cerr << "Inkling " << backend << " mixed drafter tap_rows=" << round_tap_rows << '\n';
        std::cerr << "Inkling lane_speculation on max_live " << admitted_lane_policy.max_live
                  << " drafter " << lanes_name
                  << " served_block " << (admitted_lane_policy.served_block ? "on" : "off") << '\n';
        std::cerr << "Inkling verify window programs "
                  << (window_programs.captures != 0U ? "on prewarmed " + std::to_string(window_programs.captures)
                       : window_programs.decline ? "declined (" + std::string(window_programs.decline) + ")"
                                                 : std::string("off"))
                  << " window_program_bytes " << window_programs.bytes << '\n';
        if (window_programs.decline)
            profile::record_decline({"STRIX_INKLING_WINDOW_PROGRAMS", "1", "0", profile::DeclineOrigin::backend, {},
                                     window_programs.decline},
                                    std::cerr);
    }
    // Prompt pieces beside decoding lanes (mini_serve_pieces): the shared long pieces where the admitted route cuts
    // prompt rows (CUDA either route, HIP the command line's route), the short ones on the HIP held-back route.
    const auto pieces = mini_serve_pieces(kServeHip, served_route);
    return {std::move(cohort), weights, std::move(projected_bias_dispatches), chunk_rows, pieces, served_route,
            admitted_lane_policy, std::move(selected_kv.precision)};
}

} // namespace strix::inkling2
