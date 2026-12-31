#pragma once

#if !defined(__HIPCC__)
#include "strix/serve/mixed_verify.hpp"
#include "serve/resident_attention_layout.hpp"
#endif

#include "inkling2_mini_drafters.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "inkling2_mini_resident_cohort.hpp"
#include "inkling2_mini_multipliers.hpp"
#include "inkling2_mini_serve_lanes.hpp"
#include "inkling2_mini_serve_options.hpp"
#include "inkling2_mini_weight_device.hpp"
#if defined(__HIPCC__)
#include "moe_core/hip_grouped_round_receipt.hpp"
#include "core/bf16_rows_plan.hpp"
#if defined(__HIPCC__)
#include "core/bf16_fixed_trace_hip.hpp"
#endif
#endif
#include "strix/device/gate.hpp"
#include "strix/profile/admission.hpp"
#include "strix/serve/fixed_weight_image.hpp"
#include "strix/serve/prefill_chunk_fallback.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/serve/paged_prefix.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/draft/drafter_source.hpp"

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
    const MiniServeOptions& opt, const device::Bound& device_binding, std::string_view backend,
    unsigned cold_layers = 0U,
    lowprec::ExpertBatchDecodeCapability wide_grouped_moe = {}) {
    // Lazy resident KV: bind the backend fact (HIP gfx1151 integrated -> default ON; CUDA -> eager) before any
    // budget read, one receipt line with the value and its origin. An explicit STRIX_SERVE_KV_LAZY=0/1 wins.
    const auto kv_lazy = mini_gpu::bind_served_kv_lazy(std::cerr);
    // Wide mixed verify graphs follow the tier (FAST/TURBO on) before any width, budget or prewarm read.
    serve::bind_wide_mixed_graphs_default(opt.tier);
    std::cerr << "strix-wide-mixed-graph-default/v1 tier_default=" << (profile::includes_fast(opt.tier) ? 1 : 0)
              << " enabled=" << (serve::wide_mixed_graphs_enabled() ? 1 : 0) << '\n';
    const auto arithmetic = serve::ResidentArithmeticPolicy::bound(opt.tier, kServeHip, opt.cuda_fixed_grouped_bound);
    if (!kServeHip)
        wide_grouped_moe = arithmetic.bind_expert_batch_decode(wide_grouped_moe, kMiniWideGroupedMoe, std::cerr);
    const auto& budget = device_binding.budget;
    // Packed rows preserve the same arithmetic when a logical round is divided into different passes.
    const bool packed_decode =
        mini_served_packed_decode(kServeHip, opt.served_cli_route, opt.packed_decode_flag, opt.expert_batch_decode_flag);
    // The TURBO column's block-scaled image declines without resident expert banks; an explicit request refuses.
    const bool block_scaled_moe_decode = opt.block_scaled_moe_decode && !(opt.block_scaled_moe_column && cold_layers != 0U);
    if (opt.block_scaled_moe_decode && !block_scaled_moe_decode)
        profile::process_declines().record({"STRIX_INK_MOE_BLOCK_SCALED_DECODE", "1", "0", profile::DeclineOrigin::memory,
            "", "the block-scaled MoE decode image requires resident expert banks"}, &std::cerr);
    if (block_scaled_moe_decode && cold_layers != 0U)
        throw std::invalid_argument("block-scaled decode requires resident expert banks");
    const auto geometry = mini_serve_geometry(opt);
    const auto requested = geometry.slot_cap;
    const auto capacity = kServeHip ? mini_hip_cohort_capacity(opt)
        : mini_cuda_cohort_capacity(opt, packed_decode);
    const auto [rows, slot_cap] = capacity;
    // The physical row cap of a CUDA pass: the explicit STRIX_CUDA_COHORT_ROWS override, else the cohort table cap.
    const auto cohort_override = exec::cuda_cohort_row_override();
    const auto row_limit = cohort_override != 0U ? cohort_override : exec::kCohortTableMaxRows;
    const bool wide_rows = packed_decode && serve::wide_cohort_rows_enabled();
    const auto live_tiles = serve::LiveCohortTiles::from_env(opt.tier, kServeHip, wide_rows, slot_cap);
    // Bind the same resolved sidecars as the CLI before sizing the verify rows.
    const auto block_arm = mini_block_arm(opt.tier);
    MiniDrafters drafters;
    if (opt.speculation) {
        drafters = mini_resolve_drafters(
            {.dflash = opt.dflash, .dflash_off = opt.dflash_off, .dspark = opt.dspark,
             .dspark_off = opt.dspark_off, .speculating = true,
             .block_by_default = mini_block_by_default(opt.tier, kServeHip),
             .resident_block_by_default = mini_resident_block_default(kServeHip), .serving = true,
             .production_tier = mini_resident_sampling_tier(opt.tier),
             .measured_cohort_route = mini_served_measured_cohort(kServeHip)}, opt.checkpoint, mini_dflash_asset_problem,
            [](const std::filesystem::path& file) { return MiniDSparkDeviceWeights::sidecar_problem(file.string()); });
        if (drafters.block.enabled())
            std::cerr << spec::block_route_receipt(drafters.route, mini_resident_sampling_tier(opt.tier),
                                                   mini_served_measured_cohort(kServeHip)) << '\n';
    }
    const auto step_limits = serve::resolve_cohort_step_limits(serve::unified_token_budget_enabled());
    const auto adaptive_draft = drafters.block.enabled() || drafters.dspark.enabled()
        ? mini_adaptive_draft(opt.tier) : spec::AdaptiveDraftPolicy{};
    const bool may_switch_drafter = adaptive_draft.enabled() && drafters.block.enabled() && drafters.dspark.enabled() &&
        opt.context > adaptive_draft.sidecar_from;
    const auto wide_verify = serve::WideVerifyPlan::from_env(opt.tier, {
        .packed_target = packed_decode, .stable_weights = cold_layers == 0U,
        .fixed_arithmetic = !arithmetic.width_trials, .dflash = drafters.block.enabled(),
        .grouped_verify = wide_grouped_moe.includes_verify || block_scaled_moe_decode, .slots = slot_cap},
        step_limits.rows(row_limit), MiniResidentModel::model_id);
    if (mini_resident_sampling_tier(opt.tier))
        if (const auto warning = spec::missing_block_drafter_warning(drafters.block); !warning.empty())
            std::cerr << warning << '\n';
    const auto lane_policy = serve::resolve_served_lane_policy(kServeHip, drafters.block, drafters.route, slot_cap,
        serve::wide_cohort_enabled(), opt.tier == profile::Name::standard, drafters.dspark.enabled(), wide_verify);
    std::uint64_t wide_target_row_bytes = 0U;
    const bool wide_dflash = lane_policy.wide_named_block;
    const auto spec_limit = lane_policy.limit(packed_decode, slot_cap);
    const bool mixed_requested = spec_limit > 1U;
    const auto row_plan = serve::plan_cohort_rows({
        .decode_rows = rows,
        .short_verify_rows = MiniResidentDecoder::kMixedVerifyPassLimit,
        .native_verify_rows = std::min(row_limit, MiniResidentDecoder::kMixedVerifyWidePassLimit),
        .split_decode_rows = kServeHip ? MiniResidentDecoder::kMixedVerifyPassLimit : 0U,
        .slots = slot_cap,
        .packed = packed_decode,
        .wide_rows = wide_rows,
        .wide_cohort_enabled = serve::wide_cohort_enabled(),
        .bind_split_verify_override = kServeHip && opt.tier != profile::Name::standard,
        .one_pass_verify = kServeHip && serve::hip_verify_one_pass_requested(opt.tier != profile::Name::standard),
    }, step_limits, opt.speculation && mixed_requested, "STRIX_INKLING_MIXED_VERIFY_ROWS");
    const bool wide = row_plan.wide_cohort;
    if (kServeHip && serve::hip_verify_one_pass_requested(opt.tier != profile::Name::standard))
        std::cerr << "strix-verify-one-pass/v1 state " << (row_plan.one_pass_rows != 0U ? "on" : "unavailable")
                  << " rows " << row_plan.one_pass_rows << " packed " << packed_decode << " wide_rows " << wide_rows
                  << " control " << serve::kVerifyOnePassControl << '\n';
    const serve::ResidentKvBudget slot_budget{budget.device_bytes, opt.kv_bytes, slot_cap};
    // A split round can stage packed windows across physical passes.
    const bool split_spec_default = (packed_decode && mixed_requested) ||
                                    (!kServeHip && opt.tier != profile::Name::standard);
    const bool spec_blocked = !serve::windows_in_split_round(row_plan.verify_pass, slot_cap, split_spec_default);
    const auto extent = mini_serve_weight_extent(opt, slot_cap);
    const auto probe = mini_weight_scope(opt.checkpoint, opt.tier, opt.weight_options, extent);
    const auto promotion = profile::promotion_scope((!kServeHip && mini_promotion_key_wanted()) ||
        mini_tensor_promotion_key_wanted() || (!kServeHip && !kMiniCudaSp4Bands.empty()),
        probe.cost_device, opt.checkpoint, "serve", 1U);
    const MiniPromptExecution decode_run{probe.cost_device, opt.context, opt.prefill_rows, kMiniBuildBackend, &promotion};
    auto weight_options = opt.weight_options;
    const auto cohort_extent = kServeHip ? weight::WeightLoadExtent{opt.context, slot_cap} : extent;
    const auto lowbit_head = mini_serve_decode_weights(weight_options, probe.device_class, cohort_extent,
                                                      decode_run, kServeHip, mini_serve_compact_head_leg(opt, extent.lanes));
    if constexpr (kServeHip)
        weight_options.require_decode_pack |= weight_options.qualify_decode_only && mini_lowbit_head_explicit(lowbit_head) &&
                                             lowbit_head.value != "sp4t-attn";
    const auto integer = opt.integer_projection;
    const bool live_experts = arithmetic.allow_width_dependent_trial(opt.expert_width_trial,
        "STRIX_MOE_EXPERTS_NVFP4", std::cerr);
    if (live_experts && (!kServeHip || probe.device_class != kMiniCodaWidthBand.device || integer.active()))
        throw std::invalid_argument("NVFP4 decode width trial requires gfx1151 without integer projection overrides");
    if (!lowbit_head.ladder.empty()) std::cerr << lowbit_head.ladder << '\n';
    if (lowbit_head.lever && profile::entry_declined(lowbit_head)) {
        const auto& requested_head = lowbit_head.status == profile::Status::pending ? lowbit_head.target : lowbit_head.requested;
        profile::record_decline({std::string(lowbit_head.lever->name), requested_head, lowbit_head.value,
            profile::DeclineOrigin::load, profile::decline_regime("decode", cohort_extent.context, cohort_extent.lanes),
            profile::entry_decline_reason(lowbit_head)}, std::cerr);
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
#if defined(__HIPCC__)
    std::string_view decode_wmma_identity = "off";
#else
    exec::CohortProgramPolicy programs;
    profile::TensorWeights served_tensors;
    std::string_view attention_scan;
    bool served_graphs = false;
#endif
    auto& drafter = drafters.dspark;
    const bool draft_taps = opt.speculation && !spec_blocked && envcfg::flag("STRIX_INKLING_SERVE_DRAFT_TAPS", true) &&
                            (drafter.enabled() || drafters.block.enabled());
    unsigned round_tap_rows = 0U;
    bool lanes_bound = false, resident_block = false, cohort_window_program = false;
    bool fixed_weight_image = false;
    std::string lanes_name = "lookup";  // the bound drafters (MiniServeLaneBinding::drafters_name)
    const bool wants_programs = opt.decode_step.target_graphs(mini_window_programs_requested()) || wide_verify.rows != 0U;
    // The admitted prompt chunk (serve::load_with_chunk_ladder) and the free device bytes the slot plan read.
    unsigned chunk_rows = opt.prefill_rows;
    unsigned chunk_slot_floor = 0;
    // One switch (STRIX_SERVE_KV_LAZY) for lazy lanes and every budget change that serves them; OFF = eager incumbent.
    const bool lazy_budget = kv_lazy.on;
    device::MemoryBudgetSnapshot admission_memory;
    std::uint64_t admitted_pretile_bytes = 0U;
    serve::ResidentSlotFootprint admitted_footprint{};
    serve::ResidentDensePolicy dense_policy;
    auto bound_grouped_moe = wide_grouped_moe;
    // STRIX_ROT_LUT_PACK, bound once per load (the checkpoint digest is a full read): every candidate decoder takes it.
    std::optional<weight::rot_lut::family::Binding> rot_lut_pack;
    serve::ResidentKvMode selected_kv{opt.kv, opt.kv_paged};
    auto cohort = load_mini_weights(opt.checkpoint, weights, opt.tier, weight_options, scope.view(), extent, "serve", [&](MiniLowBitRows lowbit) {
        selected_kv = {opt.kv, opt.kv_paged};
        const bool calibrated = lowbit.admitted != nullptr;
        const bool decode_only_pack = lowbit.decode_only;
        const bool hip_sp4_head = kServeHip && calibrated && decode_only_pack &&
            weights.head_storage == weight::kSP4TWeightStorage;
        const bool sp4_attention_head = hip_sp4_head && weights.storage == weight::kSP4TWeightStorage;
        // The SP4 head-only fixed image (and its wider decode-only prompt KV) binds only under its switch.
        const bool sp4_route_fix = serve::fixed_weight_image_requested();
        const bool hip_sp4_head_only = serve::FixedWeightImagePack{kServeHip, calibrated, decode_only_pack,
            weights.head_storage == weight::kSP4TWeightStorage, weights.storage == weight::kBf16WeightStorage,
            weights.gate_storage == weight::kBf16WeightStorage}.binds(sp4_route_fix);
        const bool governed_sp4 = sp4_attention_head && weight_options.governed_sp4;
        const bool automatic_weights = governed_sp4 && geometry.chunk_slot_floor != 0U;
        using Cohort = serve::FixedKvCohort<MiniResidentDecoder>;
        using Admission = serve::ChunkAdmission<std::unique_ptr<Cohort>>;
        // The served route is admitted before constructing the decoder. ONE load transaction per candidate chunk builds
        // the decoder, checks capacity and allocates the slots before publishing the cohort. The automatic target lets
        // more memory go to the CLI chunk once useful concurrency fits. Explicit slots keep the incumbent-capacity rule.
        // A smaller candidate uses held-back prefill while keeping the requested decode form.
        std::uint64_t incumbent_free = 0, incumbent_total = 0, incumbent_resident = 0, incumbent_plane = 0;
        const auto ladder = mini_served_chunk_ladder(opt.prefill_rows, opt.prefill_fallback_rows,
                                                      mini_prefill_chunk_intermediate(kServeHip, opt.tier));
        const auto load = [&](const serve::ResidentKvMode& mode, bool capacity_probe, std::uint32_t chunk, bool last) {
            const auto kv_form = mini_kv_form(mode.precision);
            const bool route = opt.served_cli_route && chunk == ladder.rows[0];
            if (sp4_attention_head && !route)
                throw std::runtime_error("SP4 residency requires the admitted CLI prefill route");
            const bool wants_windows = opt.speculation && !spec_blocked;
            // Tape allocation and the backend bind must agree on the effective split, including declines.
#if !defined(__HIPCC__)
            const bool shape_attention = wide_verify.rows != 0U && serve::FixedSpecRound::shape_guard();
            const bool row_split = opt.decode_step.attention || shape_attention;
            const bool row_split_kv = serve::resident_cuda_row_split_kv(kv_form, mode.paged,
                opt.kv_host_tail_rows != 0U, row_split);
            const auto attention = serve::resolve_resident_cuda_decode_attention(opt.tier, row_split_kv,
                opt.weight_options.tier.env, row_split, &std::cerr);
            const bool graph_row_split = attention.row_split;
#else
            constexpr bool graph_row_split = false;
#endif
            const bool kv_windows = serve::resident_draft_graph_kv_supported(kv_form, mode.paged,
                opt.kv_host_tail_rows != 0U, !kServeHip, graph_row_split);
            const bool served_block = lane_policy.served_block;
            const bool resident_draft = wants_windows && draft_taps && cold_layers == 0U && kv_windows &&
                exec::resident_draft_verify_requested(served_block || mini_resident_sampling_tier(opt.tier));
            const bool step_graphs = opt.decode_step.target_graphs(MiniForwardBackend::resolve_step_graphs(
                resident_draft && exec::resident_draft_verify_requested(), kv_form, mode.paged && kv_windows)) ||
                (wide_verify.rows != 0U && kv_windows);

            // CUDA: slot 0 binds the command line's verify window tape (the constructor's verify rows, as the command
            // line's load.verify_rows) when windows may be served: a staged window is then taped, so it replays its
            // window program and a partial commit rebuilds by copies. Without it (q63) every served window ran eagerly
            // and every partial commit replayed its kept rows: served code 100.9 tok/s vs 180.6 on the command line.
#if defined(__HIPCC__)
            const unsigned tape_rows = resident_draft || (wide_verify.rows != 0U && wants_windows && kv_windows)
                ? mini_verify_limit(packed_decode) : 0U;
#else
            const unsigned tape_rows = wants_windows && envcfg::flag("STRIX_INKLING_SERVE_TAPES", true)
                ? mini_verify_limit(packed_decode) : 0U;
#endif
            const auto mixed_verify_rows = wants_windows
                ? wide_verify.reserve(row_plan.mixed_rows(chunk, spec_limit, kMiniMaxVerifyRows),
                                      spec_limit, mini_verify_limit(packed_decode)) : 0U;
            const MiniPromptExecution tensor_run{scope.cost_device, opt.context, chunk, kMiniBuildBackend, &promotion};
            auto tensor_formats = mini_tensor_weights(opt.weight_options, kServeHip, scope.device_class,
                                                      extent, tensor_run);
            tensor_formats.wide_bf16_head = arithmetic.allow_width_dependent_trial(tensor_formats.wide_bf16_head,
                                                                                   kMiniWideBf16Head, std::cerr);
            tensor_formats.pad_narrow_head = arithmetic.allow_width_dependent_trial(tensor_formats.pad_narrow_head,
                                                                                    serve::kResidentPadNarrowHeadEnv,
                                                                                    std::cerr);
            if (tensor_formats.attention() && (integer.active() || opt.dense_a4w4 != 0U))
                throw std::invalid_argument("choose one attention projection format");
            const bool decode_only_weights = kServeHip &&
                (live_experts || (sp4_route_fix ? hip_sp4_head : sp4_attention_head)) &&
                opt.moe_w4a4 == moe_core::grouped_w4a4::Activations::bf16 && !integer.active() &&
                !opt.fp8_attention && opt.dense_a4w4 == 0U && !opt.sliced_prefill && !tensor_formats.attention();
            auto decoder = std::make_unique<MiniResidentDecoder>(opt.checkpoint, opt.context, chunk,
                packed_decode, step_graphs,
                weights.roles(), tape_rows, draft_taps, rows, route ? opt.prefill_tail : 0U,
                opt.experts_nvfp4, opt.controller_one_plane, route, lowbit, slot_cap,
                wants_windows && mini_verify_limit(packed_decode) == kMiniWideVerifyRows,
                kServeHip && packed_decode, kv_form, opt.kv_host_tail_rows, opt.experts_sp3,
                cold_layers, mixed_verify_rows, mode.paged, tensor_formats, opt.expert_nvfp4_policy,
                opt.expert_affine4_dir, resident_draft, wide, live_experts,
                serve::ResidentHeadScreenPolicy::served(opt.tier, kServeHip));
            // The shared engine multipliers that bind to the decoder itself (inkling2_mini_multipliers.hpp), the same
            // calls as the command line and before a drafter or a program records the head: STRIX_PAGED_KV_MODE is
            // refused by name (no paged reader on this decoder), STRIX_ROT_LUT_PACK binds the pack's vocabulary head
            // on HIP for every lane (the other stage classes are declined by record), and the block drafter gets its
            // rot-lut images (--dflash-rot-lut, or the pack beside the drafter) and shortlist head rows.
            static_cast<void>(mini_require_paged_kv(opt.tier));
            if (!rot_lut_pack) rot_lut_pack = mini_bind_rot_lut_pack(opt.checkpoint, opt.tier, std::cerr, kServeHip);
            mini_bind_rot_lut_head(*decoder, *rot_lut_pack, std::cerr);
            mini_bind_draft(*decoder, opt.dflash_rot_lut, drafters.block.path, opt.tier, std::cerr);
            decoder->bind_decode_step(opt.decode_step);
            decoder->set_resident_device_budget(slot_budget.device_limit);
            decoder->set_sampling_profile(opt.tier);
            decoder->bind_mixed_verify_profile(opt.tier, static_cast<unsigned>(slot_cap));
            decoder->set_integer_projection(integer, opt.tier);
            dense_policy = decoder->bind_dense_profile(opt.tier, kMiniCudaDenseBands, scope.cost_device, arithmetic);
#if defined(__HIPCC__)
            {
                using Dense = serve::ResidentDensePolicy;
                const bool requested = envcfg::flag(Dense::wide_verify_control, false, EnvFlagMatch::exact);
                std::cerr << Dense::wide_verify_identity << " state "
                          << (dense_policy.wide_fixed_wmma ? "on" : !requested ? "off"
                              : opt.tier == profile::Name::standard ? "refused-exact" : "unavailable")
                          << " verify_rows_over " << Dense::tight_verify_rows << " placement fixed_wmma control "
                          << Dense::wide_verify_control << '\n';
            }
#endif
#if defined(__HIPCC__)
            // Allocates the STRIX_HIP_BF16_FIXED_TRACE buffers before any capture; one receipt line.
            if (dense_policy.hip_fixed_wmma()) {
                core::fixed_trace::bf16_fixed_trace_receipt(std::cerr);
                // Generated rows run the lane kernels with their own-row decode partition (never a function of rows,
                // lanes or live width): the attention half of the fixed identity, set before any capture.
                const auto partition_keys = attn_core::dense::configure_fixed_identity_partition();
                std::cerr << "[serve] attention_partition=fixed identity=attention-partition-fixed/v2 form=own-row-lanes"
                          << " chunk_keys=" << partition_keys << " packed="
                          << (attn_core::dense::packed_hip_decode_attention_enabled() ? "on" : "off")
                          << " context=" << opt.context << '\n';
            }
#endif
            // The route and the startup receipt follow the decoder's decision, not the request.
            const bool fixed_decode_image = decode_only_weights && hip_sp4_head_only && !live_experts &&
                decoder->bind_fixed_decode_weight_image();
#if defined(__HIPCC__)
            auto& forward = decoder->step_program_backend();
            forward.bind_hip_attention_profile(opt.tier, arithmetic, opt.hip_decode_wmma_unset, slot_cap);
            decode_wmma_identity = forward.hip_decode_wmma_identity(kv_form);
#endif
            decoder->set_wide_served_rows(wide_rows);
            decoder->bind_live_cohort_tiles(live_tiles);
            const auto& expert_weights = decoder->step_program_weights();
            bound_grouped_moe = lowprec::bind_resident_expert_batch_decode(wide_grouped_moe,
                std::max({row_plan.decode_pass, decoder->max_slot_window(), decoder->max_mixed_rows()}),
                kPhysicalLayers * (expert_weights.has_alternate_experts() ? 2U : 1U),
                [&](unsigned image) { return expert_weights.expert_format(image % kPhysicalLayers,
                                                                          image >= kPhysicalLayers); },
                kMiniWideGroupedMoe, std::cerr);
            if (!lazy_budget) {
                // Eager incumbent (lazy OFF): the pretile image is admitted after the KV/slot promise of the slot
                // cap, before windows and taps (shared resolver, def3g order).
                if (bound_grouped_moe.min_rows != 0U) {
                    const auto slot = wide ? decoder->slot_footprint(wants_windows && packed_decode)
                        : serve::ResidentSlotFootprint{decoder->slot_bytes(), mode.paged ? 0U : decoder->slot_bytes()};
                    decoder->set_wide_expert_batch_decode(bound_grouped_moe,
                        serve::hip_pretile_kv_reserve(slot.bytes, slot.first_resident, slot_cap, opt.kv_bytes));
                    std::cerr << serve::require_hip_moe_arm(decoder->hip_moe_receipt(),
                        envcfg::text(serve::kHipWideGroupedSwitch.data()),
                        serve::explicit_switch(envcfg::text(serve::kHipPretileSwitch.data()))) << '\n';
                } else {
                    decoder->set_wide_expert_batch_decode(bound_grouped_moe);
                }
            }
            if (!mini_decode_only_pack_route_ok(calibrated, decode_only_pack, decoder->prefill_emits_first())) {
                if (sp4_attention_head)
                    throw std::runtime_error("SP4 residency requires the admitted emits-first route");
                throw std::logic_error("calibrated decode image on the held-back served prompt route");
            }
            // Held-back route: every prompt row on the prefill form whatever chunk or piece cuts it (CUDA; HIP no-op).
            // The fixed CUDA FAST image (STRIX_CUDA_FAST_GROUPED_MOE / `all`) keeps it on the served CLI route too: a
            // one-row prompt chunk or tail takes the same tile as every other row, never packed R1.
            if (!route || bound_grouped_moe.cuda_fixed) decoder->keep_prefill_grouped();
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
                                            block_scaled_moe_decode,
                                            opt.expert_gemm_turbo, opt.route_ksplit, opt.block_scaled_moe_column);
            // Admitted speculation: one-lane verify windows on any slot (per-slot tapes count in the slot's bytes). The
            // decoder declines windows on a calibrated low-bit target (mini_speculation_policy never requests both).
            windows = decoder->set_slot_windows(wants_windows);
            if (windows) decoder->reserve_mixed_window_scores();
            windows_declined = "decoder declined verify windows";

#if !defined(__HIPCC__)
            decoder->step_program_backend().bind_cuda_decode_attention(attention, row_split_kv, mode.paged,
                decoder->max_mixed_rows(), opt.context);
            attention_scan = attention.identity();
#endif
            decoder->bind_wide_verify(wide_verify, bound_grouped_moe.includes_verify || block_scaled_moe_decode,
#if defined(__HIPCC__)
                false, arithmetic.fixed_fast && !arithmetic.width_trials
#else
                attention.row_split, false
#endif
            );
            const bool model_round = !integer.active() && windows && draft_taps &&
                lane_policy.admits_model_round(spec_limit, decoder->max_mixed_rows(), decoder->max_mixed_round_rows());
            // The drafter-context cap belongs to the lazy budget; OFF keeps every lane's context (incumbent).
            const auto draft_slots = lazy_budget
                ? lane_policy.limit(packed_decode, slot_cap, decoder->max_mixed_round_rows())
                : std::numeric_limits<unsigned>::max();
            const bool mixed_dspark = model_round && (!lane_policy.model_only || may_switch_drafter) && drafter.enabled() &&
                                      envcfg::flag("STRIX_INKLING_MIXED_DSPARK", true);
            const bool mixed_dflash = model_round && drafters.block.enabled();
            round_tap_rows = mixed_dflash || mixed_dspark ? opt.context : 0U;
            decoder->set_window_programs(windows && wants_programs);
            // The drafter's device weights and context exist before the slots read the free memory.
            std::unique_ptr<MiniServeLaneBinding> binding;
            if (windows && draft_taps)
                binding = serve::measure_startup("drafter_load", [&] {
                    return std::make_unique<MiniServeLaneBinding>(*decoder, opt.context, drafter.path, drafters.block.path,
                        block_arm.wins_ties, opt.tier, slot_cap, mixed_dspark, mixed_dflash, served_block && resident_draft,
                        lane_policy.round_proposer && model_round, opt.weight_options.tier.env, adaptive_draft);
                });
            // The draft multipliers (inkling2_mini_multipliers.hpp), opt-in, decorate the lone lane's chain arms.
            if (binding)
                binding->bind_draft_multipliers(mini_multiplier_request(opt.tier, "serve-lane", binding->block_rows(),
                    opt.context, decoder->max_verify_rows()), std::cerr);
            if (spec_blocked && opt.speculation) windows_declined = "split round uses one row per lane";
            cohort_window_program = lane_policy.round_proposer && (mixed_dflash || mixed_dspark) &&
                decoder->bind_cohort_window_program();
            auto memory = mini_gpu::memory_info();
            const auto footprint = [&] {
                if (lazy_budget || wide) return decoder->slot_footprint(wide && windows && packed_decode);
                const auto bytes = decoder->slot_bytes();
                return serve::ResidentSlotFootprint{bytes, mode.paged ? 0U : bytes};
            };
            round_tap_rows = serve::admit_resident_tap_rows(round_tap_rows, MiniDSparkCheckpoint::context_window,
                !(wide_dflash && mixed_dflash), [&] {
                    return slot_budget.plan(memory.free, memory.total, footprint(), decoder->screen_device_bytes());
                }, [&](unsigned tap_rows) {
                    decoder->set_cohort_draft_taps(tap_rows,
                        tap_rows == 0U ? 0U : binding->round_bytes_per_slot(tap_rows), draft_slots);
                });
            if (lazy_budget) {
                // Lazy: the image is admitted after windows and taps, against the host-clamped budget.
                decoder->set_wide_expert_batch_decode(bound_grouped_moe,
                    serve::hip_pretile_kv_reserve(footprint(), slot_cap, opt.kv_bytes));
                if (bound_grouped_moe.min_rows != 0U)
                    std::cerr << serve::require_hip_moe_arm(decoder->hip_moe_receipt(),
                        envcfg::text(serve::kHipWideGroupedSwitch.data()),
                        serve::explicit_switch(envcfg::text(serve::kHipPretileSwitch.data()))) << '\n';
                memory = mini_gpu::memory_info();
            }
            const auto moe_receipt = decoder->hip_moe_receipt();
            const auto admit_slots = [&] {
                admitted_footprint = footprint();
                return serve::admit_resident_kv_slots(*decoder, memory, mini_gpu::memory_info, slot_budget,
                                                     admitted_footprint);
            };
            slot_host_kv_bytes = decoder->slot_host_kv_bytes();
            lanes = admit_slots();
            if (!capacity_probe && governed_sp4 && opt.speculation &&
                (!windows || (!automatic_weights && lanes < slot_cap)))
                throw std::runtime_error("governed SP4 residency cannot retain the speculative slot");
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
            admission_memory = memory;
            admitted_pretile_bytes = moe_receipt.pretile_bytes;
            if (last) {
                incumbent_free = memory.free;
                incumbent_total = memory.total;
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
            decoder->bind_group_tap_default();
            levers.head = decoder->head();
#if !defined(__HIPCC__)
            programs = decoder->cohort_programs();
            served_tensors = tensor_formats;
            served_graphs = programs.enabled && decoder->step_program_backend().programs().cohort_step_graphs();
#endif
            // The cohort owns the decoder while the server observes its projected-bias dispatches.
            auto* observed = decoder.get();
            if (wide_verify.rows != 0U) wide_target_row_bytes = observed->wide_verify_target_row_bytes();
            Cohort::PrefillPolicy policy;
            if (!kMiniProfile.ladder.empty()) {
                const auto select_prompt = [options = weight_options, device = scope.device_class,
                                            product = scope.cost_device, context = opt.context, chunk, route, promotion](
                                               std::uint64_t tokens, std::uint64_t positions, bool receipt,
                                               profile::Resolution* selected) {
                    const auto run = mini_served_prompt_execution(
                        {product, context, chunk, kMiniBuildBackend, &promotion}, kServeHip && route,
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
                decoder->bind_prompt_group_arithmetic([select_prompt, observed](std::uint64_t tokens, std::uint64_t positions) {
                    profile::Resolution selected;
                    const auto experts = observed->prefill_group_expert_operands(
                        select_prompt(tokens, positions, false, &selected));
                    const auto dense = mini_dense_a4w4(selected);
                    const bool fp8_attention = mini_prompt_fp8_attention(selected);
                    return serve::PrefillGroupArithmetic{
                        .identity = static_cast<std::uint32_t>(experts) | (dense << 8U) |
                            (static_cast<std::uint32_t>(fp8_attention) << 16U),
                        .integer_class = experts != moe_core::grouped_w4a4::Activations::bf16 || (kServeHip && dense != 0U),
                        .fp8_attention = fp8_attention,
                    };
                });
                decoder->set_sliced_prefill_group(opt.sliced_prefill && route);
#if defined(__HIPCC__)
                decoder->set_packed_group_projections(route &&
                    envcfg::flag("STRIX_INK_PACKED_PROJECTIONS", false, EnvFlagMatch::exact));
#endif
            }
#if !defined(__HIPCC__)
            decoder->set_packed_paged_attention_split(arithmetic.allow_width_dependent_trial(mode.paged &&
                serve::packed_paged_attention_split_candidate(opt.tier, opt.weight_options.tier.env),
                serve::kPackedPagedAttentionSplit, std::cerr));
#endif
            profile::Regime co_forward_regime{profile::Phase::prefill, opt.context, lanes, scope.device_class};
            co_forward_regime.backend = kServeHip ? "hip" : "cuda";
            const auto co_forward = mini_co_forward_mode(opt.tier, opt.weight_options.tier.env, co_forward_regime,
                                                           &std::cerr);
            // HIP: a calibrated pack co-forwards where each phase program reads one image (the decoder checks it:
            // the SP4 head / attention+head images decode on SP4 at every width and prefill on BF16); a dual image
            // whose decode image follows the cohort width, live experts and live-width routes still decline (decoder
            // phase images / alternate experts, cohort live routes). CUDA calibrated packs keep the incumbent rule.
            decoder->set_co_forward(co_forward != MiniCoForwardMode::off && route &&
                (!calibrated || kServeHip) && cold_layers == 0U, co_forward == MiniCoForwardMode::stages);
            // HIP packed decode splits a wide round over the resident pass limit. The slot count still
            // sizes the decoder's logical row images. A lone verify window has its own forward budget.
            const auto forward_rows = std::max({row_plan.decode_pass, windows ? decoder->max_slot_window() : 1U,
                                                decoder->max_mixed_rows()});
            const auto offered_round = std::max({forward_rows, lanes, decoder->max_mixed_round_rows()});
            const auto round_rows = row_plan.round_rows(offered_round);
            // These decode-only images can retain the ordinary BF16 prompt state.
            if (decode_only_weights) decoder->bind_decode_only_weight_routes();
            auto candidate =
                std::make_unique<Cohort>(std::move(decoder), opt.context, forward_rows, lanes, std::move(policy),
                                         round_rows);
#if defined(__HIPCC__)
            if (moe_core::hip_moe_round_trace_enabled()) {
                moe_core::HipGroupedRoundReceipt trace(bound_grouped_moe, packed_decode);
                const auto& resident_weights = observed->step_program_weights();
                for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer) {
                    trace.bind_format(resident_weights.expert_format(layer));
                    if (resident_weights.has_alternate_experts())
                        trace.bind_format(resident_weights.expert_format(layer, true));
                }
                candidate->bind_decode_round_trace(trace);
            }
#endif
            if (live_experts) {
                candidate->bind_request_weights(
                    [tier = opt.tier, device = scope.device_class](
                        MiniResidentDecoder& resident, const serve::CohortPrefillScope& request) {
                        const bool coda = kMiniCodaWidthBand.admits(tier, device, request.live_lanes, true);
                        resident.set_request_expert_weights(coda);
                        return coda ? "nvfp4-coda" : "incumbent";
                    }, true);
            } else {
                const char* image = "incumbent";
                if (calibrated) {
                    if (!kServeHip && mini_cuda_sp4_qualification(weight_options)) image = kMiniCudaSp4Identity.data();
                    else if (decode_only_pack && weights.head_storage == weight::kSP4TWeightStorage) {
                        if (weights.gate_storage == weight::kSP4TWeightStorage) image = "sp4t-attn-gate";
                        else image = weights.storage == weight::kSP4TWeightStorage ? "sp4t-attn" : "sp4t";
                    } else image = lanes == 1U ? "resident-pack" : "resident-pack-by-width";
                }
                fixed_weight_image = fixed_decode_image;
                if (fixed_decode_image) candidate->bind_fixed_request_weights(image);
                else candidate->bind_request_weights(
                    [image](MiniResidentDecoder&, const serve::CohortPrefillScope&) { return image; });
            }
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
            auto slot = MiniResidentDecoder::held_back_slot_footprint(opt.context, chunk, wide ? 1U : rows,
                mini_kv_form(mode.precision), opt.kv_host_tail_rows, mode.paged, wide);
            if (!wide) slot.first_resident = mode.paged ? 0U : slot.bytes;
            return slot_budget.replacement_slots(incumbent_free, incumbent_total, incumbent_resident, slot, incumbent_plane);
        };
        chunk_slot_floor = calibrated && !automatic_weights ? 0U : geometry.chunk_slot_floor;
        auto admitted = serve::load_resident_kv_regime(selected_kv, opt.kv_capacity, slot_cap, opt.context,
            [&](const serve::ResidentKvMode& mode, bool capacity_probe) {
                return serve::load_with_chunk_ladder(ladder.view(), slot_cap, std::cerr,
                    [&](std::uint32_t chunk, bool last) { return load(mode, capacity_probe, chunk, last); },
                    [&](std::uint32_t chunk) { return bound(mode, chunk); }, chunk_slot_floor);
            }, serve::served_kv_pressure());
        if (opt.kv_capacity) {
            if (governed_sp4 && opt.speculation && !windows)
                throw std::runtime_error("governed SP4 residency cannot retain the speculative slot");
            require_mini_weight_slot_capacity(lanes, slot_cap, calibrated && !automatic_weights);
        }
        chunk_rows = admitted.chunk;
        return std::move(admitted.service);
    }, arithmetic);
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
        ? cohort->prepare_window_programs(slot_budget, admission_memory, admitted_footprint, ready_memory,
                                          mini_gpu::memory_info)
        : serve::ResidentWindowPreparation{};
    const auto admitted_wide_verify = cohort->wide_verify_plan();
    serve::FixedSpecRound::admit_wide_verify(admitted_wide_verify.rows, std::cerr);
    serve::WideVerifyPlan::report_reservation(wide_verify, admitted_wide_verify, lanes,
        wide_target_row_bytes, window_programs.bytes, admitted_footprint.bytes, admitted_footprint.first_resident,
        ready_memory.free, windows ? "wide verify route not admitted" : windows_declined);
    cohort->prepare_round_drafts();
    cohort->prepare_cohort_programs(slot_budget, admission_memory.free, admitted_footprint,
        window_programs.decline ? 0U : window_programs.bytes, ready_memory, mini_gpu::memory_info);
#if !defined(__HIPCC__)
    if (opt.decode_step.enabled) {
        const auto tier = resolve_mini_weight_profile(opt.weight_options, opt.weight_options.tier);
        const auto* experts = tier.find(kMiniExpertsNvfp4);
        const auto form = mini_kv_form(selected_kv.precision);
        const bool tail = opt.kv_host_tail_rows != 0U;
        const bool advance = opt.decode_step.async_output(serve::decode_advance_enabled() && !tail && !draft_taps &&
            form == kv::Form::bf16 && (!selected_kv.paged || serve::extended_decode_advance_enabled()) &&
            !cohort->live_decode_weight_routes());
        opt.decode_step.report(std::cerr, {served_tensors, form, attention_scan, opt.experts_nvfp4 && experts
                ? std::string_view(experts->value) : "checkpoint",
            serve::controller_fusion_enabled() ? dense_policy.cuda_controller : serve::ResidentCudaControllerBand::off,
            selected_kv.paged, tail, packed_decode, block_scaled_moe_decode, wide_grouped_moe,
            served_graphs, advance, lanes_bound && drafters.block.enabled(),
            mini_expert_gemm_identity(block_scaled_moe_decode && opt.expert_gemm_turbo)}, "load");
    }
#endif
    if constexpr (kServeHip) {
        if (!cohort->live_decode_weight_routes()) {
            const bool sp4_head = weights.head_storage == weight::kSP4TWeightStorage;
            const bool sp4 = sp4_head && weights.storage == weight::kSP4TWeightStorage;
            std::cerr << "weight_routing instance " << (sp4 ? "sp4t-attn" : sp4_head ? "sp4t" : "bf16")
                      << " reason=" << (profile::entry_declined(lowbit_head)
                          ? profile::entry_decline_reason(lowbit_head) : weights.reason) << '\n';
        }
    }
    ready_memory = mini_gpu::memory_info();
    cohort->report_resident_memory();
    serve::report_resident_budget(ready_memory, lanes, slot_cap, admitted_pretile_bytes,
        window_programs.decline ? 0U : window_programs.bytes);
    std::cerr << "Inkling " << backend << " slots " << lanes << " context " << opt.context
              << " slots_requested " << requested << " slot_cap " << slot_cap << " slot_target " << opt.lane_target
              << " chunk_slot_floor " << chunk_slot_floor
              << " weight_routing " << (cohort->live_decode_weight_routes() ? "live-width" : "instance")
              << " physical_rows " << cohort->rows_per_forward() << " round_rows " << cohort->rows_per_round()
              << " wide_reservation " << (wide ? "on" : "off")
              << " decode_pass_cap " << row_plan.decode_pass
              << " verify_rows " << cohort->max_batch_verify_rows()
              << " wide_cohort " << ((wide_rows || !kServeHip) && cohort->rows_per_forward() > exec::kStepMaskRows ? "on" : "off")
              << " live_row_tiles " << (live_tiles.enabled ? "on" : "off")
              << " slot_limit " << (lanes < slot_cap ? "resident-memory" : slot_cap < requested ? "geometry" : "requested")
              << " prefill_chunk " << chunk_rows
              << " co_forward_requested " << ((opt.co_forward_requested || cohort->forward_prompt_rows().enabled()) ? "on" : "off")
              << " co_forward_tokens " << cohort->forward_prompt_rows().co_forward_rows
              << " co_forward_images "
              << (!cohort->forward_prompt_rows().phase_programs ? "off"
                  : cohort->forward_prompt_rows().decode_compact
                      ? (cohort->forward_prompt_rows().prefill_compact ? "prefill=compact,decode=compact"
                                                                      : "prefill=incumbent,decode=compact")
                      : (cohort->forward_prompt_rows().prefill_compact ? "prefill=compact,decode=incumbent"
                                                                      : "prefill=incumbent,decode=incumbent"))
              << " moe_decode " << mini_decode_form_name(packed_decode)
              << " wide_dense_gemm " << (dense_policy.cuda_candidate()
                    ? serve::ResidentDensePolicy::cuda_candidate_identity : "off")
              << " wide_dense_candidate " << dense_policy.candidate_name()
#if defined(__HIPCC__)
              << " bf16_fixed_rows32 " << (dense_policy.hip_fixed_wmma() && core::fma_rows::bf16_fixed_rows32_enabled()
                    ? "on" : "off")
              << " bf16_fixed_register " << (dense_policy.hip_fixed_wmma() &&
                    core::fma_rows::bf16_fixed_register_enabled() ? "on" : "off")
              << " expert_decode " << (dense_policy.hip_grouped_expert_decode() ? "grouped" : "r1-rows")
#else
              << " bf16_fixed_rows32 off"
              << " bf16_fixed_register off"
#endif
              << " sp4_head_fixed_image " << (fixed_weight_image ? serve::kFixedWeightImageIdentity
                    : serve::fixed_weight_image_requested() ? "declined" : "off")
              << " cuda_router_mma " << (dense_policy.cuda_router != serve::ResidentCudaRouterBand::off
                    ? serve::ResidentDensePolicy::cuda_router_identity : "off")
              << " cuda_controller_split_k " << (serve::controller_fusion_enabled() &&
                    dense_policy.cuda_controller != serve::ResidentCudaControllerBand::off
                    ? serve::kCudaControllerIdentity : "off")
              << " wide_moe " << (bound_grouped_moe.min_rows != 0U &&
                                    std::min(rows, lanes) >= bound_grouped_moe.min_rows
                  ? bound_grouped_moe.identity() : std::string_view("off"))
#if defined(__HIPCC__)
              << " decode_attention_wmma " << decode_wmma_identity
              << " wide_moe_target_min_rows " << bound_grouped_moe.min_rows
              << " wide_moe_register_min_rows " << (bound_grouped_moe.register_wmma
                  ? moe_core::grouped_microscaled::register_wmma::crossover() : 0U)
#endif
              << " " << selected_kv.precision.identity()
              << " KV and history bytes per slot " << slot_bytes
              << " slot budget free bytes " << admission_memory.free
              << " resident_ready_bytes " << ready_memory.total - ready_memory.free
              << " resident_slot_bytes " << admitted_footprint.reserved_bytes(lanes)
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
    std::cerr << (lanes_bound ? adaptive_draft : spec::AdaptiveDraftPolicy{}).receipt() << '\n';
    std::cerr << spec::depth_by_live_line(mini_depth_by_live(opt.tier)) << '\n';  // the command line prints the same line
    if (windows) {
        for (auto* found : {&drafter, &drafters.block}) {
            if (lanes_bound || !found->enabled()) continue;
            const auto requested_source = spec::drafter_source_name(found->source);
            *found = {{}, spec::DrafterSource::rejected, "verify windows declined"};
            profile::record_decline({"serve-drafter", std::string(requested_source), "off",
                profile::DeclineOrigin::backend, std::string(backend), found->reason}, std::cerr);
        }
        std::cerr << spec::drafter_receipt("served", drafter) << '\n';
        std::cerr << spec::drafter_receipt("served-block", drafters.block) << '\n';
        if (round_tap_rows != 0U)
            std::cerr << "Inkling " << backend << " mixed drafter tap_rows=" << round_tap_rows << '\n';
        std::cerr << "Inkling cohort round proposer " << (admitted_lane_policy.round_proposer ? "on" : "off")
                  << " cohort_verify_program "
                  << (admitted_lane_policy.round_proposer && cohort_window_program ? "on" : "off") << '\n';
        std::cerr << "Inkling lane_speculation on max_live " << admitted_lane_policy.max_live
                  << " drafter " << lanes_name
                  << " served_block " << (admitted_lane_policy.served_block ? "on" : "off") << '\n';
        std::cerr << "Inkling verify window programs "
                  << (window_programs.captures != 0U ? "on prewarmed " + std::to_string(window_programs.captures)
                       : window_programs.decline ? "declined (" + std::string(window_programs.decline) + ")"
                                                 : std::string("off"))
                  << " window_program_bytes " << window_programs.bytes << '\n';
        std::cerr << serve::chain_windows_receipt(serve::chain_windows_beside_cohort_requested(),
                                                  window_programs.captures != 0U, window_programs.decline) << '\n';
        if (window_programs.decline)
            profile::record_decline({"STRIX_INKLING_WINDOW_PROGRAMS", "1", "0", profile::DeclineOrigin::backend, {},
                                     window_programs.decline},
                                    std::cerr);
    }
    // Prompt pieces beside decoding lanes (mini_serve_pieces): the shared long pieces where the admitted route cuts
    // prompt rows (CUDA either route, HIP the command line's route), the short ones on the HIP held-back route.
    const auto pieces = mini_serve_pieces(kServeHip, served_route);
    const std::filesystem::path scalar_assets[]{opt.checkpoint, drafter.path, drafters.block.path, opt.expert_affine4_dir};
    auto scalar_depth_calibration = windows && lanes_bound &&
        (profile::includes_fast(opt.tier) || cohort->wide_verify_plan().rows != 0U)
        ? serve::lane_depth_calibration(kVocabulary, "inkling2-mini-chain", device_binding.visible, scalar_assets,
            selected_kv.precision.identity() + ";" + lanes_name + ";" + std::to_string(opt.verify_rows) +
            ";" + std::to_string(packed_decode) + ";" + std::to_string(served_route) + ";" +
            std::string(weights.storage.name) + ";" + std::string(weights.head_storage.name) +
            (wide_verify.rows != 0U ? ";wide-tier=" + std::to_string(static_cast<unsigned>(opt.tier)) +
                                      ";kv-page-rows=" + std::to_string(cohort->paged_kv_block_rows()) : ""))
        : nullptr;
    return {std::move(cohort), weights, std::move(projected_bias_dispatches), chunk_rows, pieces, served_route,
            admitted_lane_policy, std::move(selected_kv.precision), std::move(scalar_depth_calibration),
            lanes_bound ? adaptive_draft : spec::AdaptiveDraftPolicy{},
            rot_lut_pack && rot_lut_pack->consumes(weight::rot_lut::family::Stage::head) ? rot_lut_pack->summary.tag
                                                                                         : std::string{}};
}

} // namespace strix::inkling2
