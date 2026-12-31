#pragma once

#include "strix/serve/controller_fusion.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#include "strix/serve/resident_expert_route.hpp"

#include "serve/resident_attention_weights.hpp"
#include "serve/resident_forward_programs.hpp"

#include "strix/lowprec/moe_projection.hpp"
#include "core/resident_q8_rows.hpp"
#include "core/row_transforms.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "moe_core/expert_gemm_select.hpp"
#include "strix/lowprec/a4_policy.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "moe_core/grouped_plan_tile.hpp"
#include "strix/device_allocation_error.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/moe/route_file.hpp"
#include "strix/weight/formats/microscaled.hpp"
#include "exec/visit_cut_switch.hpp"
#include "inkling2_mini_row_weights.hpp"
#include "strix/lowprec/prefill_gemm.hpp"
#include "inkling2_mini_calibration.hpp"
#include "inkling2_mini_integer_device.hpp"
#include "inkling2_mini_controller_device.hpp"
#include "inkling2_mini_resident_route.hpp"
#include "inkling2_mini_residual_device.hpp"
#if !defined(__HIPCC__)
#include "inkling2_mini_controller_operands_cuda.hpp"
#include "serve/resident_dense_rows.hpp"
#endif
#include "inkling2_mini_weight_options.hpp"
#include "moe_core/microscaled_expert_batch_decode.hpp"
#include "moe_core/route_prune.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <cstdio>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__HIPCC__)
#include "core/controller_block_rows.hpp"
#include "attn_core/prepared_gqa_residual_hip.hpp"
#include "core/residual_transition_hip.hpp"
#include "core/short_convolution_residual_hip.hpp"
#include "exec/hip_decode_small_ops.hpp"
#include "inkling2_mini_attention_hip.hpp"
#include "inkling2_mini_attention_prepare_hip.hpp"
#include "inkling2_mini_moe_hip.hpp"
#include "strix/dist/cooperative_decode.hpp"
#include "moe_core/hip_grouped_round_receipt.hpp"
#else
#include "attn_core/prepared_gqa_residual.hpp"
#include "cuda/core/mix_cuda_read_norm.cuh"
#include "exec/cuda_decode_residual_fusion.hpp"
#include "serve/resident_attention_split.hpp"
#include "inkling2_mini_attention_cuda.hpp"
#include "cuda/core/dense/bf16_rows_tail.hpp"
#include "cuda/core/dense/controller_block_cuda.hpp"
#include "inkling2_mini_attention_prepare_cuda.hpp"
#include "inkling2_mini_moe_cuda.hpp"
#endif
#include "strix/exec/step_lanes.hpp"
#include "strix/dist/lockstep_hybrid.hpp"
#include "strix/exec/width_graphs.hpp"

namespace strix::inkling2 {

using serve::ResidentCohortLanes;
using serve::kResidentLaneKeys;
using serve::kResidentLaneValues;
using serve::kResidentLaneHistory;
using serve::kResidentLaneTape;
using serve::kResidentLaneDraftTaps;

namespace mini_gpu = device::native;

class MiniForwardBackend {
public:
#if defined(__HIPCC__)
    using Projection = MiniHipDenseProjection;
    using Moe = MiniHipMoeBackend;
    [[nodiscard]] mini_grouped::SparsePretile cooperative_pretile(unsigned layer) const {
        return sparse_pretile_ ? sparse_pretile_->view(layer) : mini_grouped::SparsePretile{};
    }
    void set_cooperative_slots(dist::coop::SlotHook* hook) {
        if (hook && programs_.step_graphs() && !programs_.pair_graphs())
            throw std::logic_error("cooperative slots require eager or paired execution");
        if (programs_.pair_graphs() && hook != cooperative_slots_) programs_.invalidate_step_graph();
        cooperative_slots_ = hook;
    }
    void set_attention_columns(dist::lockstep::Bf16Columns* join, bool split_kv) {
        if (join && !programs_.pair_graphs()) throw std::logic_error("column split requires paired replay");
        if (programs_.pair_graphs()) programs_.invalidate_step_graph();
        attention_columns_ = join;
        split_kv_ = split_kv;
    }
#else
    using Projection = MiniCudaDenseProjection;
    using Moe = MiniCudaMoeBackend;
#endif
    using Programs = serve::ResidentForwardPrograms<MiniForwardBackend>;
    [[nodiscard]] Programs& programs() noexcept { return programs_; }
    [[nodiscard]] const Programs& programs() const noexcept { return programs_; }

    using Tile = moe_core::device_grouped::TileRows;
    using Planner = moe_core::device_grouped::Planner<kExperts, kExpertsPerToken>;

    static weight::RowPitchRule resident_row_pitch_rule() {
        const auto device = mini_gpu::current_device();
#if defined(__HIPCC__)
        hipDeviceProp_t properties{};
        mini_gpu::check(hipGetDeviceProperties(&properties, device), "read HIP device properties");
        const std::string_view target(properties.gcnArchName);
        const auto arch = target.substr(0, target.find(':'));
        if (arch != "gfx1151" && arch != "gfx1150" && arch != "gfx1100" &&
            arch != "gfx1101" && arch != "gfx1102")
            throw std::runtime_error("Inkling 2 Mini: selected HIP device lacks the admitted BF16 WMMA path");
        return weight::row_pitch_rule_for_arch(arch);
#else
        int major{};
        mini_gpu::check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "read CUDA architecture");
        if (major < 9)
            throw std::runtime_error("Inkling 2 Mini: shared CUDA runtime requires SM90 or newer");
        return {};
#endif
    }

    static bool admits_chunk_rows(unsigned rows) noexcept {
        const auto tiles = moe_core::device_grouped::tile_bound(rows, kExpertsPerToken, kExperts, Moe::rows_per_tile);
        return rows != 0U && rows <= 65535U && tiles <= moe_core::grouped_microscaled::kMaxTiles;
    }

    static unsigned checked_chunk_rows(unsigned rows) {
        if (!admits_chunk_rows(rows)) throw std::invalid_argument("Inkling 2 Mini: unsupported device chunk size");
        return rows;
    }

    static constexpr bool default_step_graphs = Programs::default_step_graphs;
    [[nodiscard]] static bool resolve_step_graphs(bool resident_requested = false, kv::Form form = kv::Form::bf16,
                                                  bool paged_window_supported = false) {
        return Programs::resolve_step_graphs(resident_requested, form, paged_window_supported);
    }

    static constexpr bool kBackendHip =
#if defined(__HIPCC__)
        true;
#else
        false;
#endif

    MiniForwardBackend(const MiniResidentWeights& weights, unsigned max_rows, mini_gpu::Stream stream,
                        bool packed_decode = false, bool step_graphs = default_step_graphs, bool cohort_rows = false,
                        core::LowBitArithmetic lowbit_arithmetic = kMiniLowBitArithmetic,
                        unsigned verify_limit = kMiniMaxVerifyRows,
                        std::function<void(unsigned)> cold_load = {})

        : weights_(weights), stream_(stream), max_rows_(checked_chunk_rows(max_rows)), packed_decode_(packed_decode),
          cohort_rows_(mini_packed_cohort_rows(kBackendHip, packed_decode, cohort_rows)),
          lowbit_arithmetic_(lowbit_arithmetic), cold_load_(std::move(cold_load)),
          // CUDA: room for the 64-row plan panels when STRIX_MOE_CUDA_PLAN_TILE is on (grouped_plan_tile.hpp).
          tiles_(kBackendHip ? moe_core::device_grouped::tile_bound(max_rows_, kExpertsPerToken, kExperts, Moe::rows_per_tile)
                             : moe_core::grouped_plan_tile::tile_capacity(moe_core::grouped_plan_tile::process_mode(),
                                                                         max_rows_, kExpertsPerToken, kExperts,
                                                                         Moe::rows_per_tile)),
          controller_(std::max(mini_controller_elements(max_rows_), kMiniStepControllerElements)), attention_(attention_elements(max_rows_)),
#if defined(__HIPCC__)
          attention_partials_(attn_core::dense::step_lane_workspace_floats(max_rows_, kQueryHeads, kHeadWidth)),
          sp4_split_k_partials_(core::sp4_split_k_workspace_floats(max_rows_,
              2U * core::sp4_projection_panels(kQueryWidth) + 2U * core::sp4_projection_panels(kKvWidth),
              weights.sp4_split_k_units())),
#endif
          lag_weights_(kPhysicalLayers * kMiniConvLayerElements),
          matrices_(kPhysicalLayers * kExperts * (weights.has_alternate_experts() ? 2U : 1U)),
          route_data_(std::make_unique<mini_gpu::Buffer<unsigned>>(route_elements(max_rows_, tiles_))),
          route_floats_(std::size_t{max_rows_} * (kExperts + 2U * kExpertsPerToken)),
          route_scratch_(Planner::scratch_bytes(max_rows_) / sizeof(unsigned)),
          descriptors_(std::make_unique<mini_gpu::Buffer<Tile>>(2U * tiles_)), moe_bf16_(mini_moe_workspace_elements(max_rows_)),
          moe_fp32_(mini_moe_workspace_elements(max_rows_)),
          moe_verify_union_(packed_decode && max_rows_ > 1U && moe_core::microscaled_r1::verify_union_selected()
                                ? 1U : 0U),
#if defined(__HIPCC__)
          moe_activation_(mini_moe_activation_elements(max_rows_)),
#endif
          // Packed decode keeps one route status per routed row: up to verify_limit verify rows, or, with packed
          // cohort rows (the served route lever; every packed CUDA decoder), a cohort decode pass of up to max_rows_ lanes.
          flags_((1U + (packed_decode ? (mini_packed_cohort_rows(kBackendHip, packed_decode, cohort_rows)
                                             ? max_rows_ : std::min(max_rows_, verify_limit)) : 1U)) * kLogicalVisits),
          zero_padding_(kHeadWidth), programs_(*this, stream_, step_graphs) {
#if !defined(__HIPCC__)
        if (const char* enable = strix::envcfg::text("STRIX_INKLING_K1BIND"); enable && std::string_view(enable) == "1") {
            int units = 0;
            check(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, mini_gpu::current_device()));
            if (units <= 0) throw std::runtime_error("Inkling 2 Mini: invalid CUDA SM count");
            rows_profile_.emplace();
            rows_profile_->units = static_cast<unsigned>(units);
        }
        if (max_rows_ > cuda_core::kMaxShortRows) {
            big_context_.reset(cuda_core::dense_big_ctx_create());
            if (!big_context_) throw std::runtime_error("Inkling 2 Mini: could not allocate CUDA dense context");
            // Row-scaled device workspaces (cudaMalloc): an out-of-memory refusal is the typed device allocation
            // failure, as for the Buffer members above (the implicit chunk's pressure fallback keys on it).
            mini_gpu::check_device_allocation(
                cuda_core::dense_big_reserve(max_rows_, 2U * kHiddenWidth, 0U, 3, big_context_.get()),
                "Inkling 2 Mini: reserve CUDA dense rows");
        }
#endif
#if defined(__HIPCC__)
        // ReadoutTail's block counter starts at zero; every launch returns it to zero.
        check(hipMemset(tail_readout_counter_.data(), 0, sizeof(unsigned)));
        // The split residual schedule's counter starts at zero; every launch returns it to zero.
        check(hipMemset(residual_split_counter_.data(), 0, sizeof(unsigned)));
        // The step epilogue's split-merge counters (one per KV head) start at zero; every launch returns them to zero.
        check(hipMemset(step_merge_tickets_.data(), 0, sizeof(unsigned) * kKvHeads));
#endif
        try {
            for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
                const auto matrices = weights_.experts(layer);
                mini_gpu::copy(matrices_.data() + layer * kExperts, matrices.data(), matrices.size_bytes(),
                              mini_gpu::host_to_device, stream_);
                if (weights_.has_alternate_experts()) {
                    const auto alternate = weights_.experts(layer, true);
                    mini_gpu::copy(matrices_.data() + (kPhysicalLayers + layer) * kExperts,
                                  alternate.data(), alternate.size_bytes(), mini_gpu::host_to_device, stream_);
                }
            }
            check(bind_mini_convolution_weights(weights_, lag_weights_.data(), stream_));
            mini_gpu::clear(zero_padding_.data(), zero_padding_.span().size_bytes(), stream_);
#if !defined(__HIPCC__)
            // The persistent visit kernel's barrier words start at zero; every launch returns them to zero.
            mini_gpu::clear(visit_barrier_.data(), visit_barrier_.span().size_bytes(), stream_);
#endif
#if defined(__HIPCC__)
            // The one-launch controller site's counters start at zero; every launch returns them to zero.
            mini_gpu::clear(controller_site_counters_.data(), controller_site_counters_.span().size_bytes(), stream_);
#endif
            start_chunk(0U, MiniAppendKind::prefill);
            mini_gpu::synchronize(stream_);
        } catch (...) {
            // A previously enqueued copy may still borrow descriptor storage.
            try { mini_gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }

    void bind_tensor_weights(const MiniTargetTensorWeights& images, serve::ResidentAttentionWeightPolicy policy) {
        tensor_weights_ = &images;
        attention_weights_.bind(policy);
    }
    [[nodiscard]] mini_gpu::Stream stream() const { return stream_; }
#if !defined(__HIPCC__)
    // The attention linears' backend (what attention() prepares with): the operand class the staged attention weights'
    // certificate declares, on this backend's stream and dense context. `planes_report` observes each dispatch.
    [[nodiscard]] detail::MiniPreparedCudaBackend attention_operand_backend(int* planes_report = nullptr) const {
        const auto route = cuda_dense_rows();
        return detail::mini_attention_backend(stream_, big_context_.get(), weights_.attention_certificate(),
                                              planes_report, nullptr, route, cuda_rows_profile(route));
    }
#endif
#if !defined(__HIPCC__)
    struct StepProgramBuffers {
        unsigned max_rows;
        bool packed_decode;
        std::span<float> controller, attention;
        const float* lag_weights;
        std::span<const MiniMoeExpert> matrices;
        unsigned* route_ids;
        float* route_logits;
        float* route_weights;
        std::uint16_t* expert_activation;
        std::span<unsigned> flags;
    };

    [[nodiscard]] StepProgramBuffers step_program_buffers() noexcept {
        return {max_rows_, packed_decode_, controller_.span(), attention_.span(), lag_weights_.data(),
                matrices_.span(), route_data_->data(), route_floats_.data(),
                route_floats_.data() + std::size_t{max_rows_} * kExperts, moe_bf16_.data(), flags_.span()};
    }
    [[nodiscard]] const device::Profile* step_projection_profile() const noexcept {
        return rows_profile_ ? &*rows_profile_ : nullptr;
    }
#endif
    void check(mini_gpu::Status status) const {
#if !defined(__HIPCC__)
        if (status != cudaSuccess) {
            visit_barrier_stale_ = true;
            // A failed stage inside an open controller site: nothing stays held (a later layer_input outside a
            // batch would otherwise take a slice and its tail would never launch).
            cuda_controller_site_.open = false;
            cuda_controller_site_.held = {};
            cuda_controller_site_.slices = 0U;
            held_layer_input_ = {};  // never launched: the failed chunk is abandoned
        }
#endif
        mini_gpu::check(status, "Inkling 2 Mini stage");
    }
    void set_gate_route_tap(strix::moe::RouteTap* tap) {
        programs_.invalidate_step_graph();
        programs_.invalidate_width_graphs();
        gate_route_tap_ = tap;
    }
    // Calibration input statistics (strix/weight/calib_moments.hpp, off when null): every eager chunk run while a
    // registered calibration window is open hands its attention / output-projection / head input rows to the set,
    // attributed to that window (host-synchronous; step graphs stay off). Rows outside an open window (for example
    // decode steps of generated tokens) belong to no declared window and are not captured.
    void set_calibration_moments(weight::calib::MomentSet* moments) {
        programs_.invalidate_step_graph();
        programs_.invalidate_width_graphs();
        calibration_ = moments;
        calibration_window_.reset();
    }
    void set_expert_calibration(weight::calib::MomentSet* moments) {
        set_calibration_moments(moments);
        expert_calibration_ = moments != nullptr;
    }
    void set_calibration_window(std::optional<std::size_t> window) { calibration_window_ = window; }
    [[nodiscard]] weight::calib::MomentSet* calibration_moments() const noexcept {
        return calibration_window_ && !expert_calibration_ ? calibration_ : nullptr;
    }
    void capture_calibration(const float* rows_device, std::size_t rows, std::span<weight::calib::InputMoments* const> targets) {
        if (!calibration_ || !calibration_window_ || targets.empty() || rows == 0U) return;
        const std::size_t width = targets.front()->width;
        calibration_rows_.resize(rows * width);
        mini_gpu::copy(calibration_rows_.data(), rows_device, calibration_rows_.size() * sizeof(float), mini_gpu::device_to_host,
                       stream_);
        mini_gpu::synchronize(stream_);
        calibration_->add(*calibration_window_, targets, calibration_rows_.data(), rows);
    }
    void set_gate_order_null(bool enabled) {
        programs_.invalidate_step_graph();
        programs_.invalidate_width_graphs();
        gate_order_null_ = enabled;
        null_applications_ = 0;
    }
    [[nodiscard]] std::uint64_t gate_null_applications() const { return null_applications_; }
    // Resolved prepared-attention round fold (mini_prepared_round_fold): admitted on the qualified HIP target
    // (mini_prepared_round_fold_admitted), declined on any other target and on CUDA, whose preparation has no fold. Set
    // once after construction; a captured step graph made under another effective setting is dropped. Returns the
    // effective state (false = off or declined); every entry point reports that, never the request.
    bool set_prepared_round_fold(bool selected) {
        bool effective = false;
#if defined(__HIPCC__)
        if (selected) {
            hipDeviceProp_t properties{};
            mini_gpu::check(hipGetDeviceProperties(&properties, mini_gpu::current_device()), "read HIP device properties");
            const std::string_view target(properties.gcnArchName);
            effective = mini_prepared_round_fold_admitted(true, target.substr(0, target.find(':')));
        }
        if (effective != prepared_round_fold_) {
            programs_.invalidate_step_graph();
            programs_.invalidate_width_graphs();
            prepared_round_fold_ = effective;
        }
#else
        static_cast<void>(selected);
#endif
        return effective;
    }

#if defined(__HIPCC__)
    bool bind_hip_attention_profile(profile::Name tier, serve::ResidentArithmeticPolicy arithmetic = {},
                                    std::string_view unset = "0", std::size_t slots = 1U) {
        hip_attention_wmma_ = attn_core::dense::packed_decode::resolve_hip_decode_wmma(tier, arithmetic, unset);
        if (hip_attention_wmma_.fp8_rows && slots > 1U)
            throw std::invalid_argument(
                "Inkling 2 Mini: STRIX_HIP_DECODE_FP8_RING=1 is one-lane only (slots=" +
                std::to_string(slots) + "); pass --slots 1 or set STRIX_HIP_DECODE_FP8_RING=0");
        return hip_attention_wmma_.enabled;
    }
    [[nodiscard]] std::string_view hip_decode_wmma_identity(kv::Form form) const {
        return hip_attention_wmma_.admits(form) && attn_core::dense::packed_hip_decode_attention_enabled()
            ? hip_attention_wmma_.active_identity() : "off";
    }
#else
    void set_packed_paged_attention_split(bool selected) {
        packed_paged_attention_.configure(selected, kQueryHeads, kHeadWidth);
    }

    // paged_kv: this decoder's K/V is paged (the packed request-tile plan has no paged consumer).
    void bind_cuda_decode_attention(serve::ResidentCudaDecodeAttention choice, bool supported_kv, bool paged_kv,
                                    unsigned mixed_rows, unsigned context) {
        cuda_decode_lanes_ = choice.layout;
        programs_.set_decode_attention_planning(step_attention_split_.configure(
            serve::plan_resident_cuda_decode_attention(supported_kv, paged_kv, choice, mixed_rows, context),
            kQueryHeads, kHeadWidth));
    }
    [[nodiscard]] bool resident_paged_row_split() const noexcept { return step_attention_split_.row_split(); }
#endif

    // Lever inkling2-mini-attn-projected-bias@1 (bit-identical to the image route): single multi-row prompt chunks project the
    // relative bias inside the flash. Every entry point (gate, generation CLI, step program, server) passes the resolved value;
    // HIP ignores it (its projected route is selected by its own binding).
    void set_attention_projected_bias(bool enabled) {
#if defined(__HIPCC__)
        static_cast<void>(enabled);
#else
        attention_projected_bias_ = enabled;
#endif
    }
    // CUDA projected-bias attention submissions so far (0 on HIP and with the lever off): what a test observes to tell the
    // projected route from the image route, whose bits are equal.
    [[nodiscard]] std::uint64_t projected_attention_dispatches() const {
#if defined(__HIPCC__)
        return 0U;
#else
        return projected_dispatches_;
#endif
    }

    // FAST W4A4 expert lever (inkling2-mini-moe-w4a4@1): multi-row prefill chunks run admitted NVFP4 expert layers through
    // the shared grouped W4A4 operand class. The NVFP4 image of the assignment rows is allocated only when the lever is on.
    // `activations` is the shared operand class the lever value selects (moe_core/grouped_w4a4.hpp: nvfp4 = nearest@1 scale
    // rule, nvfp4_mse = mse@1, nvfp4_mse_gate_up = mse@1 gate-up with the down projection on BF16 activations,
    // nvfp4_mse_r2_gate_up / nvfp4_mse_r2 = two-term activations on gate-up / on both projections, nvfp4_r2 = two nearest@1
    // terms on both projections).
    // bf16 = lever off. Every entry point (gate, generation CLI, step program, server) passes the resolved class.
    // Bound before any step or window program is captured.
    void set_route_prune(bool selected) {
        require_mini_route_prune_decode(selected, packed_decode_);
        route_prune_ = selected;
    }
    // Resolved K-split router projection (FAST/TURBO lever kMiniRouteKsplit; HIP fused router only). Bound before any
    // step or window program is captured.
    void set_route_ksplit(bool selected) noexcept { route_ksplit_ = selected; }

    // HIP: the rotated integer class (Activations::iu4_rot, moe_core/grouped_iu4a4.hpp, grouped-iu4a4-rot-v1): every layer
    // whose experts pass admission gets a rotated image of both projections here (load time; ~13 GB at Inkling 2 Mini
    // shapes) and multi-row prefill chunks run it; the NVFP4 classes are CUDA values (ignored). CUDA declines iu4_rot.
    void set_integer_projection(MiniIntegerSelection selection, lowprec::Tier tier) {
        if (weights_.affine_experts() && (selection.moe(MiniAppendKind::prefill) != MiniIntegerMode::off ||
                                         selection.moe(MiniAppendKind::decode) != MiniIntegerMode::off))
            throw std::invalid_argument("Inkling 2 Mini: affine4 expert banks cannot bind integer expert projections");
        if (selection.active()) integer_.emplace(selection, tier, weights_, matrices_.data(), max_rows_, stream_);
#if defined(__HIPCC__)
        force_wide_verify_ = core::fma_rows::wide_bf16_verify_candidate(tier);
#else
        cuda_small_moe_union_ = moe_core::expert_batch_decode::cuda_small_union_selected(tier);
        bind_route_fold(tier);
#endif
    }

    // Lever moe-route-fold: FAST / TURBO by request, never the EXACT tier. Bound at the tier binding, so a run that
    // selects no integer projection (set_integer_projection skipped) still honours STRIX_MOE_ROUTE_FOLD.
    void bind_route_fold([[maybe_unused]] lowprec::Tier tier) {
#if !defined(__HIPCC__)
        moe_route_fold_ = exec::visit_cut::route_fold_admitted(exec::visit_cut::route_fold_requested(),
                                                               tier == lowprec::Tier::exact);
#endif
    }

    [[nodiscard]] bool integer_prefill() const {
        return integer_ && (integer_->dense_active(MiniAppendKind::prefill) || integer_->moe_active(MiniAppendKind::prefill));
    }

    void set_prompt_fp8_attention(bool selected) {
#if defined(__HIPCC__)
        if (selected) throw std::invalid_argument("STRIX_INK_PREFILL_FP8=attn requires CUDA sm120");
#else
        if (selected && !prompt_fp8_attention_) {
            require_prompt_fp8_attention();
            if (integer_ && integer_->dense_active(MiniAppendKind::prefill))
                throw std::invalid_argument("FP8 attention and integer dense prefill are exclusive");
            if (!prompt_fp8_ || !prompt_fp8_->full_attention) build_prompt_fp8(true);
        }
        prompt_fp8_attention_ = selected;
#endif
    }

    [[nodiscard]] auto prompt_expert_operands(moe_core::grouped_w4a4::Activations requested) const noexcept {
#if defined(__HIPCC__)
        return mini_grouped::hip_prompt_expert_operands(requested,
            !weights_.narrow_experts() && !weights_.sp3_experts() && !weights_.affine_experts());
#else
        return requested;
#endif
    }

    [[nodiscard]] bool supports_repacked_prefill_groups() const {
#if defined(__HIPCC__)
        return stable_weights() && weights_.narrow_experts() &&
            mini_grouped::hip_repacked_prefill_rows_invariant(weights_.expert_format(0U),
                hip::arch::detail::current_device_caps().arch);
#else
        return stable_weights() && weights_.narrow_experts() &&
            mini_grouped::cuda_repacked_prefill_rows_invariant(weights_.expert_format(0U));
#endif
    }

    void set_moe_w4a4(moe_core::grouped_w4a4::Activations activations) {
        if (integer_ && integer_->moe_active(MiniAppendKind::prefill))
            activations = moe_core::grouped_w4a4::Activations::bf16;
        // Admission for this build's backend: a class the backend cannot run is refused (CUDA: the W4A4 classes; HIP: iu4_rot).
        static_cast<void>(admit_mini_moe_w4a4(activations, kMiniBuildBackend));
#if defined(__HIPCC__)
        // Images are built on the first iu4 selection and kept; each selection (per prompt under the ladder) turns the
        // class on or off for the chunks that follow. Narrow (NVFP4-transcoded) experts keep the BF16 tile: the images
        // are built from the checkpoint's own matrices.
        const bool iu4 = prompt_expert_operands(activations) == moe_core::grouped_w4a4::Activations::iu4_rot;
        if (iu4 && !moe_iu4_) {
            hipDeviceProp_t properties{};
            check(hipGetDeviceProperties(&properties, mini_gpu::current_device()));
            const auto caps = lowprec::capabilities(lowprec::device_for_gfx(properties.gcnArchName));
            if (!lowprec::has_prefill_gemm(lowprec::PrefillGemm::grouped_iu4a4, caps))
                throw std::invalid_argument("no native grouped IU4A4 prefill body on this device");
            // Selected through the shared expert GEMM table (STRIX_MOE_EXPERT_GEMM=w4a4): the model's a4_policy gives the
            // weight rule and the layers that keep the BF16 tile. The model's own switch keeps its v1 image.
            namespace gemm = moe_core::expert_gemm;
            const bool table = gemm::override_from_env() == gemm::Override::w4a4 &&
                gemm::select(gemm::ExpertWeights::nvfp4, caps, kMiniPolicyPrefillRows, gemm::Tier::fast, gemm::Override::w4a4) ==
                    gemm::Body::grouped_iu4a4;
            build_iu4_images(table);
        }
        iu4_on_ = iu4 && moe_iu4_;
#else
        namespace grouped = moe_core::grouped_w4a4;
        const bool mx = grouped::uses_mxfp8(activations);
        if (mx) {
            require_prompt_fp8_attention();
            if (activations == grouped::Activations::mxfp8 && weights_.narrow_experts())
                throw std::invalid_argument("MXFP8 activation requires checkpoint experts or the NVFP4 r2 arm");
        }
        const bool enabled = mx || moe_core::grouped_w4a4::w4a4_gate_up(activations);
        if (enabled) {
            const auto caps = mini_integer::device_caps();
            if (!mini_grouped::CudaBackend::native_mxfp8_supported())
                throw std::invalid_argument("Inkling 2 Mini: block-scaled expert projection requires native SM120 support");
            const auto body = mx ? lowprec::PrefillGemm::grouped_mxfp8 : lowprec::PrefillGemm::grouped_nvfp4;
            if (!lowprec::has_prefill_gemm(body, caps))
                throw std::invalid_argument("no native grouped low-precision prefill body on this CUDA device");
            std::array<bool, kPhysicalLayers> admitted{};
            for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
                const auto experts = weights_.experts(layer);
                const auto format = weights_.expert_format(layer);
                const auto kind = grouped::for_weight_format(activations, format);
                const bool mx_layer = kind == grouped::Activations::mxfp8;
                const bool supported = lowprec::supports_moe_projection(caps, {format, lowprec::MoeProjectionBody::block_scaled});
                const bool fits_nvfp4 = grouped::w4a4_gate_up(kind) && (weights_.narrow_experts()
                    ? mini_grouped::admit_w4a4<MiniMoeNarrowConfig>(layer, experts)
                    : mini_grouped::admit_w4a4<MiniMoeConfig>(layer, experts));
                admitted[layer] = supported && (mx_layer ? mini_grouped::admit_mxfp8<MiniMoeConfig>(layer, experts)
                                                         : fits_nvfp4);
                if (mx_layer && !admitted[layer])
                    throw std::invalid_argument("Inkling 2 Mini: MXFP8 expert bank does not fit the prefill tile");
            }
            const auto bytes = mini_moe_nvfp4_image_bytes(max_rows_, activations);
            std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> image;
            if (!moe_nvfp4_ || moe_nvfp4_->span().size() < bytes)
                image = std::make_unique<mini_gpu::Buffer<std::uint8_t>>(bytes);
            if (mx && !prompt_fp8_) build_prompt_fp8(false);
            if (image) moe_nvfp4_ = std::move(image);
            moe_w4a4_layer_ = admitted;
        }
        moe_w4a4_ = enabled;
        moe_w4a4_class_ = activations;
        // moeport B (wave4/merge/moeport-SPEC.md 3.5): with an NVFP4 W4A4 class bound, CUDA FAST decode / verify rows run
        // the same grouped block-scaled body (m16n8k64 mxf4nvf4, small-M tile policy of sm120/grouped_w4a4_layout.hpp)
        // instead of the scalar rows launch. Same refusals as the explicit image; EXACT never binds a W4A4 class.
        // The body comes from the shared expert GEMM table (moe_core/expert_gemm_select.hpp) for the decode / verify
        // regime: NVFP4 (W4A4) and MXFP8 (coda) x sm_120 x small-M / mid.
        // The shared dispatch picks the body per launch (expert_small_m::selected); this adapter only
        // binds the block-scaled image (same admission predicate as the explicit switch) and reserves the arena.
        if (enabled && w4a4_decode_rows_selected(mx) && !moe_decode_image_ &&
            mini_grouped::block_scaled_decode_refusal(block_scaled_decode_request()) == nullptr) {
            enable_block_scaled_moe_decode();
            narrow_decode_expert_tiles_ = true;
            reserve_small_m_arena();
        }
#endif
    }

#if !defined(__HIPCC__)
    [[nodiscard]] bool w4a4_decode_rows_selected(bool mxfp8_bank) const {
        namespace gemm = moe_core::expert_gemm;
        return gemm::select(mxfp8_bank ? gemm::ExpertWeights::mxfp8 : gemm::ExpertWeights::nvfp4,
                   mini_integer::device_caps(), moe_core::microscaled_r1::kMaxLaunchRows,
                   expert_gemm_turbo_ ? gemm::Tier::turbo : gemm::Tier::fast, gemm::override_from_env()) != gemm::Body::incumbent;
    }
    [[nodiscard]] mini_grouped::BlockScaledDecodeRequest block_scaled_decode_request() const {
        return {lowprec::block_scaled_decode_capability(mini_integer::device_caps()).available() &&
                    mini_grouped::CudaBackend::native_mxfp8_supported(),
                wide_expert_batch_decode_.min_rows != 0U, route_prune_,
                integer_ && integer_->moe_active(MiniAppendKind::decode)};
    }
    // Arena of the shared small-M decode / verify path (moe_core/expert_small_m.hpp), sized for this decoder's launch rows.
    void reserve_small_m_arena() {
        if (small_m_arena_ || !moe_decode_image_) return;
        namespace gemm = moe_core::expert_gemm;
        const bool fused = expert_gemm_turbo_ && !gemm::fused_policy_identity(gemm::override_from_env()).empty();
        const auto bytes = moe_core::expert_small_m::bytes(max_rows_, kExpertsPerToken, kExperts, MiniMoeConfig::hidden,
                                                           MiniMoeConfig::intermediate, fused);
        if (bytes == 0U) return;
        small_m_arena_ = std::make_unique<mini_gpu::Buffer<std::uint8_t>>(bytes);
        programs_.reset_step_graph();
        std::fprintf(stderr, "strix-moe-small-m-arena bytes=%zu rows=%u\n", bytes,
                     std::min(max_rows_, moe_core::expert_small_m::kMaxRows));
    }
    [[nodiscard]] moe_core::expert_small_m::Workspace small_m_workspace() const {
        if (!small_m_arena_) return {};
        return {small_m_arena_->span(), mini_integer::device_caps(), small_m_ready_.data(),
                std::min(max_rows_, moe_core::expert_small_m::kMaxRows), expert_gemm_turbo_};
    }
#endif

#if !defined(__HIPCC__)
    [[nodiscard]] moe_core::grouped_w4a4::Activations moe_w4a4_class(unsigned layer) const noexcept {
        namespace grouped = moe_core::grouped_w4a4;
        return moe_w4a4_ && moe_w4a4_layer_[layer]
            ? grouped::for_weight_format(moe_w4a4_class_, weights_.expert_format(layer)) : grouped::Activations::bf16;
    }
#endif

    // True while a W4A4 class is bound (CUDA only; HIP refuses a selected class in set_moe_w4a4).
    [[nodiscard]] bool moe_w4a4_bound() const noexcept {
#if defined(__HIPCC__)
        return false;
#else
        return moe_w4a4_;
#endif
    }

    // Exact down-image lever (inkling2-mini-combine-down-image@1; mini_combine_image resolves it): on the qualified HIP
    // target (mini_combine_image_arch) the grouped MoE down stores a BF16 image the combine reads, with the NaN side-channel
    // word allocated here, zeroed once. Unselected, or on any other target, no word exists and the dispatch keeps the
    // FP32 down rows (null pointer). Returns whether the image route is active. CUDA ignores it.
    // Verify rows lever (MiniResidentDecoder::set_verify_rows): HIP verify windows attend their rows in one lanes launch
    // set. A change retires the verify graphs that were captured with the previous form. CUDA ignores it.
    void set_verify_lanes(bool enabled) noexcept {
#if defined(__HIPCC__)
        if (verify_lanes_ != enabled) programs_.invalidate_window_graphs();
        verify_lanes_ = enabled;
#else
        static_cast<void>(enabled);
#endif
    }
    // A4W4 dense lever (kMiniDenseA4w4; roles = mini_dense_a4w4 bits, 0 = off): HIP builds a rotated image of every
    // covered attention call of every layer on the first selection of a role set (from the resident BF16 weights; a
    // compact resident load has none and declines) and multi-row prefill chunks run those calls on it. Turning the
    // lever off keeps the images available. CUDA declines. True when active.
    bool set_dense_a4w4(unsigned roles) {
#if defined(__HIPCC__)
        if (roles != 0U && roles != a4w4_roles_) {
            a4w4_roles_ = roles;
            build_dense_a4w4(roles);
        }
        a4w4_on_ = roles != 0U && !a4w4_images_.empty();
        return a4w4_on_;
#else
        static_cast<void>(roles);
        return false;
#endif
    }

    [[nodiscard]] bool dense_a4w4_selected() const noexcept {
#if defined(__HIPCC__)
        return a4w4_on_;
#else
        return false;
#endif
    }

    bool set_combine_image(bool selected) {
#if defined(__HIPCC__)
        if (!selected || moe_nan_seen_) return moe_nan_seen_.has_value();
        hipDeviceProp_t properties{};
        mini_gpu::check(hipGetDeviceProperties(&properties, mini_gpu::current_device()), "read HIP device properties");
        const std::string_view target(properties.gcnArchName);
        if (!mini_combine_image_arch(target.substr(0, target.find(':')))) return false;
        programs_.invalidate_step_graph();
        programs_.invalidate_width_graphs();
        moe_nan_seen_.emplace(1U);
        mini_gpu::clear(moe_nan_seen_->data(), moe_nan_seen_->span().size_bytes(), stream_);
        mini_gpu::synchronize(stream_);
        return true;
#else
        static_cast<void>(selected);
        return false;
#endif
    }

    [[nodiscard]] bool sp4_decode_bound() const noexcept {
        return weights_.bf16_bound() && weights_.compact_head_bound() &&
               weights_.compact_head().storage == weight::kSP4TWeightStorage;
    }

    [[nodiscard]] bool cuda_sp4_decode_bound() const noexcept {
        return !kBackendHip && weights_.compact() && sp4_decode_bound();
    }

    [[nodiscard]] bool lowbit_applies(MiniAppendKind kind, unsigned rows,
                                      unsigned decode_cohort_width = 0U) const noexcept {
        return compact_weight_format(kind, rows, decode_cohort_width) != serve::ResidentCompactWeights::incumbent;
    }

    [[nodiscard]] serve::ResidentCompactWeights compact_weight_format(MiniAppendKind kind, unsigned rows,
        unsigned decode_cohort_width = 0U) const noexcept {
        static_assert(kMiniWideVerifyRows <= kMiniLowBitStepBand);
        bool fixed_sp4 = kBackendHip ? sp4_decode_bound() : cuda_sp4_decode_bound();
        if constexpr (kBackendHip) {
            if (weights_.compact() && weights_.bf16_bound()) {
                // The SP4 gate pack keeps the fixed SP4 accumulator for every row count.
                const auto& gate =
                    weights_.compact_attention(0U).matrix[static_cast<unsigned>(MiniAttentionProjection::output_gate)];
                const auto* compact = std::get_if<weight::ResidentMatrixView>(&gate);
                if (compact && compact->storage == weight::kSP4TWeightStorage) fixed_sp4 = true;
            }
        }
        return serve::resident_compact_weight_pass(weights_.compact() || weights_.compact_head_bound(),
            weights_.bf16_bound(), serve::ResidentCompactWeights::all, fixed_sp4, kind, rows,
            decode_cohort_width, kMiniLowBitStepBand);
    }
    // The current chunk reads the compact roles (attention projections here, the head in the decoder).
    bool select_expert_image(bool alternate) noexcept { return expert_route_.select(alternate); }

    [[nodiscard]] serve::ResidentCompactWeights compact_weight_format() const noexcept { return compact_chunk_; }
    [[nodiscard]] bool lowbit_chunk() const noexcept { return compact_chunk_ != serve::ResidentCompactWeights::incumbent; }
    [[nodiscard]] core::LowBitArithmetic lowbit_arithmetic() const noexcept { return lowbit_arithmetic_; }
    void set_lowbit_arithmetic(core::LowBitArithmetic arithmetic) noexcept {
        if (lowbit_arithmetic_ == arithmetic) return;
        programs_.reset_step_graph();
        lowbit_arithmetic_ = arithmetic;
    }

    void start_chunk(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U, unsigned live_rows = 0U) {
#if !defined(__HIPCC__)
        // A failure this thread's runtime still reports (a graph replay that failed outside check(), any stage of
        // the previous chunk): the next persistent launch zeroes the barrier words first. Best effort on top of
        // the launches' epochs (cuda/core/visit_barrier.cuh), which already keep a launch from counting another
        // launch's arrivals; an open controller site of a chunk that did not finish is dropped too.
        if (cudaPeekAtLastError() != cudaSuccess) visit_barrier_stale_ = true;
        cuda_controller_site_.open = false;
        cuda_controller_site_.held = {};
        held_layer_input_ = {};
#endif
        // Route capture/replay reads or writes host data synchronously. The step graph itself is
        // decided by try_step_graph; the route only picks the row geometry here.
        select_route(rows, kind, decode_cohort_width, live_rows);
        clear_paged_attention();
        clear_flags();
    }

    void prepare_route(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U, unsigned live_rows = 0U) {
        select_route(rows, kind, decode_cohort_width, live_rows);
    }

#if defined(__HIPCC__)
    void bind_stage_program_flags(std::span<unsigned> flags) noexcept { stage_program_flags_ = flags; }
    [[nodiscard]] std::size_t stage_program_flag_capacity() { return flags_.span().size(); }
    void bind_stage_program_arithmetic(core::LowBitArithmetic arithmetic) noexcept { lowbit_arithmetic_ = arithmetic; }
    [[nodiscard]] bool stage_programs_supported() const noexcept { return host_taps_off() && stable_weights(); }
    [[nodiscard]] bool stage_program_rows_supported(unsigned rows) const noexcept { return rows != 1U || !bank_batch_; }
#endif

    // Bind resident expert images and resize the shared CSR arena at startup.
    // kv_reserve_bytes: what the KV/slot plan still needs after the pretile image (serve binding).
    void set_wide_expert_batch_decode(lowprec::ExpertBatchDecodeCapability caps,
        [[maybe_unused]] std::uint64_t kv_reserve_bytes = 0U, [[maybe_unused]] std::uint64_t device_budget = 0U) {
#if defined(__HIPCC__)
        const auto bank = [this](unsigned image) -> std::span<const MiniMoeExpert> {
            const unsigned layer = image % kPhysicalLayers;
            const bool alternate = image >= kPhysicalLayers;
            if (weights_.expert_format(layer, alternate) != weight::microscaled::MatrixFormat::nvfp4)
                return {};
            return weights_.experts(layer, alternate);
        };
        // SP3 format trait of the short program (STRIX_HIP_MOE_SP3_SHORT): SP3 banks get the SP3 N128 image instead.
        const bool sp3_image = weights_.sp3_experts() && moe_core::grouped_microscaled::register_wmma::sp3_short_enabled();
        const auto image_format = sp3_image ? weight::microscaled::MatrixFormat::sp3 : weight::microscaled::MatrixFormat::nvfp4;
        const auto image_bank = [this, image_format](unsigned image) -> std::span<const MiniMoeExpert> {
            const unsigned layer = image % kPhysicalLayers;
            const bool alternate = image >= kPhysicalLayers;
            if (weights_.expert_format(layer, alternate) != image_format) return {};
            return weights_.experts(layer, alternate);
        };
        const unsigned banks = kPhysicalLayers * (weights_.has_alternate_experts() ? 2U : 1U);
        if (!register_scales_ && mini_grouped::needs_register_scales(caps))
            register_scales_.emplace(banks, bank, stream_);
        // Binding: the shared FAST default resolver decides the pretile image once, from memory, at load. The image is
        // sized for the wide program it is planned for or for the TURBO FP16 trait.
        bool pretile_budgeted = true;  // false only when this decoder's memory verdict refused the image
        const bool lazy_budget = device::served_kv_lazy();
        if (caps.min_rows != 0U && !caps.register_wmma) {
            serve::HipGroupedMoeInputs in;
            in.explicit_pretile = serve::explicit_switch(envcfg::text(serve::kHipPretileSwitch.data()));
            in.pretile_bytes = moe_core::grouped_dispatch::SparsePretileBank::resident_bytes(
                banks, image_bank, kExperts,
                sp3_image || caps.uses_hip_fp16() || moe_core::grouped_microscaled::register_wmma::wide_pretile_planned(),
                image_format);
            in.reserve_bytes = kv_reserve_bytes;
            const auto memory = mini_gpu::memory_info();
            in.lazy_budget = lazy_budget;
            in.free_bytes = lazy_budget ? serve::resident_device_free(memory.free, memory.total, device_budget)
                                        : memory.free;
            const auto binding = serve::bind_hip_pretile_budget(in);
            // Kept from def3g: the kernels read the bound image, which no longer fits this candidate: refuse it as
            // a device allocation failure so the chunk ladder tries fewer rows (never a stale memory verdict).
            if (binding.bound_image_refused())
                throw DeviceAllocationError("hip sparse pretile: bound image no longer admitted by memory", 2);
            const auto& decision = binding.decision;
            pretile_budgeted = decision.pretile;
            // OFF prints the receipt only when this candidate agrees with the process identity (def3g).
            if (lazy_budget || binding.rebound.agrees)
                serve::report_hip_moe_default(decision, serve::kHipPretileSwitch,
                                              in.explicit_pretile == 0 ? "0" : "memory-admitted-default",
                                              profile::DeclineOrigin::memory, std::cerr,
                                              std::string("pretile_wide=") +
                                                  (moe_core::grouped_microscaled::register_wmma::wide_pretile_enabled() ? "1" : "0") +
                                                  " short_wmma=" +
                                                  (moe_core::grouped_microscaled::register_wmma::short_wmma_enabled() ? "1" : "0"));
        }
        // Lazy: a refused image is never allocated. OFF: the eager incumbent's process-identity rule alone.
        if ((pretile_budgeted || !lazy_budget) && !sparse_pretile_ &&
            (mini_grouped::needs_sparse_pretile(caps, stable_weights()) || (sp3_image && stable_weights())))
            sparse_pretile_.emplace(banks, image_bank, matrices_.span(), kExperts, stream_,
                                    sp3_image || mini_grouped::uses_wide_pretile(caps), image_format);
        caps = mini_grouped::bind_resident_fp16_pretile(caps, sparse_pretile_ ? &*sparse_pretile_ : nullptr,
                                                      banks, std::cerr);
        const auto capacity = mini_grouped::pretile_tile_capacity(max_rows_, kExpertsPerToken, kExperts,
                                                                  sparse_pretile_.has_value(), caps);
        // Serve setup binds capacity before a caller borrows StepProgramBuffers.
        // Graph invalidation cannot refresh an already returned route_ids pointer.
        if (capacity > tiles_) {
            auto routes = std::make_unique<mini_gpu::Buffer<unsigned>>(route_elements(max_rows_, capacity));
            auto descriptors = std::make_unique<mini_gpu::Buffer<Tile>>(2U * capacity);
            mini_gpu::synchronize(stream_);
            programs_.invalidate_step_graph();
            programs_.invalidate_width_graphs();
            route_data_ = std::move(routes);
            descriptors_ = std::move(descriptors);
            tiles_ = capacity;
        }
#endif
        if (wide_expert_batch_decode_.hip_fp16 != caps.hip_fp16)
            programs_.invalidate_step_graph();
        wide_expert_batch_decode_ = caps;
        programs_.invalidate_width_graphs();
    }

    void bind_narrow_decode_expert_tiles(bool selected) noexcept { narrow_decode_expert_tiles_ = selected; }

    // Binding: what the bound grouped decode runs, for the shared strict receipt (serve and command line).
    [[nodiscard]] serve::HipGroupedMoeReceipt hip_moe_receipt() const {
        serve::HipGroupedMoeReceipt receipt;
        receipt.grouped = wide_expert_batch_decode_.min_rows != 0U;
        receipt.register_wmma = wide_expert_batch_decode_.register_wmma;
        receipt.pretile_decided = serve::hip_pretile_load::enabled();
#if defined(__HIPCC__)
        if (sparse_pretile_) receipt.pretile_bytes = sparse_pretile_->device_bytes();
#endif
        return receipt;
    }

    // The profile tier of the shared expert GEMM table. Bind before enabling the block-scaled image.
    void set_expert_gemm_turbo(bool turbo) noexcept { expert_gemm_turbo_ = turbo; }

    void enable_block_scaled_moe_decode() {
#if defined(__HIPCC__)
        throw std::invalid_argument("STRIX_INK_MOE_BLOCK_SCALED_DECODE requires CUDA SM120");
#else
        if (moe_decode_image_) return;
        const auto caps = lowprec::block_scaled_decode_capability(mini_integer::device_caps());
        if (const char* refusal = mini_grouped::block_scaled_decode_refusal(block_scaled_decode_request()))
            throw std::invalid_argument(std::string("STRIX_INK_MOE_BLOCK_SCALED_DECODE: ") + refusal);
        const auto bank = [this](unsigned layer) { return weights_.experts(layer); };
        const auto format = [this](unsigned layer) { return weights_.expert_format(layer); };
        const auto binding = weights_.narrow_experts()
            ? mini_grouped::bind_block_scaled_decode<MiniMoeNarrowConfig>(caps, max_rows_, bank, format)
            : mini_grouped::bind_block_scaled_decode<MiniMoeConfig>(caps, max_rows_, bank, format);
        if (binding.workspace_bytes == 0U)
            throw std::invalid_argument("block-scaled decode found no eligible expert banks");
        moe_decode_image_ = std::make_unique<mini_gpu::Buffer<std::uint8_t>>(binding.workspace_bytes);
        moe_decode_operands_ = binding.operands;
        small_m_ready_ = binding.small_m_ready;
        if (w4a4_decode_rows_selected(false) || w4a4_decode_rows_selected(true)) reserve_small_m_arena();
        programs_.reset_step_graph();
        const auto policy = mini_expert_gemm_identity(expert_gemm_turbo_);
        const auto identity = policy.empty() ? lowprec::kBlockScaledDecodeIdentity : policy;
        std::fprintf(stderr, "strix-moe-block-scaled-decode %s nvfp4=%u mxfp8=%u workspace=%zu descriptor_capacity=%u\n",
                     identity.data(), binding.nvfp4_layers, binding.mxfp8_layers,
                     binding.workspace_bytes, tiles_);
#endif
    }

    [[nodiscard]] bool packed_decode() const noexcept { return packed_decode_; }

    [[nodiscard]] serve::ResidentDraftProjectionBinding draft_projection_binding() const noexcept {
        return {chunk_kind_, chunk_rows_, route_.packed_moe, wide_served_rows_,
#if defined(__HIPCC__)
                force_wide_verify_
#else
                false
#endif
        };
    }

    [[nodiscard]] serve::ResidentDraftLaunchBinding draft_launch_binding() const noexcept {
#if defined(__HIPCC__)
        return {.dense = static_cast<unsigned>(dense_policy_.hip_fixed_wmma()),
                .packed = route_.packed_moe,
                .wide = dense_policy_.hip_packed_decode(chunk_kind_, route_.packed_moe, wide_served_rows_),
                .forced = force_wide_verify_, .packed_window = programs_.packs_resident_verify_dense()};
#else
        return {.dense = static_cast<unsigned>(cuda_dense_rows())};
#endif
    }

    // Served held-back route on a chunk-invariant backend (CUDA): every prefill row keeps the grouped tile, a one-row
    // prefill chunk included (mini_resident_chunk_route grouped_prefill), so a served prompt row's bits do not depend
    // on the admitted chunk or the pieces. Set once before any append; the command line keeps its one-row route.
    void keep_prefill_grouped() noexcept { grouped_prefill_ = !kBackendHip; }
    [[nodiscard]] bool prefill_grouped() const noexcept { return grouped_prefill_; }
    // HIP fixed WMMA identity: prompt rows on the packed R1 form at every prefill chunk height
    // (mini_resident_chunk_route fixed_prompt_rows); the flags and expert scratch are sized for max_rows_ packed rows
    // only with packed cohort rows, which the route also requires.
    [[nodiscard]] bool fixed_prompt_moe_rows() const noexcept {
#if defined(__HIPCC__)
        return dense_policy_.hip_fixed_wmma() && cohort_rows_;
#else
        return false;
#endif
    }
    // The rotated integer prefill class is selected (images built and on): prompt rows then run a lossy class.
    [[nodiscard]] bool prefill_iu4_selected() const noexcept {
#if defined(__HIPCC__)
        return iu4_on_;
#else
        return false;  // the rotated integer class is a HIP route
#endif
    }

    [[nodiscard]] std::span<const unsigned> resident_verify_flags() { return active_flags(); }

    template <class T>
    void copy(std::span<const T> input, std::span<T> output) { programs_.copy(input, output); }

    void set_wide_served_rows(bool enabled) noexcept { wide_served_rows_ = enabled; }

    void bind_dense_policy(serve::ResidentDensePolicy policy) noexcept { dense_policy_ = policy; }

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections) {
        dense(input, width, rows, projections, stream_);
    }

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections,
               mini_gpu::Stream stream) {
#if defined(__HIPCC__)
        const bool wide_decode = dense_policy_.hip_packed_decode(chunk_kind_, route_.packed_moe, wide_served_rows_);
        const auto policy = dense_policy_.for_dense_pass(chunk_kind_ == serve::ResidentAppendKind::verify);
        check(serve::enqueue_resident_hip_dense(policy, input, width, rows, projections, kVocabulary, stream,
                                               route_.packed_moe, wide_decode, force_wide_verify_,
                                               programs_.packs_resident_verify_dense()));
#else
        const auto route = cuda_dense_rows();
        check(enqueue_mini_cuda_dense_rows(input, width, rows, projections, stream,
                                          cuda_core::DenseArith::mma3, big_context_.get(),
                                          core::Bf16Operand::fp32, nullptr, route, cuda_rows_profile(route)));
#endif
    }

#if !defined(__HIPCC__)
    // The opt-in CUDA schedule uses one plane for declared BF16 operands with certified resident weights.
    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections,
               core::Bf16Operand operand) {
        check(enqueue_controller_dense(weights_.controller_certificate(), input, width, rows, projections, stream_,
                                       big_context_.get(), operand, cuda_dense_rows()).status);
    }

    // Before a drafter's graph records (ResidentDFlashTarget::prepare_dense_capture): the dense context of this
    // stream holds planes for max_rows_ x the widest drafter input and the split table of each width, so the big
    // path never allocates, copies or synchronizes inside a capture. Same kernels, same bits. A failure is
    // reported and left to the capture's eager fallback.
    void prepare_dense_capture(std::span<const unsigned> requested) {
        if (!big_context_) return;
        const auto widths = ::strix::device::capture_dense_widths(requested);
        if (widths.empty()) return;
        auto status = cuda_core::dense_big_reserve(max_rows_, std::max(widths.back(), 2U * kHiddenWidth), 0U, 3,
                                                   big_context_.get());
        if (status == cudaSuccess) status = cuda_core::dense_big_prepare_bf16(widths, *big_context_.get());
        if (status != cudaSuccess) (void)cudaGetLastError();
        std::string list;
        for (const auto width : widths) list += (list.empty() ? "" : ",") + std::to_string(width);
        std::fprintf(stderr, "strix-dense-capture-prep/v1 route=draft widths=%s max_rows=%u reserved_bytes=%llu "
                     "status=%s\n", list.c_str(), max_rows_,
                     static_cast<unsigned long long>(cuda_core::dense_big_reserved_bytes(big_context_.get())),
                     status == cudaSuccess ? "ok" : cudaGetErrorName(status));
    }
#endif

#if defined(__HIPCC__)
    [[nodiscard]] serve::ResidentHipControllerRows controller_rows() const {
        return {dense_policy_, dense_policy_.hip_packed_decode(chunk_kind_, route_.packed_moe, wide_served_rows_)};
    }

    // Projections on a BF16 operand image (the shared tile's image rows: same bits as dense on the FP32 rows).
    bool admits_dense_bf16_image(unsigned width, unsigned rows, std::span<const Projection> projections) const {
        return controller_rows().allow_tiled() &&
               core::fma_rows::admits_bf16_image_projections(width, rows, projections, kVocabulary);
    }
    void dense_bf16_image(const std::uint16_t* input, unsigned width, unsigned rows,
                          std::span<const Projection> projections) {
        check(core::fma_rows::enqueue_bf16_image_rows(input, width, rows, projections, kVocabulary, stream_));
    }

    // Low-rank controller gate pair with the controller as the shared tile's epilogue; false = not admitted.
    bool dense_controller(const float* input, unsigned width, unsigned rows, std::span<const Projection> gates,
                          const core::residual_mix::ControllerArgs& control) {
        if (!controller_rows().allow_tiled()) return false;
        const auto status = core::fma_rows::enqueue_bf16_controller_rows(input, width, rows, gates, control.current,
                                                                         control.message, control.output, stream_);
        if (status == hipErrorNotSupported) return false;
        check(status);
        return true;
    }

    // The gate pair, the controller and rms() below (the shared BF16-rows norm, kMiniHipRmsEpsilon) as one row-owner
    // launch writing the normalized rows to control.output; false = not admitted (the caller keeps the launches).
    bool dense_controller_rms(const float* input, unsigned width, unsigned rows, std::span<const Projection> gates,
                              const core::residual_mix::ControllerArgs& control, const std::uint16_t* scale) {
        if (rows > kMaxContext || !controller_rows().allow_tiled()) return false;
        const auto status = core::fma_rows::enqueue_bf16_controller_rms_rows(
            input, width, rows, gates, control.current, control.message, scale, kMiniHipRmsEpsilon, control.output,
            stream_);
        if (status == hipErrorNotSupported) return false;
        check(status);
        return true;
    }
#endif

    // The whole low-rank controller (readout or given message, operand norms, down, gates, controller, final norm) as the
    // shared fused controller. The profile also binds the CUDA wide candidate on eligible decode/verify rows.
    // A false return keeps the caller's separate launches.
    bool fused_controller(core::controller_block::Args args) {
        if (!serve::controller_fusion_enabled()) return false;
#if defined(__HIPCC__)
        namespace block = core::controller_block;
        args.norm_epsilon = kMiniHipRmsEpsilon;
        const auto row_limit = controller_rows().fused_row_limit();
        if (!block::admits(args, row_limit)) return false;
        if (controller_site_switch_ && args.rows == 1U) {
            if (controller_batch_open_) {
                // A controller of the open site batch: its own scratch region, launched by end_controller_batch.
                if (controller_batch_.count < block::kMaxStreams) {
                    block::Args stream = args;
                    stream.scratch = controller_site_scratch_.data() + controller_batch_.count * kControllerSiteStride;
                    stream.scratch_elements = kControllerSiteStride;
                    if (block::admits(stream, row_limit)) {
                        controller_batch_.args[controller_batch_.count++] = stream;
                        return true;
                    }
                }
            } else {
                block::Streams site{};
                site.args[0] = args;
                site.count = 1U;
                if (block::one_launch_admits(site, controller_site_counters_.data(), row_limit)) {
                    check(block::enqueue_site(site, controller_site_counters_.data(), stream_, row_limit));
                    return true;
                }
            }
        }
        check(block::enqueue(args, stream_, row_limit, serve::hip_controller_row_tile(),
                             serve::hip_controller_widen_one_row()));
#else
        args.norm_epsilon = kMiniController.epsilon;
        const bool wide = dense_policy_.prefers_cuda_controller(chunk_kind_, args.rows);
        // Banks form (visit cut, site controller_read): the narrow down launch computes the readout itself, so the
        // controller has no readout launch. Declined (the caller then issues the readout and calls again with the
        // message) wherever the site is off or the form does not admit.
        const bool banks = cuda_core::controller_block_banks_form(args);
        if (banks) {
            if (wide || !controller_read_site_enabled(args.rows) || !cuda_core::controller_block_banks_admits(args))
                return false;
        } else if (!cuda_core::controller_block_admits(args, wide)) {
            return false;
        }
        // A controller of the open site (visit cut, site controller_site): held on its own scratch slice (layer_input
        // gave it one, with its message) and launched by end_controller_batch with the site's other controllers.
        // One form per site launch: a controller of the other form launches on its own.
        if (!wide && cuda_controller_site_.open && cuda_controller_site_.held.count < core::controller_block::kMaxStreams &&
            (cuda_controller_site_.held.count == 0U ||
             cuda_core::controller_block_banks_form(cuda_controller_site_.held.args[0]) == banks) &&
            cuda_controller_site_.owns(args.scratch)) {
            cuda_controller_site_.held.args[cuda_controller_site_.held.count++] = args;
            return true;
        }
        check(cuda_core::enqueue_controller_block(args, stream_, wide));
#endif
        return true;
    }

    // The controllers of one site (the q / k / v layer inputs of a visit) between these two calls: on HIP, one-row fused
    // controllers are held and launched together as one controller site launch (core::controller_block::enqueue_site,
    // blockIdx.z = controller; STRIX_HIP_CONTROLLER_SITE=0 keeps one launch pair per controller). The site's outputs
    // are read only after end_controller_batch.
    void begin_controller_batch() {
#if defined(__HIPCC__)
        controller_batch_ = {};
        controller_batch_open_ = controller_site_switch_;
#else
        // CUDA (visit cut, site controller_site): the narrow tails of a decode window's q / k / v controllers launch as
        // one down and one gate launch (cuda_core::controller_block_down / _gate over Streams: grid z = controller,
        // every stream the values of its own two launches).
        cuda_controller_site_.held = {};
        cuda_controller_site_.slices = 0U;
        cuda_controller_site_.open = cuda_controller_site_.scratch != nullptr &&
            exec::visit_cut::admitted(exec::visit_cut::enabled(), chunk_kind_ == serve::ResidentAppendKind::prefill, true);
#endif
    }

    void end_controller_batch() {
#if defined(__HIPCC__)
        namespace block = core::controller_block;
        controller_batch_open_ = false;
        const block::Streams site = controller_batch_;
        controller_batch_ = {};
        if (site.count == 0U) return;
        const auto row_limit = controller_rows().fused_row_limit();
        if (block::one_launch_admits(site, controller_site_counters_.data(), row_limit)) {
            check(block::enqueue_site(site, controller_site_counters_.data(), stream_, row_limit));
            return;
        }
        for (unsigned i = 0; i < site.count; ++i) check(block::enqueue(site.args[i], stream_, row_limit));
#else
        cuda_controller_site_.open = false;
        const core::controller_block::Streams site = cuda_controller_site_.held;
        cuda_controller_site_.held = {};
        if (site.count == 0U) return;
        if (site.count > 1U && cuda_core::controller_block_site_narrow_admits(site)) {
            check(cuda_core::controller_block_down(site, stream_));
            check(cuda_core::controller_block_gate(site, stream_));
            return;
        }
        for (unsigned i = 0; i < site.count; ++i) check(cuda_core::enqueue_controller_block(site.args[i], stream_));
#endif
    }

    void rms(const float* input, const std::uint16_t* scale, float* output, unsigned rows) {
#if defined(__HIPCC__)
        check(enqueue_mini_hip_rms({input, scale, output, rows, kHiddenWidth, kHiddenWidth, kHiddenWidth}, stream_));
#else
        check(enqueue_mini_cuda_rmsnorm(input, scale, output, rows, stream_));
#endif
    }

#if defined(__HIPCC__)
    // rms(output, scale, output, rows) on rows that `fill` writes in the same launch (an embedding gather as the norm's
    // prologue: ops::norm::enqueue_rms_bf16_rows_prologue, the same bits). false = not admitted (STRIX_HIP_EMBED_NORM_FOLD=0
    // or that shape): the caller keeps its gather and rms() launches.
    template <class Fill>
    bool try_fill_rms(const Fill& fill, const std::uint16_t* scale, float* output, unsigned rows) {
        static const bool enabled = envcfg::flag("STRIX_HIP_EMBED_NORM_FOLD", true);
        if (!enabled || rows == 0U || rows > kMaxContext) return false;
        const auto status = ops::norm::enqueue_rms_bf16_rows_prologue(
            ops::norm::Bf16RmsRows{output, scale, output, rows, kHiddenWidth, kHiddenWidth, kHiddenWidth}, fill,
            kMiniHipRmsEpsilon, stream_);
        if (status == hipErrorNotSupported) return false;
        check(status);
        return true;
    }

    // The pass-0 layer inputs of a full-attention visit (query, key and value: three gains, the rms() bits each) as one
    // launch (ops::norm::enqueue_rms_bf16_rows_set); false = not admitted (the caller keeps the three layer_input calls).
    // Default on; STRIX_INK_HIP_RMS_SET=0 keeps the three launches.
    bool try_layer_input_set(LayerVisit visit, const std::array<MiniConstRows, 3>& inputs,
                             const std::array<MiniMutableRows, 3>& outputs) {
        static const bool enabled = env_flag_default_on("STRIX_INK_HIP_RMS_SET");
        if (!enabled || visit.pass != 0U || !valid_mini_visit(visit)) return false;
        constexpr std::array paths{MessagePath::query, MessagePath::key, MessagePath::value};
        const auto rows = rows_of(inputs[0]);
        if (rows == 0U || rows > kMaxContext) return false;
        std::array<ops::norm::Bf16RmsRows, paths.size()> set{};
        for (std::size_t q = 0; q < paths.size(); ++q) {
            const auto elements = std::size_t{rows} * kHiddenWidth;
            if (inputs[q].size() != elements || outputs[q].size() != elements) return false;
            const auto* gain = weights_.bf16(mini_layer_parameter(
                visit.physical_layer, mini_input_norm_suffix(visit, paths[q]))).data();
            set[q] = {inputs[q].data(), gain, outputs[q].data(), rows, kHiddenWidth, kHiddenWidth, kHiddenWidth};
        }
        const auto status = ops::norm::enqueue_rms_bf16_rows_set(set, kMiniHipRmsEpsilon, stream_);
        if (status == hipErrorNotSupported) return false;
        check(status);
        return true;
    }
#endif

    void norm(MiniConstRows input, std::string_view scale_name, MiniMutableRows output) {
        rms(input.data(), weights_.bf16(scale_name).data(), output.data(), rows_of(input));
    }

    void layer_input(LayerVisit visit, MessagePath path, MiniConstRows input,
                     std::span<const MiniConstRows> previous_bank, MiniMutableRows output) {
#if defined(__HIPCC__)
        // The message row of this controller was produced by the pass's residual bank batch (capture_message_bank).
        if (visit.pass != 0U && batched_bank_[0] != nullptr && previous_bank.size() == 2U &&
            previous_bank[0].data() == batched_bank_[0] && previous_bank[1].data() == batched_bank_[1] &&
            rows_of(input) == 1U) {
            const auto controller = controller_.span();
            const auto row = mini_message_slot(visit, path).row();
            enqueue_mini_layer_input_message(
                weights_, visit, path, 1U, input,
                MiniConstRows(controller.subspan(kMiniController.scratch_elements_per_row() +
                                                     std::size_t{row} * kHiddenWidth, kHiddenWidth)),
                output, controller.first(kMiniController.scratch_elements_per_row()), *this);
            return;
        }
#endif
#if !defined(__HIPCC__)
        // Site norm_join: the pass-0 norm of a decode window's q / k / v input is held for the join's launch.
        if (visit.pass == 0U && path != MessagePath::moe && hold_layer_norm(visit, path, input, output)) return;
        // An open controller site: this controller's message and tail scratch on its own slice, so the held tail
        // still reads its own message when the site launches (the next controller's readout would overwrite it).
        if (const auto slice = cuda_controller_site_.slice(visit.pass != 0U ? rows_of(input) : 0U); !slice.empty()) {
            enqueue_mini_layer_input(weights_, visit, path, rows_of(input), input, previous_bank, output, slice, *this);
            return;
        }
#endif
        enqueue_mini_layer_input(weights_, visit, path, rows_of(input), input, previous_bank,
                                 output, controller_.span(), *this);
    }

    void residual_read(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                       std::span<const MiniMutableRows> output) {
#if defined(__HIPCC__)
        if (residual_split_switch_ && chunk_kind_ != serve::ResidentAppendKind::prefill) {
            check(core::residual_mix::launch_residual_read_split(blocks, current, weights_.f32(site), output,
                                                                 kHiddenWidth, kMaxContext, 1e-6F, residual_split(),
                                                                 stream_));
            return;
        }
#endif
        check(launch_mini_residual_read(weights_, blocks, current, site, output, stream_));
    }

    // The readout + layer-input RMS of a pass-0 site as one launch (both backends: residual_read_norm_enabled admits).
    bool try_layer_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                             std::span<const MiniMutableRows> raw, std::span<const MiniMutableRows> normalized,
                             LayerVisit visit, MessagePath first_path) {
        if (visit.pass != 0U || !residual_read_norm_enabled(current)) return false;
        constexpr std::array paths{MessagePath::query, MessagePath::key, MessagePath::value};
        std::array<const std::uint16_t*, paths.size()> gains{};
        for (std::size_t q = 0; q < raw.size(); ++q) {
            const auto path = first_path == MessagePath::moe ? first_path : paths[q];
            gains[q] = weights_.bf16(mini_layer_parameter(
                visit.physical_layer, mini_input_norm_suffix(visit, path))).data();
        }
#if !defined(__HIPCC__)
        if (first_path == MessagePath::query &&
            hold_layer_read_norm(blocks, current, site, raw, normalized, std::span(gains).first(raw.size())))
            return true;
#endif
        return try_residual_read_norm(blocks, current, site, raw, normalized, std::span(gains).first(raw.size()));
    }

    bool try_output_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current,
                              MiniMutableRows raw, MiniMutableRows normalized) {
        if (!residual_read_norm_enabled(current)) return false;
        const auto* gain = weights_.bf16("norm.weight").data();
        return try_residual_read_norm(blocks, current, "attn_res.output_query",
                                      std::span(&raw, 1U), std::span(&normalized, 1U), std::span(&gain, 1U));
    }

    void capture_message_bank(const std::array<MiniConstRows, 2>& bank,
                              const std::array<MiniMutableRows, 2>& normalized) {
        check(launch_mini_capture_message_bank(bank, normalized, stream_));
#if defined(__HIPCC__)
        enqueue_message_batch(normalized);
#endif
    }

    void add(MiniConstRows lhs, MiniConstRows rhs, MiniMutableRows output, bool round_bf16) {
        check(launch_mini_residual_add(lhs, rhs, output, round_bf16, stream_));
    }

    // `output` starts at the tap's column of the chunk's first position. During a one-row step capture it starts at
    // the tap's column of position 0 instead and the row comes from the step descriptor, so the replayed graph stores
    // every step at its own position (same bytes, same place as the eager store).
    void store_draft_tap(MiniConstRows input, std::span<std::uint16_t> output, bool bounded = false) {
        namespace rows = core::row_transforms;
        if (const auto* position = programs_.capture_position()) {
            if (bounded) {
                check(core::pointwise::resident_elements(input.size(), rows::StoreBoundedBf16SliceAtRow{
                    {input.data(), output.data(), kHiddenWidth, MiniDSparkTapPlan::width, position}, output.size()}, stream_));
            } else {
                check(core::pointwise::resident_elements(input.size(), rows::StoreBf16SliceAtRow{
                    input.data(), output.data(), kHiddenWidth, MiniDSparkTapPlan::width, position}, stream_));
            }
            return;
        }
        check(core::pointwise::resident_elements(input.size(), rows::StoreBf16Slice{
            input.data(), output.data(), kHiddenWidth, MiniDSparkTapPlan::width}, stream_));
    }

    template <class Groups, class ResolveTaps>
    void store_group_draft_tap(MiniConstRows input, unsigned column, const Groups& groups, ResolveTaps resolve) {
        namespace rows = core::row_transforms;
        if (programs_.active_cohort_lanes()) {
            check(core::pointwise::resident_elements(input.size(), rows::StoreLaneBf16Slice{
                input.data(), programs_.active_cohort_lanes()->lanes, kResidentLaneDraftTaps, kHiddenWidth,
                MiniDSparkTapPlan::width, column}, stream_));
            return;
        }
        std::size_t first = 0U;
        for (const auto& group : groups) {
            const auto taps = resolve(group.state);
            const auto plane_rows = taps.size() / MiniDSparkTapPlan::width;
            const auto position = group.chunk.first_position;
            if (position < plane_rows) {
                const auto count = std::min<std::size_t>(group.chunk.rows, plane_rows - position);
                store_draft_tap(input.subspan(first, count * kHiddenWidth),
                    taps.subspan(MiniDSparkTapPlan::elements(position) + column));
            }
            first += std::size_t{group.chunk.rows} * kHiddenWidth;
        }
    }

    void clear_paged_attention() noexcept { programs_.clear_paged_attention(); }

    void prepare_paged_attention(std::span<const MiniResidentAppendGroup> groups) {
        programs_.prepare_paged_attention(groups, chunk_kind_, route_.attention_rows == 1U, chunk_rows_, max_rows_);
    }

    void prepare_paged_attention(MiniResidentSessionState& state, MiniResidentChunk chunk) {
        const MiniResidentAppendGroup group{&state, chunk};
        prepare_paged_attention(std::span(&group, 1U));
    }

    unsigned bind_paged_attention(LayerVisit visit, const MiniResidentSessionState& state, std::size_t sequence,
                                  MiniVisitKvCache& cache) {
        const auto& step = programs_.paged_attention().step();
        if (!cache.pages) {
#if defined(__HIPCC__)
            bind_fp8_ring(cache);
#endif
            return 0U;
        }
        if (step.rows() == 0U) return 0U;
        paged_attention_group_ = state.plan().visit(visit).page_group;
        cache.pages = step.bind(paged_attention_group_, sequence, cache.pages);
        return step.query_offset(sequence);
    }

    void attention(LayerVisit visit, MiniResidentChunk chunk, MiniConstRows query,
                   MiniConstRows key, MiniConstRows value, const MiniResidentVisitState& state, MiniMutableRows output) {
        const MiniResidentAttentionGroup group{chunk, state};
        attention_grouped(visit, &group, {}, query, key, value, output);
    }

    void set_packed_prompt_projections(bool selected) noexcept { packed_prompt_projections_ = selected; }

    void attention_batch(LayerVisit visit, std::span<const MiniResidentAttentionGroup> groups,
                         MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output) {
        if (groups.empty()) throw std::invalid_argument("Inkling 2 Mini: empty attention batch");
        if (groups.size() == 1U) {
            attention_grouped(visit, &groups.front(), {}, query, key, value, output);
        } else if (!programs_.active_cohort_lanes() && !packed_prompt_projections_ &&
                   std::ranges::all_of(groups, [](const auto& group) { return group.chunk.rows > kMiniGroupSoloRows; })) {
            // Grouped prompt members: each runs the attention stage of its own solo chunk (the same single-chunk route,
            // flash geometry and projected-bias form), on its rows of the packed images.
            std::size_t base = 0;
            for (const auto& group : groups) {
                const auto elements = std::size_t{group.chunk.rows} * kHiddenWidth;
                attention_grouped(visit, &group, {}, query.subspan(base, elements), key.subspan(base, elements),
                                  value.subspan(base, elements), output.subspan(base, elements));
                base += elements;
            }
        } else {
            attention_grouped(visit, nullptr, groups, query, key, value, output);
        }
    }

private:
#if defined(__HIPCC__)
    // TURBO STRIX_HIP_DECODE_FP8_RING (HipDecodeWmma::fp8_rows): a linear BF16 visit ring holds E4M3 group-32 rows
    // (kv-e4m3-e8m0-g32-pow2-v1, 1,056 of the 2,048 bytes of a slot) addressed as one affine page run over its own
    // planes (kv_grouped_rows::contiguous_ring_pages, no directory reads). Every visit of the session binds it from
    // the first prompt row, so the prepared glue writes and the shared paged flash / WMMA kernels read that form.
    void bind_fp8_ring(MiniVisitKvCache& cache) const {
        constexpr auto form = kv::Form::e4m3_e8m0_g32;
        constexpr attn::kv_grouped_rows::Row<form> layout{kKvHeads, kHeadWidth};
        static_assert(layout.bytes() <= std::size_t{kKvWidth} * sizeof(std::uint16_t));
        // One-lane decode only: the lane replay planes (cohort capture, cohort lanes, window lanes) address pages
        // through a per-lane directory and cannot carry the ring's affine run. Returning early would leave an FP8
        // ring read as BF16 silently, so refuse loudly whenever any lane mode is active.
        if (!hip_attention_wmma_.fp8_rows || cache.host_keys || cache.slots == 0U) return;
        if (programs_.cohort_capturing() || programs_.active_cohort_lanes() || programs_.active_window_lanes())
            throw std::invalid_argument(
                "Inkling 2 Mini: the E4M3 visit ring is one-lane only "
                "(STRIX_HIP_DECODE_FP8_RING=0 for lane replay)");
        if (cache.form != kv::Form::bf16) return;
        const auto pages = attn::kv_grouped_rows::contiguous_ring_pages(cache.keys, cache.values, cache.slots,
                                                                        layout.bytes());
        if (!pages) return;
        cache.pages = pages;
        cache.form = form;
        cache.writer = kv::effective_writer(form, kv::Writer::standard);
    }

    bool residual_read_norm_enabled(MiniConstRows current) const {
        const bool prefill = chunk_kind_ == serve::ResidentAppendKind::prefill;
        return exec::hip_decode::residual_fusion_admitted(prefill, current.size() == kHiddenWidth) ||
               exec::hip_decode::prefill_read_norm_admitted(
                   prefill, !current.empty() && current.size() % kHiddenWidth == 0U &&
                                current.size() / kHiddenWidth <= core::residual_mix::kTransitionMaxRows);
    }

    bool try_residual_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                                std::span<const MiniMutableRows> raw, std::span<const MiniMutableRows> normalized,
                                std::span<const std::uint16_t* const> gains) {
        // A prefill chunk binds all its rows (one transition block per row); decode keeps its one row.
        const bool prefill = chunk_kind_ == serve::ResidentAppendKind::prefill;
        const auto rows = static_cast<unsigned>(current.size() / kHiddenWidth);
        const auto result = core::residual_mix::try_launch_residual_read_norm(
            blocks, current, weights_.f32(site), raw, normalized, gains, kHiddenWidth, 1e-6F, kMiniHipRmsEpsilon,
            stream_, rows, prefill ? core::residual_mix::SplitScratch{} : residual_split());
        if (!result) return false;
        check(*result);
        return true;
    }
#else
    // Decode rows of any count (a cohort step, a verify window): the CUDA body runs one block per row, so a row's bits
    // do not depend on the live width. A prefill chunk keeps its split chain.
    bool residual_read_norm_enabled(MiniConstRows current) const {
        namespace fusion = exec::cuda_decode_fusion;
        // The visit cut (STRIX_VISIT_CUT) binds this site too (exec/visit_cut_switch.hpp, Site::read_norm).
        return fusion::admitted(fusion::enabled() || exec::visit_cut::enabled(),
                                chunk_kind_ == serve::ResidentAppendKind::prefill,
                                !current.empty() && current.size() % kHiddenWidth == 0U &&
                                    current.size() / kHiddenWidth <= core::residual_mix::kTransitionMaxRows);
    }

    bool try_residual_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                                std::span<const MiniMutableRows> raw, std::span<const MiniMutableRows> normalized,
                                std::span<const std::uint16_t* const> gains) {
        const auto rows = static_cast<unsigned>(current.size() / kHiddenWidth);
        // The epsilons of launch_mini_residual_read and enqueue_mini_cuda_rmsnorm.
        const auto result = core::residual_mix::try_launch_residual_read_norm(
            blocks, current, weights_.f32(site), raw, normalized, gains, kHiddenWidth, 1e-6F, kMiniCudaRmsEpsilon,
            stream_, rows);
        if (!result) return false;
        check(*result);
        return true;
    }
#endif

    // Key / value convolution tape of a staged append (bound only for verify windows), or none.
    static float* tape_rows(std::span<float> tape) { return tape.empty() ? nullptr : tape.data(); }

    // Defined out of line, once per backend (inkling2_mini_forward_attention_{hip.hip,cuda.cu}).
    void attention_grouped(LayerVisit visit, const MiniResidentAttentionGroup* single,
                           std::span<const MiniResidentAttentionGroup> groups,
                           MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output);

public:
    void convolve(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                  MiniMutableRows history, MiniMutableRows output) {
        if ((path != MiniConvolutionStream::attention && path != MiniConvolutionStream::moe) ||
            output.size() != input.size() || history.size() != (kConvTaps - 1U) * kHiddenWidth)
            throw std::invalid_argument("Inkling 2 Mini: incompatible residual convolution rows");
        const auto* weights = mini_post_convolution_weights(lag_weights_.data(), visit, path == MiniConvolutionStream::moe);
        const auto rows = rows_of(input);
#if defined(__HIPCC__)
        check(enqueue_mini_hip_post_convolution(rows, weights, input.data(),
                                                history.data(), output.data(), stream_, prepared_round_fold_));
#else
        check(enqueue_mini_cuda_post_convolution(rows, weights, input.data(),
                                                 history.data(), output.data(), stream_));
#endif
    }

#if defined(__HIPCC__)
    bool try_convolve_add(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                          MiniMutableRows history, MiniMutableRows convolution, MiniConstRows residual,
                          MiniMutableRows sum, bool convolution_first, bool round_sum) {
        const unsigned rows = rows_of(input);
        if (!exec::hip_decode::fuse_small_ops(exec::hip_decode::small_ops_enabled(), rows)) return false;
        constexpr auto plan = attn_core::prepared_gqa_post_convolution_plan<MiniPreparedGqaShape>();
        if ((path != MiniConvolutionStream::attention && path != MiniConvolutionStream::moe) ||
            history.size() != (kConvTaps - 1U) * kHiddenWidth || convolution.size() != kHiddenWidth ||
            residual.size() != kHiddenWidth || sum.size() != kHiddenWidth)
            throw std::invalid_argument("Inkling 2 Mini: incompatible convolution residual rows");
        const auto* weights = mini_post_convolution_weights(lag_weights_.data(), visit, path == MiniConvolutionStream::moe);
        check(core::causal_conv::launch_with_residual<attn_core::kPreparedGqaPostConvolutionRound, core::causal_conv::OrderedOps>(
            plan, {rows, input.data(), weights, nullptr, history.data(), convolution.data()}, residual.data(), sum.data(),
            convolution_first, round_sum, stream_));
        return true;
    }

    template <class Groups>
    bool try_convolve_add_lanes(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                                const Groups& groups, MiniMutableRows convolution, MiniConstRows residual,
                                MiniMutableRows sum, bool convolution_first, bool round_sum) {
        if (!exec::hip_decode::residual_fusion_admitted(chunk_kind_ == serve::ResidentAppendKind::prefill,
                                                        static_cast<bool>(programs_.active_cohort_lanes()))) return false;
        if (residual.size() != input.size() || sum.size() != input.size())
            throw std::invalid_argument("Inkling 2 Mini: incompatible lane residual rows");
        convolve_lanes(visit, path, input, groups, convolution,
                       core::residual_mix::ordered_add(convolution.data(), residual.data(), sum.data(), sum.size(),
                                                       convolution_first, round_sum));
        return true;
    }
#else
    bool try_convolve_add(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                          MiniMutableRows history, MiniMutableRows, MiniConstRows residual,
                          MiniMutableRows sum, bool convolution_first, bool round_sum) {
        const auto* weights = mini_post_convolution_weights(lag_weights_.data(), visit, path == MiniConvolutionStream::moe);
        const auto status = attn_core::try_prepared_gqa_prefill_post_residual<MiniPreparedGqaShape>(
            chunk_kind_ == MiniAppendKind::prefill, weights, input, history, residual, sum, convolution_first,
            round_sum, stream_);
        if (!status) return false;
        check(*status);
        return true;
    }

    // The lane post convolution with the residual add in its epilogue (one launch instead of two), decode cohorts only.
    template <class Groups>
    bool try_convolve_add_lanes(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                                const Groups& groups, MiniMutableRows convolution, MiniConstRows residual,
                                MiniMutableRows sum, bool convolution_first, bool round_sum) {
        namespace fusion = exec::cuda_decode_fusion;
        if (!fusion::admitted(fusion::enabled() || exec::visit_cut::enabled(),
                              chunk_kind_ == serve::ResidentAppendKind::prefill,
                              static_cast<bool>(programs_.active_cohort_lanes()))) return false;
        if (residual.size() != input.size() || sum.size() != input.size())
            throw std::invalid_argument("Inkling 2 Mini: incompatible lane residual rows");
        convolve_lanes(visit, path, input, groups, convolution,
                       core::residual_mix::ordered_add(convolution.data(), residual.data(), sum.data(), sum.size(),
                                                       convolution_first, round_sum));
        return true;
    }
#endif

    // Visit cut, site conv_window (both backends, one shared body): the post convolution of a decode window of one
    // sequence as ONE launch with its tape store, its history commit and, with a `residual` (CUDA), the residual add
    // (attn_core::try_prepared_gqa_window_post_convolution: the bits of the separate launches). `tape` empty: no tape.
    // false: not admitted (switch off, prefill, one row, more rows than a window), the caller keeps its launches.
    bool try_convolve_window(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                             MiniMutableRows history, MiniMutableRows tape, MiniMutableRows output,
                             MiniConstRows residual, bool convolution_first, bool round_sum) {
        if (path != MiniConvolutionStream::attention && path != MiniConvolutionStream::moe) return false;
        const bool bound = input.size() % kHiddenWidth == 0U && exec::visit_cut::window_rows(input.size() / kHiddenWidth) &&
                           output.size() == input.size() && history.size() == (kConvTaps - 1U) * kHiddenWidth;
        if (!exec::visit_cut::admitted(exec::visit_cut::enabled(), chunk_kind_ == serve::ResidentAppendKind::prefill,
                                       bound)) return false;
        const auto* weights = mini_post_convolution_weights(lag_weights_.data(), visit, path == MiniConvolutionStream::moe);
        const auto status = attn_core::try_prepared_gqa_window_post_convolution<MiniPreparedGqaShape>(
            true, weights, input, history, tape, residual, output, convolution_first, round_sum, stream_);
        if (!status) return false;
        check(*status);
        return true;
    }

    // Lane mode: one post convolution launch over every lane; `history` is lane 0's visit history of this
    // stream (its plane offset), each lane's own history is resolved on the device.
    // `groups`: the visit's append groups (the windows of a mixed step), whose bound tapes give the tape plane.
    template <class Groups>
    void convolve_lanes(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                        const Groups& groups, MiniMutableRows output,
                        [[maybe_unused]] core::residual_mix::AddArgs add = {}) {
        if (groups.empty()) throw std::invalid_argument("Inkling 2 Mini: lane convolution without groups");
        const auto stream = static_cast<unsigned>(path);
        const auto history = groups.front().state.history[stream];
        if (!programs_.active_cohort_lanes() || (path != MiniConvolutionStream::attention && path != MiniConvolutionStream::moe) ||
            output.size() != input.size() || history.size() != (kConvTaps - 1U) * kHiddenWidth ||
            rows_of(input) != programs_.active_cohort_lanes()->lanes.lanes)
            throw std::invalid_argument("Inkling 2 Mini: incompatible lane convolution rows");
        const auto* weights = mini_post_convolution_weights(lag_weights_.data(), visit, path == MiniConvolutionStream::moe);
        const state::LaneState<float> lanes{programs_.active_cohort_lanes()->lanes, programs_.active_cohort_lanes()->plane(kResidentLaneHistory, history.data()),
                                            programs_.active_cohort_lanes()->tape_plane(groups, stream)};
#if defined(__HIPCC__)
        if (add.output) {
            check(attn_core::launch_prepared_gqa_post_convolution_lanes_add<MiniPreparedGqaShape>(
                rows_of(input), weights, input.data(), lanes, output.data(), add, stream_));
            return;
        }
        check(attn_core::enqueue_prepared_gqa_post_convolution_lanes<MiniPreparedGqaShape>(
            detail::MiniPreparedHipBackend{{stream_}}, rows_of(input), weights, input.data(), lanes, output.data()));
#else
        if (add.output) {
            check(attn_core::launch_prepared_gqa_post_convolution_lanes_add<MiniPreparedGqaShape>(
                rows_of(input), weights, input.data(), lanes, output.data(), add, stream_));
            return;
        }
        check(enqueue_mini_cuda_post_convolution_lanes(rows_of(input), weights, input.data(), lanes, output.data(), stream_));
#endif
    }

    // Defined out of line, once per backend (inkling2_mini_forward_decode_{hip.hip,cuda.cu}).
    void moe(LayerVisit visit, MiniConstRows input, MiniMutableRows output);

    // Visit cut, site moe_tail (both backends, one shared body): a decode window of one sequence whose grouped combine
    // runs, in its own launch, the MoE post convolution with its tape store, its history commit and the residual add
    // (moe_core::grouped_rows::combine_window: the thread of a channel combines the window's rows and then convolves
    // them with the functions of the separate launches, so the stored bytes are the split chain's). Five launches of a
    // taped window (combine, tape copy, convolution, commit, add) become one.
    const moe_core::grouped_rows::CombineWindowTail* combine_tail_ = nullptr;  // of the moe() call in flight
    bool* combine_tail_done_ = nullptr;
    [[nodiscard]] bool moe_window_tail_enabled(unsigned rows) const {
        return exec::visit_cut::admitted(exec::visit_cut::enabled(), chunk_kind_ == serve::ResidentAppendKind::prefill,
                                         exec::visit_cut::window_rows(rows)) && calibration_ == nullptr;
    }
    // Visit cut, site moe_plan (CUDA): the grouped plan of a decode window from one launch
    // (moe_core::device_grouped::enqueue_sparse; grouped_dispatch admits it per visit, else the five launches run).
    [[nodiscard]] bool moe_plan_site_enabled(unsigned rows) const {
        return !kBackendHip && exec::visit_cut::admitted(exec::visit_cut::enabled(),
            chunk_kind_ == serve::ResidentAppendKind::prefill, exec::visit_cut::plan_rows(rows));
    }
    // Visit cut, sites expert_prologue and gather_gate_up (CUDA): the expert stage of a decode window's grouped MoE.
    [[nodiscard]] bool moe_expert_stage_site_enabled(unsigned rows) const {
        return !kBackendHip && calibration_ == nullptr &&
            exec::visit_cut::admitted(exec::visit_cut::enabled(), chunk_kind_ == serve::ResidentAppendKind::prefill,
                                      exec::visit_cut::window_rows(rows));
    }
    bool moe_route_fold_ = false;  // bind_route_fold (tier binding): FAST class lever, requested and not the EXACT tier
    // Visit cut, site qkv_join (CUDA): the projection groups of a decode window's attention prologue issue as one
    // grouped rows launch (the batch of the one-row decode: the same rows tile, K chains and epilogue per job).
    // Only on the dense routes whose separate launches run that tile's text (exec::visit_cut::join_route_admitted;
    // review P2-2): the ordinary short projection (automatic) and the rows planner of a packed verify window. The
    // tensor route (another kernel family) and the wide packed route keep their own launches.
    [[nodiscard]] bool qkv_join_site_enabled(unsigned rows) const {
#if defined(__HIPCC__)
        (void)rows;
        return false;
#else
        const auto route = cuda_dense_rows();
        const auto join = route == serve::ResidentDenseRows::automatic ? exec::visit_cut::JoinRoute::short_rows :
            route == serve::ResidentDenseRows::packed_window ? exec::visit_cut::JoinRoute::planner_window :
            exec::visit_cut::JoinRoute::other;
        return exec::visit_cut::join_route_admitted(join) && exec::visit_cut::admitted(exec::visit_cut::enabled(),
            chunk_kind_ == serve::ResidentAppendKind::prefill, exec::visit_cut::join_rows(rows));
#endif
    }
#if !defined(__HIPCC__)
    // Sites norm_join and read_norm_join (CUDA, decode windows of 2..8 rows on a join route): the producer of the
    // q / k / v input rows of the attention() call that follows is held here instead of launched. The join's batch
    // takes it (bind_join_input) and either binds it into its one launch or calls flush_layer_inputs() first; every
    // other path of attention_grouped flushes before its first launch, so the held rows are always produced before
    // anything reads them. A producer still held when another one arrives is a sequencing error (it throws).
    struct HeldLayerInput {
        cuda_core::Bf16JoinSite site{};
        core::residual_mix::TransitionArgs transition{};  // storage of site.read_norm
        unsigned rows = 0U;
        bool read_norm = false;
        [[nodiscard]] bool held() const noexcept { return read_norm || site.count != 0U; }
    };
    mutable HeldLayerInput held_layer_input_{};
    [[nodiscard]] bool join_input_site_enabled(unsigned rows) const {
        return calibration_ == nullptr && rows_profile_.has_value() && qkv_join_site_enabled(rows);
    }
    bool hold_layer_norm(LayerVisit visit, MessagePath path, MiniConstRows input, MiniMutableRows output) {
        const auto rows = rows_of(input);
        auto& held = held_layer_input_;
        if (!join_input_site_enabled(rows) || input.size() != output.size() || held.read_norm ||
            held.site.count >= cuda_core::kBf16JoinMaxNorms || (held.site.count != 0U && held.rows != rows))
            return false;
        held.rows = rows;
        held.site.epsilon = kMiniCudaRmsEpsilon;
        held.site.norms[held.site.count++] = {input.data(), output.data(), weights_.bf16(mini_layer_parameter(
            visit.physical_layer, mini_input_norm_suffix(visit, path))).data()};
        return true;
    }
    // The persistent form, only where it was chosen by measured cost (exec::visit_cut::persistent()).
    bool hold_layer_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                              std::span<const MiniMutableRows> raw, std::span<const MiniMutableRows> normalized,
                              std::span<const std::uint16_t* const> gains) {
        const auto rows = static_cast<unsigned>(current.size() / kHiddenWidth);
        auto& held = held_layer_input_;
        if (held.held()) throw std::logic_error("Inkling 2 Mini: a held layer input was not consumed");
        if (!join_input_site_enabled(rows) || !exec::visit_cut::persistent_chosen(exec::visit_cut::persistent()))
            return false;
        core::residual_mix::TransitionArgs args{};
        if (!core::residual_mix::bind_residual_read_norm(args, blocks, current, weights_.f32(site), raw, normalized,
                                                         gains, kHiddenWidth, 1e-6F, kMiniCudaRmsEpsilon,
                                                         std::min(rows, core::residual_mix::kTransitionMaxRows)) ||
            !core::residual_mix::read_norm_rows_admits(args))
            return false;
        held.transition = args;
        held.rows = rows;
        held.read_norm = true;
        return true;
    }
    // The held producer's own launches (the split chain), in the order it was held; nothing held: nothing.
    void flush_layer_inputs() {
        const HeldLayerInput held = std::exchange(held_layer_input_, {});
        if (held.read_norm) {
            const auto status = cuda::mix::enqueue_read_norm(held.transition, stream_);
            if (status == cudaSuccess) {
                exec::record_fusion_site(exec::FusionSite::read_norm);
                exec::record_fusion_site(exec::FusionSite::read_norm_queries, core::residual_mix::norm_count(held.transition));
            }
            check(status);
        }
        for (unsigned n = 0; n < held.site.count; ++n)
            rms(held.site.norms[n].raw, held.site.norms[n].gain, held.site.norms[n].normalized, held.rows);
    }
    void joined_layer_inputs() { held_layer_input_ = {}; }
    // Binds the held producer for the join's batch; false: nothing held (or another window's rows: flushed).
    bool bind_join_input(detail::MiniJoinInput& join, unsigned rows) {
        auto& held = held_layer_input_;
        if (!held.held()) return false;
        if (held.rows != rows) {
            flush_layer_inputs();
            return false;
        }
        join.site = held.site;
        if (held.read_norm) {
            if (visit_barrier_stale_) {
                mini_gpu::clear(visit_barrier_.data(), visit_barrier_.span().size_bytes(), stream_);
                visit_barrier_stale_ = false;
            }
            join.site.read_norm = &held.transition;
            join.site.barrier = visit_barrier_.data();
        }
        join.context = this;
        join.separate = [](void* self) -> cudaError_t {
            static_cast<MiniForwardBackend*>(self)->flush_layer_inputs();
            return cudaSuccess;
        };
        return true;
    }
#endif
    // Visit cut, site controller_read (CUDA): a pass 1-2 controller of a decode window computes its readout in its
    // down launch (cuda_core::controller_block_banks_admits), so the readout launch disappears.
    [[nodiscard]] bool controller_read_site_enabled(unsigned rows) const {
        return !kBackendHip && calibration_ == nullptr &&
            exec::visit_cut::admitted(exec::visit_cut::enabled(), chunk_kind_ == serve::ResidentAppendKind::prefill,
                                      rows >= 2U && rows <= core::controller_block::kMaxRows);
    }
    // moe(), with the tail bound for its combine: sum = residual + convolved rows, BF16-rounded (the incumbent
    // add(residual, conv, sum, true)). `tape` empty: no tape. false: the visit's route has no grouped combine or did
    // not admit the tail; moe() ran unchanged and the caller convolves and adds.
    bool moe_window_tail(LayerVisit visit, MiniConstRows input, MiniMutableRows moe_output, MiniMutableRows history,
                         MiniMutableRows tape, MiniConstRows residual, MiniMutableRows sum) {
        // A shape the tail does not admit keeps the split chain (the site rule): moe() runs unchanged.
        if (!moe_window_tail_enabled(rows_of(input)) || history.size() != (kConvTaps - 1U) * kHiddenWidth ||
            moe_output.size() != input.size() || residual.size() != input.size() || sum.size() != input.size() ||
            (!tape.empty() && tape.size() != input.size())) {
            moe(visit, input, moe_output);
            return false;
        }
        const moe_core::grouped_rows::CombineWindowTail tail{
            attn_core::prepared_gqa_post_convolution_plan<MiniPreparedGqaShape>(),
            mini_post_convolution_weights(lag_weights_.data(), visit, true), history.data(), tape_rows(tape),
            sum.data(), residual.data(), false, true, attn_core::kPreparedGqaPostConvolutionRound};
        bool done = false;
        combine_tail_ = &tail;
        combine_tail_done_ = &done;
        struct Reset {
            MiniForwardBackend& backend;
            ~Reset() {
                backend.combine_tail_ = nullptr;
                backend.combine_tail_done_ = nullptr;
            }
        } reset{*this};
        moe(visit, input, moe_output);
        return done;
    }

#if defined(__HIPCC__)
    // MoE post-convolution and residual add inside the R1 down-combine launch (moe_core/r1_tail.hpp): one routed row on
    // the packed decode route. Read once at construction; STRIX_MOE_TAIL=0 keeps the separate convolution and add.
    [[nodiscard]] bool packed_moe_tail() const noexcept {
        return route_.packed_moe && !wide_expert_batch_decode_.uses_hip_fp16() &&
               !wide_expert_batch_decode_.admits_target(chunk_rows_, integer_kind_ == MiniAppendKind::decode,
                                                  chunk_kind_ == MiniAppendKind::prefill);
    }
    // The grouped route (short-WMMA image down) takes the same tail as the per-panel epilogue of its down launch
    // (moe_core::grouped_microscaled::launch_image_combine, STRIX_HIP_MOE_IMAGE_COMBINE); where that launch does not
    // admit it, moe_tail runs the incumbent convolution and add after moe().
    [[nodiscard]] bool moe_tail_enabled() const noexcept {
        return moe_tail_ && chunk_rows_ == 1U &&
               (packed_moe_tail() || moe_core::grouped_microscaled::image_combine_enabled());
    }

    // moe(), then convolve(moe stream) and add(residual, conv, sum, BF16 round) as one down-combine launch: the tail
    // carries the plan, weights, history and rounding of those two nodes.
    void moe_tail(LayerVisit visit, MiniConstRows input, MiniMutableRows moe_output, MiniMutableRows history,
                  MiniConstRows residual, MiniMutableRows conv_output, MiniMutableRows sum) {
        if (!moe_tail_enabled() || rows_of(input) != 1U || history.size() != (kConvTaps - 1U) * kHiddenWidth ||
            residual.size() != kHiddenWidth || conv_output.size() != kHiddenWidth || sum.size() != kHiddenWidth)
            throw std::invalid_argument("Inkling 2 Mini: incompatible MoE tail rows");
        static_assert(MiniPreparedGqaShape::kConvTaps == kConvTaps);
        const moe_core::r1_tail::ConvResidualTail<kConvTaps> tail{
            attn_core::prepared_gqa_post_convolution_plan<MiniPreparedGqaShape>(),
            mini_post_convolution_weights(lag_weights_.data(), visit, true), history.data(), conv_output.data(),
            residual.data(), sum.data(), attn_core::kPreparedGqaPostConvolutionRound, true,
        };
        static_assert(kConvTaps == moe_core::grouped_microscaled::kDownTailTaps);
        bool done = false;
        moe_tail_done_ = &done;
        struct Reset { bool*& slot; ~Reset() { slot = nullptr; } } reset{moe_tail_done_};
        moe_with(visit, input, moe_output, tail);
        if (done) return;
        // The incumbent nodes (MiniResidentDecoder convolve_add on the MoE stream: add(residual, conv), BF16 sum).
        constexpr auto moe = MiniConvolutionStream::moe;
        if (!try_convolve_add(visit, moe, MiniConstRows(moe_output), history, conv_output, residual, sum, false, true)) {
            convolve(visit, moe, MiniConstRows(moe_output), history, conv_output);
            add(residual, MiniConstRows(conv_output), sum, true);
        }
    }

    // The attention mirror of moe_tail: one decode row whose output projection stores its rounded row and, in the same
    // launch, the attention post convolution (history commit included) and the residual add, where the stage admits it
    // (attn_core::enqueue_prepared_gqa_output_tail; BF16 output on the tight rows). `addend` empty: the visit starts a
    // residual block, conv_output receives the convolved row and no add runs. Otherwise conv_output receives
    // addend + convolved row (unrounded, the incumbent add(conv, addend, false); IEEE addition commutes, so the sum
    // has the incumbent bits) and the convolved row itself is not stored (the incumbent add overwrote it).
    // Returns false when the stage was not admitted: attention ran unchanged and the caller convolves and adds.
    // STRIX_ATTN_TAIL=0 keeps the separate round, convolution and add.
    [[nodiscard]] bool attention_tail_enabled() const noexcept { return attention_tail_switch_ && chunk_rows_ == 1U; }
    //
    // `readout` (optional, an add visit only): the residual readout residual_read(readout->blocks, conv_output,
    // readout->site, {readout->output}) would run right after, as the tail launch's last-block epilogue where the
    // switch and residual_mix::tail_readout_admits allow it. On a pass-0 site the read+norm fusion admits, the same
    // epilogue also stores the layer-input RMS of the readout into readout->normalized (the bits of the transition
    // launch try_layer_read_norm would run; residual_mix::tail_readout_norm_admits); without `normalized` such a site
    // keeps its transition launch. readout->done is set when the readout ran (readout->normed when the norm ran too);
    // otherwise the caller reads as before.
    struct TailReadout {
        std::span<const MiniConstRows> blocks;
        std::string_view site;
        MiniMutableRows output;
        MiniMutableRows normalized{};
        bool done = false;
        bool normed = false;
    };
    bool attention_tail(LayerVisit visit, MiniResidentChunk chunk, MiniConstRows query, MiniConstRows key,
                        MiniConstRows value, const MiniResidentVisitState& state, MiniMutableRows output,
                        MiniMutableRows history, MiniMutableRows conv_output, MiniConstRows addend,
                        TailReadout* readout = nullptr) {
        if (readout) readout->done = readout->normed = false;
        const bool add = !addend.empty();
        if (!attention_tail_enabled() || rows_of(query) != 1U || history.size() != (kConvTaps - 1U) * kHiddenWidth ||
            output.size() != kHiddenWidth || conv_output.size() != kHiddenWidth ||
            (add && addend.size() != kHiddenWidth))
            throw std::invalid_argument("Inkling 2 Mini: incompatible attention tail rows");
        static_assert(MiniPreparedGqaShape::kConvTaps == kConvTaps);
        const moe_core::r1_tail::ConvResidualTail<kConvTaps> tail{
            attn_core::prepared_gqa_post_convolution_plan<MiniPreparedGqaShape>(),
            mini_post_convolution_weights(lag_weights_.data(), visit, false), history.data(),
            add ? nullptr : conv_output.data(), add ? addend.data() : nullptr, add ? conv_output.data() : nullptr,
            attn_core::kPreparedGqaPostConvolutionRound, false,
        };
        // The tail's own legality plus disjointness from the projection's store (the GEMV writes `output` while
        // other waves stage history / addend: no byte may be shared).
        const auto f = moe_core::r1_tail::footprint(tail, 1U, kHiddenWidth);
        const auto out = moe_core::r1_tail::range_of(output.data(), output.size(), sizeof(float));
        bool admitted = moe_core::r1_tail::admits(tail, 1U, kHiddenWidth);
        for (const auto& r : f.reads) admitted = admitted && !moe_core::r1_tail::overlap(r, out);
        for (const auto& w : f.writes) admitted = admitted && !moe_core::r1_tail::overlap(w, out);
        if (!admitted) {
            attention(visit, chunk, query, key, value, state, output);
            return false;
        }
        std::optional<core::residual_mix::ReadoutTail<moe_core::r1_tail::ConvResidualTail<kConvTaps>, core::residual_mix::TransitionNormAfter>> read_tail;
        const bool norm_site = visit.pass == 0U && residual_read_norm_enabled(conv_output);
        if (readout && add && tail_readout_switch_ && (!norm_site || !readout->normalized.empty())) {
            core::residual_mix::MixArgs mix{};
            const std::array outputs{readout->output};
            const auto queries = weights_.f32(readout->site);
            // The readout output is written by the last block only: no other byte of the launch may share it.
            const auto read_out =
                moe_core::r1_tail::range_of(readout->output.data(), readout->output.size(), sizeof(float));
            bool fused = core::residual_mix::bind_residual_read(mix, readout->blocks, conv_output, queries,
                                                                std::span<const MiniMutableRows>(outputs),
                                                                kHiddenWidth, kMaxContext, 1e-6F) &&
                         core::residual_mix::tail_readout_admits(mix) &&
                         !moe_core::r1_tail::overlap(read_out, out);
            for (const auto& r : f.reads) fused = fused && !moe_core::r1_tail::overlap(r, read_out);
            for (const auto& w : f.writes) fused = fused && !moe_core::r1_tail::overlap(w, read_out);
            for (const auto& block : readout->blocks)
                fused = fused && !moe_core::r1_tail::overlap(
                                     moe_core::r1_tail::range_of(block.data(), block.size(), sizeof(float)), read_out);
            core::residual_mix::TransitionNormAfter after{};
            if (fused && norm_site) {
                // The layer-input RMS of the MoE site (try_layer_read_norm's gain and epsilon), stored by the last block
                // only: its image may share no byte with the launch's other images or the readout row.
                after = {{weights_.bf16(mini_layer_parameter(visit.physical_layer,
                                                             mini_input_norm_suffix(visit, MessagePath::moe))).data(),
                          readout->normalized.data()},
                         kMiniHipRmsEpsilon};
                const auto norm_out = moe_core::r1_tail::range_of(readout->normalized.data(),
                                                                  readout->normalized.size(), sizeof(float));
                fused = readout->normalized.size() == kHiddenWidth &&
                        core::residual_mix::tail_readout_norm_admits(mix, after.norm) &&
                        !moe_core::r1_tail::overlap(norm_out, out) && !moe_core::r1_tail::overlap(norm_out, read_out) &&
                        !moe_core::r1_tail::overlap(norm_out, moe_core::r1_tail::range_of(
                                                                  queries.data(), queries.size(), sizeof(float)));
                for (const auto& r : f.reads) fused = fused && !moe_core::r1_tail::overlap(r, norm_out);
                for (const auto& w : f.writes) fused = fused && !moe_core::r1_tail::overlap(w, norm_out);
                for (const auto& block : readout->blocks)
                    fused = fused && !moe_core::r1_tail::overlap(
                                         moe_core::r1_tail::range_of(block.data(), block.size(), sizeof(float)), norm_out);
            }
            if (fused) read_tail.emplace(core::residual_mix::ReadoutTail<moe_core::r1_tail::ConvResidualTail<kConvTaps>, core::residual_mix::TransitionNormAfter>{
                tail, mix, tail_readout_counter_.data(), after});
        }
        attention_tail_ = &tail;
        attention_readout_tail_ = read_tail ? &*read_tail : nullptr;
        attention_tail_ran_ = false;
        try {
            attention(visit, chunk, query, key, value, state, output);
        } catch (...) {
            attention_tail_ = nullptr;
            attention_readout_tail_ = nullptr;
            throw;
        }
        attention_tail_ = nullptr;
        attention_readout_tail_ = nullptr;
        if (readout && read_tail && attention_tail_ran_) {
            readout->done = true;
            readout->normed = read_tail->after.norm.output != nullptr;
            if (readout->normed) {
                exec::record_fusion_site(exec::FusionSite::read_norm);
                exec::record_fusion_site(exec::FusionSite::read_norm_queries, 1U);
            }
        }
        return attention_tail_ran_;
    }
#else
    // Visit cut, site attention_tail (exec/visit_cut_switch.hpp): a decode window of 2..8 rows of one sequence whose
    // output projection runs its sigmoid gate as the tile's prologue and stores its rounded rows, and in the same
    // launch the attention post convolution with its tape store, its history commit and the residual add
    // (cuda_core::dense_bf16_mma3_rows_gated_tail: the gate, round, convolution and add functions of the separate
    // launches on the rows tile's K chains, so the stored bytes are the split chain's). Seven launches of a taped add
    // visit (gate, projection, round, tape copy, convolution, commit, add) become one.
    // The residual readout + layer-input norm of the MoE site that follows an add visit's tail (the launch
    // try_layer_read_norm would run next): with the persistent visit chosen (STRIX_PERSISTENT_VISIT and its measured
    // costs, exec/visit_cut_switch.hpp) and a pass-0 site, the tail launch runs it as a second phase behind a grid
    // barrier and sets `done`; otherwise the caller reads and norms as before.
    struct WindowReadout {
        std::span<const MiniConstRows> blocks;
        std::string_view site;
        MiniMutableRows output;
        MiniMutableRows normalized;
        bool done = false;
    };
    // The tail bound for the output stage of the attention() call in flight (null: none).
    struct WindowTail {
        const float* taps;
        float* history;
        float* tape;
        float* output;
        const float* residual;
        WindowReadout* readout;
        bool ran = false;
    };
    WindowTail* window_tail_ = nullptr;
    // Epoch-tagged barrier words of the persistent visit kernels (cuda/core/visit_barrier.cuh ClearingWords: two
    // 64-bit words per barrier; every persistent kernel of this backend uses barrier 0 of its own launch).
    mini_gpu::Buffer<unsigned long long> visit_barrier_{2U};
    // Releases this backend's claim on the process's barrier kernels (cuda/core/visit_barrier.cuh) with the words.
    struct BarrierClaim {
        const void* words;
        ~BarrierClaim() { cuda_core::release_persistent_visit(words); }
    } visit_barrier_claim_{visit_barrier_.data()};
    // Site controller_site of the visit cut: the held controller tails of the open site and one scratch slice per
    // controller (message + tail scratch of a window of at most kRows rows). No buffer with the switch off.
    struct CudaControllerSite {
        static constexpr unsigned kRows = core::controller_block::kMaxRows;
        static constexpr std::size_t kStride = (kMiniController.scratch_elements(kRows) + 3U) / 4U * 4U;
        std::optional<mini_gpu::Buffer<float>> buffer;
        float* scratch = nullptr;
        core::controller_block::Streams held{};
        unsigned slices = 0U;
        bool open = false;
        CudaControllerSite() {
            if (!exec::visit_cut::enabled()) return;
            buffer.emplace(core::controller_block::kMaxStreams * kStride);
            scratch = buffer->data();
        }
        [[nodiscard]] bool owns(const float* p) const noexcept {
            return scratch != nullptr && p >= scratch && p < scratch + core::controller_block::kMaxStreams * kStride;
        }
        // The next slice of the open site for a window of `rows` rows (2..kRows); empty: the shared scratch.
        [[nodiscard]] std::span<float> slice(unsigned rows) noexcept {
            if (!open || rows < 2U || rows > kRows || slices >= core::controller_block::kMaxStreams) return {};
            return {scratch + std::size_t{slices++} * kStride, kStride};
        }
    };
    mutable CudaControllerSite cuda_controller_site_{};  // check() drops it on a failed stage
    // Set by a failed stage (check(), or an error start_chunk still finds on the runtime, e.g. a failed graph
    // replay): the next persistent launch zeroes the barrier words first. Best effort: the launches' epochs are what
    // keeps a launch from passing on another launch's partial count.
    mutable bool visit_barrier_stale_ = false;
    [[nodiscard]] bool attention_window_tail_enabled(unsigned rows) const {
        return exec::visit_cut::admitted(exec::visit_cut::enabled(), chunk_kind_ == serve::ResidentAppendKind::prefill,
                                         exec::visit_cut::tail_rows(rows)) && calibration_ == nullptr;
    }
    // attention(), with the tail bound for its output stage. `addend` empty: the visit starts a residual block and
    // tail_output receives the convolved rows; otherwise tail_output receives convolved + addend (the incumbent
    // add(conv, addend, false)). `tape` empty: no tape. false: the stage did not admit the tail, attention ran
    // unchanged and the caller convolves and adds.
    bool attention_window_tail(LayerVisit visit, MiniResidentChunk chunk, MiniConstRows query, MiniConstRows key,
                               MiniConstRows value, const MiniResidentVisitState& state, MiniMutableRows output,
                               MiniMutableRows history, MiniMutableRows tape, MiniMutableRows tail_output,
                               MiniConstRows addend, WindowReadout* readout = nullptr) {
        if (readout) readout->done = false;
        // A shape the tail does not admit keeps the split chain (the site rule): attention() runs unchanged.
        if (!attention_window_tail_enabled(rows_of(query)) || history.size() != (kConvTaps - 1U) * kHiddenWidth ||
            output.size() != query.size() || tail_output.size() != output.size() ||
            (!tape.empty() && tape.size() != output.size()) || (!addend.empty() && addend.size() != output.size())) {
            attention(visit, chunk, query, key, value, state, output);
            return false;
        }
        WindowTail tail{mini_post_convolution_weights(lag_weights_.data(), visit, false), history.data(),
                        tape_rows(tape), tail_output.data(), addend.empty() ? nullptr : addend.data(),
                        addend.empty() ? nullptr : readout};
        window_tail_ = &tail;
        struct Reset { WindowTail*& slot; ~Reset() { slot = nullptr; } } reset{window_tail_};
        attention(visit, chunk, query, key, value, state, output);
        return tail.ran;
    }
#endif

private:
    // Defined in the decode translation unit of each backend, which instantiates it for every tail in use.
    template <class Tail>
    void moe_with(LayerVisit visit, MiniConstRows input, MiniMutableRows output, const Tail& tail);

private:
    template <class Config>
    mini_integer_moe::Override<Config> integer_moe(unsigned layer) const {
        return integer_ ? integer_->moe<Config>(integer_kind_, layer) : mini_integer_moe::Override<Config>{};
    }

#if !defined(__HIPCC__)
    void require_prompt_fp8_attention() const {
        if (tensor_weights_)
            throw std::invalid_argument("choose one attention projection format");
        if (!cuda_core::dense_big_fast8_supported() || weights_.compact() ||
            weights_.attention_certificate().route(core::Bf16Operand::bf16_exact) != core::Bf16Operand::bf16_exact)
            throw std::invalid_argument("STRIX_INK_PREFILL_FP8 requires sm120 and BF16 attention weights");
    }

    [[nodiscard]] bool prompt_fp8_chunk() const noexcept {
        return prompt_fp8_ && chunk_kind_ == MiniAppendKind::prefill && chunk_rows_ > 1U &&
               (prompt_fp8_attention_ || (chunk_w4a4_ && moe_core::grouped_w4a4::uses_mxfp8(moe_w4a4_class_)));
    }

    struct PromptFp8Weights {
        using Binding = core::PreparedBf16Projection<cuda_core::DenseE4m3Image>;
        static constexpr auto kRoles = attn_core::kPromptFp8AttentionRoles.size();

        PromptFp8Weights(std::size_t code_count, std::size_t scale_count, unsigned rows, unsigned width,
                         std::size_t role_count, bool full)
            : weight_codes(code_count), weight_scales(scale_count), weight_failures(kPhysicalLayers * role_count),
              activation_codes(std::size_t{rows} * width), activation_scales(rows), activation_failures(2U),
              activation{activation_codes.data(), activation_scales.data(), activation_failures.data(), width, sizeof(float),
                         activation_failures.data() + 1U}, max_width(width), full_attention(full) {}

        mini_gpu::Buffer<std::uint8_t> weight_codes;
        mini_gpu::Buffer<float> weight_scales;
        mini_gpu::Buffer<unsigned> weight_failures;
        mini_gpu::Buffer<std::uint8_t> activation_codes;
        mini_gpu::Buffer<float> activation_scales;
        mini_gpu::Buffer<unsigned> activation_failures;
        cuda_core::DenseE4m3Image activation;
        unsigned max_width;
        bool full_attention;
        std::array<std::array<Binding, kRoles>, kPhysicalLayers> bindings{};
    };

    void build_prompt_fp8(bool full_attention);

    std::unique_ptr<PromptFp8Weights> prompt_fp8_;
    bool prompt_fp8_attention_ = false;
#endif
#if defined(__HIPCC__)
    // Rotated images of the covered attention calls of every layer (one image per call: its selected projections in
    // call order), built from the resident BF16 matrices.
    void build_dense_a4w4(unsigned roles) {
        namespace ip = core::iu4a4_projections;
        using Role = MiniAttentionProjection;
        a4w4_keys_.clear();
        a4w4_layouts_.clear();
        a4w4_seals_.clear();
        a4w4_images_.clear();
        a4w4_codes_.clear();
        a4w4_steps_.clear();
        a4w4_ = {};
        if (roles == 0U || weights_.compact()) return;
        unsigned widest = 0U;
        struct Member {
            Role role;
            unsigned bit;
        };
        const auto add = [&](unsigned layer, std::initializer_list<Member> group) {
            std::array<Role, ip::kMaxSegments> chosen{};
            std::array<unsigned, ip::kMaxSegments> outputs{};
            unsigned count = 0U;
            for (const auto& member : group)
                if ((roles & member.bit) != 0U) {
                    chosen[count] = member.role;
                    outputs[count++] = mini_attention_projection_spec(member.role).output_width;
                }
            if (count == 0U) return;
            const unsigned in = mini_attention_projection_spec(chosen[0]).input_width;
            const ip::Layout layout = ip::make_layout(in, std::span<const unsigned>(outputs.data(), count));
            if (!layout.admitted()) throw std::runtime_error("Inkling 2 Mini: dense A4W4 call layout refused");
            ip::Bf16Segments source{};
            source.layout = layout;
            const auto image = static_cast<unsigned>(a4w4_images_.size());
            for (unsigned s = 0; s < count; ++s) {
                const auto spec = mini_attention_projection_spec(chosen[s]);
                const std::string name = "layers." + std::to_string(layer) + "." + std::string(spec.tensor_suffix);
                const std::uint16_t* data = nullptr;
                std::size_t pitch = spec.input_width;
                if (chosen[s] == Role::output) {  // resident with a row pitch (mini_device_projection_weights reads it so)
                    const auto view = weights_.bf16_rows(name);
                    if (view.rows != spec.output_width || view.columns != spec.input_width ||
                        view.row_bytes % sizeof(std::uint16_t) != 0U || view.row_bytes / sizeof(std::uint16_t) < in)
                        throw std::runtime_error("Inkling 2 Mini: dense A4W4 weight shape: " + name);
                    data = view.data;
                    pitch = static_cast<std::size_t>(view.row_bytes) / sizeof(std::uint16_t);
                } else {
                    const auto view = weights_.bf16(name);
                    if (view.size() != std::size_t{spec.input_width} * spec.output_width)
                        throw std::runtime_error("Inkling 2 Mini: dense A4W4 weight shape: " + name);
                    data = view.data();
                }
                if (spec.input_width != in) throw std::runtime_error("Inkling 2 Mini: dense A4W4 call widths differ: " + name);
                source.weights[s] = data;
                source.pitch[s] = pitch;
                a4w4_keys_.push_back({data, image, s});
            }
            auto& codes = a4w4_codes_.emplace_back(layout.weight_code_bytes());
            auto& steps = a4w4_steps_.emplace_back(layout.weight_step_bytes() / sizeof(float));
            check(ip::enqueue_build_image(source, codes.data(), steps.data(), stream_));
            // Sealed for unrounded stores: a folded-round call (the output projection under the prepared round fold asks
            // RoundPolicy::separate) is refused by the class and keeps its BF16 route.
            const auto seal = ip::seal_of(source, ip::RoundPolicy::none);
            a4w4_layouts_.push_back(layout);
            a4w4_seals_.push_back(seal);
            a4w4_images_.push_back({codes.data(), steps.data(), layout, seal});
            widest = std::max(widest, in);
        };
        // The calls of enqueue_prepared_gqa: a local layer projects query, relative, sink, gate, key and value from one
        // input in one call (the sink keeps the BF16 route: 24 outputs); a full layer makes three calls (query group,
        // key + key taps, value + value taps). The output projection is its own call.
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            if (is_full_attention(layer)) {
                add(layer, {{Role::query, kMiniDenseQuery}, {Role::relative, kMiniDenseRelative},
                            {Role::output_gate, kMiniDenseGate}});
                add(layer, {{Role::key, kMiniDenseKey}, {Role::key_taps, kMiniDenseKey}});
                add(layer, {{Role::value, kMiniDenseValue}, {Role::value_taps, kMiniDenseValue}});
            } else {
                add(layer, {{Role::query, kMiniDenseQuery}, {Role::relative, kMiniDenseRelative},
                            {Role::output_gate, kMiniDenseGate}, {Role::key, kMiniDenseKey}, {Role::value, kMiniDenseValue}});
            }
            add(layer, {{Role::output, kMiniDenseOutput}});
        }
        mini_gpu::synchronize(stream_);
        if (a4w4_images_.empty()) return;
        a4w4_act_codes_.emplace(ip::workspace_code_bytes(max_rows_, widest));
        a4w4_act_u_.emplace(ip::workspace_u_bytes(max_rows_, widest) / sizeof(std::uint32_t));
        a4w4_act_base_.emplace(ip::workspace_base_bytes(max_rows_) / sizeof(float));
        a4w4_.keys = a4w4_keys_;
        a4w4_.layouts = a4w4_layouts_;
        a4w4_.seals = a4w4_seals_;
        a4w4_.images = a4w4_images_;
        a4w4_.workspace = {a4w4_act_codes_->data(), a4w4_act_u_->data(), a4w4_act_base_->data(), max_rows_, widest};
        std::fprintf(stderr, "Inkling dense_a4w4 roles %u images %zu\n", roles, a4w4_images_.size());
    }

    // Rotated images of both expert projections of every admitted layer (gate/up in the paired column order), built once
    // from the resident matrices; a layer whose matrices do not sit at one code stride keeps the BF16 tile.
    static constexpr unsigned kMiniPolicyPrefillRows = 128U;  // a row count of the table's prefill regime
    void build_iu4_images(bool policy_recipe) {
        namespace gi = moe_core::grouped_iu4a4;
        namespace a4 = lowprec::a4;
        static constexpr a4::Policy policy = STRIX_A4_POLICY(model_data::inkling2_mini::moe);
        // The class runs both projections of a layer or neither, with H128 and activation groups of 32: a policy layer
        // with either projection at A8 keeps the BF16 tile.
        static_assert(policy.gate_up.rotation == 128U && policy.gate_up.group == 32U && policy.down.rotation == 128U &&
                      policy.down.group == 32U && policy.gate_up.smooth == a4::Smooth::off && policy.down.smooth == a4::Smooth::off,
                      "the inkling2-mini a4_policy must stay inside grouped-iu4a4-rot");
        const auto rule = policy_recipe && policy.gate_up.weight == a4::WeightRule::mse_clip ? gi::rot::WeightRule::mse_clip
                                                                                             : gi::rot::WeightRule::amax;
        unsigned policy_kept = 0U;
        using weight::microscaled::MatrixFormat;
        constexpr unsigned gate_width = 2U * kExpertWidth;
        const std::size_t gate_codes = gi::image_code_bytes(kHiddenWidth, gate_width);
        const std::size_t gate_steps = gi::image_step_floats(kHiddenWidth, gate_width);
        const std::size_t down_codes = gi::image_code_bytes(kExpertWidth, kHiddenWidth);
        const std::size_t down_steps = gi::image_step_floats(kExpertWidth, kHiddenWidth);
        unsigned built = 0U;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            const auto experts = weights_.experts(layer);
            if (experts.size() != kExperts || kExperts < 2U) continue;
            if (policy_recipe && (policy.act_class(layer, a4::Projection::gate_up) != a4::ActClass::a4 ||
                                  policy.act_class(layer, a4::Projection::down) != a4::ActClass::a4)) {
                ++policy_kept;
                continue;
            }
            std::array<weight::microscaled::PackedMatrix, kExperts> gate{}, down{};
            for (unsigned e = 0; e < kExperts; ++e) gate[e] = experts[e].gate_up, down[e] = experts[e].down;
            const auto stride = [](const auto& m) { return static_cast<std::size_t>(m[1].codes - m[0].codes); };
            if (!gi::expert_codes_strided(gate, gate[0].codes, stride(gate)) ||
                !gi::expert_codes_strided(down, down[0].codes, stride(down)))
                continue;
            auto& codes = iu4_codes_.emplace_back(std::size_t{kExperts} * (gate_codes + down_codes));
            auto& steps = iu4_steps_.emplace_back(std::size_t{kExperts} * (gate_steps + down_steps));
            gi::LayerImages& im = iu4_images_[layer];
            im.gate_up = {codes.data(), steps.data(), gate_codes, gate_steps, kExperts};
            im.down = {codes.data() + std::size_t{kExperts} * gate_codes, steps.data() + std::size_t{kExperts} * gate_steps,
                       down_codes, down_steps, kExperts};
            im.gate_up_codes = gate[0].codes;
            im.gate_up_stride = stride(gate);
            im.down_codes = down[0].codes;
            im.down_stride = stride(down);
            for (unsigned e = 0; e < kExperts; ++e) {
                const auto run = [&]<MatrixFormat F>() {
                    gi::enqueue_requantise_expert<F>(gate[e], kExpertWidth, kHiddenWidth, gate_width,
                                                     im.gate_up.codes + e * gate_codes, im.gate_up.steps + e * gate_steps, stream_, rule);
                    gi::enqueue_requantise_expert<F>(down[e], 0U, kExpertWidth, kHiddenWidth,
                                                     im.down.codes + e * down_codes, im.down.steps + e * down_steps, stream_, rule);
                };
                if (MiniMoeConfig::format(layer) == MatrixFormat::nvfp4) run.template operator()<MatrixFormat::nvfp4>();
                else run.template operator()<MatrixFormat::mxfp8>();
            }
            check(hipGetLastError());
            ++built;
        }
        mini_gpu::synchronize(stream_);
        moe_iu4_ = built > 0U;
        const auto act = gi::act_bytes(max_rows_, max_rows_ * kExpertsPerToken, kHiddenWidth, kExpertWidth);
        if (moe_iu4_ && !moe_nvfp4_) moe_nvfp4_.emplace(act);
        if (policy_recipe)
            std::fprintf(stderr, "strix-moe-iu4a4 selected by the shared expert GEMM table: a4_policy recipe gate/up %s down %s, "
                                 "%u layers kept on the BF16 tile by a8_layers\n",
                         a4::identity(policy.gate_up).data(), a4::identity(policy.down).data(), policy_kept);
        std::fprintf(stderr, "strix-moe-iu4a4 %s layers %u/%u (rotated expert images %.2f GB)\n",
                     rule == gi::rot::WeightRule::mse_clip ? "grouped-iu4a4-rot-v2" : moe_core::grouped_iu4a4::kArithmeticId,
                     built, kPhysicalLayers, double(built) * double(kExperts) * double(gate_codes + down_codes + 4U * (gate_steps + down_steps)) / 1e9);
    }
#endif
    // The row geometry of a chunk and the prompt-row rule of the bound W4A4 class (mini_resident_chunk_route). The class
    // quantises each token row on its own and sums each (row, output) in a fixed K order, so a prompt row's bits do not
    // depend on how the prompt is chunked.
    void select_route(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width, unsigned live_rows) {
        // Cohorts may schedule independent decode lanes with the verify kernel form. The receipt still names
        // the full decode cohort and the active width of this pass.
        const auto weight_kind = decode_cohort_width ? MiniAppendKind::decode : kind;
        integer_kind_ = weight_kind;
        attention_weights_.select(weight_kind, rows, rows);
        compact_chunk_ = compact_weight_format(weight_kind, rows, decode_cohort_width);
        bool grouped_low_bit = moe_w4a4_bound();
#if !defined(__HIPCC__)
        if (moe_w4a4_class_ == moe_core::grouped_w4a4::Activations::mxfp8 && rows <= 1U) grouped_low_bit = false;
#endif
        route_ = mini_integer_chunk_route(kind, rows, packed_decode_, grouped_low_bit, cohort_rows_, grouped_prefill_,
                                          integer_ && integer_->moe_active(integer_kind_), fixed_prompt_moe_rows());
#if defined(__HIPCC__)
        if (kind == MiniAppendKind::prefill && fixed_prompt_moe_rows()) {
            static const bool receipt = [] {
                std::fprintf(stderr, "strix-fixed-prompt-moe/v1 prompt_rows=r1-rows identity=%s\n",
                             serve::ResidentDensePolicy::hip_candidate_identity);
                return true;
            }();
            (void)receipt;
        }
#endif
        chunk_kind_ = kind;
#if defined(__HIPCC__)
        chunk_iu4_ = iu4_on_ && kind == MiniAppendKind::prefill && rows > 1U;
        chunk_a4w4_ = a4w4_on_ && kind == MiniAppendKind::prefill && rows > 1U;
#else
        chunk_w4a4_ = mini_w4a4_rows(grouped_low_bit, kind);
#endif
        verify_union_chunk_ = kind == MiniAppendKind::verify && decode_cohort_width == 0U &&
                              rows > 1U && rows <= moe::expert_union::max_rows;
        route_flag_rows_ = route_.packed_moe ? rows : 1U;
        chunk_rows_ = rows;
        chunk_live_rows_ = live_rows;
        attention_weights_.select(weight_kind, rows, live_rows ? live_rows : rows);
    }

    void clear_flags() {
        const auto flags = active_flags();
        mini_gpu::clear(flags.data(), flags.size_bytes(), stream_);
#if !defined(__HIPCC__)
        if (prompt_fp8_chunk())
            mini_gpu::clear(prompt_fp8_->activation.sticky_failure, sizeof(unsigned), stream_);
#endif
    }

    [[nodiscard]] std::span<unsigned> active_flags() {
        auto flags = flags_.span();
#if defined(__HIPCC__)
        if (!stage_program_flags_.empty()) flags = stage_program_flags_;
#endif
        return flags.first((1U + route_flag_rows_) * kLogicalVisits);
    }

    // Packed MoE (inkling2_mini_forward_packed_moe.inc), defined in the decode translation unit of each backend.
#if defined(__HIPCC__)
    template <class Tail>
    void enqueue_packed_decode(unsigned layer, unsigned rows, MiniConstRows input, MiniMutableRows logits, MiniConstRows bias,
                               MiniMutableRows output, MiniMoeResidentRouteBuffers route,
                               std::span<const MiniMoeExpert> matrices, unsigned* failure,
                               std::span<const std::uint16_t> router, moe_core::RoutePrune prune,
                               unsigned* packed_ids, float* packed_weights, const Tail& tail,
                               const moe_core::microscaled_r1::ExpertBatchDecodeWorkspace& scratch);
#else
    template <class Tail>
    void enqueue_packed_decode(unsigned layer, unsigned rows, MiniConstRows input, MiniConstRows logits, MiniConstRows bias,
                               MiniMutableRows output, MiniMoeResidentRouteBuffers route,
                               std::span<const MiniMoeExpert> matrices, unsigned* failure, moe_core::RoutePrune prune,
                               unsigned* packed_ids, float* packed_weights, const Tail& tail,
                               const moe_core::microscaled_r1::ExpertBatchDecodeWorkspace& scratch);
#endif

    template <unsigned TopK, class Tail>
    void enqueue_packed_experts(unsigned layer, unsigned rows, MiniConstRows input, MiniMutableRows output,
                                const unsigned* ids, const float* route_weights, std::span<const MiniMoeExpert> matrices,
                                unsigned* failure, [[maybe_unused]] const Tail& tail,
                                const moe_core::microscaled_r1::ExpertBatchDecodeWorkspace& scratch);

#if defined(__HIPCC__)
    // One launch per pass for every pass 1-2 controller message (2 x kMiniMessageQueryRows single-query readouts of
    // the captured bank, residual_mix::launch_bank_batch); each row is the readout its controller would issue. One
    // routed row only (decode); other shapes keep the per-controller readout.
    void enqueue_message_batch(const std::array<MiniMutableRows, 2>& normalized) {
        batched_bank_ = {};
        if (!bank_batch_ || normalized[0].size() != kHiddenWidth || normalized[1].size() != kHiddenWidth) return;
        const auto queries = weights_.f32("middle_cycle_cross_pass_queries");
        const auto kv_queries = weights_.f32("middle_cycle_cross_pass_kv_queries");
        constexpr auto rows = std::size_t{kMiniMessageQueryRows} * kHiddenWidth;
        const auto controller = controller_.span();
        if (queries.size() != rows || kv_queries.size() != rows ||
            controller.size() < kMiniController.scratch_elements_per_row() + 2U * rows)
            return;
        auto* messages = controller.data() + kMiniController.scratch_elements_per_row();
        core::residual_mix::BankBatchArgs args{};
        args.banks[0] = normalized[0].data();
        args.banks[1] = normalized[1].data();
        args.sets[0] = {queries.data(), messages, kMiniMessageQueryRows};
        args.sets[1] = {kv_queries.data(), messages + rows, kMiniMessageQueryRows};
        args.width = kHiddenWidth;
        args.bank_count = 2U;
        args.set_count = 2U;
        args.epsilon = kMiniController.epsilon;
        args.normalized = true;
        if (!core::residual_mix::fits(args)) return;
        check(core::residual_mix::launch_bank_batch(args, stream_));
        batched_bank_ = {normalized[0].data(), normalized[1].data()};
    }
#endif

    [[nodiscard]] unsigned rows_of(MiniConstRows input) const {
        const auto rows = input.size() / kHiddenWidth;
        if (rows == 0U || rows > max_rows_ || input.size() % kHiddenWidth != 0U)
            throw std::invalid_argument("Inkling 2 Mini: rows exceed the resident workspace");
        return static_cast<unsigned>(rows);
    }

    static constexpr std::size_t attention_elements(unsigned rows) {
        return std::size_t{rows} * (4U * kKvWidth + 2U * kKvHeads * kConvTaps +
            kQueryHeads * kRelativeWidth + 4U * kQueryWidth + kQueryHeads * kRelativeExtent + kQueryHeads
#if defined(__HIPCC__)
            + kQueryWidth / 2U  // the u16 operand image of the prefill projections
#endif
            );
    }

#if !defined(__HIPCC__)
    [[nodiscard]] serve::ResidentDenseRows cuda_dense_rows() const noexcept {
        static_assert(serve::ResidentDensePolicy::short_rows == cuda_core::kMaxShortRows);
        return dense_policy_.packed_route(chunk_kind_, route_.packed_moe, chunk_rows_,
                                          programs_.packs_resident_verify_dense());
    }
    [[nodiscard]] const device::Profile* cuda_rows_profile(serve::ResidentDenseRows route) const noexcept {
        if (route == serve::ResidentDenseRows::packed_window) return programs_.resident_verify_dense_profile();
        return route == serve::ResidentDenseRows::automatic ? nullptr : step_projection_profile();
    }
#endif
    static constexpr std::size_t route_elements(unsigned rows, unsigned tiles) {
        return std::size_t{rows} * (4U * kExpertsPerToken + 1U) + 2U * kExperts + 2U * tiles + 3U;
    }

    std::vector<attn_core::PreparedGqaGroup> prep_groups_;
#if defined(__HIPCC__)
    std::vector<attn_core::dense::PreparedBf16Lane> lanes_;
    bool force_wide_verify_ = false;
    // Opt-in while native identity and workload qualification are pending.
    bool share_decode_kv_ = envcfg::flag("STRIX_INKLING_HIP_COHORT_KV", false);
    bool verify_lanes_{false};  // verify rows lever (set_verify_lanes): verify windows attend in one lanes launch set
#endif
#if !defined(__HIPCC__)
    std::vector<attn::lanes::PreparedBf16Lane> lane_scratch_;  // cohort attention lanes of one visit
#endif
    unsigned paged_attention_group_{};
    const MiniTargetTensorWeights* tensor_weights_{};
    serve::ResidentAttentionWeights attention_weights_;
    const MiniResidentWeights& weights_;
    mini_gpu::Stream stream_;
    unsigned max_rows_;
    bool packed_decode_;
    bool wide_served_rows_ = false;
    serve::ResidentDensePolicy dense_policy_{};
#if defined(__HIPCC__)
    attn::HipDecodeWmma hip_attention_wmma_{};
    static constexpr bool cuda_small_moe_union_ = false;
#else
    bool cuda_small_moe_union_{};
#endif
    bool cohort_rows_;  // packed cohort decode passes of up to max_rows_ lanes (mini_packed_cohort_rows)
    bool grouped_prefill_ = false;  // keep_prefill_grouped (served held-back route, CUDA)
#if !defined(__HIPCC__)
    moe_core::grouped_microscaled::Decode moe_decode_ = mini_cuda_moe_decode();
    moe_core::grouped_microscaled::Schedule moe_schedule_ = mini_cuda_moe_schedule();
    bool moe_w4a4_ = false, chunk_w4a4_ = false;
    serve::ResidentPackedPagedAttention packed_paged_attention_;
    serve::ResidentStepAttentionSplit step_attention_split_;
    cuda_core::PreparedDecodeLanes cuda_decode_lanes_ = cuda_core::PreparedDecodeLanes::legacy;
    bool attention_projected_bias_ = false;  // lever inkling2-mini-attn-projected-bias@1 (resolved; set once after load)
    std::uint64_t projected_dispatches_ = 0;  // projected-bias appends submitted (projected_attention_dispatches)
    moe_core::grouped_w4a4::Activations moe_w4a4_class_ = moe_core::grouped_w4a4::Activations::nvfp4;
    std::array<bool, kPhysicalLayers> moe_w4a4_layer_{};
    std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> moe_nvfp4_;
    std::array<moe_core::grouped_w4a4::Activations, kPhysicalLayers> moe_decode_operands_{};
    std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> moe_decode_image_;
#if !defined(__HIPCC__)
    std::array<bool, kPhysicalLayers> small_m_ready_{};
    std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> small_m_arena_;
#endif
#else
    bool moe_iu4_ = false, iu4_on_ = false, chunk_iu4_ = false;  // images built, class selected, this chunk
    std::array<moe_core::grouped_iu4a4::LayerImages, kPhysicalLayers> iu4_images_{};
    std::deque<mini_gpu::Buffer<std::uint8_t>> iu4_codes_;  // deque: Buffer is not movable
    std::deque<mini_gpu::Buffer<float>> iu4_steps_;
    std::optional<mini_gpu::Buffer<std::uint8_t>> moe_nvfp4_;  // A4 activation images of a pass (grouped_iu4a4::act_bytes)
    // A4W4 dense lever: call images (deque: Buffer is not movable), their keys / layouts, the row workspace.
    unsigned a4w4_roles_ = 0U;
    bool a4w4_on_ = false, chunk_a4w4_ = false;  // images built, this chunk
    std::deque<mini_gpu::Buffer<std::uint8_t>> a4w4_codes_;
    std::deque<mini_gpu::Buffer<float>> a4w4_steps_;
    std::vector<core::iu4a4_projections::SegmentKey> a4w4_keys_;
    std::vector<core::iu4a4_projections::Layout> a4w4_layouts_;
    std::vector<core::iu4a4_projections::Seal> a4w4_seals_;
    std::vector<core::iu4a4_projections::Image> a4w4_images_;
    std::optional<mini_gpu::Buffer<std::uint8_t>> a4w4_act_codes_;
    std::optional<mini_gpu::Buffer<std::uint32_t>> a4w4_act_u_;
    std::optional<mini_gpu::Buffer<float>> a4w4_act_base_;
    detail::MiniHipDenseA4w4 a4w4_{};
#endif
    core::LowBitArithmetic lowbit_arithmetic_;
    std::optional<MiniIntegerBindings> integer_;
    MiniAppendKind integer_kind_ = MiniAppendKind::prefill;
    std::function<void(unsigned)> cold_load_;
    unsigned route_flag_rows_ = 1U;
    static void validate_finish(std::span<const unsigned> flags, unsigned fp8_failure) {
        if (fp8_failure != 0U) throw std::runtime_error("Inkling 2 Mini: nonfinite FP8 attention activation");
        if (std::ranges::any_of(flags, [](unsigned flag) { return flag != 0U; }))
            throw std::runtime_error("Inkling 2 Mini: device rejected a route or an attention row");
    }
    unsigned chunk_rows_ = 0U;
    unsigned chunk_live_rows_ = 0U;  // rows of the chunk that belong to a request (0: every row)
#if defined(__HIPCC__)
    // Fused decode transitions (HIP), read once: the residual bank batch of each pass's controller messages
    // (STRIX_RESIDUAL_BANK_BATCH=0 keeps one readout per controller) and the MoE tail (STRIX_MOE_TAIL=0).
    bool bank_batch_ = mini_residual_bank_batch_switch();
    bool moe_tail_ = mini_moe_tail_switch();
#if defined(__HIPCC__)
    bool* moe_tail_done_ = nullptr;  // Set by moe_with when a launch consumed the MoE tail (moe_tail only).
#endif
#if defined(__HIPCC__)
    // attention_tail(): the switch, and the tail of the one attention call in flight (set only inside attention_tail).
    bool attention_tail_switch_ = env_flag_default_on("STRIX_ATTN_TAIL");
    const moe_core::r1_tail::ConvResidualTail<kConvTaps>* attention_tail_{};
    bool attention_tail_ran_ = false;
    // attention_tail() with a readout request: the residual readout of the next site as the tail launch's last-block
    // epilogue (core::residual_mix::ReadoutTail). Default on: plain C1 E/F ids equal to main, -40 nodes/token
    // (gfx1151, sgap-fuseK1 turn). STRIX_HIP_TAIL_READOUT=0 keeps the separate residual_mix::mix launch.
    bool tail_readout_switch_ = env_flag_default_on("STRIX_HIP_TAIL_READOUT");
    mini_gpu::Buffer<unsigned> tail_readout_counter_{1U};
    const core::residual_mix::ReadoutTail<moe_core::r1_tail::ConvResidualTail<kConvTaps>, core::residual_mix::TransitionNormAfter>* attention_readout_tail_{};
    // attention step epilogue (one-row step): output gate in the attention output store and the split merge in the
    // flash (attn_core::dense::PreparedBf16StepEpilogue). Default ON (exact, same ids and logits; gfx1151 EXACT p5k
    // decode -0.16 %); admitted only on BF16 attention layers. STRIX_HIP_STEP_EPILOGUE=0 restores the separate gate and
    // combine launches.
    bool step_epilogue_switch_ = env_flag_default_on("STRIX_HIP_STEP_EPILOGUE");
    mini_gpu::Buffer<unsigned> step_merge_tickets_{kKvHeads};
    // attention step prologue (one-row step, with the epilogue): the grouped glue inside the step's flash
    // (attn_core::PreparedGqaGlueDeferral); the clipped query and relative features go to these buffers.
    // Default OFF, measured: the fused flash spilled on gfx1151 (256 VGPR, 480 B scratch; EXACT p5k decode +6.8 %)
    // until bind_device_step was force-inlined (244 VGPR, no scratch, other kernels unchanged). With the binding
    // inlined its device A/B still loses: 8,669.4 vs 8,506.9 ms, +1.9 % (EXACT p5k, 256 tokens, same ids and
    // logits). Cause: the grouped glue runs serially in every work-group of the fused flash
    // (attn_core/prepared_gqa_glue_hip.hpp).
    // STRIX_HIP_STEP_PROLOGUE=1 opts in (the grouped glue launch otherwise).
    bool step_prologue_switch_ = env_flag_default_off("STRIX_HIP_STEP_PROLOGUE");
    mini_gpu::Buffer<float> step_query_{kQueryWidth};
    mini_gpu::Buffer<float> step_relative_{kQueryHeads * kRelativeWidth};
#endif
    // The bank whose message rows the last batch produced (the controller scratch after one controller row).
    std::array<const float*, 2> batched_bank_{};
    // One-row controller sites as one launch (fused_controller, begin/end_controller_batch): the switch, the held
    // controllers of the open site, one 16-byte aligned scratch region per controller and the per-controller counters.
    static constexpr std::size_t kControllerSiteStride =
        (core::controller_block::scratch_elements_for(1U, kHiddenWidth) + 3U) / 4U * 4U;
    bool controller_site_switch_ = env_flag_default_on("STRIX_HIP_CONTROLLER_SITE");
    bool controller_batch_open_ = false;
    core::controller_block::Streams controller_batch_{};
    mini_gpu::Buffer<float> controller_site_scratch_{core::controller_block::kMaxStreams * kControllerSiteStride};
    mini_gpu::Buffer<unsigned> controller_site_counters_{core::controller_block::kMaxStreams};
    // TURBO plain preset (residual-split): one-row decode readouts and read+norm transitions on the split schedule
    // (core::residual_mix::launch_transition_split, the same bits on kSplitGroups workgroups). Off: the one-block launch.
    bool residual_split_switch_ = envcfg::flag("STRIX_HIP_RESIDUAL_SPLIT", false);
    mini_gpu::Buffer<unsigned> residual_split_counter_{1U};
    mini_gpu::Buffer<float> residual_split_partials_{core::residual_mix::kSplitPartials};
    core::residual_mix::SplitScratch residual_split() {
        if (!residual_split_switch_) return {};
        return {residual_split_counter_.data(), residual_split_partials_.data()};
    }
#endif
    MiniResidentRoute route_{};
    serve::ResidentExpertRoute expert_route_{weights_.has_alternate_experts()};
    MiniAppendKind chunk_kind_ = MiniAppendKind::prefill;
    bool packed_prompt_projections_ = false;
    bool route_prune_ = false;
    bool route_ksplit_ = false;
    lowprec::ExpertBatchDecodeCapability wide_expert_batch_decode_{};
#if defined(__HIPCC__)
    dist::coop::SlotHook* cooperative_slots_ = nullptr;
    dist::lockstep::Bf16Columns* attention_columns_ = nullptr;
    bool split_kv_ = false;
    moe_core::HipGroupedWidthReceipt wide_grouped_width_receipt_;
#endif
    bool gate_order_null_{};
    bool prepared_round_fold_{};
    std::uint64_t null_applications_{};
    strix::moe::RouteTap* gate_route_tap_{};
    serve::ResidentCompactWeights compact_chunk_{};
    weight::calib::MomentSet* calibration_{};
    bool expert_calibration_{};
    std::optional<std::size_t> calibration_window_;
    std::vector<float> calibration_rows_;
    // The process route tap (STRIX_MOE_ROUTES_OUT / _IN / _ROUTE_NULL / _ROUTE_STATS through route_tap_config_from_env,
    // the resolver the CLI and the server share; read once). It copies and waits per router call, so every captured
    // program declines while it is active (a captured router call would refuse it). Statistics only keep the eager
    // lane passes: their router runs once over the cohort rows, the union the experts read.
    bool process_route_tap_ = strix::moe::RouteTap::instance().active();
    bool process_route_stats_only_ = strix::moe::RouteTap::instance().config().stats_only();
    [[nodiscard]] bool lane_taps_off() const noexcept {
        return !gate_route_tap_ && !gate_order_null_ && !calibration_ && (!process_route_tap_ || process_route_stats_only_);
    }
    [[nodiscard]] bool host_taps_off() const noexcept { return lane_taps_off() && !process_route_tap_; }
    // The call view of one MoE dispatch for the route statistics (RouteViewScope; built only while a tap is active):
    // live rows of the chunk (cohort padding excluded), the layer visit, the expert image and its format-exact bytes per
    // expert, and the route state (phase, packed / grouped form, prune).
    [[nodiscard]] strix::moe::RouteCallView moe_route_view(unsigned rows, unsigned visit, unsigned image,
                                                           weight::microscaled::MatrixFormat format,
                                                           std::span<const MiniMoeExpert> host_matrices,
                                                           const char* route) const {
        strix::moe::RouteCallView view;
        view.live_rows = std::min(chunk_live_rows_ ? chunk_live_rows_ : rows, rows);
        view.keyed = true;
        view.visit = visit;
        view.image = image;
        view.expert_bytes = host_matrices.empty() ? 0U  // host descriptors (matrices_ is the device copy)
            : weight::microscaled::packed_matrix_bytes(format, host_matrices.front().gate_up) +
              weight::microscaled::packed_matrix_bytes(format, host_matrices.front().down);
        view.format = weight::microscaled::matrix_format_name(format);
        view.phase = chunk_kind_ == MiniAppendKind::prefill ? "prefill"
            : chunk_kind_ == MiniAppendKind::verify ? "verify" : "decode";
        view.route = route;
        return view;
    }
    unsigned tiles_;
    bool narrow_decode_expert_tiles_ = false;
    bool expert_gemm_turbo_ = false;
    mini_gpu::Buffer<float> controller_, attention_;
#if defined(__HIPCC__)
    mini_gpu::Buffer<float> attention_partials_;
    mini_gpu::Buffer<float> sp4_split_k_partials_;
#endif
    mini_gpu::Buffer<float> lag_weights_;
    mini_gpu::Buffer<MiniMoeExpert> matrices_;
    std::unique_ptr<mini_gpu::Buffer<unsigned>> route_data_;
    mini_gpu::Buffer<float> route_floats_;
    mini_gpu::Buffer<unsigned> route_scratch_;
    std::unique_ptr<mini_gpu::Buffer<Tile>> descriptors_;
    mini_gpu::Buffer<std::uint16_t> moe_bf16_;
    mini_gpu::Buffer<float> moe_fp32_;
    mini_gpu::Buffer<moe::expert_union::Plan> moe_verify_union_;
    bool verify_union_chunk_{};
#if defined(__HIPCC__)
    std::optional<moe_core::grouped_dispatch::RegisterScaleBank> register_scales_;
    std::optional<moe_core::grouped_dispatch::SparsePretileBank> sparse_pretile_;
    mini_gpu::Buffer<std::uint16_t> moe_activation_;  // gate-up epilogue activations (grouped_dispatch)
    // grouped_dispatch::Workspace::nan_seen: zeroed once; raised (sticky) by a down that stored a NaN sum.
    // Allocated by set_combine_image; no word, no image route.
    std::optional<mini_gpu::Buffer<unsigned>> moe_nan_seen_;  // only while the down-image lever is active
#endif
    mini_gpu::Buffer<unsigned> flags_;
#if defined(__HIPCC__)
    std::span<unsigned> stage_program_flags_;
#endif
    mini_gpu::Buffer<std::uint16_t> zero_padding_;
#if !defined(__HIPCC__)
    std::optional<device::Profile> rows_profile_;
    std::unique_ptr<cuda_core::BigCtx, decltype(&cuda_core::dense_big_ctx_destroy)>
        big_context_{nullptr, cuda_core::dense_big_ctx_destroy};
#endif
    friend Programs;
    static constexpr std::size_t inline_status_words = (1U + kMiniMaxVerifyRows) * kLogicalVisits;
    static constexpr const char* name = "inkling2";
    // Bind only the resident incumbent images. Request-scoped alternate
    // projections keep their own eager launch and arithmetic selection.
    [[nodiscard]] std::optional<unsigned> prefill_program_format() const noexcept {
        if (lowbit_chunk() || integer_prefill() || moe_w4a4_bound() || dense_a4w4_selected() ||
            weights_.has_alternate_experts() || route_prune_) return std::nullopt;
#if defined(__HIPCC__)
        const bool extra_image = moe_nan_seen_.has_value();
#else
        if (prompt_fp8_chunk()) return std::nullopt;
        const bool extra_image = attention_projected_bias_;
#endif
        return unsigned{grouped_prefill_} | (unsigned{prepared_round_fold_} << 1U) |
               (unsigned{wide_served_rows_} << 2U) | (unsigned{packed_prompt_projections_} << 3U) |
               (unsigned{extra_image} << 4U);
    }
    [[nodiscard]] bool stable_weights() const noexcept { return !cold_load_; }
    [[nodiscard]] bool admits_window_rows([[maybe_unused]] unsigned rows, bool taped) const noexcept {
#if defined(__HIPCC__)
        return rows <= 1U || (taped && verify_lanes_ && rows <= attn_core::dense::kMaxPreparedBf16Lanes);
#else
        return taped;
#endif
    }
    [[nodiscard]] std::size_t status_capacity() { return flags_.span().size(); }
    [[nodiscard]] const unsigned* auxiliary_status() const {
#if !defined(__HIPCC__)
        if (prompt_fp8_chunk()) return prompt_fp8_->activation.sticky_failure;
#endif
        return nullptr;
    }
    Programs programs_;

};

}  // namespace strix::inkling2

namespace strix::serve {
extern template class ResidentForwardPrograms<inkling2::MiniForwardBackend>;
}  // namespace strix::serve
