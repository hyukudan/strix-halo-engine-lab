#pragma once

#include "strix/serve/controller_fusion.hpp"
#include "strix/serve/resident_expert_route.hpp"

#include "serve/resident_forward_programs.hpp"

#include "strix/lowprec/moe_projection.hpp"
#include "core/resident_q8_rows.hpp"
#include "core/row_transforms.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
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
#include "moe_core/microscaled_grouped_decode.hpp"
#include "moe_core/route_prune.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <cstdio>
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
#else
#include "serve/resident_attention_split.hpp"
#include "inkling2_mini_attention_cuda.hpp"
#include "cuda/core/dense/controller_block_cuda.hpp"
#include "inkling2_mini_attention_prepare_cuda.hpp"
#include "inkling2_mini_moe_cuda.hpp"
#endif
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_graphs.hpp"

namespace strix::inkling2 {

using serve::ResidentCohortLanes;
using serve::kResidentLaneKeys;
using serve::kResidentLaneValues;
using serve::kResidentLaneHistory;
using serve::kResidentLaneTape;
using serve::kResidentLaneDraftTaps;

namespace mini_gpu = device::native;

#if defined(__HIPCC__)
#include "inkling2_mini_forward_attention_adapter.inc"
#endif

class MiniForwardBackend {
public:
#if defined(__HIPCC__)
    using Projection = MiniHipDenseProjection;
    using Moe = MiniHipMoeBackend;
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
          tiles_(moe_core::device_grouped::tile_bound(max_rows_, kExpertsPerToken, kExperts, Moe::rows_per_tile)),
          controller_(std::max(mini_controller_elements(max_rows_), kMiniStepControllerElements)), attention_(attention_elements(max_rows_)),
#if defined(__HIPCC__)
          attention_partials_(attn_core::dense::key_split_workspace_floats(max_rows_, kQueryHeads, kHeadWidth)),
          sp4_split_k_partials_(core::sp4_split_k_workspace_floats(max_rows_,
              2U * core::sp4_projection_panels(kQueryWidth) + 2U * core::sp4_projection_panels(kKvWidth),
              weights.sp4_split_k_units())),
#endif
          lag_weights_(kPhysicalLayers * kMiniConvLayerElements),
          matrices_(kPhysicalLayers * kExperts * (weights.has_alternate_experts() ? 2U : 1U)), route_data_(route_elements(max_rows_, tiles_)),
          route_floats_(std::size_t{max_rows_} * (kExperts + 2U * kExpertsPerToken)),
          route_scratch_(Planner::scratch_bytes(max_rows_) / sizeof(unsigned)),
          descriptors_(2U * tiles_), moe_bf16_(mini_moe_workspace_elements(max_rows_)),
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
        const bool split_rows = env_flag_default_off("STRIX_DENSE_ROWS_SPLIT_K");
        if (const char* enable = strix::envcfg::text("STRIX_INKLING_K1BIND");
            split_rows || (enable && std::string_view(enable) == "1")) {
            int units = 0;
            check(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, mini_gpu::current_device()));
            if (units <= 0) throw std::runtime_error("Inkling 2 Mini: invalid CUDA SM count");
            rows_profile_.emplace();
            rows_profile_->units = static_cast<unsigned>(units);
            if (split_rows) rows_split_scratch_.emplace(std::size_t{kVocabulary} * cuda_core::kBf16RowsSplitChains);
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
            start_chunk(0U, MiniAppendKind::prefill);
            mini_gpu::synchronize(stream_);
        } catch (...) {
            // A previously enqueued copy may still borrow descriptor storage.
            try { mini_gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }

    void bind_tensor_weights(const MiniTargetTensorWeights& images) { tensor_weights_ = &images; }
    [[nodiscard]] mini_gpu::Stream stream() const { return stream_; }
#if !defined(__HIPCC__)
    // The attention linears' backend (what attention() prepares with): the operand class the staged attention weights'
    // certificate declares, on this backend's stream and dense context. `planes_report` observes each dispatch.
    [[nodiscard]] detail::MiniPreparedCudaBackend attention_operand_backend(int* planes_report = nullptr) const {
        const auto route = cuda_dense_rows();
        const auto split = rows_split_scratch_ && chunk_kind_ != MiniAppendKind::prefill
            ? cuda_core::Bf16RowsSplit{step_projection_profile(), rows_split_scratch_->span()} : cuda_core::Bf16RowsSplit{};
        return detail::mini_attention_backend(stream_, big_context_.get(), weights_.attention_certificate(),
                                              planes_report, nullptr, route, cuda_rows_profile(route), split);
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
                matrices_.span(), route_data_.data(), route_floats_.data(),
                route_floats_.data() + std::size_t{max_rows_} * kExperts, moe_bf16_.data(), flags_.span()};
    }
    [[nodiscard]] const device::Profile* step_projection_profile() const noexcept {
        return rows_profile_ ? &*rows_profile_ : nullptr;
    }
#endif
    void check(mini_gpu::Status status) const { mini_gpu::check(status, "Inkling 2 Mini stage"); }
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
    bool bind_hip_attention_profile(profile::Name tier) {
        hip_attention_wmma_ = attn_core::dense::packed_decode::resolve_hip_decode_wmma(tier);
        return hip_attention_wmma_.enabled;
    }
#else
    void set_packed_paged_attention_split(bool selected) {
        packed_paged_attention_.configure(selected, kQueryHeads, kHeadWidth);
    }

    void set_step_attention_split(bool selected) {
        step_attention_split_.configure(selected, kQueryHeads, kKvHeads, kHeadWidth);
    }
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

    void set_moe_w4a4(moe_core::grouped_w4a4::Activations activations) {
        if (integer_ && integer_->moe_active(MiniAppendKind::prefill))
            activations = moe_core::grouped_w4a4::Activations::bf16;
        // Admission for this build's backend: a class the backend cannot run is refused (CUDA: the W4A4 classes; HIP: iu4_rot).
        static_cast<void>(admit_mini_moe_w4a4(activations, kMiniBuildBackend));
#if defined(__HIPCC__)
        // Images are built on the first iu4 selection and kept; each selection (per prompt under the ladder) turns the
        // class on or off for the chunks that follow. Narrow (NVFP4-transcoded) experts keep the BF16 tile: the images
        // are built from the checkpoint's own matrices.
        const bool iu4 = activations == moe_core::grouped_w4a4::Activations::iu4_rot && !weights_.narrow_experts() && !weights_.sp3_experts() && !weights_.affine_experts();
        if (iu4 && !moe_iu4_) {
            hipDeviceProp_t properties{};
            check(hipGetDeviceProperties(&properties, mini_gpu::current_device()));
            const auto caps = lowprec::capabilities(lowprec::device_for_gfx(properties.gcnArchName));
            if (!lowprec::has_prefill_gemm(lowprec::PrefillGemm::grouped_iu4a4, caps))
                throw std::invalid_argument("no native grouped IU4A4 prefill body on this device");
            build_iu4_images();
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
#endif
    }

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

    // Request turns can change the weight bindings of previously captured graphs.
    void set_request_compact_weights(serve::ResidentCompactWeights format) noexcept {
        if (request_compact_weights_ == format) return;
        programs_.reset_step_graph();
        request_compact_weights_ = format;
    }

    // CUDA binds the SP4 image once for the instance, including verification and split cohort passes.
    [[nodiscard]] bool cuda_sp4_decode_bound() const noexcept {
        return !kBackendHip && weights_.compact() && weights_.bf16_bound() && weights_.compact_head_bound() &&
               weights_.compact_head().storage == weight::kSP4TWeightStorage;
    }

    [[nodiscard]] bool lowbit_applies(MiniAppendKind kind, unsigned rows,
                                      unsigned decode_cohort_width = 0U) const noexcept {
        return compact_weight_format(kind, rows, decode_cohort_width) != serve::ResidentCompactWeights::incumbent;
    }

    [[nodiscard]] serve::ResidentCompactWeights compact_weight_format(MiniAppendKind kind, unsigned rows,
        unsigned decode_cohort_width = 0U) const noexcept {
        static_assert(kMiniWideVerifyRows <= kMiniLowBitStepBand);
        return serve::resident_compact_weight_pass(weights_.compact() || weights_.compact_head_bound(),
            weights_.bf16_bound(), request_compact_weights_, cuda_sp4_decode_bound(), kind, rows,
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

    void start_chunk(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U) {
        // Route capture/replay reads or writes host data synchronously. The step graph itself is
        // decided by try_step_graph; the route only picks the row geometry here.
        select_route(rows, kind, decode_cohort_width);
        clear_paged_attention();
        clear_flags();
    }

    void prepare_route(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U) {
        select_route(rows, kind, decode_cohort_width);
    }

    // False: nothing ran (programs off, a gate tap or order-null arm, or this width declined); run eagerly.
    void set_wide_grouped_decode(lowprec::GroupedDecodeCapability caps) {
        wide_grouped_decode_ = caps;
        programs_.invalidate_width_graphs();
    }

    void enable_block_scaled_moe_decode() {
#if defined(__HIPCC__)
        throw std::invalid_argument("STRIX_INK_MOE_BLOCK_SCALED_DECODE requires CUDA SM120");
#else
        if (moe_decode_image_) return;
        const auto caps = lowprec::block_scaled_decode_capability(mini_integer::device_caps());
        if (!caps.available() || !mini_grouped::CudaBackend::native_mxfp8_supported())
            throw std::invalid_argument("STRIX_INK_MOE_BLOCK_SCALED_DECODE requires a native SM120 image");
        if (wide_grouped_decode_.min_rows != 0U || route_prune_ ||
            (integer_ && integer_->moe_active(MiniAppendKind::decode)))
            throw std::invalid_argument("block-scaled decode cannot combine with a decode MoE override");
        const auto bank = [this](unsigned layer) { return weights_.experts(layer); };
        const auto format = [this](unsigned layer) { return weights_.expert_format(layer); };
        const auto binding = weights_.narrow_experts()
            ? mini_grouped::bind_block_scaled_decode<MiniMoeNarrowConfig>(caps, max_rows_, bank, format)
            : mini_grouped::bind_block_scaled_decode<MiniMoeConfig>(caps, max_rows_, bank, format);
        if (binding.workspace_bytes == 0U)
            throw std::invalid_argument("block-scaled decode found no eligible expert banks");
        moe_decode_image_ = std::make_unique<mini_gpu::Buffer<std::uint8_t>>(binding.workspace_bytes);
        moe_decode_operands_ = binding.operands;
        programs_.reset_step_graph();
        std::fprintf(stderr, "strix-moe-block-scaled-decode %s nvfp4=%u mxfp8=%u workspace=%zu descriptor_capacity=%u\n",
                     lowprec::kBlockScaledDecodeIdentity.data(), binding.nvfp4_layers, binding.mxfp8_layers,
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

    // Served held-back route on a chunk-invariant backend (CUDA): every prefill row keeps the grouped tile, a one-row
    // prefill chunk included (mini_resident_chunk_route grouped_prefill), so a served prompt row's bits do not depend
    // on the admitted chunk or the pieces. Set once before any append; the command line keeps its one-row route.
    void keep_prefill_grouped() noexcept { grouped_prefill_ = !kBackendHip; }
    [[nodiscard]] bool prefill_grouped() const noexcept { return grouped_prefill_; }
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

    void reset_prompt_operands_for_mixed_forward() {
        set_moe_w4a4(moe_core::grouped_w4a4::Activations::bf16);
        set_prompt_fp8_attention(false);
        static_cast<void>(set_dense_a4w4(0U));
    }

    void set_wide_served_rows(bool enabled) noexcept { wide_served_rows_ = enabled; }

    void bind_dense_policy(serve::ResidentDensePolicy policy) noexcept { dense_policy_ = policy; }

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections) {
        dense(input, width, rows, projections, stream_);
    }

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections,
               mini_gpu::Stream stream) {
#if defined(__HIPCC__)
        const bool wide_decode = dense_policy_.hip_packed_decode(chunk_kind_, route_.packed_moe, wide_served_rows_);
        const auto plan = core::fma_rows::plan_wide_bf16_verify(
            input, width, rows, projections, kVocabulary, route_.packed_moe, wide_decode, force_wide_verify_,
            dense_policy_.prefers_candidate(rows));
        using enum core::fma_rows::WideBf16Verify;
        if (plan == refused)
            throw std::invalid_argument("Inkling packed decode: wide dense rows require disjoint projections");
        check(enqueue_mini_hip_dense_rows(input, width, rows, projections, stream, plan == tight,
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
#endif

#if defined(__HIPCC__)
    [[nodiscard]] serve::ResidentHipControllerRows controller_rows() const {
        return {dense_policy_, dense_policy_.hip_packed_decode(chunk_kind_, route_.packed_moe, wide_served_rows_)};
    }

    // Projections on a BF16 operand image (the shared tile's image rows: same bits as dense on the FP32 rows).
    bool admits_dense_bf16_image(unsigned width, unsigned rows, std::span<const Projection> projections) const {
        return controller_rows().allow_tiled(rows) &&
               core::fma_rows::admits_bf16_image_projections(width, rows, projections, kVocabulary);
    }
    void dense_bf16_image(const std::uint16_t* input, unsigned width, unsigned rows,
                          std::span<const Projection> projections) {
        check(core::fma_rows::enqueue_bf16_image_rows(input, width, rows, projections, kVocabulary, stream_));
    }

    // Low-rank controller gate pair with the controller as the shared tile's epilogue; false = not admitted.
    bool dense_controller(const float* input, unsigned width, unsigned rows, std::span<const Projection> gates,
                          const core::residual_mix::ControllerArgs& control) {
        if (!controller_rows().allow_tiled(rows)) return false;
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
        if (rows > kMaxContext || !controller_rows().allow_tiled(rows)) return false;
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
        args.norm_epsilon = kMiniHipRmsEpsilon;
        const auto row_limit = controller_rows().fused_row_limit(args.rows);
        if (!core::controller_block::admits(args, row_limit)) return false;
        check(core::controller_block::enqueue(args, stream_, row_limit));
#else
        args.norm_epsilon = kMiniController.epsilon;
        const bool wide = dense_policy_.prefers_cuda_controller(chunk_kind_, args.rows);
        if (!cuda_core::controller_block_admits(args, wide)) return false;
        check(cuda_core::enqueue_controller_block(args, stream_, wide));
#endif
        return true;
    }

    void rms(const float* input, const std::uint16_t* scale, float* output, unsigned rows) {
#if defined(__HIPCC__)
        check(enqueue_mini_hip_rms({input, scale, output, rows, kHiddenWidth, kHiddenWidth, kHiddenWidth}, stream_));
#else
        check(enqueue_mini_cuda_rmsnorm(input, scale, output, rows, stream_));
#endif
    }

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
        enqueue_mini_layer_input(weights_, visit, path, rows_of(input), input, previous_bank,
                                 output, controller_.span(), *this);
    }

    void residual_read(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                       std::span<const MiniMutableRows> output) {
        check(launch_mini_residual_read(weights_, blocks, current, site, output, stream_));
    }

#if defined(__HIPCC__)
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
        return try_residual_read_norm(blocks, current, site, raw, normalized, std::span(gains).first(raw.size()));
    }

    bool try_output_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current,
                              MiniMutableRows raw, MiniMutableRows normalized) {
        if (!residual_read_norm_enabled(current)) return false;
        const auto* gain = weights_.bf16("norm.weight").data();
        return try_residual_read_norm(blocks, current, "attn_res.output_query",
                                      std::span(&raw, 1U), std::span(&normalized, 1U), std::span(&gain, 1U));
    }
#endif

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
        if (!cache.pages || step.rows() == 0U) return 0U;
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
    bool residual_read_norm_enabled(MiniConstRows current) const {
        return exec::hip_decode::residual_fusion_admitted(chunk_kind_ == serve::ResidentAppendKind::prefill,
                                                          current.size() == kHiddenWidth);
    }

    bool try_residual_read_norm(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view site,
                                std::span<const MiniMutableRows> raw, std::span<const MiniMutableRows> normalized,
                                std::span<const std::uint16_t* const> gains) {
        const auto result = core::residual_mix::try_launch_residual_read_norm(
            blocks, current, weights_.f32(site), raw, normalized, gains, kHiddenWidth, 1e-6F, kMiniHipRmsEpsilon,
            stream_);
        if (!result) return false;
        check(*result);
        return true;
    }
#endif

    // Key / value convolution tape of a staged append (bound only for verify windows), or none.
    static float* tape_rows(std::span<float> tape) { return tape.empty() ? nullptr : tape.data(); }

#if defined(__HIPCC__)
    void attention_grouped(LayerVisit visit, const MiniResidentAttentionGroup* single,
                           std::span<const MiniResidentAttentionGroup> groups,
                           MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output)
#include "inkling2_mini_forward_attention_grouped.inc"
#else
    void attention_grouped(LayerVisit visit, const MiniResidentAttentionGroup* single,
                           std::span<const MiniResidentAttentionGroup> groups,
                           MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output);
#endif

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
#endif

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
        check(enqueue_mini_cuda_post_convolution_lanes(rows_of(input), weights, input.data(), lanes, output.data(), stream_));
#endif
    }

#if defined(__HIPCC__)
    void moe(LayerVisit visit, MiniConstRows input, MiniMutableRows output)
#include "inkling2_mini_forward_moe.inc"
#else
    void moe(LayerVisit visit, MiniConstRows input, MiniMutableRows output);
#endif

#if defined(__HIPCC__)
    // MoE post-convolution and residual add inside the R1 down-combine launch (moe_core/r1_tail.hpp): one routed row on
    // the packed decode route. Read once at construction; STRIX_MOE_TAIL=0 keeps the separate convolution and add.
    [[nodiscard]] bool moe_tail_enabled() const noexcept {
        return moe_tail_ && route_.packed_moe && chunk_rows_ == 1U &&
               !(wide_grouped_decode_.register_wmma && chunk_kind_ != MiniAppendKind::prefill);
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
        moe_with(visit, input, moe_output, tail);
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
    bool attention_tail(LayerVisit visit, MiniResidentChunk chunk, MiniConstRows query, MiniConstRows key,
                        MiniConstRows value, const MiniResidentVisitState& state, MiniMutableRows output,
                        MiniMutableRows history, MiniMutableRows conv_output, MiniConstRows addend) {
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
        attention_tail_ = &tail;
        attention_tail_ran_ = false;
        try {
            attention(visit, chunk, query, key, value, state, output);
        } catch (...) {
            attention_tail_ = nullptr;
            throw;
        }
        attention_tail_ = nullptr;
        return attention_tail_ran_;
    }
#endif

private:
#if defined(__HIPCC__)
    template <class Tail>
    void moe_with(LayerVisit visit, MiniConstRows input, MiniMutableRows output, const Tail& tail)
#include "inkling2_mini_forward_moe_with.inc"
#else
    template <class Tail>
    void moe_with(LayerVisit visit, MiniConstRows input, MiniMutableRows output, const Tail& tail);
#endif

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
    void build_iu4_images() {
        namespace gi = moe_core::grouped_iu4a4;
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
                                                     im.gate_up.codes + e * gate_codes, im.gate_up.steps + e * gate_steps, stream_);
                    gi::enqueue_requantise_expert<F>(down[e], 0U, kExpertWidth, kHiddenWidth,
                                                     im.down.codes + e * down_codes, im.down.steps + e * down_steps, stream_);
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
        std::fprintf(stderr, "strix-moe-iu4a4 %s layers %u/%u (rotated expert images %.2f GB)\n", moe_core::grouped_iu4a4::kArithmeticId,
                     built, kPhysicalLayers, double(built) * double(kExperts) * double(gate_codes + down_codes + 4U * (gate_steps + down_steps)) / 1e9);
    }
#endif
    // The row geometry of a chunk and the prompt-row rule of the bound W4A4 class (mini_resident_chunk_route). The class
    // quantises each token row on its own and sums each (row, output) in a fixed K order, so a prompt row's bits do not
    // depend on how the prompt is chunked.
    void select_route(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U) {
        // Cohorts may schedule independent decode lanes with the verify kernel form. The receipt still names
        // the full decode cohort and the active width of this pass.
        const auto weight_kind = decode_cohort_width ? MiniAppendKind::decode : kind;
        integer_kind_ = weight_kind;
        compact_chunk_ = compact_weight_format(weight_kind, rows, decode_cohort_width);
        bool grouped_low_bit = moe_w4a4_bound();
#if !defined(__HIPCC__)
        if (moe_w4a4_class_ == moe_core::grouped_w4a4::Activations::mxfp8 && rows <= 1U) grouped_low_bit = false;
#endif
        route_ = mini_integer_chunk_route(kind, rows, packed_decode_, grouped_low_bit, cohort_rows_, grouped_prefill_,
                                          integer_ && integer_->moe_active(integer_kind_));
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
    }

    void clear_flags() {
        mini_gpu::clear(flags_.data(), active_flags().size_bytes(), stream_);
#if !defined(__HIPCC__)
        if (prompt_fp8_chunk())
            mini_gpu::clear(prompt_fp8_->activation.sticky_failure, sizeof(unsigned), stream_);
#endif
    }

    [[nodiscard]] std::span<unsigned> active_flags() {
        return flags_.span().first((1U + route_flag_rows_) * kLogicalVisits);
    }

#if defined(__HIPCC__)
#include "inkling2_mini_forward_packed_moe.inc"
#else
    template <class Tail>
    void enqueue_packed_decode(unsigned layer, unsigned rows, MiniConstRows input, MiniConstRows logits, MiniConstRows bias,
                               MiniMutableRows output, MiniMoeResidentRouteBuffers route,
                               std::span<const MiniMoeExpert> matrices, unsigned* failure, moe_core::RoutePrune prune,
                               unsigned* packed_ids, float* packed_weights, const Tail& tail,
                               const moe_core::microscaled_r1::GroupedDecodeWorkspace& scratch);

    template <unsigned TopK, class Tail>
    void enqueue_packed_experts(unsigned layer, unsigned rows, MiniConstRows input, MiniMutableRows output,
                                const unsigned* ids, const float* route_weights, std::span<const MiniMoeExpert> matrices,
                                unsigned* failure, [[maybe_unused]] const Tail& tail,
                                const moe_core::microscaled_r1::GroupedDecodeWorkspace& scratch);
#endif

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
    const MiniResidentWeights& weights_;
    mini_gpu::Stream stream_;
    unsigned max_rows_;
    bool packed_decode_;
    bool wide_served_rows_ = false;
    serve::ResidentDensePolicy dense_policy_{};
#if defined(__HIPCC__)
    attn::HipDecodeWmma hip_attention_wmma_{};
#endif
    bool cohort_rows_;  // packed cohort decode passes of up to max_rows_ lanes (mini_packed_cohort_rows)
    bool grouped_prefill_ = false;  // keep_prefill_grouped (served held-back route, CUDA)
#if !defined(__HIPCC__)
    moe_core::grouped_microscaled::Decode moe_decode_ = mini_cuda_moe_decode();
    moe_core::grouped_microscaled::Schedule moe_schedule_ = mini_cuda_moe_schedule();
    bool moe_w4a4_ = false, chunk_w4a4_ = false;
    serve::ResidentPackedPagedAttention packed_paged_attention_;
    serve::ResidentStepAttentionSplit step_attention_split_;
    bool attention_projected_bias_ = false;  // lever inkling2-mini-attn-projected-bias@1 (resolved; set once after load)
    std::uint64_t projected_dispatches_ = 0;  // projected-bias appends submitted (projected_attention_dispatches)
    moe_core::grouped_w4a4::Activations moe_w4a4_class_ = moe_core::grouped_w4a4::Activations::nvfp4;
    std::array<bool, kPhysicalLayers> moe_w4a4_layer_{};
    std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> moe_nvfp4_;
    std::array<moe_core::grouped_w4a4::Activations, kPhysicalLayers> moe_decode_operands_{};
    std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> moe_decode_image_;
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
#if defined(__HIPCC__)
    // Fused decode transitions (HIP), read once: the residual bank batch of each pass's controller messages
    // (STRIX_RESIDUAL_BANK_BATCH=0 keeps one readout per controller) and the MoE tail (STRIX_MOE_TAIL=0).
    bool bank_batch_ = mini_residual_bank_batch_switch();
    bool moe_tail_ = mini_moe_tail_switch();
#if defined(__HIPCC__)
    // attention_tail(): the switch, and the tail of the one attention call in flight (set only inside attention_tail).
    bool attention_tail_switch_ = env_flag_default_on("STRIX_ATTN_TAIL");
    const moe_core::r1_tail::ConvResidualTail<kConvTaps>* attention_tail_{};
    bool attention_tail_ran_ = false;
#endif
    // The bank whose message rows the last batch produced (the controller scratch after one controller row).
    std::array<const float*, 2> batched_bank_{};
#endif
    MiniResidentRoute route_{};
    serve::ResidentExpertRoute expert_route_{weights_.has_alternate_experts()};
    MiniAppendKind chunk_kind_ = MiniAppendKind::prefill;
    bool packed_prompt_projections_ = false;
    bool route_prune_ = false;
    lowprec::GroupedDecodeCapability wide_grouped_decode_{};
    bool gate_order_null_{};
    bool prepared_round_fold_{};
    std::uint64_t null_applications_{};
    strix::moe::RouteTap* gate_route_tap_{};
    serve::ResidentCompactWeights compact_chunk_{};
    serve::ResidentCompactWeights request_compact_weights_{serve::ResidentCompactWeights::all};
    weight::calib::MomentSet* calibration_{};
    bool expert_calibration_{};
    std::optional<std::size_t> calibration_window_;
    std::vector<float> calibration_rows_;
    [[nodiscard]] bool host_taps_off() const noexcept { return !gate_route_tap_ && !gate_order_null_ && !calibration_; }
    unsigned tiles_;
    mini_gpu::Buffer<float> controller_, attention_;
#if defined(__HIPCC__)
    mini_gpu::Buffer<float> attention_partials_;
    mini_gpu::Buffer<float> sp4_split_k_partials_;
#endif
    mini_gpu::Buffer<float> lag_weights_;
    mini_gpu::Buffer<MiniMoeExpert> matrices_;
    mini_gpu::Buffer<unsigned> route_data_;
    mini_gpu::Buffer<float> route_floats_;
    mini_gpu::Buffer<unsigned> route_scratch_;
    mini_gpu::Buffer<Tile> descriptors_;
    mini_gpu::Buffer<std::uint16_t> moe_bf16_;
    mini_gpu::Buffer<float> moe_fp32_;
    mini_gpu::Buffer<moe::expert_union::Plan> moe_verify_union_;
    bool verify_union_chunk_{};
#if defined(__HIPCC__)
    mini_gpu::Buffer<std::uint16_t> moe_activation_;  // gate-up epilogue activations (grouped_dispatch)
    // grouped_dispatch::Workspace::nan_seen: zeroed once; raised (sticky) by a down that stored a NaN sum.
    // Allocated by set_combine_image; no word, no image route.
    std::optional<mini_gpu::Buffer<unsigned>> moe_nan_seen_;  // only while the down-image lever is active
#endif
    mini_gpu::Buffer<unsigned> flags_;
    mini_gpu::Buffer<std::uint16_t> zero_padding_;
#if !defined(__HIPCC__)
    std::optional<device::Profile> rows_profile_;
    std::optional<mini_gpu::Buffer<float>> rows_split_scratch_;
    std::unique_ptr<cuda_core::BigCtx, decltype(&cuda_core::dense_big_ctx_destroy)>
        big_context_{nullptr, cuda_core::dense_big_ctx_destroy};
#endif
    friend Programs;
    static constexpr std::size_t inline_status_words = (1U + kMiniMaxVerifyRows) * kLogicalVisits;
    static constexpr const char* name = "inkling2";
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
