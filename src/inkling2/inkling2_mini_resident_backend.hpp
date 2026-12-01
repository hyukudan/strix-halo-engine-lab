#pragma once

#include "core/resident_q8_rows.hpp"
#include "core/row_transforms.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "inkling2_mini_calibration.hpp"
#include "inkling2_mini_integer_device.hpp"
#include "inkling2_mini_controller_device.hpp"
#include "inkling2_mini_resident_route.hpp"
#include "inkling2_mini_residual_device.hpp"
#if !defined(__HIPCC__)
#include "inkling2_mini_controller_operands_cuda.hpp"
#endif
#include "inkling2_mini_weight_options.hpp"
#include "moe_core/microscaled_r1.hpp"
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
#include "core/short_convolution_residual_hip.hpp"
#include "exec/hip_decode_small_ops.hpp"
#include "exec/hip_run_ahead.hpp"
#include "strix/dist/run_ahead.hpp"
#include "inkling2_mini_attention_hip.hpp"
#include "inkling2_mini_attention_prepare_hip.hpp"
#include "inkling2_mini_moe_hip.hpp"
#else
#include "inkling2_mini_attention_cuda.hpp"
#include "inkling2_mini_attention_prepare_cuda.hpp"
#include "inkling2_mini_moe_cuda.hpp"
#endif
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_graphs.hpp"

namespace strix::inkling2 {

// Slot directory states of the cohort decode programs (strix/exec/step_lanes.hpp): every slot's K plane,
// V plane, convolution histories and convolution tape (staged windows of a mixed step), in that order.
inline constexpr std::uint32_t kMiniLaneKeys = 0U, kMiniLaneValues = 1U, kMiniLaneHistory = 2U, kMiniLaneTape = 3U,
                               kMiniLaneDraftTaps = 4U, kMiniLaneStates = 5U;

// The device lanes of a cohort decode program (step block + slot directory) and the host base addresses of
// lane 0's slot for each directory state: a visit's pointers of lane 0 minus these bases are the plane
// offsets, the same for every slot of the uniform session layout.
struct MiniCohortLanes {
    state::LaneView lanes;
    std::array<std::uintptr_t, kMiniLaneStates> base;
    // Mixed steps: the tape base of each append group's slot (group order = window order of the step block), so a
    // visit's tape pointer of a taped group gives the tape plane offset (uniform per slot, like the other planes).
    std::array<std::uintptr_t, exec::kStepMaxRows> tape_base{};
    std::uint32_t tape_groups = 0U;

    // The tape plane of one stream of a visit: from the first group whose tape is bound; none when no group tapes.
    template <class Groups>
    [[nodiscard]] state::LanePlane tape_plane(const Groups& groups, unsigned stream) const {
        for (std::size_t i = 0; i < groups.size() && i < tape_groups; ++i) {
            const auto tape = groups[i].state.tape[stream];
            if (tape.empty() || tape_base[i] == 0U) continue;
            const auto at = reinterpret_cast<std::uintptr_t>(tape.data());
            if (at < tape_base[i]) throw std::logic_error("Inkling 2 Mini: lane tape outside its slot");
            return {kMiniLaneTape, static_cast<std::uint64_t>(at - tape_base[i])};
        }
        return {state::kNoLanePlane, 0U};
    }

    [[nodiscard]] state::LanePlane plane(std::uint32_t which, const void* address) const {
        const auto at = reinterpret_cast<std::uintptr_t>(address);
        if (which >= kMiniLaneStates || at < base[which]) throw std::logic_error("Inkling 2 Mini: lane plane outside its slot");
        return {which, static_cast<std::uint64_t>(at - base[which])};
    }
};

namespace mini_gpu = device::native;

namespace detail {

#if defined(__HIPCC__)
using MiniNativeGqaBackend = MiniPreparedHipBackend;
#else
using MiniNativeGqaBackend = MiniPreparedCudaBackend;
#endif

// Base is the native preparation backend; on CUDA one-row decode with a rows
// profile it is the projection batch (BF16 groups deferred to the first round).
template <class Base = MiniNativeGqaBackend>
struct MiniResidentGqaBackend : Base {
    using Status = typename Base::Status;
    using Base::success;
    using Base::invalid;
    std::uint64_t* null_applications{};
    core::LowBitArithmetic lowbit_arithmetic = kMiniLowBitArithmetic;
    MiniIntegerDenseBinding integer_dense{};

    Status linear(const float* input, unsigned width, unsigned rows,
                  std::span<const MiniAttentionLinear> views) const {
        if (!integer_dense) return Base::linear(input, width, rows, views);
        return mini_integer::project_rows(integer_dense.route, integer_dense.scratch, input, width, rows, views,
            this->stream,
            [&](const auto& projection, unsigned columns) -> const mini_integer::Image* {
                if (const auto* image = integer_dense.find(projection, columns)) return &image->image;
                return nullptr;
            },
            [&](std::span<const MiniAttentionLinear> group) { return Base::linear(input, width, rows, group); },
            [&](float* output, std::size_t count) { return Base::round(output, count); });
    }

    Status linear(const float* input, unsigned width, unsigned rows,
                  std::span<const core::ResidentRowProjection> views) const {
        return core::dispatch_resident_rows<MiniProjectionWeights::role_count>(input, width, rows, views, success, invalid,
            [&](std::span<const MiniAttentionLinear> group) {
                return Base::linear(input, width, rows, group);
            },
            [&](std::span<const core::ResidentRowProjection> group) {
                return core::enqueue_resident_q8_projections<MiniProjectionWeights::role_count>(
                    input, width, rows, group, this->stream
#if !defined(__HIPCC__)
                    , this->big_context
#endif
                    , lowbit_arithmetic);
            },
            [&](std::span<const MiniAttentionLinear> group) {
                return Base::linear_admitted(input, width, rows, group);
            },
            [&](std::span<const core::ResidentRowProjection> group) {
                return core::resident_q8_projections_admitted<MiniProjectionWeights::role_count>(
                    input, width, rows, group, lowbit_arithmetic);
            });
    }

#if defined(__HIPCC__)
    std::optional<Status> try_grouped_linear(
        unsigned width, std::span<const core::InputRowProjection<MiniAttentionLinear>> members) const {
        if (integer_dense) return std::nullopt;
        return Base::try_grouped_linear(width, members);
    }

    auto output_image_plan(unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views,
                           const float* input, const float* logits) const
        requires requires(const Base& base) { base.output_image_plan(width, rows, views, input, logits); } {
        return Base::output_image_plan(width, rows, integer_dense ? std::span<const MiniAttentionLinear>{} : views,
                                       input, logits);
    }

    std::optional<Status> try_grouped_linear(
        unsigned width, std::span<const core::InputRowProjection<core::ResidentRowProjection>> members) const {
        if (integer_dense || !Base::grouped_linear_enabled()) return std::nullopt;
        std::array<core::InputRowProjection<MiniAttentionLinear>, core::dense_linear::kWideTightGroupMax> bf16{};
        if (members.size() > bf16.size()) return std::nullopt;
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto& [input, projection] = members[i];
            const auto* weights = std::get_if<const std::uint16_t*>(&projection.weights);
            if (!weights) return std::nullopt;
            bf16[i] = {input, {*weights, projection.outputs, projection.output}};
        }
        return Base::try_grouped_linear(width, std::span(bf16).first(members.size()));
    }

#endif

    // The grouped glue computes the logits in the forward order only: the null-order count keeps the separate stages.
    bool decode_glue_admitted() const requires requires(const Base& base) { base.decode_glue_admitted(); } {
        return !null_applications && !integer_dense && Base::decode_glue_admitted();
    }

    Status relative_logits(const float* input, const std::uint16_t* weights, float* output, unsigned rows,
                           unsigned* failure) const {
        if (!null_applications) return Base::relative_logits(input, weights, output, rows, failure);
        const auto status = Base::template relative_logits<true>(input, weights, output, rows, failure);
        if (status == success) *null_applications += rows;
        return status;
    }
};

}  // namespace detail

class MiniResidentBackend {
public:
#if defined(__HIPCC__)
    using Projection = MiniHipDenseProjection;
    using Moe = MiniHipMoeBackend;
#else
    using Projection = MiniCudaDenseProjection;
    using Moe = MiniCudaMoeBackend;
#endif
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

    static constexpr bool default_step_graphs =
#if defined(__HIPCC__)
        false;
#else
        true;
#endif

    [[nodiscard]] static bool resolve_step_graphs() {
#if defined(__HIPCC__)
        return envcfg::flag("STRIX_DECODE_STEP_REPLAY", default_step_graphs);
#else
        return default_step_graphs;
#endif
    }

    static constexpr bool kBackendHip =
#if defined(__HIPCC__)
        true;
#else
        false;
#endif

    MiniResidentBackend(const MiniResidentWeights& weights, unsigned max_rows, mini_gpu::Stream stream,
                        bool packed_decode = false, bool step_graphs = default_step_graphs, bool cohort_rows = false,
                        core::LowBitArithmetic lowbit_arithmetic = kMiniLowBitArithmetic,
                        unsigned verify_limit = kMiniMaxVerifyRows,
                        std::function<void(unsigned)> cold_load = {})

        : weights_(weights), stream_(stream), max_rows_(checked_chunk_rows(max_rows)), packed_decode_(packed_decode),
          cohort_rows_(mini_packed_cohort_rows(kBackendHip, packed_decode, cohort_rows)),
          lowbit_arithmetic_(lowbit_arithmetic), step_graphs_(step_graphs), cold_load_(std::move(cold_load)),
          tiles_(moe_core::device_grouped::tile_bound(max_rows_, kExpertsPerToken, kExperts, Moe::rows_per_tile)),
          controller_(std::max(mini_controller_elements(max_rows_), kMiniStepControllerElements)), attention_(attention_elements(max_rows_)),
#if defined(__HIPCC__)
          attention_partials_(attn_core::dense::key_split_workspace_floats(max_rows_, kQueryHeads, kHeadWidth)),
#endif
          lag_weights_(kPhysicalLayers * kMiniConvLayerElements),
          matrices_(kPhysicalLayers * kExperts), route_data_(route_elements(max_rows_, tiles_)),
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
          zero_padding_(kHeadWidth) {
#if defined(__HIPCC__)
        if (dist::hip_run_ahead_enabled()) run_ahead_.emplace();
#else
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
        if (max_rows_ > cuda_core::kMaxRows) {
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

    [[nodiscard]] mini_gpu::Stream stream() const { return stream_; }
#if !defined(__HIPCC__)
    // The attention linears' backend (what attention() prepares with): the operand class the staged attention weights'
    // certificate declares, on this backend's stream and dense context. `planes_report` observes each dispatch.
    [[nodiscard]] detail::MiniPreparedCudaBackend attention_operand_backend(int* planes_report = nullptr) const {
        return detail::mini_attention_backend(stream_, dense_context(), weights_.attention_certificate(),
                                              planes_report, nullptr, wide_short_rows(),
                                              wide_short_rows() ? step_projection_profile() : nullptr);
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
        graph_.invalidate();
        invalidate_width_graphs();
        gate_route_tap_ = tap;
    }
    // Calibration input statistics (strix/weight/calib_moments.hpp, off when null): every eager chunk run while a
    // registered calibration window is open hands its attention / output-projection / head input rows to the set,
    // attributed to that window (host-synchronous; step graphs stay off). Rows outside an open window (for example
    // decode steps of generated tokens) belong to no declared window and are not captured.
    void set_calibration_moments(weight::calib::MomentSet* moments) {
        graph_.invalidate();
        invalidate_width_graphs();
        calibration_ = moments;
        calibration_window_.reset();
    }
    void set_calibration_window(std::optional<std::size_t> window) { calibration_window_ = window; }
    [[nodiscard]] weight::calib::MomentSet* calibration_moments() const noexcept {
        return calibration_window_ ? calibration_ : nullptr;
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
        graph_.invalidate();
        invalidate_width_graphs();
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
            graph_.invalidate();
            invalidate_width_graphs();
            prepared_round_fold_ = effective;
        }
#else
        static_cast<void>(selected);
#endif
        return effective;
    }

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
        if (selection.active()) integer_.emplace(selection, tier, weights_, matrices_.data(), max_rows_, stream_);
    }

    [[nodiscard]] bool integer_prefill() const {
        return integer_ && (integer_->dense_active(MiniAppendKind::prefill) || integer_->moe_active(MiniAppendKind::prefill));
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
        const bool iu4 = activations == moe_core::grouped_w4a4::Activations::iu4_rot && !weights_.narrow_experts() && !weights_.sp3_experts();
        if (iu4 && !moe_iu4_) build_iu4_images();
        iu4_on_ = iu4 && moe_iu4_;
#else
        namespace grouped = moe_core::grouped_w4a4;
        const bool mx = grouped::uses_mxfp8(activations);
        if (mx && (!cuda_core::dense_big_fast8_supported() || weights_.narrow_experts() || weights_.compact() ||
                   weights_.attention_certificate().route(core::Bf16Operand::bf16_exact) != core::Bf16Operand::bf16_exact))
            throw std::invalid_argument("STRIX_INK_PREFILL_FP8=1 requires sm120, checkpoint experts and BF16 attention weights");
        const bool enabled = mx || moe_core::grouped_w4a4::w4a4_gate_up(activations);
        if (enabled) {
            std::array<bool, kPhysicalLayers> admitted{};
            for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
                const auto experts = weights_.experts(layer);
                const auto kind = grouped::for_weight_format(activations, weights_.expert_format(layer));
                const bool mx_layer = kind == grouped::Activations::mxfp8;
                admitted[layer] = mx_layer ? mini_grouped::admit_mxfp8<MiniMoeConfig>(layer, experts)
                    : grouped::w4a4_gate_up(kind) && mini_grouped::admit_w4a4<MiniMoeConfig>(layer, experts);
                if (mx_layer && !admitted[layer])
                    throw std::invalid_argument("Inkling 2 Mini: MXFP8 expert bank does not fit the prefill tile");
            }
            const auto bytes = mini_moe_nvfp4_image_bytes(max_rows_, activations);
            std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> image;
            if (!moe_nvfp4_ || moe_nvfp4_->span().size() < bytes)
                image = std::make_unique<mini_gpu::Buffer<std::uint8_t>>(bytes);
            if (mx && !prompt_fp8_) build_prompt_fp8();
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
        if (verify_lanes_ != enabled) window_graphs_.invalidate();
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
        graph_.invalidate();
        invalidate_width_graphs();
        moe_nan_seen_.emplace(1U);
        mini_gpu::clear(moe_nan_seen_->data(), moe_nan_seen_->span().size_bytes(), stream_);
        mini_gpu::synchronize(stream_);
        return true;
#else
        static_cast<void>(selected);
        return false;
#endif
    }

    // The served one-slot binding selects once before each request; drop any graph captured on the other image.
    void set_request_compact_weights(bool enabled) noexcept {
        if (request_compact_weights_ == enabled) return;
        reset_step_graph();
        request_compact_weights_ = enabled;
    }

    // CUDA binds the SP4 image once for the instance, including verification and split cohort passes.
    [[nodiscard]] bool cuda_sp4_decode_bound() const noexcept {
        return !kBackendHip && weights_.compact() && weights_.bf16_bound() && weights_.compact_head_bound() &&
               weights_.compact_head().storage == weight::kSP4TWeightStorage;
    }

    [[nodiscard]] bool lowbit_applies(MiniAppendKind kind, unsigned rows,
                                      unsigned decode_cohort_width = 0U) const noexcept {
        static_assert(kMiniWideVerifyRows <= kMiniLowBitStepBand);
        return mini_compact_weight_pass(weights_.compact() || weights_.compact_head_bound(), weights_.bf16_bound(),
                                        request_compact_weights_, cuda_sp4_decode_bound(), kind, rows,
                                        decode_cohort_width);
    }
    // The current chunk reads the compact roles (attention projections here, the head in the decoder).
    [[nodiscard]] bool lowbit_chunk() const noexcept { return lowbit_chunk_; }
    [[nodiscard]] core::LowBitArithmetic lowbit_arithmetic() const noexcept { return lowbit_arithmetic_; }
    void set_lowbit_arithmetic(core::LowBitArithmetic arithmetic) noexcept {
        if (lowbit_arithmetic_ == arithmetic) return;
        reset_step_graph();
        lowbit_arithmetic_ = arithmetic;
    }

    void start_chunk(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U) {
        // Route capture/replay reads or writes host data synchronously. The step graph itself is
        // decided by try_step_graph; the route only picks the row geometry here.
        select_route(rows, kind, decode_cohort_width);
        clear_flags();
    }

    void set_step_token(std::optional<unsigned> token) { step_token_ = token; }
    void reset_step_graph() noexcept {
        graph_.reset();
        cohort_graphs_.reset();
        window_graphs_.reset();
#if !defined(__HIPCC__)
        mixed_graphs_.reset();
#endif
    }

    void invalidate_width_graphs() noexcept {
        cohort_graphs_.invalidate();
        window_graphs_.invalidate();
#if !defined(__HIPCC__)
        mixed_graphs_.invalidate();
#endif
    }

    void invalidate_window_graphs() noexcept { window_graphs_.invalidate(); }
    [[nodiscard]] const auto& step_graph() const noexcept { return graph_; }
    [[nodiscard]] bool step_replayed() const noexcept { return step_replayed_; }

    [[nodiscard]] exec::StepBlock* cohort_block() { return cohort_graphs_.block(); }
    [[nodiscard]] bool cohort_lanes_active() const noexcept { return cohort_lanes_.has_value(); }

#if defined(__HIPCC__)
    [[nodiscard]] bool admits_eager_lanes() const { return host_taps_off(); }

    template <class Work>
    void run_eager_lanes(const exec::StepBlock& block, const MiniCohortLanes& lanes, Work&& work) {
        cohort_graphs_.upload(stream_, block);
        struct ClearLanes {
            std::optional<MiniCohortLanes>& active;
            ~ClearLanes() { active.reset(); }
        } clear{cohort_lanes_};
        cohort_lanes_ = lanes;
        work();
    }
#endif
    // Cohort decode programs: one captured graph per program width over one device step block. While a
    // program is captured the backend is in lane mode: every lane-stateful stage (K/V and post convolutions,
    // position-scaled clips, cache store + attention) is one launch over the lanes, reading each lane's slot,
    // position and id from the step block (no host position or slot address is baked into the graph).
    [[nodiscard]] const auto& cohort_graphs() const noexcept { return cohort_graphs_; }

    // The host route of a chunk whose device work replays (the captured start_chunk also clears the flags).
    void prepare_route(unsigned rows, MiniAppendKind kind, unsigned decode_cohort_width = 0U) {
        select_route(rows, kind, decode_cohort_width);
    }

    // False: nothing ran (programs off, a gate tap or order-null arm, or this width declined); run eagerly.
    template <class MakeLanes, class Work>
    bool try_cohort_graph(bool enabled, const exec::StepBlock& block, MakeLanes make_lanes, Work& work,
                          const exec::CohortProgramKey& key) {
        return cohort_graphs_.try_launch(stream_, enabled && step_graphs_, host_taps_off(), block,
            [&] {
                struct Leave {
                    std::optional<MiniCohortLanes>& active;
                    ~Leave() { active.reset(); }
                } leave{cohort_lanes_};
                cohort_lanes_ = make_lanes();
                clear_flags();
                work();
            }, key);
    }

#if !defined(__HIPCC__)
    // Mixed cohort programs (several rows of one slot: the staged windows of a mixed verify step, exec::
    // make_cohort_window_step): one captured graph per program width over their own device step block, so the decode
    // cohort programs of the same width stay installed. Lane mode as above; the lane kernels read the windows from
    // the block (state::lane_continues_window) and the staged windows' tapes through the slot directory.
    [[nodiscard]] exec::StepBlock* mixed_block() { return mixed_graphs_.block(); }
    [[nodiscard]] const auto& mixed_graphs() const noexcept { return mixed_graphs_; }
    template <class MakeLanes, class Work>
    bool try_mixed_graph(bool enabled, const exec::StepBlock& block, MakeLanes make_lanes, Work& work,
                         const exec::CohortProgramKey& key) {
        return mixed_graphs_.try_launch(stream_, enabled && step_graphs_, host_taps_off(), block,
            [&] {
                struct Leave {
                    std::optional<MiniCohortLanes>& active;
                    ~Leave() { active.reset(); }
                } leave{cohort_lanes_};
                cohort_lanes_ = make_lanes();
                clear_flags();
                work();
            }, key);
    }
#endif
    [[nodiscard]] const session::StepDescriptor* capture_descriptor() const noexcept {
        return graph_.capture_descriptor();
    }

    // Device position of the first row of the chunk being captured (the one-row step's descriptor, or the first row of a
    // captured verify window); null when the chunk runs eagerly. Row r of the chunk is at *position + r.
    [[nodiscard]] const std::uint32_t* capture_position() const noexcept {
        if (const auto* step = graph_.capture_descriptor()) return &step->position;
        if (window_lanes_) return window_position_;
        return nullptr;
    }

    // Verify window program: the K rows of one staged verify window of one sequence (StepBlock row r = the window's row r:
    // its id, position first + r and the sequence's slot), captured once per K and replayed for any position. Inside the
    // capture the attention store + flash run the device-resolved lanes form (every lane at its own position on the
    // sequence's caches: the bind_lane / flash_body of the eager lanes launch, so the same bits), the position-scaled
    // clips and the DSpark tap store read *capture_position() + row, the embedding reads the ids from the block; every
    // other stage is position-free (fixed addresses). The decoder sets the program around its staged verify append.
    // KV addresses used through the slot directory can vary per replay. The serial convolution,
    // tape copies, tap plane and choice of head remain physical operands of a captured window.
    struct WindowBinding {
        const float* history;
        const float* tape;
        const std::uint16_t* taps;
        unsigned tape_rows;
        unsigned pick_rows;
        bool lanes_screened;
        bool screened;
        bool taped{};
        bool compact{};
        bool operator==(const WindowBinding&) const = default;
    };
    struct WindowProgram {
        WindowBinding binding;
        exec::StepBlock block;
        MiniCohortLanes lanes;
    };
    void set_window_program(const WindowProgram* program) noexcept {
        window_program_ = program;
        window_replayed_ = false;
    }
    [[nodiscard]] exec::StepBlock* window_block() { return window_graphs_.block(); }
    [[nodiscard]] bool window_capturing() const noexcept { return window_lanes_ != nullptr; }
    [[nodiscard]] bool window_replayed() const noexcept { return window_replayed_; }
    // Window programs that ran so far (monotonic): window_replayed() is cleared with the program when the append ends,
    // so a reader after the append (the identity fixture) counts runs here.
    [[nodiscard]] std::uint64_t window_runs() const noexcept { return window_runs_; }
    [[nodiscard]] const auto& window_graphs() const noexcept { return window_graphs_; }

    // session::RowAppendState::append offers a taped staged window here (after its eager checkpoints). False: nothing
    // ran (no program set, graphs off, a host tap, or this width declined); the work then runs eagerly.
    template <class Work>
    bool try_window_graph(MiniResidentChunk chunk, Work& work, bool taped) {
        window_replayed_ = false;
        if (!window_program_ || !step_graphs_ || window_program_->block.h.rows != chunk.rows) return false;
#if defined(__HIPCC__)
        if (chunk.rows > 1U && (!taped || !verify_lanes_ || chunk.rows > attn_core::dense::kMaxPreparedBf16Lanes))
            return false;
#else
        if (!taped) return false;
#endif
        const auto& program = *window_program_;
        // The host route of the replayed window (finish reads its flags); the capture's start_chunk sets the same one.
        prepare_route(chunk.rows, MiniAppendKind::verify);
        auto binding = program.binding;
        binding.taped = taped;
        const bool ran = window_graphs_.try_launch(stream_, true, host_taps_off(), program.block, [&] {
            auto lanes = program.lanes;
            auto* block = window_block();
            lanes.lanes = exec::step_lane_view(block, lanes.lanes.entries, lanes.lanes.slots, chunk.rows);
            struct Leave {
                const MiniCohortLanes*& active;
                ~Leave() { active = nullptr; }
            } leave{window_lanes_};
            window_position_ = &block->row[0].position;
            window_lanes_ = &lanes;
            clear_flags();
            work();
        }, binding);
        window_replayed_ = ran;
        window_runs_ += ran ? 1U : 0U;
        return ran;
    }

    template <class Work>
    bool try_step_graph(MiniResidentChunk chunk, Work& work) {
        // Layout and workspace addresses are fixed for this backend's lifetime. A route tap and the
        // order-null gate perform host-synchronous reads and writes.
        // An append that is not the one-row decode step (a prompt chunk, the kept rows a partial verify commit replays)
        // runs eagerly and leaves the captured step as it is: it binds no other address, and every setting a capture
        // depends on drops the graph where it changes (levers, low-bit arithmetic, the screened head, slot resets).
        // Without this, every verify replay of a drafting run made the next plain step capture again.
        step_replayed_ = false;
        if (!step_token_) {
            clear_flags();
            return false;
        }
        prepare_route(chunk.rows, MiniAppendKind::decode);
        if (graph_.try_launch(stream_, step_graphs_, chunk.rows, step_token_.has_value(),
                              host_taps_off(),
                              {chunk.first_position, step_token_.value_or(0U)}, [&] {
            clear_flags();
            work();
        })) {
            step_replayed_ = true;
            return true;
        }
        clear_flags();
        return false;
    }

#if defined(__HIPCC__)
    template <class Work>
    bool submit_eager_step(MiniResidentChunk chunk, Work& work) {
        if (!run_ahead_ || !step_token_ || chunk.rows != 1U || !host_taps_off()) return false;
        run_ahead_->submit_and_retire(work);
        if (!run_ahead_reported_) {
            std::fprintf(stderr, "inkling2 hip run-ahead active\n");
            run_ahead_reported_ = true;
        }
        return true;
    }
#endif

    bool abandon_capture() noexcept {
        graph_.invalidate();
        window_graphs_.invalidate();
        // try_launch closes even a failed capture before it returns or throws.
        return false;
    }
    // A prompt drops the one-row step program only. The verify window programs are position-free like the cohort
    // programs (row positions and the slot come from the step block, every other address is fixed for this backend's
    // lifetime), so they stay captured across requests; a change of levers, head form or low-bit arithmetic still drops
    // them through abandon_capture / reset_step_graph.
    bool abandon_step_capture() noexcept {
        graph_.invalidate();
        return false;
    }

    // Decode expert form this backend was built with (packed one-row form or the grouped tile kernel).
    [[nodiscard]] bool packed_decode() const noexcept { return packed_decode_; }
    [[nodiscard]] bool step_graphs() const noexcept { return step_graphs_; }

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

    void finish() {
        std::array<unsigned, (1U + kMiniMaxVerifyRows) * kLogicalVisits> storage{};
        const auto active = active_flags().size();
        // Packed cohort rows (served route lever) can route more rows than the verify window: a host copy that grows
        // once to the widest routed call.
        if (active > storage.size() && host_flags_.size() < active) host_flags_.resize(active);
        const auto flags = active > storage.size() ? std::span(host_flags_).first(active) : std::span(storage).first(active);
        mini_gpu::copy(flags.data(), flags_.data(), flags.size_bytes(), mini_gpu::device_to_host, stream_);
#if !defined(__HIPCC__)
        unsigned fp8_failure = 0U;
        if (prompt_fp8_chunk())
            mini_gpu::copy(&fp8_failure, prompt_fp8_->activation.sticky_failure, sizeof(fp8_failure),
                           mini_gpu::device_to_host, stream_);
#endif
        mini_gpu::synchronize(stream_);
#if !defined(__HIPCC__)
        if (fp8_failure != 0U) throw std::runtime_error("Inkling 2 Mini: nonfinite FP8 attention activation");
#endif
        if (std::ranges::any_of(flags, [](unsigned flag) { return flag != 0U; }))
            throw std::runtime_error("Inkling 2 Mini: device rejected a route or an attention row");
    }

    template <class T>
    void copy(std::span<const T> input, std::span<T> output) {
        if (input.size() != output.size()) throw std::invalid_argument("Inkling 2 Mini: incompatible copy rows");
        if (input.data() == output.data()) return;
        mini_gpu::copy(output.data(), input.data(), input.size_bytes(), mini_gpu::device_to_device, stream_);
    }

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections) {
#if defined(__HIPCC__)
        const bool wide_verify = route_.packed_moe && rows > core::gemv_rows::max_rows &&
                                 rows <= core::rows::kWideVerifyRows &&
                                 env_flag_default_off("STRIX_DENSE_WIDE_VERIFY");
        const auto purpose = core::fma_rows::Bf16RowsPurpose::verify;
        const bool admitted = wide_verify && core::fma_rows::bf16_rows_input_aligned(input) &&
            core::fma_rows::bf16_rows_path(width, rows, projections, kVocabulary, purpose) ==
                core::fma_rows::Bf16RowsPath::tight_rows &&
            core::image_routes_order_free(input, width, rows, projections, true);
        check(enqueue_mini_hip_dense_rows(input, width, rows, projections, stream_, admitted));
#else
        check(enqueue_mini_cuda_dense_rows(input, width, rows, projections, stream_,
                                          cuda_core::DenseArith::mma3, dense_context(),
                                          core::Bf16Operand::fp32, nullptr, wide_short_rows(),
                                          wide_short_rows() ? step_projection_profile() : nullptr));
#endif
    }

#if !defined(__HIPCC__)
    // The opt-in CUDA schedule uses one plane for declared BF16 operands with certified resident weights.
    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections,
               core::Bf16Operand operand) {
        check(enqueue_controller_dense(weights_.controller_certificate(), input, width, rows, projections, stream_,
                                       dense_context(), operand, wide_short_rows()).status);
    }
#endif

#if defined(__HIPCC__)
    // Projections on a BF16 operand image (the shared tile's image rows: same bits as dense on the FP32 rows).
    static bool admits_dense_bf16_image(unsigned width, unsigned rows, std::span<const Projection> projections) {
        return core::fma_rows::admits_bf16_image_projections(width, rows, projections, kVocabulary);
    }
    void dense_bf16_image(const std::uint16_t* input, unsigned width, unsigned rows,
                          std::span<const Projection> projections) {
        check(core::fma_rows::enqueue_bf16_image_rows(input, width, rows, projections, kVocabulary, stream_));
    }

    // Low-rank controller gate pair with the controller as the shared tile's epilogue; false = not admitted.
    bool dense_controller(const float* input, unsigned width, unsigned rows, std::span<const Projection> gates,
                          const core::residual_mix::ControllerArgs& control) {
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
        if (rows > kMaxContext) return false;
        const auto status = core::fma_rows::enqueue_bf16_controller_rms_rows(
            input, width, rows, gates, control.current, control.message, scale, kMiniHipRmsEpsilon, control.output,
            stream_);
        if (status == hipErrorNotSupported) return false;
        check(status);
        return true;
    }
#endif

#if defined(__HIPCC__)
    // The whole low-rank controller (readout or given message, operand norms, down, gates, controller, final norm) as the
    // shared fused controller (two launches) for the row counts the shared plan prefers it at (controller_block::preferred:
    // 1..16 decode, verify and cohort rows; STRIX_RESIDUAL_CONTROLLER_FUSED=0 keeps the launches); false = the caller
    // keeps the launches. Same bits either way.
    bool fused_controller(core::controller_block::Args args) {
        if (!controller_fused_ || !core::controller_block::preferred(args.rows)) return false;
        args.norm_epsilon = kMiniHipRmsEpsilon;
        if (!core::controller_block::admits(args)) return false;
        check(core::controller_block::enqueue(args, stream_));
        return true;
    }
#endif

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

    void residual_read(std::span<const MiniConstRows> blocks, MiniConstRows current, std::string_view name,
                       std::span<const MiniMutableRows> output) {
        check(launch_mini_residual_read(weights_, blocks, current, name, output, stream_));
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
        if (const auto* position = capture_position()) {
            if (bounded) {
                check(rows::elements(input.size(), rows::StoreBoundedBf16SliceAtRow{
                    {input.data(), output.data(), kHiddenWidth, MiniDSparkTapPlan::width, position}, output.size()}, stream_));
            } else {
                check(rows::elements(input.size(), rows::StoreBf16SliceAtRow{
                    input.data(), output.data(), kHiddenWidth, MiniDSparkTapPlan::width, position}, stream_));
            }
            return;
        }
        check(rows::elements(input.size(), rows::StoreBf16Slice{
            input.data(), output.data(), kHiddenWidth, MiniDSparkTapPlan::width}, stream_));
    }

    template <class Groups, class ResolveTaps>
    void store_group_draft_tap(MiniConstRows input, unsigned column, const Groups& groups, ResolveTaps resolve) {
        namespace rows = core::row_transforms;
        if (cohort_lanes_) {
            check(rows::elements(input.size(), rows::StoreLaneBf16Slice{
                input.data(), cohort_lanes_->lanes, kMiniLaneDraftTaps, kHiddenWidth,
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

    void attention(LayerVisit visit, MiniResidentChunk chunk, MiniConstRows query,
                   MiniConstRows key, MiniConstRows value, const MiniResidentVisitState& state, MiniMutableRows output) {
        const MiniResidentAttentionGroup group{chunk, state};
        attention_grouped(visit, &group, {}, query, key, value, output);
    }

    void attention_batch(LayerVisit visit, std::span<const MiniResidentAttentionGroup> groups,
                         MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output) {
        if (groups.empty()) throw std::invalid_argument("Inkling 2 Mini: empty attention batch");
        if (groups.size() == 1U) {
            attention_grouped(visit, &groups.front(), {}, query, key, value, output);
        } else if (!cohort_lanes_ &&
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
    // Key / value convolution tape of a staged append (bound only for verify windows), or none.
    static float* tape_rows(std::span<float> tape) { return tape.empty() ? nullptr : tape.data(); }

    void attention_grouped(LayerVisit visit, const MiniResidentAttentionGroup* single,
                           std::span<const MiniResidentAttentionGroup> groups,
                           MiniConstRows query, MiniConstRows key, MiniConstRows value, MiniMutableRows output) {
        const auto rows = rows_of(query);
        if (single && single->chunk.rows != rows)
            throw std::invalid_argument("Inkling 2 Mini: incompatible attention chunk");
        if (key.size() != query.size() ||
            value.size() != query.size() || output.size() != query.size())
            throw std::invalid_argument("Inkling 2 Mini: incompatible attention rows");
        auto arena = attention_.span();
        const auto take = [&](unsigned width) {
            const auto elems = std::size_t{max_rows_} * width;
            auto* ptr = arena.data();
            arena = arena.subspan(elems);
            return ptr;
        };
        const MiniProjectionInputs inputs{query.data(), key.data(), value.data()};
        const MiniProjectionWorkspace work{
            take(kKvWidth), take(kKvWidth), take(kKvHeads * kConvTaps), take(kKvHeads * kConvTaps),
            take(kQueryHeads * kRelativeWidth),
            single ? single->state.history[0].data() : nullptr,
            single ? single->state.history[1].data() : nullptr,
            single ? tape_rows(single->state.tape[0]) : nullptr,
            single ? tape_rows(single->state.tape[1]) : nullptr,
        };
        const MiniPreparedAttention prep{
            take(kQueryWidth), take(kKvWidth), take(kKvWidth), take(kQueryHeads * kRelativeExtent),
            take(kQueryHeads), take(kQueryWidth),
        };
        auto* attended = take(kQueryWidth);
        auto* gated = take(kQueryWidth);
#if defined(__HIPCC__)
        // The prefill projections' BF16 operand image: rows x the widest projection input (u16). A moments capture runs
        // without it: the fused output gate (attn_core::PreparedGqaGateImage) stores the gated rows only as that image,
        // and the output-input moments read the FP32 gated rows (the routed entry without an image: same bits).
        auto* const operand_rows = reinterpret_cast<std::uint16_t*>(take(kQueryWidth / 2U));
        const std::span<std::uint16_t> operand_image =
            calibration_ != nullptr ? std::span<std::uint16_t>{}
                                    : std::span<std::uint16_t>(operand_rows, std::size_t{max_rows_} * kQueryWidth);
#endif
        const auto* lag = mini_convolution_layer(lag_weights_.data(), visit);
        auto* failure = flags_.data() + visit.logical_layer;
        [[maybe_unused]] const auto* step = capture_descriptor();  // HIP split workspaces
        // The one-row step's position, or a captured verify window's first row (its clips take + row).
        const auto* device_position = capture_position();
        const std::span<const MiniResidentAttentionGroup> visits =
            single ? std::span<const MiniResidentAttentionGroup>(single, 1U) : groups;
        const auto integer_dense = integer_ ? integer_->dense(integer_kind_, visit.physical_layer) : MiniIntegerDenseBinding{};
        const auto image_of = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            return attn_core::PreparedGqaAttentionRows{
                prep.query + base * kQueryWidth, prep.key + base * kKvWidth, prep.value + base * kKvWidth,
                prep.relative_logits + base * kQueryHeads * kRelativeExtent, prep.sinks + base * kQueryHeads,
                attended + base * kQueryWidth, group.chunk.first_position, group.chunk.rows,
            };
        };
#if defined(__HIPCC__)
        const auto cache_of = [&](const MiniResidentAttentionGroup& group) {
            const auto& kv = group.state.kv;
            return MiniHipAttentionCache{kv.keys, kv.values, zero_padding_.data(), kv.slots, kv.wrapped};
        };
        const auto key_splits = [&](const auto& window) {
            return attn_core::dense::small_row_key_splits(
                window.first_position, window.count, mini_prepared_gqa_window(visit));
        };
        const auto workspace = [&](unsigned splits) {
            return splits > 1U || step ? attention_partials_.span() : std::span<float>{};
        };
        namespace dense = attn_core::dense;
        const auto host_attention_positions = [&] {
            return !step && !device_position && !window_lanes_ && !cohort_graphs_.capturing();
        };
        const auto share_kv = [&](const MiniResidentAttentionGroup& group) {
            return share_decode_kv_ && host_attention_positions() && route_.attention_rows == 1U &&
                   group.chunk.rows > 1U && group.chunk.rows <= dense::kMaxCohortDecodeRows;
        };
        // Admit every lane before any preparation writes.
        const auto admit = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto attention = image_of(group, base);
            if (group.kv_pages) {
                const auto& kv = group.state.kv;
                const auto window = mini_prepared_gqa_window(visit);
                if (!host_attention_positions() || route_.attention_rows != 1U ||
                    !valid_mini_hip_attention_rows(visit, attention) || attention.count == 0U ||
                    attention.count > dense::kMaxCohortDecodeRows ||
                    kv.wrapped || !dense::valid_prepared_bf16_pages({kv.keys, kv.values, *group.kv_pages},
                        attn_core::mask::window_lo(attention.first_position, window),
                        attention.first_position + attention.count, kKvHeads, kHeadWidth))
                    check(hipErrorInvalidValue);
            }
            const auto splits = key_splits(attention);
            if (!can_enqueue_mini_hip_attention(visit, attention, cache_of(group), failure,
                                                workspace(splits).size(), splits))
                check(hipErrorInvalidValue);
        };
        const detail::MiniResidentGqaBackend<detail::MiniPreparedHipA4w4<detail::MiniPreparedHipImageBackend>> adapter{
            {{{{stream_}, prepared_round_fold_}, operand_image}, chunk_a4w4_ ? &a4w4_ : nullptr},
            gate_order_null_ ? &null_applications_ : nullptr, lowbit_arithmetic_, integer_dense};
        const auto prepare_with = [&](const auto& body) { return body(adapter); };
        auto* operand_failure = failure;
        const auto launch_group = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto cache = cache_of(group);
            if (group.kv_pages)
                return dense::append_prepared_bf16_cohort<detail::MiniHipAttentionPolicy, true, true>(
                    kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, image_of(group, base), cache,
                    failure, stream_, attention_partials_.span(), {cache.keys, cache.values, *group.kv_pages});
            if (share_kv(group))
                return dense::append_prepared_bf16_cohort<detail::MiniHipAttentionPolicy, true>(
                    kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, image_of(group, base), cache,
                    failure, stream_, attention_partials_.span());
            const auto launch = [&](const auto& window) {
                const auto window_splits = key_splits(window);
                return enqueue_mini_hip_attention<true>(visit, window, cache, failure, stream_,
                                                        workspace(window_splits), window_splits, device_position);
            };
            // A window changes the key tile limits and, on HIP, the Split-K
            // partition. Use each query's decode geometry in verification.
            return attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                image_of(group, base), route_.attention_rows, adapter.success, launch);
        };
        // Keep the decode attention geometry for every query in a mixed
        // window. The shared lane launcher validates the ring for each slot.
        const bool decode_lanes = !single && !step && std::ranges::all_of(groups, [](const auto& group) {
            return group.chunk.rows == 1U && !group.kv_pages;
        });
        const bool verify_lanes = !step && route_.attention_rows == 1U &&
            rows > 1U && rows <= attn_core::dense::kMaxPreparedBf16Lanes && (!single || verify_lanes_) &&
            std::ranges::none_of(visits, [&](const auto& group) { return group.kv_pages || share_kv(group); });
        const auto launch_lanes = [&] {
            lanes_.clear();
            for (const auto& group : visits) {
                const auto& kv = group.state.kv;
                for (unsigned row = 0; row < group.chunk.rows; ++row)
                    lanes_.push_back({kv.keys, kv.values, group.chunk.first_position + row,
                                      kv.slots, kv.wrapped ? 1U : 0U});
            }
            auto image = image_of(visits.front(), 0U);
            image.count = rows;
            return attn_core::dense::append_prepared_bf16_lanes<detail::MiniHipAttentionPolicy>(
                kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, image, lanes_, zero_padding_.data(),
                failure, stream_, attention_partials_.span());
        };
        const auto launch_visits = [&](std::span<const MiniResidentAttentionGroup> lanes) {
            const auto* indirect = window_lanes_ ? window_lanes_ :
                (cohort_graphs_.capturing() && cohort_lanes_ ? &*cohort_lanes_ : nullptr);
            if (indirect) {
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                check(attn_core::dense::append_prepared_bf16_step_lanes<detail::MiniHipAttentionPolicy>(
                    kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, packed,
                    {indirect->lanes, indirect->plane(kMiniLaneKeys, kv.keys), indirect->plane(kMiniLaneValues, kv.values),
                     kv.slots, kv.wrapped}, zero_padding_.data(), failure, stream_, attention_partials_.span()));
                return;
            }
            if (decode_lanes || verify_lanes) {
                check(launch_lanes());
                return;
            }
            std::size_t base = 0;
            for (const auto& group : lanes) {
                check(launch_group(group, base));
                base += group.chunk.rows;
            }
        };
#else
        const auto admit = [](const MiniResidentAttentionGroup& group, std::size_t) {
            if (group.kv_pages) throw std::invalid_argument("Inkling 2 Mini: use the CUDA paged attention program");
        };
        // Producer-backed operands: the attention inputs are rmsnorm_bf16 rows and the output projection reads the
        // BF16 gated product, so the linears declare bf16_exact (one plane, same bits) where the staged attention
        // weights are certified (finite, ranges kept finite); otherwise they keep FP32 operands (three planes).
        auto native = attention_operand_backend();
        std::optional<detail::MiniE4m3Prefill> fp8_plan;
        if (prompt_fp8_chunk()) {
            if (integer_dense)
                throw std::invalid_argument("Inkling 2 Mini: the prompt FP8 and integer dense projection measurements are exclusive");
            fp8_plan.emplace(detail::MiniE4m3Prefill{
                attn_core::kPromptFp8Qualification, prompt_fp8_->bindings[visit.physical_layer], prompt_fp8_->activation,
                2U, max_rows_, prompt_fp8_->max_width});
            native.e4m3 = &*fp8_plan;
        }
        const detail::MiniResidentGqaBackend<> adapter{native, gate_order_null_ ? &null_applications_ : nullptr,
                                                       kMiniLowBitArithmetic, integer_dense};
        // One-row decode over native BF16 weights with a rows profile issues the
        // projection groups as one grouped rows call at the first round (the
        // incumbent CUDA prepare); resident Q8_0 weights keep the plain adapter.
        const auto prepare_with = [&](const auto& body) {
            if (rows_profile_ && rows == 1U && !lowbit_chunk_ && !integer_dense) {
                const detail::MiniResidentGqaBackend<detail::MiniPreparedCudaProjectionBatch> batch{
                    {native, rows, *rows_profile_,
                     rows_split_scratch_ ? rows_split_scratch_->span() : std::span<float>{}}, adapter.null_applications};
                return body(batch);
            }
            return body(adapter);
        };
        unsigned* operand_failure = nullptr;  // CUDA validates with the append.
        const MiniCohortLanes* cohort = cohort_lanes_ ? &*cohort_lanes_ : nullptr;
        if (cohort && device_position) throw std::logic_error("Inkling 2 Mini: lane mode inside a one-row step capture");
        const auto launch_group = [&](const MiniResidentAttentionGroup& group, std::size_t base) {
            const auto launch = [&](const auto& window) {
                return enqueue_mini_cuda_attention(visit, window, group.state.kv, stream_,
                                                   cuda_core::FlashPipe::pad2, failure, device_position);
            };
            return attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                image_of(group, base), route_.attention_rows, adapter.success, launch);
        };
        // Several one-row windows at host positions (cohort decode): every lane's window goes into one
        // lane-batched append with exactly the arguments of its own launch above (same bits per row,
        // independent of the other lanes). Multi-row windows and device-position steps keep the
        // per-window launch.
        const auto launch_visits = [&](std::span<const MiniResidentAttentionGroup> lanes) {
            if (window_lanes_) {
                // Captured verify window: its rows are lanes of one sequence (all stored, then each attends up to its
                // own position), resolved on the device: the bind_lane / flash_body of the eager host-lane launch
                // below, so every row keeps its bits while the graph replays at any position.
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                const cuda_core::PreparedBf16StepLanes step_lanes{window_lanes_->lanes,
                    window_lanes_->plane(kMiniLaneKeys, kv.keys), window_lanes_->plane(kMiniLaneValues, kv.values),
                    kv.slots, kv.wrapped ? 1U : 0U};
                check(enqueue_mini_cuda_attention_step_lanes(visit, packed, step_lanes, stream_, failure));
                return;
            }
            if (cohort) {
                // Lane mode: lane 0's visit caches give the plane offsets; the device resolves every lane.
                auto packed = image_of(lanes.front(), 0U);
                packed.count = rows;
                const auto& kv = lanes.front().state.kv;
                const cuda_core::PreparedBf16StepLanes step_lanes{cohort->lanes, cohort->plane(kMiniLaneKeys, kv.keys),
                    cohort->plane(kMiniLaneValues, kv.values), kv.slots, kv.wrapped ? 1U : 0U};
                check(enqueue_mini_cuda_attention_step_lanes(visit, packed, step_lanes, stream_, failure));
                return;
            }
            if (lanes.front().state.kv.form != kv::Form::bf16 || lanes.front().state.kv.host_keys) {
                std::size_t base = 0;
                for (const auto& group : lanes) {
                    check(launch_group(group, base));
                    base += group.chunk.rows;
                }
                return;
            }
            lane_scratch_.clear();
            bool one_row = device_position == nullptr;
            std::size_t base = 0;
            for (const auto& group : lanes) {
                check(attn_core::for_each_prepared_gqa_window<MiniPreparedGqaShape>(
                    image_of(group, base), route_.attention_rows, adapter.success, [&](const auto& window) {
                        one_row = one_row && window.count == 1U;
                        const auto& kv = group.state.kv;
                        lane_scratch_.push_back({kv.keys, kv.values, window.first_position, kv.slots,
                                                 kv.wrapped ? 1U : 0U});
                        return adapter.success;
                    }));
                base += group.chunk.rows;
            }
            if (!one_row || lane_scratch_.size() < 2U) {
                base = 0;
                for (const auto& group : lanes) {
                    check(launch_group(group, base));
                    base += group.chunk.rows;
                }
                return;
            }
            auto packed = image_of(lanes.front(), 0U);
            packed.count = static_cast<unsigned>(base);
            check(enqueue_mini_cuda_attention_lanes(visit, packed, lane_scratch_, stream_, failure));
        };
#endif
        prep_groups_.clear();
        if (!single) {
            for (const auto& group : groups)
                prep_groups_.push_back({group.chunk.first_position, group.chunk.rows,
                                        group.state.history[0].data(), group.state.history[1].data(),
                                        tape_rows(group.state.tape[0]), tape_rows(group.state.tape[1])});
        }
#if defined(__HIPCC__)
        const auto* cohort = cohort_lanes_ ? &*cohort_lanes_ : nullptr;
#endif
        std::optional<attn_core::PreparedGqaStepLanes> prep_step;
        if (cohort) {
            const auto& front = visits.front().state;
            prep_step = attn_core::PreparedGqaStepLanes{cohort->lanes,
                cohort->plane(kMiniLaneHistory, front.history[static_cast<unsigned>(MiniConvolutionStream::key)].data()),
                cohort->plane(kMiniLaneHistory, front.history[static_cast<unsigned>(MiniConvolutionStream::value)].data()),
                cohort->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::key)),
                cohort->tape_plane(visits, static_cast<unsigned>(MiniConvolutionStream::value))};
        }
        const attn_core::PreparedGqaStepLanes* prep_lanes = prep_step ? &*prep_step : nullptr;
        const auto enqueue = [&](const auto& weights) {
            {
                std::size_t base = 0;
                for (const auto& group : visits) {
                    admit(group, base);
                    base += group.chunk.rows;
                }
            }
            const auto prepare = [&](const auto& backend) {
                return attn_core::enqueue_prepared_gqa<MiniPreparedGqaShape>(
                    backend, is_full_attention(visit.physical_layer), single ? single->chunk.first_position : 0U,
                    rows, inputs, weights, work, prep, operand_failure, device_position, prep_groups_, prep_lanes);
            };
#if defined(__HIPCC__)
            // A single prefill chunk in one window (the route mini_hip_bias_in_attention admits) projects the relative
            // bias inside the flash: the prepare stage skips the [row][head][distance] image and its producer, the
            // flash computes the same logits and flags (shared DenseProjectedBias trait). The null-order count needs
            // the image producer, so it keeps the image route.
            const auto* bias_weights =
                attn_core::detail::bf16_projection(weights.projection(MiniAttentionProjection::relative_bias));
            if (single && !adapter.null_applications && route_.attention_rows >= rows &&
                mini_hip_bias_in_attention(rows, key_splits(image_of(*single, 0U)), device_position,
                                           work.relative_features, bias_weights)) {
                const detail::MiniResidentGqaBackend<detail::MiniPreparedHipA4w4<detail::MiniPreparedHipImageProjectedBackend>>
                    projected{{{{{{stream_}, prepared_round_fold_}, operand_image}}, chunk_a4w4_ ? &a4w4_ : nullptr}, nullptr,
                              lowbit_arithmetic_, integer_dense};
                check(prepare(projected));
                check(enqueue_mini_hip_attention_projected<true>(visit, image_of(*single, 0U), cache_of(*single),
                                                                 work.relative_features, bias_weights, failure, stream_));
            } else
#else
            // A single multi-row prompt chunk in one window projects the relative bias inside the CUDA flash (lever
            // inkling2-mini-attn-projected-bias@1, off by default until its identity receipt): the prepare stage skips
            // the image and its producer, the flash computes the same logits and raises the same flag
            // (cuda_core::PreparedBf16Projection). The null-order count needs the image producer and lane mode
            // resolves positions on the device, so both keep the image route. The whole projected append is prepared
            // ONCE, BEFORE the image producer is dropped (prepare_mini_cuda_attention_projected): a declined value
            // (e.g. the dynamic shared memory of the 1024-column projection above the device opt-in) keeps the image
            // route, any other status is a real error, and the admitted value is the one submitted after the
            // preparation of q / k / v, with no second admission.
            const auto* bias_weights =
                attn_core::detail::bf16_projection(weights.projection(MiniAttentionProjection::relative_bias));
            bool projected_route = attention_projected_bias_ && single && !cohort && !adapter.null_applications &&
                                   route_.attention_rows >= rows &&
                                   mini_cuda_bias_in_attention(rows, device_position, work.relative_features, bias_weights);
            if (projected_route) {
                auto ran = MiniCudaAttentionRoute::image;
                check(dispatch_mini_cuda_attention(
                    visit, image_of(*single, 0U), single->state.kv, work.relative_features, bias_weights, failure, stream_,
                    [&] {
                        const detail::MiniResidentGqaBackend<detail::MiniPreparedCudaProjectedBackend> projected{
                            {native}, nullptr, kMiniLowBitArithmetic, integer_dense};
                        return prepare(projected);
                    },
                    [&] {
                        check(prepare_with(prepare));
                        launch_visits(visits);
                        return cudaSuccess;
                    },
                    ran));
                if (ran == MiniCudaAttentionRoute::projected) ++projected_dispatches_;
            } else
#endif
            {
                check(prepare_with(prepare));
                launch_visits(visits);
            }
            if (single) {
                // A taped (staged verify) chunk keeps its raw K/V rows, the inputs of the two KV convolutions
                // (verify rows lever: the shared session tape is bound only then).
                const auto kv_rows = std::size_t{rows} * kKvWidth;
                if (const auto key_tape = single->state.tape[0]; !key_tape.empty())
                    copy(std::span<const float>(work.raw_keys, kv_rows), key_tape);
                if (const auto value_tape = single->state.tape[1]; !value_tape.empty())
                    copy(std::span<const float>(work.raw_values, kv_rows), value_tape);
#if defined(__HIPCC__)
                // The history stores the BF16-rounded K/V inputs. Without the round fold the stage rounds raw_keys /
                // raw_values in place before the convolution (the tape copied rounded rows); with the fold the
                // convolution rounds its inputs on the fly and the raw rows stay FP32, so the tape takes the same
                // round here and a partial commit restores the history the replayed rows would leave.
                if (prepared_round_fold_) {
                    for (const auto tape : {single->state.tape[0], single->state.tape[1]})
                        if (!tape.empty()) check(adapter.round(tape.data(), kv_rows));
                }
#endif
            }
#if defined(__HIPCC__)
            // attention_tail(): the output stage, its round, the post convolution and the residual add as one launch
            // where enqueue_prepared_gqa_output_tail admits the call; otherwise the incumbent stage below.
            std::optional<hipError_t> tailed;
            if (attention_tail_ && single && rows == 1U)
                tailed = attn_core::enqueue_prepared_gqa_output_tail<MiniPreparedGqaShape>(
                    adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                    gated, output.data(), weights.output_row_bytes, *attention_tail_);
            if (tailed) {
                check(*tailed);
                attention_tail_ran_ = true;
            } else
#endif
            check(attn_core::enqueue_prepared_gqa_output<MiniPreparedGqaShape>(
                adapter, rows, weights.projection(MiniAttentionProjection::output), attended, prep.gate_logits,
                gated, output.data(), weights.output_row_bytes));
            if (auto* moments = calibration_moments(); moments && single) {
                weight::calib::InputMoments* const target =
                    &mini_calibration_input(*moments, MiniCalibrationInput::output, visit.physical_layer);
                capture_calibration(gated, rows, std::span(&target, 1U));
            }
        };
        if (weights_.compact() && lowbit_chunk_ && !integer_dense) {
            auto weights = weights_.compact_attention(visit.physical_layer);
            weights.key_convolution = lag;
            weights.value_convolution = lag + kKvWidth * kConvTaps;
            enqueue(weights);
        } else {
            enqueue(mini_device_projection_weights(weights_, visit, lag));
        }
    }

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
#endif

    // Lane mode: one post convolution launch over every lane; `history` is lane 0's visit history of this
    // stream (its plane offset), each lane's own history is resolved on the device.
    // `groups`: the visit's append groups (the windows of a mixed step), whose bound tapes give the tape plane.
    template <class Groups>
    void convolve_lanes(LayerVisit visit, MiniConvolutionStream path, MiniConstRows input,
                        const Groups& groups, MiniMutableRows output) {
        if (groups.empty()) throw std::invalid_argument("Inkling 2 Mini: lane convolution without groups");
        const auto stream = static_cast<unsigned>(path);
        const auto history = groups.front().state.history[stream];
        if (!cohort_lanes_ || (path != MiniConvolutionStream::attention && path != MiniConvolutionStream::moe) ||
            output.size() != input.size() || history.size() != (kConvTaps - 1U) * kHiddenWidth ||
            rows_of(input) != cohort_lanes_->lanes.lanes)
            throw std::invalid_argument("Inkling 2 Mini: incompatible lane convolution rows");
        const auto* weights = mini_post_convolution_weights(lag_weights_.data(), visit, path == MiniConvolutionStream::moe);
        const state::LaneState<float> lanes{cohort_lanes_->lanes, cohort_lanes_->plane(kMiniLaneHistory, history.data()),
                                            cohort_lanes_->tape_plane(groups, stream)};
#if defined(__HIPCC__)
        check(attn_core::enqueue_prepared_gqa_post_convolution_lanes<MiniPreparedGqaShape>(
            detail::MiniPreparedHipBackend{{stream_}}, rows_of(input), weights, input.data(), lanes, output.data()));
#else
        check(enqueue_mini_cuda_post_convolution_lanes(rows_of(input), weights, input.data(), lanes, output.data(), stream_));
#endif
    }

    void moe(LayerVisit visit, MiniConstRows input, MiniMutableRows output) {
        moe_with(visit, input, output, moe_core::r1_tail::NoTail{});
    }

#if defined(__HIPCC__)
    // MoE post-convolution and residual add inside the R1 down-combine launch (moe_core/r1_tail.hpp): one routed row on
    // the packed decode route. Read once at construction; STRIX_MOE_TAIL=0 keeps the separate convolution and add.
    [[nodiscard]] bool moe_tail_enabled() const noexcept {
        return moe_tail_ && route_.packed_moe && chunk_rows_ == 1U;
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
    template <class Tail>
    void moe_with(LayerVisit visit, MiniConstRows input, MiniMutableRows output, const Tail& tail) {
        if (cold_load_) cold_load_(visit.physical_layer);
        namespace route = moe_core::device_grouped;
        const auto rows = rows_of(input);
        const auto count = route::tile_bound(rows, kExpertsPerToken, kExperts, Moe::rows_per_tile);
        const auto assignments = std::size_t{max_rows_} * kExpertsPerToken;
        auto bits = route_data_.span();
        const auto take = [&](std::size_t size) {
            const auto ptr = bits.data();
            bits = bits.subspan(size);
            return ptr;
        };
        auto* ids = take(assignments);
        auto* status = take(max_rows_);
        route::CsrTables csr{
            take(kExperts + 1U), take(kExperts), take(tiles_), take(tiles_ + 1U),
            take(assignments), take(assignments),
        };
        auto* combine = take(assignments);
        auto* tile_count = take(1U);
        auto values = route_floats_.span();
        auto logits = values.first(std::size_t{rows} * kExperts);
        auto route_weights = values.subspan(std::size_t{max_rows_} * kExperts, assignments);
        route::Output planned{
            values.last(assignments).data(), combine, descriptors_.data(), descriptors_.data() + tiles_,
            tile_count, flags_.data() + kLogicalVisits + visit.logical_layer * route_flag_rows_, count,
        };
        const auto layer = visit.physical_layer;
        const auto router = weights_.bf16(mini_layer_parameter(layer, "mlp.gate.weight"));
        const auto bias = weights_.f32(mini_layer_parameter(layer, "mlp.gate.bias"));
#if defined(__HIPCC__)
        const std::array projection{Projection{router.data(), kExperts, logits.data()}};
        dense(input.data(), kHiddenWidth, rows, projection);
#else
        check(enqueue_mini_cuda_router_logits({router.data(), cuda_core::WeightFormat::bf16,
                                                    kExperts, kHiddenWidth}, rows, input, logits, stream_));
#endif
#if defined(__HIPCC__)
        const bool iu4 = chunk_iu4_ && iu4_images_[layer].gate_up.codes != nullptr;
        const MiniMoeWorkspace workspace{moe_bf16_.span(), moe_fp32_.span(), moe_activation_.span(),
                                         iu4 ? moe_nvfp4_->span() : std::span<std::uint8_t>{},
                                         moe_nan_seen_ ? moe_nan_seen_->data() : nullptr};
#else
        using A = moe_core::grouped_w4a4::Activations;
        const auto selected = chunk_w4a4_ ? moe_w4a4_class(layer) : A::bf16;
        const auto activations = selected == A::mxfp8 && rows <= 1U ? A::bf16 : selected;
        const MiniMoeWorkspace workspace{moe_bf16_.span(), moe_fp32_.span(), {},
                                         activations != A::bf16 ? moe_nvfp4_->span() : std::span<std::uint8_t>{}};
#endif
        const MiniMoeResidentRouteBuffers buffers{{ids, assignments}, {status, max_rows_},
                                                  route_scratch_.span(), route_weights};
        const auto matrices = matrices_.span().subspan(std::size_t{layer} * kExperts, kExperts);
        if (route_.packed_moe) {
            const auto prune = mini_route_prune_for_visit(route_prune_, chunk_kind_, visit.logical_layer);
            // These grouped-plan arrays are idle on the packed path and disjoint from the full router output.
            enqueue_packed_decode(layer, rows, input, logits, bias, output, buffers, matrices, planned.failure,
                                  prune, planned.combine_rows, planned.assignment_weights, tail);
            return;
        }
        if constexpr (Tail::enabled) throw std::logic_error("Inkling 2 Mini: MoE tail without the packed route");
#if defined(__HIPCC__)
        if (weights_.sp3_experts())
            check(enqueue_mini_hip_resident_moe_for<MiniMoeSp3Config>(layer, rows, input, logits, bias, output, buffers,
                                                                      matrices, csr, planned, workspace, stream_,
                                                                      gate_route_tap_));
        else if (weights_.narrow_experts())
            check(enqueue_mini_hip_resident_moe_for<MiniMoeNarrowConfig>(layer, rows, input, logits, bias, output, buffers,
                                                                         matrices, csr, planned, workspace, stream_,
                                                                         gate_route_tap_, {},
                                                                         integer_moe<MiniMoeNarrowConfig>(layer)));
        else
            check(enqueue_mini_hip_resident_moe(layer, rows, input, logits, bias, output, buffers,
                                                matrices, csr, planned, workspace, stream_, gate_route_tap_,
                                                iu4 ? moe_core::grouped_iu4a4::Selection{&iu4_images_[layer]}
                                                    : moe_core::grouped_iu4a4::Selection{}, integer_moe<MiniMoeConfig>(layer)));
#else
        if (weights_.narrow_experts())
            check(enqueue_mini_cuda_resident_moe_decoded<MiniMoeNarrowConfig>(
                moe_decode_, layer, rows, input, logits, bias, output, buffers, matrices, csr, planned, workspace, stream_,
                gate_route_tap_, activations, moe_schedule_, false, integer_moe<MiniMoeNarrowConfig>(layer)));
        else
            check(enqueue_mini_cuda_resident_moe_decoded(moe_decode_, layer, rows, input, logits, bias, output, buffers,
                                                         matrices, csr, planned, workspace, stream_, gate_route_tap_,
                                                         activations, moe_schedule_,
                                                         chunk_w4a4_, integer_moe<MiniMoeConfig>(layer)));
#endif
    }

private:
    template <class Config>
    mini_integer_moe::Override<Config> integer_moe(unsigned layer) const {
        return integer_ ? integer_->moe<Config>(integer_kind_, layer) : mini_integer_moe::Override<Config>{};
    }

#if !defined(__HIPCC__)
    [[nodiscard]] bool prompt_fp8_chunk() const noexcept {
        return chunk_rows_ > 1U && chunk_w4a4_ && moe_core::grouped_w4a4::uses_mxfp8(moe_w4a4_class_);
    }

    struct PromptFp8Weights {
        using Binding = core::PreparedBf16Projection<cuda_core::DenseE4m3Image>;
        static constexpr auto kRoles = attn_core::kPromptFp8Roles.size();
        static constexpr auto kWeightFlags = kPhysicalLayers * kRoles;

        PromptFp8Weights(std::size_t code_count, std::size_t scale_count, unsigned rows, unsigned width)
            : weight_codes(code_count), weight_scales(scale_count), weight_failures(kWeightFlags),
              activation_codes(std::size_t{rows} * width), activation_scales(rows), activation_failures(2U),
              activation{activation_codes.data(), activation_scales.data(), activation_failures.data(), width, sizeof(float),
                         activation_failures.data() + 1U}, max_width(width) {}

        mini_gpu::Buffer<std::uint8_t> weight_codes;
        mini_gpu::Buffer<float> weight_scales;
        mini_gpu::Buffer<unsigned> weight_failures;
        mini_gpu::Buffer<std::uint8_t> activation_codes;
        mini_gpu::Buffer<float> activation_scales;
        mini_gpu::Buffer<unsigned> activation_failures;
        cuda_core::DenseE4m3Image activation;
        unsigned max_width;
        std::array<std::array<Binding, kRoles>, kPhysicalLayers> bindings{};
    };

    void build_prompt_fp8() {
        namespace fp8 = core::dense_prefill;
        std::size_t code_count = 0U, scale_count = 0U;
        unsigned widest = 0U;
        for (const auto role : attn_core::kPromptFp8Roles) {
            const auto spec = mini_attention_projection_spec(role);
            const auto pitch = fp8::row_e4m3_padded_k(spec.input_width);
            code_count += pitch * spec.output_width;
            scale_count += spec.output_width;
            widest = std::max(widest, static_cast<unsigned>(pitch));
        }
        auto packed = std::make_unique<PromptFp8Weights>(code_count * kPhysicalLayers, scale_count * kPhysicalLayers,
                                                         max_rows_, widest);
        auto* codes = packed->weight_codes.data();
        auto* scales = packed->weight_scales.data();
        auto* weight_failure = packed->weight_failures.data();
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            const auto prefix = "layers." + std::to_string(layer) + ".";
            auto& bindings = packed->bindings[layer];
            for (std::size_t i = 0; i < bindings.size(); ++i) {
                const auto spec = mini_attention_projection_spec(attn_core::kPromptFp8Roles[i]);
                const auto matrix = weights_.bf16(prefix + std::string(spec.tensor_suffix));
                if (matrix.size() != std::size_t{spec.input_width} * spec.output_width)
                    throw std::invalid_argument("Inkling 2 Mini: invalid FP8 attention source extent");
                const auto pitch = fp8::row_e4m3_padded_k(spec.input_width);
                const cuda_core::DenseE4m3Image image{codes, scales, weight_failure++, pitch, sizeof(float)};
                check(cuda_core::dense_big_pack_e4m3_rows(matrix.data(), std::size_t{spec.input_width} * sizeof(std::uint16_t),
                    lowprec::Format::bf16, spec.output_width, spec.input_width, image, stream_));
                bindings[i] = {matrix.data(), spec.output_width, spec.input_width, image};
                codes += pitch * spec.output_width;
                scales += spec.output_width;
            }
        }
        std::array<unsigned, PromptFp8Weights::kWeightFlags> failures{};
        mini_gpu::copy(failures.data(), packed->weight_failures.data(), sizeof(failures), mini_gpu::device_to_host, stream_);
        mini_gpu::synchronize(stream_);
        if (std::ranges::any_of(failures, [](unsigned flag) { return flag != 0U; }))
            throw std::invalid_argument("Inkling 2 Mini: nonfinite FP8 attention weights");
        prompt_fp8_ = std::move(packed);
    }

    std::unique_ptr<PromptFp8Weights> prompt_fp8_;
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
        lowbit_chunk_ = lowbit_applies(weight_kind, rows, decode_cohort_width);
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

    template <class Tail>
    void enqueue_packed_decode(unsigned layer, unsigned rows, MiniConstRows input, MiniConstRows logits, MiniConstRows bias,
                               MiniMutableRows output, MiniMoeResidentRouteBuffers route,
                               std::span<const MiniMoeExpert> matrices, unsigned* failure, moe_core::RoutePrune prune,
                               unsigned* packed_ids, float* packed_weights, const Tail& tail) {
#if defined(__HIPCC__)
        check(moe_core::enqueue_route_wave<MiniRoutePolicy, detail::MiniMoeMath, moe::RouteWaveTraits<true, true>>(
            logits.data(), bias.data(), route.ids.data(), route.weights.data(), failure, rows, stream_));
        moe_core::route_tap(layer, rows, kExpertsPerToken, kExperts, route.ids.data(),
                            route.weights.data(), stream_, gate_route_tap_);
#else
        check(moe_core::enqueue_route_wave<MiniRoutePolicy, detail::MiniMoeMath, moe::RouteWaveTraits<true>>(
            logits.data(), bias.data(), route.ids.data(), route.weights.data(), failure, rows, stream_));
        cuda::core::route_tap(layer, rows, kExpertsPerToken, kExperts, route.ids.data(),
                              route.weights.data(), stream_, gate_route_tap_);
#endif
        // Capture/replay the original top-k first. The same cap then runs for replayed and free routes.
        if (prune.active()) {
            check(moe_core::enqueue_route_prune_cap(route.ids.data(), route.weights.data(), failure, rows,
                                                    kExpertsPerToken, kMiniRoutePruneKeep, prune,
                                                    packed_ids, packed_weights, stream_));
            enqueue_packed_experts<kMiniRoutePruneKeep>(layer, rows, input, output, packed_ids, packed_weights,
                                                       matrices, failure, tail);
        } else {
            enqueue_packed_experts<kExpertsPerToken>(layer, rows, input, output, route.ids.data(), route.weights.data(),
                                                    matrices, failure, tail);
        }
    }

    template <unsigned TopK, class Tail>
    void enqueue_packed_experts(unsigned layer, unsigned rows, MiniConstRows input, MiniMutableRows output,
                                const unsigned* ids, const float* route_weights, std::span<const MiniMoeExpert> matrices,
                                unsigned* failure, [[maybe_unused]] const Tail& tail) {
        namespace decode = moe_core::microscaled_r1;
        using weight::microscaled::MatrixFormat;
        const auto format = weights_.expert_format(layer);
        const auto launch = [&]<class Fn>(const Fn& run) {
#if defined(__HIPCC__)
            if (format == MatrixFormat::sp3) return run.template operator()<MatrixFormat::sp3>();
#endif
            if (format == MatrixFormat::nvfp4) return run.template operator()<MatrixFormat::nvfp4>();
            return run.template operator()<MatrixFormat::mxfp8>();
        };
        // The verify window's expert union (STRIX_MOE_R1_VERIFY_UNION, default off) reads the effective route.
        const decode::Args batch{
            matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
            output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
        };
#if defined(__HIPCC__)
        if constexpr (Tail::enabled) {
            // One routed row: gate-up + the down-combine with the tail (moe_tail()).
            const decode::Args args{
                matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
                output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            if (rows != 1U || !decode::admits_tail(args, tail, 1U, TopK))
                throw std::invalid_argument("Inkling 2 Mini: MoE tail not admitted");
            check(launch([&]<MatrixFormat F>() { return decode::launch_tail<F, TopK>(args, tail, stream_); }));
            return;
        }
#endif
        if (verify_union_chunk_ && format != MatrixFormat::sp3 && !moe_verify_union_.span().empty() &&
            moe_bf16_.span().size() >= std::size_t{rows} * TopK * kExpertWidth) {
            if (format == MatrixFormat::nvfp4)
                check(decode::launch_verify_union<MatrixFormat::nvfp4, TopK>(
                    batch, stream_, rows, moe_verify_union_.data()));
            else
                check(decode::launch_verify_union<MatrixFormat::mxfp8, TopK>(
                    batch, stream_, rows, moe_verify_union_.data()));
            return;
        }
#if defined(__HIPCC__)
        // HIP: one microscaled_r1 rows launch serves the routed rows (row r's bits are those of a one-row launch,
        // ink_hip_dec); the route status words stay one per row, contiguous from failure.
        if (!cohort_rows_ && rows > 1U && rows <= decode::kMaxRows &&
            moe_bf16_.span().size() >= std::size_t{rows} * TopK * kExpertWidth) {
            const decode::Args args{
                matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
                output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            check(launch([&]<MatrixFormat F>() { return decode::launch<F, TopK>(args, stream_, rows); }));
            return;
        }
#endif
        // Packed cohort rows (the HIP served route lever; every packed CUDA decoder, mini_packed_cohort_rows):
        // launch_rows limits each group to the activation scratch and the shared row policy. Each row keeps its one-row bits
        // (HIP and CUDA rows fixtures, mini_moe_device_fixture run_r1_rows; CUDA served lanes: cohort-lanes fixture).
        const auto scratch_rows = static_cast<unsigned>(
            std::min<std::size_t>(moe_bf16_.span().size() / (std::size_t{TopK} * kExpertWidth),
                                  decode::kWideLaunchRows));
        if ((cohort_rows_ || (route_.attention_rows == 1U && rows > decode::kMaxRows)) &&
            rows > 1U && scratch_rows != 0U) {
            const decode::Args args{
                matrices.data(), ids, route_weights, failure, input.data(), moe_bf16_.data(),
                output.data(), kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            check(launch([&]<MatrixFormat F>() { return decode::launch_rows<F, TopK>(args, stream_, rows, scratch_rows); }));
            return;
        }
        // One route status per token remains live until finish(). Expert scratch
        // is reused in stream order after each decode form has consumed it.
        for (unsigned row = 0; row < rows; ++row) {
            const auto route_offset = std::size_t{row} * TopK;
            const auto hidden_offset = std::size_t{row} * kHiddenWidth;
            const decode::Args args{
                matrices.data(), ids + route_offset, route_weights + route_offset,
                failure + row, input.data() + hidden_offset, moe_bf16_.data(), output.data() + hidden_offset,
                kExperts, kHiddenWidth, kExpertWidth, kMlpGateSoftcap, kMlpUpSoftcap,
            };
            check(launch([&]<MatrixFormat F>() { return decode::launch<F, TopK>(args, stream_); }));
        }
    }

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
    // A packed decode pass keeps the short-row reduction even when the prefill workspace has a tall context.
    [[nodiscard]] bool wide_short_rows() const noexcept {
        return route_.packed_moe && chunk_rows_ > cuda_core::kMaxRows;
    }
    [[nodiscard]] cuda_core::BigCtx* dense_context() const noexcept {
        return wide_short_rows() ? nullptr : big_context_.get();
    }
#endif
    static constexpr std::size_t route_elements(unsigned rows, unsigned tiles) {
        return std::size_t{rows} * (4U * kExpertsPerToken + 1U) + 2U * kExperts + 2U * tiles + 3U;
    }

    std::vector<attn_core::PreparedGqaGroup> prep_groups_;
#if defined(__HIPCC__)
    std::vector<attn_core::dense::PreparedBf16Lane> lanes_;
    // Opt-in while native identity and workload qualification are pending.
    bool share_decode_kv_ = envcfg::flag("STRIX_INKLING_HIP_COHORT_KV", false);
    bool verify_lanes_{false};  // verify rows lever (set_verify_lanes): verify windows attend in one lanes launch set
#endif
#if !defined(__HIPCC__)
    std::vector<attn::lanes::PreparedBf16Lane> lane_scratch_;  // cohort attention lanes of one visit
#endif
#if defined(__HIPCC__)
    exec::KeyedWidthStepGraphs<exec::CohortProgramKey, exec::kWidthGraphCacheEntries> cohort_graphs_;
#else
    exec::BoundWidthStepGraphs<exec::CohortProgramKey> cohort_graphs_;
    exec::BoundWidthStepGraphs<exec::CohortProgramKey> mixed_graphs_;
#endif
    std::optional<MiniCohortLanes> cohort_lanes_;  // set while a cohort is captured or submitted eagerly
#if defined(__HIPCC__)
    exec::KeyedWidthStepGraphs<WindowBinding, exec::kWidthGraphCacheEntries> window_graphs_{
        exec::GraphRows::inclusive_window};
#else
    exec::BoundWidthStepGraphs<WindowBinding> window_graphs_{exec::GraphRows::inclusive_window};
#endif
    const WindowProgram* window_program_{};        // set by the decoder around a staged verify append
    const MiniCohortLanes* window_lanes_{};        // set while a verify window program is captured
    const std::uint32_t* window_position_{};       // device position of the window's first row
    bool window_replayed_{};
    std::uint64_t window_runs_{};
    const MiniResidentWeights& weights_;
    mini_gpu::Stream stream_;
    unsigned max_rows_;
    bool packed_decode_;
    bool cohort_rows_;  // packed cohort decode passes of up to max_rows_ lanes (mini_packed_cohort_rows)
    bool grouped_prefill_ = false;  // keep_prefill_grouped (served held-back route, CUDA)
#if !defined(__HIPCC__)
    moe_core::grouped_microscaled::Decode moe_decode_ = mini_cuda_moe_decode();
    moe_core::grouped_microscaled::Schedule moe_schedule_ = mini_cuda_moe_schedule();
    bool moe_w4a4_ = false, chunk_w4a4_ = false;
    bool attention_projected_bias_ = false;  // lever inkling2-mini-attn-projected-bias@1 (resolved; set once after load)
    std::uint64_t projected_dispatches_ = 0;  // projected-bias appends submitted (projected_attention_dispatches)
    moe_core::grouped_w4a4::Activations moe_w4a4_class_ = moe_core::grouped_w4a4::Activations::nvfp4;
    std::array<bool, kPhysicalLayers> moe_w4a4_layer_{};
    std::unique_ptr<mini_gpu::Buffer<std::uint8_t>> moe_nvfp4_;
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
    bool step_graphs_;
    std::function<void(unsigned)> cold_load_;
    unsigned route_flag_rows_ = 1U;
    std::vector<unsigned> host_flags_;  // host copy of the route / attention status words of the last call
    unsigned chunk_rows_ = 0U;
#if defined(__HIPCC__)
    // Fused decode transitions (HIP), read once: the residual bank batch of each pass's controller messages
    // (STRIX_RESIDUAL_BANK_BATCH=0 keeps one readout per controller) and the MoE tail (STRIX_MOE_TAIL=0).
    bool bank_batch_ = mini_residual_bank_batch_switch();
    // The shared fused controller (STRIX_RESIDUAL_CONTROLLER_FUSED=0 keeps the launches).
    bool controller_fused_ = env_flag_default_on("STRIX_RESIDUAL_CONTROLLER_FUSED");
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
    MiniAppendKind chunk_kind_ = MiniAppendKind::prefill;
    bool route_prune_ = false;
    bool gate_order_null_{};
    bool prepared_round_fold_{};
    std::uint64_t null_applications_{};
    std::optional<unsigned> step_token_;
    strix::moe::RouteTap* gate_route_tap_{};
    bool lowbit_chunk_{};
    bool request_compact_weights_{true};
    weight::calib::MomentSet* calibration_{};
    std::optional<std::size_t> calibration_window_;
    std::vector<float> calibration_rows_;
    [[nodiscard]] bool host_taps_off() const noexcept { return !gate_route_tap_ && !gate_order_null_ && !calibration_; }
    unsigned tiles_;
    mini_gpu::Buffer<float> controller_, attention_;
#if defined(__HIPCC__)
    mini_gpu::Buffer<float> attention_partials_;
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
    mini_gpu::StepGraph graph_;
#if defined(__HIPCC__)
    std::optional<exec::HipRunAhead> run_ahead_;
    bool run_ahead_reported_ = false;
#endif
    bool step_replayed_{};
};

}  // namespace strix::inkling2
