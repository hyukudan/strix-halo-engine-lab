#pragma once

#include "core/resident_row_plan.hpp"
#include "core/resident_projection_workspace.hpp"
#include "core/row_weight_activations.hpp"
#include "core/row_transforms.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/q6p32_pack.hpp"
#include "strix/lowprec/row_weight.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/weight/source.hpp"
#include "strix/weight/w6_post_scale_profile.hpp"

#if defined(__HIPCC__)
#include "core/lowprec_hip/row_weight_a8.hpp"
#include "core/lowprec_hip/q6p32_register_b.hpp"
#else
#include "cuda/core/lowprec/row_weight.cuh"
#include "cuda/core/lowprec/row_weight_mma.cuh"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <memory>
#include <limits>
#include <optional>

namespace strix::lowprec::resident_projection {

namespace gpu = device::native;
#if defined(__HIPCC__)
namespace body = hip_backend::w6;
inline constexpr auto success = hipSuccess;
#else
namespace body = cuda::core::lowprec;
inline constexpr auto success = cudaSuccess;

[[nodiscard]] inline bool reuse_row_weights() {
    static const bool enabled = env_flag_default_on("STRIX_CUDA_ROW_WEIGHT_REUSE");
    return enabled;
}

// W6 (q6p32) scale-after-accumulate kernels for the resolved profile row cuda.w6-post-scale (weight::cuda_w6_post_scale,
// bound by profile::apply_tensor_w6; no environment read here). off is the EXACT bf16(scale * code) contract.
[[nodiscard]] inline body::W6ScalePolicy w6_scale_policy(::strix::weight::W6PostScale value) {
    using body::detail::W6Scale;
    using enum ::strix::weight::W6PostScale;
    return {.decode = value == decode || value == all ? W6Scale::post : W6Scale::pre,
            .wide = value == wide || value == all ? W6Scale::post : W6Scale::pre};
}
#endif

struct Device {
    DeviceCaps caps;
    unsigned units{};

    [[nodiscard]] static Device current() {
#if defined(__HIPCC__)
        hipDeviceProp_t prop{};
        gpu::check(hipGetDeviceProperties(&prop, gpu::current_device()), "read tensor projection device");
        return {capabilities(device_for_gfx(prop.gcnArchName)), static_cast<unsigned>(prop.multiProcessorCount)};
#else
        cudaDeviceProp prop{};
        gpu::check(cudaGetDeviceProperties(&prop, gpu::current_device()), "read tensor projection device");
        DeviceCaps caps{};
        gpu::check(body::gemm_q_device(caps), "read tensor projection capabilities");
        return {caps, static_cast<unsigned>(prop.multiProcessorCount)};
#endif
    }
};

#if !defined(__HIPCC__)
inline constexpr unsigned kWideProjectionInputs = 3U;  // Q, K, V may read distinct activation rows.

[[nodiscard]] inline bool wide_attention_batch_requested() {
    static const bool enabled = env_flag_default_off("STRIX_CUDA_GQA_WIDE_PROJECTION_BATCH");
    return enabled;
}

inline void trace_wide_projection(unsigned rows, const char* decision, unsigned projections = 0U,
                                  unsigned inputs = 0U, unsigned batches = 0U) {
    static const bool trace = env_flag_default_off("STRIX_CUDA_GQA_PROJECTION_TRACE");
    if (trace)
        std::fprintf(stderr, "strix-gqa-projection/v1 rows=%u decision=%s projections=%u inputs=%u batches=%u\n",
                     rows, decision, projections, inputs, batches);
}
#endif

struct Workspace {
    explicit Workspace(WorkspaceShape shape
#if !defined(__HIPCC__)
                       , bool wide_projection = false
#endif
                       )
        : activations(shape.activations), partials(shape.partials), a8_codes(shape.a8_codes), a8_scales(shape.a8_scales),
#if !defined(__HIPCC__)
          extra_codes(wide_projection ? (kWideProjectionInputs - 1U) * shape.a8_codes : 0U),
          extra_scales(wide_projection ? (kWideProjectionInputs - 1U) * shape.a8_scales : 0U),
#endif
          shape_(shape) {}

    [[nodiscard]] row_weight_activations::Rows narrow() noexcept { return {a8_codes.data(), a8_scales.data()}; }
    [[nodiscard]] const WorkspaceShape& shape() const noexcept { return shape_; }

    gpu::Buffer<std::uint16_t> activations;
    gpu::Buffer<float> partials;
    gpu::Buffer<std::uint8_t> a8_codes;
    gpu::Buffer<float> a8_scales;
#if !defined(__HIPCC__)
    gpu::Buffer<std::uint8_t> extra_codes;
    gpu::Buffer<float> extra_scales;
#endif

private:
    const WorkspaceShape shape_;
};

struct TargetWorkspaces {
#if defined(__HIPCC__)
    explicit TargetWorkspaces(const TargetWorkspaceShapes& shapes) : head(shapes.head), attention(shapes.attention) {}
#else
    explicit TargetWorkspaces(const TargetWorkspaceShapes& shapes, bool wide_projection = false)
        : head(shapes.head), attention(shapes.attention, wide_projection) {}
#endif

    Workspace head;
    Workspace attention;
};

// Scalar view for a one-time fold over the same resident row image.
struct RowWeightScalarMatrix {
    operand::Bound weights;

    __device__ float load(std::size_t row, unsigned column) const {
        return operand::value(weights, row, column);
    }
};

// The shared preparation contract can carry this storage through the same
// ResidentMatrixView used by other packed linears. Only this binder may
// dispatch these identities.
[[nodiscard]] inline weight::FormatId storage_id(TensorWeight format) {
    switch (format) {
        case TensorWeight::int8_row: return {"strix.int8_row", 1};
        case TensorWeight::e4m3_row: return {"strix.e4m3_row", 1};
        case TensorWeight::w6_group32: return weight::kQ6P32WeightStorage;
        case TensorWeight::w8_group32: return weight::kQ8WeightStorage;
        case TensorWeight::bf16: return weight::kBf16WeightStorage;
        default: break;
    }
    return {};
}

[[nodiscard]] inline gpu::Status prepare_activations(TensorActivation format, const float* input,
    unsigned rows, unsigned width, Workspace& work, gpu::Stream stream) {
    if (!input || rows == 0U || width == 0U) return core::row_transforms::invalid;
    if (format != TensorActivation::bf16) {
        if (rows > work.a8_codes.span().size() / width || rows > work.a8_scales.span().size())
            return core::row_transforms::invalid;
        return row_weight_activations::enqueue(format, input, rows, width, work.narrow(), stream);
    }
    if (rows > work.activations.span().size() / width) return core::row_transforms::invalid;
    return core::row_transforms::elements(std::size_t{rows} * width,
        core::row_transforms::StoreBf16Slice{input, work.activations.data(), width, width}, stream);
}

class Image {
public:
    [[nodiscard]] static std::unique_ptr<Image> load(TensorWeight format, Device device,
        const weight::Slice& source, unsigned outputs, unsigned inputs, gpu::Stream stream, bool activation8 = false,
        TensorSchedule schedule = TensorSchedule::incumbent, const std::optional<weight::Slice>& packed_w6 = std::nullopt,
        bool try_attention_candidate = false, TensorActivationPolicy policy = TensorActivationPolicy::by_rows,
        [[maybe_unused]] bool group_attention_rows = false, [[maybe_unused]] bool local_group = false,
        [[maybe_unused]] ::strix::weight::W6PostScale w6_post_scale = ::strix::weight::W6PostScale::off,
        [[maybe_unused]] bool w6_register_b = false, unsigned short_w8a8_rows = 0U) {
        const bool fixed_bf16 = policy == TensorActivationPolicy::fixed_bf16;
        const bool fixed_int8 = policy == TensorActivationPolicy::fixed_int8;
        const auto* cap = tensor_projection_capability(format, device.caps, inputs);
        const bool candidate = try_attention_candidate && tensor_attention_schedule(schedule) &&
            (format == TensorWeight::w6_group32 || format == TensorWeight::e4m3_row);
        const auto a8 = tensor_w8a8_activation(format, device.caps, inputs);
        const bool native_fp8_attention = !fixed_bf16 && candidate &&
            a8 == TensorActivation::e4m3_row && inputs % 32U == 0U;
        const bool cuda_fp8_attention = tensor_cuda_fp8_attention(format, schedule, device.caps, inputs);
        const auto wide = !fixed_bf16 && (fixed_int8 || activation8 || native_fp8_attention || cuda_fp8_attention)
            ? a8 : TensorActivation::bf16;
        if ((fixed_int8 || short_w8a8_rows != 0U) && (a8 != TensorActivation::int8_row ||
            device.caps.family != InstructionFamily::nv_blackwell || schedule != TensorSchedule::incumbent))
            throw std::invalid_argument("W8A8 head activation requires a CUDA INT8 projection");
        const auto source_row = std::uint64_t{inputs} * sizeof(std::uint16_t);
        if (!cap || !source.source || outputs == 0U || source.range.bytes / source_row != outputs ||
            source.range.bytes % source_row != 0U)
            throw std::invalid_argument("unsupported tensor projection source or device");
        if (activation8 && !fixed_bf16 && wide == TensorActivation::bf16)
            throw std::invalid_argument("unsupported W8A8 tensor projection shape or device");

        const bool group6 = format == TensorWeight::w6_group32;
        const bool tiled_candidate = tensor_hip_tiled_w6(schedule);
        if (tiled_candidate && device.caps.family != InstructionFamily::rdna_wmma)
            throw std::invalid_argument("tiled W6 schedule requires HIP WMMA");
        if (!group6 && (schedule == TensorSchedule::w6_decode || schedule == TensorSchedule::w6_attention_output ||
                        tiled_candidate || packed_w6))
            throw std::invalid_argument("Q6P32 schedule or pack requires W6 weights");
        const auto w6_bytes = group6 ? w6::storage_bytes(outputs, inputs) : 0U;
        if (group6 && w6_bytes == 0U)
            throw std::invalid_argument("invalid Q6P32 image geometry");
        const auto operand = format == TensorWeight::int8_row ? int8_row_weight : e4m3_row_weight;
        const auto layout = row_weight_image_layout(operand, outputs, inputs);
#if defined(__HIPCC__)
        if (!body::available(format)) throw std::invalid_argument("tensor projection requires the bound RDNA WMMA layout");
        const bool narrow = (group6 && schedule != TensorSchedule::incumbent) || candidate;
        const auto tile = narrow ? kTensorW6HipTile : core::f16_tile_gemm::kBN;
        static const bool hip_q6p32_tiled = envcfg::flag("STRIX_HIP_Q6P32_TILED", false, EnvFlagMatch::exact);
        const bool tiled = group6 && (tiled_candidate || (outputs >= w6::kTileOutputs && hip_q6p32_tiled));
        const auto tiled_bytes = tiled ? w6::storage_bytes(w6::tiled_outputs(outputs), inputs) : 0U;
        if (tiled && tiled_bytes == 0U) throw std::invalid_argument("invalid tiled Q6P32 image geometry");
        const auto sizes = group6 ? (tiled_bytes != 0U ? tiled_bytes : w6_bytes) :
            format == TensorWeight::w8_group32 ? std::size_t{outputs} * core::onfly::q8_row_bytes(inputs) : layout.bytes;
        auto image = std::unique_ptr<Image>(new Image(format, outputs, inputs,
            tensor_projection_splits(outputs, inputs, device.units, tile), sizes, schedule, candidate, false));
        if (group6) {
            image->tiled_w6_ = tiled_bytes != 0U;
            image->stage_group6(source, packed_w6, stream);
            // TURBO register-B W6 decode kernel reading the tiled image in place (q6p32_register_b.hpp).
            if (w6_register_b) {
                if (!image->tiled_w6_) throw std::invalid_argument("W6 register-B requires the tiled W6 image");
                image->register_b_ = hip_backend::w6_register_b::Binding::bind(image->bytes_.data(), outputs, inputs,
                                                                               stream);
                if (!image->register_b_) throw std::invalid_argument("W6 register-B requires inputs % 64 == 0");
            }
        } else if (format == TensorWeight::w8_group32) {
            image->stage_group8(source, stream);
        } else {
            image->stage_row_weight(operand, layout, source, stream);
        }
#else
        constexpr auto tile = body::detail::kTileN * body::detail::kWarpsPerBlock;
        auto image = std::unique_ptr<Image>(new Image(format, outputs, inputs,
            tensor_projection_splits(outputs, inputs, device.units, tile), group6 ? w6_bytes : layout.bytes,
            schedule, candidate, native_fp8_attention));
        const auto plan = row_weight_plan(1, outputs, inputs, image->splits(1U));
        const auto reuse = reuse_row_weights() ? (candidate ? 1U : 2U) * device.units : 0U;
        static const bool wide_fp8_group = envcfg::flag("STRIX_CUDA_GQA_WIDE_PROJECTION_BATCH", false);
        image->group_attention_rows_ = cuda_fp8_attention && (group_attention_rows ||
                                                            (native_fp8_attention && wide_fp8_group));
        const auto local_min_blocks = candidate || image->group_attention_rows_ ? device.units : 0U;
        if (short_w8a8_rows != 0U)
            gpu::check(body::prepare_row_weight_a8(operand, inputs, cap->pdl, image->short_launch_),
                       "bind short W8A8 tensor projection body");
        if (fixed_int8) {
            gpu::check(body::prepare_row_weight_a8(operand, inputs, cap->pdl, image->wide_launch_),
                       "bind fixed W8A8 tensor projection body");
            image->stage_row_weight(operand, layout, source, stream);
        } else if (group6) {
            gpu::check(body::prepare_q6p_row_weight(plan, device.caps, cap->pdl, image->launch_, reuse,
                           false, local_min_blocks, w6_scale_policy(w6_post_scale)),
                       "bind W6 tensor projection body");
            if (candidate)
                gpu::check(body::prepare_q6p_row_weight(plan, device.caps, cap->pdl, image->fused_launch_, 0U,
                               true, local_min_blocks, w6_scale_policy(w6_post_scale)),
                           "bind fused W6 tensor projection body");
            image->stage_group6(source, packed_w6, stream);
        } else if (native_fp8_attention) {
            gpu::check(body::prepare_fp8_attention(plan, device.caps, cap->pdl, image->launch_, reuse, local_min_blocks),
                       "bind native FP8 attention projection");
            image->stage_row_weight(operand, layout, source, stream);
        } else {
            const auto contract = GemmQContract{.a = {Format::bf16}, .b = operand, .output = Format::fp32};
            const bool tight = (cuda_fp8_attention || (format == TensorWeight::int8_row && (activation8 || fixed_bf16) &&
                device.caps.family == InstructionFamily::nv_blackwell)) && inputs % (plan.splits * 16U) == 0U;
            const auto status = tight
                ? body::prepare_tight_row_weight(contract, plan, device.caps, cap->pdl, image->launch_,
                                                 cuda_fp8_attention ? device.units : 0U, reuse)
                : body::prepare_row_weight(contract, plan, cap->pdl, image->launch_, reuse);
            gpu::check(status, "bind tensor projection body");
            // Same-input INT8 rows (q/k/v, gate/up) may share one CTA-local launch. The tight body keeps the K
            // partitions, MMA sequence, ascending split sum and scale epilogue of the staged body above.
            if (local_group && !tight && format == TensorWeight::int8_row && !activation8 &&
                inputs % (plan.splits * 16U) == 0U &&
                body::prepare_tight_row_weight(contract, plan, device.caps, cap->pdl, image->local_group_launch_,
                                               device.units) != success)
                image->local_group_launch_ = {};
            static const bool fuse_a16 = envcfg::flag("STRIX_CUDA_ROW_WEIGHT_FUSE_A16", true, EnvFlagMatch::exact);
            if (tight && fuse_a16) {
                auto fused = contract;
                fused.a = {Format::fp32};
                gpu::check(body::prepare_tight_row_weight(fused, plan, device.caps, cap->pdl, image->fused_launch_,
                    cuda_fp8_attention ? device.units : 0U), "bind fused W8A16 tensor projection body");
            }
            if (wide != TensorActivation::bf16)
                gpu::check(body::prepare_row_weight_a8(operand, inputs, image->launch_.pdl, image->wide_launch_,
                                                       image->group_attention_rows_),
                           "bind W8A8 tensor projection body");
            image->stage_row_weight(operand, layout, source, stream);
            image->resolution_ = {{contract, cap->identity, MatrixClass::bf16, Tier::fast, true}, Body::native};
        }
#endif
        image->wide_activation_ = wide;
        image->activation_policy_ = policy;
        image->short_w8a8_rows_ = short_w8a8_rows;
        // A fixed INT8 image runs its wide rows on the shared row band in every tier: same bits as its staged tile
        // (tensor_w8a8_band_bind); an unbound band keeps the tile.
        if (tensor_w8a8_band_bind(policy, wide) == TensorW8A8BandBind::always) image->bind_w8a8_band(device);
        return image;
    }

    [[nodiscard]] TensorActivation activation(unsigned rows) const noexcept {
        return tensor_projection_activation(wide_activation_, rows, native_fp8_attention_, activation_policy_);
    }

    // Row band: rows above kTensorW8A16MaxRows of a by-rows image whose wide activation is 8-bit (TURBO W8A8 lever value
    // kTensorW8A8BandValue) or of a fixed INT8 image (bound at load) run the shared row-band body; narrower rows keep
    // their bound bodies.
    bool bind_w8a8_band([[maybe_unused]] const Device& device) {
#if defined(__HIPCC__)
        return false;
#else
        if (tensor_w8a8_band_bind(activation_policy_, wide_activation_) == TensorW8A8BandBind::none) return false;
        if (band_launch_) return true;
        const auto operand = format_ == TensorWeight::int8_row ? int8_row_weight : e4m3_row_weight;
        if (body::prepare_row_weight_band(operand, inputs_, device.units, launch_.pdl || wide_launch_.pdl,
                                          band_launch_) != success)
            band_launch_ = {};
        return static_cast<bool>(band_launch_);
#endif
    }

    [[nodiscard]] bool band_bound() const noexcept {
#if defined(__HIPCC__)
        return false;
#else
        return static_cast<bool>(band_launch_);
#endif
    }

    // A workspace whose images all bind the row band plans its 8-bit codes for the full shared chunk
    // (tensor_w8a8_workspace_rows), so a wide call is one chunk. The BF16 image and the split partials keep the rows
    // include_workspace planned: the band reads neither, and the narrow bodies of a band image run at most
    // kTensorW8A16MaxRows rows of a chunk (chunk_rows).
    void include_band_workspace(WorkspaceShape& shape) const {
        if (!band_bound()) return;
        const auto rows = tensor_w8a8_workspace_rows(true, 0U);
        shape.a8_codes = std::max(shape.a8_codes, std::size_t{rows} * inputs_);
        shape.a8_scales = std::max<std::size_t>(shape.a8_scales, rows);
    }

    [[nodiscard]] bool fused_w8a16() const noexcept {
#if defined(__HIPCC__)
        return false;
#else
        return fused_launch_.tight_mixed && fused_launch_.producer;
#endif
    }

    [[nodiscard]] unsigned inputs() const noexcept { return inputs_; }
    [[nodiscard]] unsigned outputs() const noexcept { return outputs_; }
    [[nodiscard]] TensorWeight format() const noexcept { return format_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return storage_bytes_; }
    [[nodiscard]] unsigned splits(unsigned rows = 1U) const noexcept {
        return tensor_projection_live_splits(schedule_, rows, inputs_, splits_, attention_candidate_);
    }

    [[nodiscard]] bool fuse_activation(const float* input, const float* output, unsigned output_pitch,
                                       unsigned rows) const noexcept {
#if defined(__HIPCC__)
        const bool fused = (attention_candidate_ || tiled_w6_) &&
            (format_ == TensorWeight::w6_group32 || format_ == TensorWeight::e4m3_row);
        constexpr unsigned max_rows = kTensorW6SmallRows;
#else
        const bool fused = fused_launch_.producer != nullptr;
        const unsigned max_rows = fused_launch_.tight_mixed ? kTensorW8A16MaxRows : kTensorW6SmallRows;
#endif
        return fused && rows != 0U && rows <= max_rows && activation(rows) == TensorActivation::bf16 &&
            reinterpret_cast<std::uintptr_t>(input) % 16U == 0U &&
            core::disjoint_float_ranges(input, std::size_t{rows} * inputs_, output,
                                       std::size_t{rows - 1U} * output_pitch + outputs_);
    }

    [[nodiscard]] weight::ResidentMatrixView matrix() const noexcept {
#if defined(__HIPCC__)
        if (tiled_w6_)
            return {{bytes_.data(), storage_bytes_}, w6::kTiledStorage, outputs_, inputs_, 0U};
        const auto row_bytes = packed_.row_stride_bytes != 0U ? packed_.row_stride_bytes : storage_bytes_ / outputs_;
#else
        const auto row_bytes = format_ == TensorWeight::w6_group32 ? storage_bytes_ / outputs_ : inputs_;
#endif
        return {{bytes_.data(), storage_bytes_}, storage_id(format_), outputs_, inputs_, row_bytes};
    }

    [[nodiscard]] q6p::Tensor w6_weights() const noexcept {
        if (format_ != TensorWeight::w6_group32) return {};
#if defined(__HIPCC__)
        if (tiled_w6_) return {bytes_.data(), outputs_, inputs_, q6p::Kind::q6p32_tiled};
#endif
        return {bytes_.data(), outputs_, inputs_, q6p::Kind::q6p32};
    }

    [[nodiscard]] RowWeightScalarMatrix scalar_weights() const noexcept {
        return {{format_ == TensorWeight::int8_row ? int8_row_weight : e4m3_row_weight, packed_}};
    }

    void include_workspace(WorkspaceShape& shape, unsigned max_rows) const {
        const auto format = activation(max_rows);
        // A binder that plans the full shared chunk plans the full chunk of a split-free tiled W6 image
        // (single_chunk_limit: one launch per served round); every other image keeps min(max_rows, shared chunk).
        const auto shared = tensor_projection_chunk_rows(format), chunk = single_chunk_limit(format);
        const auto rows = chunk > shared && max_rows >= shared ? chunk : std::min(max_rows, shared);
        const bool wide = format != TensorActivation::bf16;
        const auto a8_rows = wide ? rows : std::min(max_rows, short_w8a8_rows_);
        shape.a8_codes = std::max(shape.a8_codes, std::size_t{a8_rows} * inputs_);
        shape.a8_scales = std::max<std::size_t>(shape.a8_scales, a8_rows);
        // The fixed INT8 path uses only row codes and scales. Both tile shapes
        // accumulate full K in INT32, so no BF16 image or split scratch is needed.
        if (activation_policy_ == TensorActivationPolicy::fixed_int8) return;
        const auto a16_rows = native_fp8_attention_ ? 0U : wide ? kTensorW8A16MaxRows : rows;
        const auto split_rows = schedule_ == TensorSchedule::w6_attention_output && !attention_candidate_
            ? std::min(a16_rows, kTensorW6SmallRows) : a16_rows;
        const auto planned_rows = native_fp8_attention_ ? rows : split_rows;
        const auto plan = row_weight_plan(planned_rows, outputs_, inputs_, splits(planned_rows));
        if (!plan) throw std::invalid_argument("invalid tensor projection workspace");
        shape.activations = std::max(shape.activations, std::size_t{a16_rows} * inputs_);
        shape.partials = std::max(shape.partials, plan.scratch_bytes / sizeof(float));
#if defined(__HIPCC__)
        if (register_b_) {
            const hip_backend::w6_register_b::Binding* const one[] = {register_b_.get()};
            shape.partials = std::max(shape.partials, hip_backend::w6_register_b::Binding::partial_floats(
                one, std::min(max_rows, hip_backend::w6_register_b::kSplitRows)));
        }
#endif
    }

#if defined(__HIPCC__)
    // Reserve the simultaneous partials of one same-input W6 group. Each
    // member's individual workspace still covers the fallback projections.
    static void include_group_workspace(WorkspaceShape& shape, unsigned max_rows,
                                        std::span<const Image* const> images) {
        if (images.size() < 2U || images.size() > kTensorAttentionGroupMax || !images.front() || max_rows == 0U)
            return;
        const unsigned rows = std::min(max_rows, w6::kMaxRows);
        std::size_t partials = 0U;
        for (const auto* image : images) {
            if (!image || !image->grouped_tiled_w6() || image->inputs_ != images.front()->inputs_)
                return;
            const auto plan = row_weight_plan(rows, image->outputs_, image->inputs_, image->splits(rows));
            const auto count = plan.scratch_bytes / sizeof(float);
            if (!plan || count > std::numeric_limits<std::size_t>::max() / sizeof(float) - partials)
                throw std::invalid_argument("invalid grouped W6 projection workspace");
            partials += count;
        }
        shape.partials = std::max(shape.partials, partials);
        // Register-B group launch: one split scratch for all members at the split height.
        std::array<const hip_backend::w6_register_b::Binding*, hip_backend::w6_register_b::kernel::kMaxJobs> bound{};
        if (images.size() > bound.size()) return;
        for (std::size_t i = 0U; i < images.size(); ++i) {
            if (!images[i]->register_b_) return;
            bound[i] = images[i]->register_b_.get();
        }
        shape.partials = std::max(shape.partials, hip_backend::w6_register_b::Binding::partial_floats(
            std::span<const hip_backend::w6_register_b::Binding* const>(bound.data(), images.size()),
            std::min(rows, hip_backend::w6_register_b::kSplitRows)));
    }
#endif

    // The logical forward may be wider than the resident workspace. In
    // particular, attention can bind a 64-row workspace and run long prompts.
    [[nodiscard]] unsigned chunk_rows(TensorActivation format, const Workspace& work, unsigned limit = 0U) const noexcept {
        auto rows = work.shape().chunk_rows(format, inputs_, limit);
        if (format != TensorActivation::bf16 && native_fp8_attention_ && splits_ > 1U) {
            // The split partials bound the native body's rows. A bound band runs every chunk above
            // kTensorW8A16MaxRows rows (project_prepared) without partials, so they bound only the narrow chunks.
            const auto native = static_cast<unsigned>(std::min<std::size_t>(
                kTensorW8A8MaxRows, work.partials.span().size() / outputs_ / splits_));
            if (!band_bound() || native < kTensorW8A16MaxRows) rows = std::min(rows, native);
        }
        return rows;
    }

    // Rows of one launch of this image alone (project): the shared chunk, or kTensorW6TiledMaxRows for a split-free
    // tiled W6 image (tensor_projection_image_chunk_rows). Grouped calls keep chunk_rows: the batched launch admits
    // w6::kMaxRows only.
    [[nodiscard]] unsigned single_chunk_limit(TensorActivation format) const noexcept {
#if defined(__HIPCC__)
        return tensor_projection_image_chunk_rows(format, tiled_w6_, schedule_, inputs_, splits_, attention_candidate_);
#else
        return tensor_projection_chunk_rows(format);
#endif
    }

    struct Dispatch {
        unsigned batches{};
        unsigned row_weight_band_batches{};
    };

#if !defined(__HIPCC__)
    [[nodiscard]] bool admit_band_pick(unsigned rows, std::size_t scratch_bytes, const Workspace& work) const {
        const auto band = activation(rows);
        const auto chunks = tensor_w8a8_band_pick_chunks(outputs_);
        return activation_policy_ == TensorActivationPolicy::fixed_int8 && band == TensorActivation::int8_row &&
            band_launch_.pick_kernels[0] && rows > kTensorW8A16MaxRows &&
            rows <= chunk_rows(band, work, single_chunk_limit(band)) &&
            chunks != 0U && rows <= scratch_bytes / sizeof(::strix::head_argmax::Pick) / chunks;
    }

    [[nodiscard]] gpu::Status project_band_pick(const float* input, unsigned rows, std::span<float> scratch,
        Workspace& work, gpu::Stream stream, float softcap) const {
        if (!input || !admit_band_pick(rows, scratch.size_bytes(), work)) return core::row_transforms::invalid;
        const auto narrowed = work.narrow();
        GemmQArgs args{{.data = narrowed.codes, .scales = narrowed.scales}, packed_,
            {.data = scratch.data(), .row_stride_bytes = std::size_t{outputs_} * sizeof(float)}, rows, outputs_, inputs_};
        if (!body::bind_row_weight_band_args(band_launch_, args)) return core::row_transforms::invalid;
        if (const auto status = prepare_activations(TensorActivation::int8_row, input, rows, inputs_, work, stream);
            status != success) return status;
        return body::enqueue_row_weight_band(band_launch_, args, stream, RowWeightEpilogue::pick, softcap);
    }
#endif

    [[nodiscard]] gpu::Status project_prepared(TensorActivation activation_format, unsigned rows, float* output,
        unsigned output_pitch, TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, float softcap = 0.0F,
        bool short_w8a8 = false, Dispatch* dispatch = nullptr) const {
#if defined(__HIPCC__)
        (void)dispatch;
#endif
        if (!output || rows == 0U || rows > single_chunk_limit(activation_format) || output_pitch < outputs_ ||
            (epilogue == TensorEpilogue::bf16_softcap && (!(softcap > 0.0F) || !std::isfinite(softcap))))
            return core::row_transforms::invalid;
        const bool wide = activation_format != TensorActivation::bf16;
        const auto bound_activation = short_w8a8 ? TensorActivation::int8_row : wide_activation_;
        if (wide ? activation_format != bound_activation || rows > work.a8_codes.span().size() / inputs_ ||
                       rows > work.a8_scales.span().size()
                 : native_fp8_attention_ || activation_policy_ == TensorActivationPolicy::fixed_int8 ||
                       rows > work.activations.span().size() / inputs_)
            return core::row_transforms::invalid;
#if defined(__HIPCC__)
        const body::detail::PackedProjection projection{
            bytes_.data(), outputs_, inputs_, output, output_pitch, epilogue, softcap,
            static_cast<const float*>(packed_.scales)};
        if (wide) return hip_backend::row_weight_a8::enqueue(projection, work.narrow(), rows, stream);
        return body::project_packed(projection, work.activations.data(), rows, splits(rows), format_,
                                    work.partials.span(), stream, attention_candidate_ ||
                                        (format_ == TensorWeight::w6_group32 && schedule_ != TensorSchedule::incumbent),
                                    tiled_w6_);
#else
        const auto tail = epilogue == TensorEpilogue::bf16_softcap ? RowWeightEpilogue::bf16_softcap :
            epilogue == TensorEpilogue::bf16 ? RowWeightEpilogue::bf16 : RowWeightEpilogue::raw;
        GemmQArgs args{{.data = work.activations.data()}, packed_,
            {.data = output, .row_stride_bytes = std::size_t{output_pitch} * sizeof(float)}, rows, outputs_, inputs_};
        if (wide) {
            const auto narrowed = work.narrow();
            args.a = {.data = narrowed.codes, .scales = narrowed.scales};
            if (auto band = args; band_launch_ && rows > kTensorW8A16MaxRows &&
                body::bind_row_weight_band_args(band_launch_, band)) {
                if (dispatch) ++dispatch->row_weight_band_batches;
                return body::enqueue_row_weight_band(band_launch_, band, stream, tail, softcap);
            }
            if (native_fp8_attention_) {
                auto launch = launch_;
                launch.plan = row_weight_plan(rows, outputs_, inputs_, splits(rows));
                return body::enqueue_fp8_attention(launch, args, work.partials.span(), stream, tail, softcap);
            }
            return body::enqueue_row_weight_a8(short_w8a8 ? short_launch_ : wide_launch_, args, stream, tail, softcap);
        }
        auto launch = launch_;
        launch.plan = row_weight_plan(rows, outputs_, inputs_, splits(rows));
        if (format_ == TensorWeight::w6_group32)
            return body::enqueue_q6p_row_weight(launch, w6_weights(), args, work.partials.span(), stream, tail, softcap);
        return body::enqueue_row_weight(launch, resolution_, args, work.partials.span(), stream, tail, softcap);
#endif
    }

    [[nodiscard]] gpu::Status project_fused(const float* input, unsigned rows, float* output,
        unsigned output_pitch, TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, float softcap) const {
        if (!input || !output || output_pitch < outputs_ || !fuse_activation(input, output, output_pitch, rows) ||
            (epilogue == TensorEpilogue::bf16_softcap && (!(softcap > 0.0F) || !std::isfinite(softcap))))
            return core::row_transforms::invalid;
#if defined(__HIPCC__)
        const body::detail::PackedProjection projection{
            bytes_.data(), outputs_, inputs_, output, output_pitch, epilogue, softcap,
            static_cast<const float*>(packed_.scales)};
        return body::project_packed(projection, input, rows, splits(rows), format_, work.partials.span(), stream,
                                    true, tiled_w6_);
#else
        const auto tail = epilogue == TensorEpilogue::bf16_softcap ? RowWeightEpilogue::bf16_softcap :
            epilogue == TensorEpilogue::bf16 ? RowWeightEpilogue::bf16 : RowWeightEpilogue::raw;
        auto launch = fused_launch_;
        launch.plan = row_weight_plan(rows, outputs_, inputs_, splits(rows));
        const GemmQArgs args{{.data = input}, packed_,
            {.data = output, .row_stride_bytes = std::size_t{output_pitch} * sizeof(float)}, rows, outputs_, inputs_};
        if (launch.tight_mixed)
            return body::enqueue_fused_a16_row_weight(launch, args, work.partials.span(), stream, tail, softcap);
        return body::enqueue_q6p_row_weight(launch, w6_weights(), args, work.partials.span(), stream, tail, softcap);
#endif
    }

    // Linears consuming the same input can launch together. Every
    // projection keeps its K plan, storage and destination. Fall back to the
    // individual bodies if the batch does not fit the active geometry.
    [[nodiscard]] static std::optional<gpu::Status> project_group(const float* input, unsigned first,
        unsigned rows, std::span<const Image* const> images, std::span<const core::ResidentRowProjection> projections,
        TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, unsigned logical_rows) {
        if (!input || images.size() < 2U || images.size() > kTensorAttentionGroupMax ||
            images.size() != projections.size() || !images.front() || rows == 0U ||
            epilogue == TensorEpilogue::bf16_softcap) return std::nullopt;
        const auto& first_image = *images.front();
        const auto format = first_image.format_;
        const bool fp8 = first_image.native_fp8_attention_;
        const bool wide = rows > kTensorW6SmallRows;
#if defined(__HIPCC__)
        (void)logical_rows;
        // TURBO register-B W6: one launch for every projection of the group per chunk of at most kMaxRows rows, at
        // every height. A taller call must not fall back to the incumbent operand: a row's bits would then depend on
        // how many rows share its call (a served round's height varies with request timing). The group has no
        // softcap argument, so a bf16_softcap request is refused here (and at the top of project_group).
        if (epilogue != TensorEpilogue::bf16_softcap && images.size() <= hip_backend::w6_register_b::kernel::kMaxJobs &&
            std::all_of(images.begin(), images.end(), [&](const Image* image) {
                return image && image->register_b_ && image->inputs_ == first_image.inputs_;
            })) {
            using hip_backend::w6_register_b::Binding;
            std::array<const Binding*, hip_backend::w6_register_b::kernel::kMaxJobs> bindings{};
            std::array<float*, hip_backend::w6_register_b::kernel::kMaxJobs> outputs{};
            std::array<unsigned, hip_backend::w6_register_b::kernel::kMaxJobs> pitches{};
            const auto count = images.size();
            for (std::size_t i = 0U; i < count; ++i) {
                bindings[i] = images[i]->register_b_.get();
                pitches[i] = projections[i].outputs;
            }
            const auto bound = std::span<const Binding* const>(bindings.data(), count);
            for (unsigned base = 0U; base < rows;) {
                const unsigned live = Binding::launch_rows(bound, rows - base, work.partials.span().size());
                if (live == 0U) return core::row_transforms::invalid;
                for (std::size_t i = 0U; i < count; ++i)
                    outputs[i] = projections[i].output + std::size_t{first + base} * projections[i].outputs;
                if (const auto status = register_b_launch(bound, input + std::size_t{base} * first_image.inputs_, live,
                        std::span<float* const>(outputs.data(), count), std::span<const unsigned>(pitches.data(), count),
                        epilogue, 0.0F /* never bf16_softcap here */, work, stream); status != success)
                    return status;
                base += live;
            }
            return success;
        }
        constexpr bool mixed = false;
        constexpr bool grouped_fp8 = false;
        if (wide && (!first_image.tiled_w6_ || rows > w6::kMaxRows)) return std::nullopt;
#else
        const auto activation = first_image.activation(logical_rows);
        const bool grouped_fp8 = wide && fp8 && first_image.group_attention_rows_ &&
                                 activation == TensorActivation::e4m3_row;
        if (first_image.local_group_launch_.local_producer && activation == TensorActivation::bf16)
            if (auto status = project_local_group(input, first, rows, images, projections, epilogue, work, stream,
                                                  logical_rows)) return status;
        if (wide && !fp8 && first_image.group_attention_rows_ && activation == TensorActivation::e4m3_row &&
            first_image.wide_launch_.tiled_batch) {
            return project_a8_group(input, first, rows, images, projections, epilogue, work, stream, logical_rows);
        }
        const bool grouped_mixed = first_image.group_attention_rows_ && activation == TensorActivation::bf16;
        if (wide && !grouped_mixed && !grouped_fp8) return std::nullopt;
        const bool mixed = (tensor_cuda_row_weight_route(CudaRowWeightRole::dense, logical_rows) ==
                                CudaRowWeightRoute::w8a16 || grouped_mixed) &&
            first_image.launch_.tight_mixed && first_image.launch_.local_producer;
        const bool fused_mixed = mixed && !wide && first_image.fused_launch_.local_producer &&
            reinterpret_cast<std::uintptr_t>(input) % 16U == 0U;
        const bool staged_mixed = mixed && !fused_mixed;
#endif
        const auto destination = [&](std::size_t i) {
            return projections[i].output + std::size_t{first} * projections[i].outputs;
        };
        for (std::size_t i = 0U; i < images.size(); ++i) {
            if (!images[i] || !projections[i].output || images[i]->inputs_ != first_image.inputs_ ||
                images[i]->outputs_ != projections[i].outputs) return std::nullopt;
            const auto& image = *images[i];
            const bool grouped = image.attention_candidate_
#if defined(__HIPCC__)
                || image.grouped_tiled_w6()
#endif
                ;
            if ((!mixed && !grouped && !grouped_fp8) || image.format_ != format || image.native_fp8_attention_ != fp8 ||
                (!wide && !mixed && !fp8 && !image.fuse_activation(input, destination(i), image.outputs_, rows)))
                return std::nullopt;
        }
#if defined(__HIPCC__)
        body::detail::AttentionBatch batch{};
        batch.count = static_cast<unsigned>(images.size());
        for (std::size_t i = 0U; i < images.size(); ++i) {
            const auto& image = *images[i];
            if (image.tiled_w6_ != first_image.tiled_w6_) return std::nullopt;
            batch.jobs[i] = {{image.bytes_.data(), image.outputs_, image.inputs_, destination(i), image.outputs_,
                epilogue, 0.0F, static_cast<const float*>(image.packed_.scales)}, image.splits(rows), 0U};
        }
        return body::project_attention_batch(batch, input, rows, format, work.partials.span(), stream,
                                             first_image.tiled_w6_, work.activations.span());
#else
        const auto& first_launch = fp8 || staged_mixed ? first_image.launch_ : first_image.fused_launch_;
        if (!first_launch.local_producer) return std::nullopt;
        constexpr unsigned max_grid = 0x7fffffffU;
        body::LocalRowWeightBatch batch{};
        batch.count = static_cast<unsigned>(images.size());
        unsigned tiles = 0U, max_splits = 0U;
        for (std::size_t i = 0U; i < images.size(); ++i) {
            const auto& image = *images[i];
            const auto& launch = fp8 || staged_mixed ? image.launch_ : image.fused_launch_;
            const auto splits = image.splits(rows);
            if (grouped_fp8 && (!image.group_attention_rows_ || image.activation(logical_rows) != activation ||
                launch.contract != first_launch.contract ||
                !tensor_fp8_split_group_admits(rows, image.band_bound(), splits))) return std::nullopt;
            if (launch.local_producer != first_launch.local_producer || launch.pdl != first_launch.pdl ||
                splits > kTensorAttentionMaxSplits) return std::nullopt;
            const auto columns = body::detail::ceil_div(image.outputs_, body::detail::kTileN);
            if (columns > max_grid - tiles) return std::nullopt;
            GemmQArgs args{{.data = input}, image.packed_, {.data = destination(i)}, rows, image.outputs_, image.inputs_};
            if (fp8) {
                const auto narrow = work.narrow();
                args.a = {.data = narrow.codes, .scales = narrow.scales};
            }
            if (staged_mixed) args.a = {.data = work.activations.data()};
            const auto plan = row_weight_plan(rows, image.outputs_, image.inputs_, splits);
            const bool valid = mixed ? body::bind_tight_row_weight_args(launch, plan, args)
                : fp8 ? body::bind_fp8_attention_args(launch, plan, args)
                      : body::bind_q6p_row_weight_args(launch, plan, image.w6_weights(), args);
            if (!valid) return core::row_transforms::invalid;
            batch.members[i] = {args, tiles, splits};
            tiles += static_cast<unsigned>(columns);
            max_splits = std::max(max_splits, splits);
        }
        const auto m_tiles = static_cast<unsigned>(body::detail::ceil_div(rows, body::detail::kTileM));
        if (std::size_t{tiles} * m_tiles < first_launch.local_min_blocks) return std::nullopt;
        if (fp8 || staged_mixed) {
            const auto activation_format = fp8 ? TensorActivation::e4m3_row : TensorActivation::bf16;
            const auto status = prepare_activations(activation_format, input, rows, first_image.inputs_, work, stream);
            if (status != success) return status;
        }
        const auto tail = epilogue == TensorEpilogue::bf16 ? RowWeightEpilogue::bf16 : RowWeightEpilogue::raw;
        const auto status = body::enqueue_local_row_weight_batch(first_launch, batch, tiles, max_splits, stream, tail, m_tiles);
        if (grouped_fp8 && status == success) {
            static const bool trace = envcfg::flag("STRIX_CUDA_GQA_PROJECTION_TRACE", false);
            if (trace) std::fprintf(stderr,
                "strix-gqa-projection/v1 rows=%u chunk=%u decision=fp8-split-batch projections=%zu max_splits=%u\n",
                logical_rows, rows, images.size(), max_splits);
        }
        return status;
#endif
    }

#if !defined(__HIPCC__)
    using InputProjection = core::InputRowProjection<core::ResidentRowProjection>;

    // The CUDA row-band route uses a full K chain and a raw FP32 destination for each member. Combine
    // those independent blocks without changing any member's tile geometry or activation quantizer.
    [[nodiscard]] static std::optional<gpu::Status> project_attention_bands(unsigned width, unsigned rows,
        std::span<const Image* const> images, std::span<const InputProjection> members, Workspace& work,
        gpu::Stream stream) {
        if (!wide_attention_batch_requested()) {
            trace_wide_projection(rows, "disabled");
            return std::nullopt;
        }
        if (images.size() < 2U || images.size() > members.size() || members.size() > kTensorAttentionGroupMax ||
            width == 0U || rows <= kTensorW6SmallRows || rows > kTensorW8A8MaxRows)
            return std::nullopt;
        const auto cells = std::size_t{rows} * width;
        if (cells > work.a8_codes.span().size() || rows > work.a8_scales.span().size()) {
            trace_wide_projection(rows, "chunk-capacity");
            return std::nullopt;
        }
        for (std::size_t i = 0U; i < members.size(); ++i) {
            const auto& to = members[i].projection;
            if (!to.output || to.outputs == 0U) return std::nullopt;
            const auto size = std::size_t{rows} * to.outputs;
            for (const auto& member : members) {
                if (!member.input || !core::disjoint_float_ranges(member.input, cells, to.output, size))
                    return std::nullopt;
            }
            for (const auto& earlier : members.first(i))
                if (!core::disjoint_float_ranges(earlier.projection.output,
                        std::size_t{rows} * earlier.projection.outputs, to.output, size)) return std::nullopt;
        }
        std::array<const float*, kWideProjectionInputs> inputs{};
        std::array<row_weight_activations::Rows, kWideProjectionInputs> operands{work.narrow()};
        unsigned inputs_used = 0U;
        std::array<body::detail::RowBandBatch, 3> batches{};
        std::array<unsigned, 3> blocks{}, counts{};
        bool pdl = true;
        constexpr std::array band_rows{32U, 64U, 128U};
        for (std::size_t i = 0U; i < images.size(); ++i) {
            const auto* image = images[i];
            const auto& [from, to] = members[i];
            if (!image || !from || !to.output || image->inputs_ != width || image->outputs_ != to.outputs ||
                image->group_attention_rows_ || image->activation(rows) != TensorActivation::e4m3_row ||
                !image->band_launch_ || image->chunk_rows(TensorActivation::e4m3_row, work) < rows) {
                trace_wide_projection(rows, "projection-route");
                return std::nullopt;
            }
            unsigned source = 0U;
            while (source < inputs_used && inputs[source] != from) ++source;
            if (source == inputs_used) {
                if (inputs_used == inputs.size() || cells * source > work.extra_codes.span().size() ||
                    std::size_t{rows} * source > work.extra_scales.span().size()) {
                    trace_wide_projection(rows, "input-capacity");
                    return std::nullopt;
                }
                inputs[inputs_used++] = from;
                if (source != 0U)
                    operands[source] = {work.extra_codes.data() + cells * (source - 1U),
                                        work.extra_scales.data() + std::size_t{rows} * (source - 1U)};
            }
            const auto& launch = image->band_launch_;
            GemmQArgs args{{.data = operands[source].codes, .scales = operands[source].scales}, image->packed_,
                {.data = to.output}, rows, to.outputs, width};
            if (!body::bind_row_weight_band_args(launch, args)) {
                trace_wide_projection(rows, "band-geometry");
                return std::nullopt;
            }
            const unsigned band = tensor_w8a8_band_rows(rows, to.outputs, launch.units);
            const std::size_t bucket = band == 32U ? 0U : band == 64U ? 1U : 2U;
            const auto m_tiles = (rows + band - 1U) / band;
            const auto n_tiles = (std::size_t{to.outputs} + kTensorW8A8BandCols - 1U) / kTensorW8A8BandCols;
            constexpr unsigned max_grid = 0x7fffffffU;
            if (n_tiles > (max_grid - blocks[bucket]) / m_tiles) return std::nullopt;
            blocks[bucket] += static_cast<unsigned>(n_tiles) * m_tiles;
            batches[bucket].members[counts[bucket]++] = {args, blocks[bucket], m_tiles};
            pdl = pdl && launch.pdl;
        }
        for (unsigned i = 0U; i < inputs_used; ++i)
            if (const auto status = row_weight_activations::enqueue(TensorActivation::e4m3_row, inputs[i], rows,
                    width, operands[i], stream); status != success) return status;
        unsigned launched = 0U;
        for (std::size_t i = 0U; i < batches.size(); ++i) {
            if (blocks[i] == 0U) continue;
            if (const auto status = body::enqueue_fp8_row_band_batch(batches[i], blocks[i], band_rows[i], pdl, stream);
                status != success) return status;
            ++launched;
        }
        trace_wide_projection(rows, "band-batch", static_cast<unsigned>(images.size()), inputs_used, launched);
        return success;
    }
#endif

    [[nodiscard]] gpu::Status project(const float* input, unsigned rows, float* output, unsigned output_pitch,
        TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, float softcap = 0.0F,
        bool short_w8a8 = false, Dispatch* dispatch = nullptr) const {
        if (dispatch) *dispatch = {};
        if (!input || !output || rows == 0U || output_pitch < outputs_ || (short_w8a8 && rows > short_w8a8_rows_))
            return core::row_transforms::invalid;
#if defined(__HIPCC__)
        if (const auto register_b = project_register_b(input, rows, output, output_pitch, epilogue, work, stream, softcap)) {
            if (dispatch) dispatch->batches = 1U;
            return *register_b;
        }
#endif
        const auto format = short_w8a8 ? TensorActivation::int8_row : activation(rows);
        const auto limit = chunk_rows(format, work, single_chunk_limit(format));
        if (limit == 0U) return core::row_transforms::invalid;
        for (unsigned first = 0; first < rows;) {
            const unsigned live = std::min(limit, rows - first);
            if (dispatch) ++dispatch->batches;
            const auto* x = input + std::size_t{first} * inputs_;
            auto* y = output + std::size_t{first} * output_pitch;
            if (format == TensorActivation::bf16 && fuse_activation(x, y, output_pitch, live)) {
                if (const auto result = project_fused(x, live, y, output_pitch, epilogue, work, stream, softcap);
                    result != success) return result;
            } else {
                if (const auto result = prepare_activations(format, x, live, inputs_, work, stream); result != success)
                    return result;
                if (const auto result = project_prepared(format, live, y, output_pitch, epilogue, work, stream, softcap,
                                                         short_w8a8, dispatch); result != success) return result;
            }
            first += live;
        }
        return success;
    }

private:
#if !defined(__HIPCC__)
    // BF16-activation INT8 rows bound with a local group launch: one staged
    // BF16 operand, one CTA per output tile and M tile across every member.
    [[nodiscard]] static std::optional<gpu::Status> project_local_group(const float* input, unsigned first,
        unsigned rows, std::span<const Image* const> images, std::span<const core::ResidentRowProjection> projections,
        TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, unsigned logical_rows) {
        const auto& first_image = *images.front();
        const auto& launch = first_image.local_group_launch_;
        if (rows > work.activations.span().size() / first_image.inputs_) return std::nullopt;
        constexpr unsigned max_grid = 0x7fffffffU;
        body::LocalRowWeightBatch batch{};
        batch.count = static_cast<unsigned>(images.size());
        unsigned tiles = 0U, max_splits = 0U;
        for (std::size_t i = 0U; i < images.size(); ++i) {
            const auto* image = images[i];
            const auto& bound = projections[i];
            if (!image || !bound.output || image->inputs_ != first_image.inputs_ ||
                image->outputs_ != bound.outputs || image->activation(logical_rows) != TensorActivation::bf16 ||
                image->local_group_launch_.local_producer != launch.local_producer ||
                image->local_group_launch_.pdl != launch.pdl) return std::nullopt;
            const auto splits = image->splits(rows);
            if (splits == 0U || splits > kTensorAttentionMaxSplits) return std::nullopt;
            const auto columns = body::detail::ceil_div(image->outputs_, body::detail::kTileN);
            if (columns > max_grid - tiles) return std::nullopt;
            GemmQArgs args{{.data = work.activations.data()}, image->packed_,
                {.data = bound.output + std::size_t{first} * bound.outputs}, rows, image->outputs_, image->inputs_};
            if (!body::bind_tight_row_weight_args(image->local_group_launch_,
                    row_weight_plan(rows, image->outputs_, image->inputs_, splits), args)) return std::nullopt;
            batch.members[i] = {args, tiles, splits};
            tiles += static_cast<unsigned>(columns);
            max_splits = std::max(max_splits, splits);
        }
        const auto m_tiles = static_cast<unsigned>(body::detail::ceil_div(rows, body::detail::kTileM));
        if (std::size_t{tiles} * m_tiles < launch.local_min_blocks) return std::nullopt;
        if (const auto status = prepare_activations(TensorActivation::bf16, input, rows, first_image.inputs_, work,
                                                    stream); status != success) return status;
        const auto tail = epilogue == TensorEpilogue::bf16 ? RowWeightEpilogue::bf16 : RowWeightEpilogue::raw;
        return body::enqueue_local_row_weight_batch(launch, batch, tiles, max_splits, stream, tail, m_tiles);
    }

    [[nodiscard]] static std::optional<gpu::Status> project_a8_group(const float* input, unsigned first,
        unsigned rows, std::span<const Image* const> images, std::span<const core::ResidentRowProjection> projections,
        TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, unsigned logical_rows) {
        const auto& first_image = *images.front();
        const auto& launch = first_image.wide_launch_;
        const auto tail = epilogue == TensorEpilogue::bf16 ? RowWeightEpilogue::bf16 : RowWeightEpilogue::raw;
        body::detail::WideRowWeightBatch batch{};
        batch.count = static_cast<unsigned>(images.size());
        const auto narrow = work.narrow();
        unsigned tiles = 0U;
        for (std::size_t i = 0U; i < images.size(); ++i) {
            const auto* image = images[i];
            const auto& bound = projections[i];
            if (!image || !bound.output || image->inputs_ != first_image.inputs_ ||
                image->outputs_ != bound.outputs || image->activation(logical_rows) != TensorActivation::e4m3_row ||
                image->wide_launch_.tiled_batch != launch.tiled_batch || image->wide_launch_.pdl != launch.pdl)
                return std::nullopt;
            const auto n_tiles = body::detail::ceil_div(bound.outputs, body::detail::kWideRowTile);
            if (n_tiles > 0x7fffffffU - tiles) return std::nullopt;
            GemmQArgs args{{.data = narrow.codes, .scales = narrow.scales}, image->packed_,
                {.data = bound.output + std::size_t{first} * bound.outputs}, rows, bound.outputs, image->inputs_};
            const auto status = body::bind_row_weight_a8_args(launch, args, tail, 0.0F);
            if (status != success) return status;
            batch.members[i] = {args, tiles};
            tiles += static_cast<unsigned>(n_tiles);
        }
        const auto status = prepare_activations(TensorActivation::e4m3_row, input, rows, first_image.inputs_, work, stream);
        if (status != success) return status;
        return body::enqueue_row_weight_a8_batch(launch, batch, tiles, rows, stream, tail);
    }
#endif

    Image(TensorWeight format, unsigned outputs, unsigned inputs, unsigned splits, std::size_t bytes,
        TensorSchedule schedule, bool attention_candidate, bool native_fp8_attention)
        : format_(format), schedule_(schedule), attention_candidate_(attention_candidate),
          native_fp8_attention_(native_fp8_attention), outputs_(outputs), inputs_(inputs), splits_(splits),
          storage_bytes_(bytes), bytes_(bytes) {}

    void stage_group6(const weight::Slice& source, const std::optional<weight::Slice>& packed, gpu::Stream stream) {
        const auto canonical_bytes = w6::storage_bytes(outputs_, inputs_);
#if defined(__HIPCC__)
        const auto row_bytes = canonical_bytes / outputs_;
        const auto panel_bytes = row_bytes * w6::kTileOutputs;
        std::vector<std::uint8_t> tiled;
#endif
        const auto upload = [&](std::size_t offset, std::span<const std::uint8_t> bytes) {
#if defined(__HIPCC__)
            if (tiled_w6_) {
                if (offset % panel_bytes != 0U ||
                    (bytes.size() % panel_bytes != 0U && bytes.size() != canonical_bytes - offset))
                    return weight::Status{weight::Error::malformed, "Q6P32 staging split an output panel"};
                const auto rows = static_cast<unsigned>(bytes.size() / row_bytes);
                tiled.resize(w6::storage_bytes(w6::tiled_outputs(rows), inputs_));
                if (!w6::tile_rows(bytes, tiled, rows, inputs_))
                    return weight::Status{weight::Error::malformed, "invalid tiled Q6P32 staging chunk"};
                bytes = tiled;
            }
#endif
            gpu::copy(bytes_.data() + offset, bytes.data(), bytes.size(), gpu::host_to_device, stream);
            gpu::synchronize(stream);
            return weight::Status{weight::Error::ok, {}};
        };
        if (!packed) {
            const auto status = w6::stage_bf16(source, outputs_, inputs_, upload);
            if (!status) throw std::runtime_error("stage Q6P32 tensor projection: " + status.detail);
            return;
        }
        if (packed->range.bytes != canonical_bytes)
            throw std::invalid_argument("Q6P32 pack does not match the resident image size");
        std::size_t staging_bytes = std::size_t{1} << 20U;
#if defined(__HIPCC__)
        if (tiled_w6_)
            staging_bytes = std::max(std::size_t{1}, staging_bytes / panel_bytes) * panel_bytes;
#endif
        std::vector<std::uint8_t> staging(std::min(canonical_bytes, staging_bytes));
        const auto raw = std::as_writable_bytes(std::span(staging));
        for (std::size_t offset = 0U; offset < canonical_bytes;) {
            const auto count = std::min(staging.size(), canonical_bytes - offset);
            weight::Slice chunk;
            if (const auto status = weight::subslice(*packed, {offset, count}, chunk); !status)
                throw std::runtime_error("slice Q6P32 packed weights: " + status.detail);
            if (const auto status = weight::read_slice(chunk, raw.first(count)); !status)
                throw std::runtime_error("read Q6P32 packed weights: " + status.detail);
            if (const auto status = upload(offset, std::span(staging).first(count)); !status)
                throw std::runtime_error("upload Q6P32 packed weights: " + status.detail);
            offset += count;
        }
    }

    void stage_row_weight(Operand operand, RowWeightImageLayout layout, const weight::Slice& source, gpu::Stream stream) {
        const auto status = stage_bf16_row_weights(operand, source, outputs_, inputs_,
            [&](std::size_t offset, std::span<const weight::Byte> bytes) {
                gpu::copy(bytes_.data() + offset, bytes.data(), bytes.size(), gpu::host_to_device, stream);
                gpu::synchronize(stream);
                return weight::Status{weight::Error::ok, {}};
            });
        if (!status) throw std::runtime_error("stage tensor projection: " + status.detail);
        packed_ = layout.view(bytes_.data(), inputs_);
    }

#if defined(__HIPCC__)
    [[nodiscard]] bool grouped_tiled_w6() const noexcept {
        return tiled_w6_ && (attention_candidate_ || tensor_hip_tiled_w6(schedule_));
    }

    bool tiled_w6_{};

public:
    // True when this image runs the TURBO register-B W6 kernel (receipts name only the bound tensors).
    [[nodiscard]] bool register_b_bound() const noexcept { return register_b_ != nullptr; }
    // A row's bits are the same at every call height up to max_rows (grouped prefill concatenates member rows):
    // the activation class does not change with the height and every body a call can take keeps each output's full-K
    // order. The tiled W6 image does: grouped calls take register-B (a row's bits never depend on the live height or
    // chunking, q6p32_register_b.hpp); a lone image takes body::project_packed with one K split at every height
    // (tensor_projection_live_splits), whose row / column tiling never reorders an output's K reduction, from FP32
    // rows (fused, <= kTensorW6SmallRows) or the same BF16 rounding staged (prepare_activations).
    [[nodiscard]] bool rows_invariant(unsigned max_rows) const noexcept {
        if (!register_b_ || !tiled_w6_ || format_ != TensorWeight::w6_group32) return false;
        for (unsigned rows = 1U; rows <= max_rows; ++rows)
            if (splits(rows) != 1U) return false;
        return tensor_projection_activation_rows_invariant(wide_activation_, max_rows, native_fp8_attention_,
                                                           activation_policy_);
    }

private:
    std::unique_ptr<hip_backend::w6_register_b::Binding> register_b_;

    // Register-B (TURBO lever): decode heights read FP32 rows directly (BF16 rounding in the kernel's staging).
    // Split heights stage FP32 rows directly (rounding in the kernel); taller unsplit launches reuse one BF16 row copy
    // when the workspace holds it (same rounding, so the same bits either way).
    [[nodiscard]] static gpu::Status register_b_launch(std::span<const hip_backend::w6_register_b::Binding* const> bound,
        const float* x, unsigned rows, std::span<float* const> outputs, std::span<const unsigned> pitches,
        TensorEpilogue epilogue, float softcap, Workspace& work, gpu::Stream stream) {
        using hip_backend::w6_register_b::Binding;
        const unsigned width = bound.front()->inputs();
        if (rows > hip_backend::w6_register_b::kSplitRows && rows <= work.activations.span().size() / width) {
            if (const auto status = prepare_activations(TensorActivation::bf16, x, rows, width, work, stream);
                status != success) return status;
            return Binding::launch(bound, static_cast<const std::uint16_t*>(work.activations.data()), rows, outputs,
                                   pitches, epilogue, softcap, work.partials.data(), stream);
        }
        return Binding::launch(bound, x, rows, outputs, pitches, epilogue, softcap, work.partials.data(), stream);
    }

public:
    // nullopt: no register-B binding (or a height above it); the caller runs the image's tile bodies.
    [[nodiscard]] std::optional<gpu::Status> project_register_b(const float* input, unsigned rows, float* output,
        unsigned output_pitch, TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, float softcap) const {
        using hip_backend::w6_register_b::Binding;
        // Every height, in chunks of at most kMaxRows (launch_rows): a row's bits never depend on its call's height.
        if (!register_b_) return std::nullopt;
        // Same contract as project_prepared: a softcap epilogue needs a finite positive cap.
        if (epilogue == TensorEpilogue::bf16_softcap && (!(softcap > 0.0F) || !std::isfinite(softcap)))
            return core::row_transforms::invalid;
        const Binding* const one[] = {register_b_.get()};
        for (unsigned first = 0U; first < rows;) {
            const unsigned live = Binding::launch_rows(one, rows - first, work.partials.span().size());
            if (live == 0U) return core::row_transforms::invalid;
            float* const out[] = {output + std::size_t{first} * output_pitch};
            const unsigned pitch[] = {output_pitch};
            if (const auto status = register_b_launch(one, input + std::size_t{first} * inputs_, live, out, pitch, epilogue,
                    softcap, work, stream); status != success) return status;
            first += live;
        }
        return success;
    }

private:
    void stage_group8(const weight::Slice& source, gpu::Stream stream) {
        const auto pitch = core::onfly::q8_row_bytes(inputs_);
        constexpr unsigned chunk = 256U;
        std::vector<std::uint16_t> host(std::size_t{std::min(chunk, outputs_)} * inputs_);
        for (unsigned first = 0U; first < outputs_;) {
            const unsigned live = std::min(chunk, outputs_ - first);
            auto rows = std::span(host).first(std::size_t{live} * inputs_);
            auto raw = std::as_writable_bytes(rows);
            weight::Slice range;
            if (const auto status = weight::subslice(source,
                    {std::uint64_t{first} * inputs_ * sizeof(std::uint16_t), raw.size()}, range); !status)
                throw std::runtime_error("slice W8 weights: " + status.detail);
            if (const auto status = weight::read_slice(range, raw); !status)
                throw std::runtime_error("read W8 weights: " + status.detail);
            if constexpr (std::endian::native == std::endian::big)
                for (auto& bits : rows) bits = static_cast<std::uint16_t>((bits << 8U) | (bits >> 8U));
            if (std::ranges::any_of(rows, [](auto bits) { return (bits & 0x7f80U) == 0x7f80U; }))
                throw std::invalid_argument("nonfinite BF16 source for W8 tensor projection");
            const auto packed = core::onfly::bf16_to_q8_0_host(rows.data(), live, inputs_);
            for (std::size_t i = 1U; i < packed.size(); i += 34U)
                if ((packed[i] & 0x7cU) == 0x7cU)
                    throw std::invalid_argument("W8 tensor projection scale exceeds FP16");
            gpu::copy(bytes_.data() + std::size_t{first} * pitch, packed.data(), packed.size(), gpu::host_to_device, stream);
            gpu::synchronize(stream);
            first += live;
        }
    }

#else
public:
    // The CUDA bodies choose split-K and the A8/A16 operand from the call height: no height-invariant body.
    [[nodiscard]] bool rows_invariant(unsigned) const noexcept { return false; }

private:
    body::RowWeightLaunch launch_;
    body::RowWeightLaunch fused_launch_;
    body::RowWeightLaunch local_group_launch_;
    body::RowWeightA8Launch wide_launch_;
    body::RowWeightA8Launch short_launch_;
    body::RowWeightBandLaunch band_launch_;
    Resolution<GemmQContract> resolution_;
#endif
    OperandView packed_{};
    TensorActivation wide_activation_{};
    TensorActivationPolicy activation_policy_{};
    unsigned short_w8a8_rows_{};
#if !defined(__HIPCC__)
    bool group_attention_rows_{};
#endif
    TensorWeight format_;
    TensorSchedule schedule_;
    bool attention_candidate_, native_fp8_attention_;
    unsigned outputs_, inputs_, splits_;
    std::size_t storage_bytes_;
    gpu::Buffer<std::uint8_t> bytes_;
};

// Packed and BF16 projections can share one preparation group. Only the
// uncompressed members pass through the incumbent BF16 dispatcher.
template <std::size_t Max, class Find, class Exact>
[[nodiscard]] gpu::Status dispatch(const float* input, unsigned width, unsigned rows,
    std::span<const core::ResidentRowProjection> projections, const Find& find, Workspace& work,
    gpu::Stream stream, const Exact& exact, TensorEpilogue epilogue = TensorEpilogue::raw) {
    if (!input || width == 0U || rows == 0U || projections.size() > Max) return core::row_transforms::invalid;
    std::array<core::Bf16RowProjection, Max> bf16{};
    std::array<const Image*, Max> images{};
    constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (rows > max_elements / width) return core::row_transforms::invalid;
    const auto input_elements = std::size_t{rows} * width;
    for (std::size_t i = 0U; i < projections.size(); ++i) {
        const auto& projection = projections[i];
        if (!projection.output || projection.outputs == 0U || rows > max_elements / projection.outputs)
            return core::row_transforms::invalid;
        const auto cells = std::size_t{rows} * projection.outputs;
        if (!core::disjoint_float_ranges(input, input_elements, projection.output, cells))
            return core::row_transforms::invalid;
        for (const auto& earlier : projections.first(i))
            if (!core::disjoint_float_ranges(earlier.output, std::size_t{rows} * earlier.outputs,
                                             projection.output, cells)) return core::row_transforms::invalid;
        if (const auto* ref = std::get_if<const std::uint16_t*>(&projection.weights)) {
            bf16[i] = {*ref, projection.outputs, projection.output};
        } else {
            const auto& view = std::get<weight::ResidentMatrixView>(projection.weights);
            if (view.storage == weight::kBf16WeightStorage) {
                bf16[i] = {reinterpret_cast<const std::uint16_t*>(view.bytes.data()), projection.outputs,
                           projection.output, false, static_cast<std::size_t>(view.row_bytes)};
                continue;
            }
            images[i] = find(view);
            if (!images[i] || images[i]->inputs() != width || images[i]->outputs() != projection.outputs)
                return core::row_transforms::invalid;
        }
    }
    const auto run_bf16 = [&](std::size_t start, std::size_t count) {
        return count == 0U ? success : exact(std::span<const core::Bf16RowProjection>(bf16).subspan(start, count));
    };
    std::size_t start = 0U;
    for (std::size_t i = 0U; i < projections.size();) {
        if (!images[i]) { ++i; continue; }
        if (const auto status = run_bf16(start, i - start); status != success) return status;
        const auto begin = i;
        unsigned limit = kTensorW8A8MaxRows;
        while (i < projections.size() && images[i]) {
            limit = std::min(limit, images[i]->chunk_rows(images[i]->activation(rows), work));
            ++i;
        }
        if (limit == 0U) return core::row_transforms::invalid;
        for (unsigned first = 0U; first < rows;) {
            const auto live = std::min(limit, rows - first);
            const auto* x = input + std::size_t{first} * width;
            if (const auto status = Image::project_group(x, first, live,
                std::span(images).subspan(begin, i - begin), projections.subspan(begin, i - begin), epilogue, work, stream,
                rows)) {
                if (*status != success) return *status;
                first += live;
                continue;
            }
            std::optional<TensorActivation> prepared;
            for (std::size_t j = begin; j < i; ++j) {
                const auto& projection = projections[j];
                auto* y = projection.output + std::size_t{first} * projection.outputs;
#if defined(__HIPCC__)
                // A member the group launch declined (a lone image, a mixed group) keeps its bound register-B kernel,
                // exactly as Image::project does; only images without one reach the tile bodies below.
                if (const auto register_b = images[j]->project_register_b(x, live, y, projection.outputs, epilogue,
                        work, stream, 0.0F)) {
                    if (*register_b != success) return *register_b;
                    continue;
                }
#endif
                if (images[j]->fuse_activation(x, y, projection.outputs, live) &&
                    images[j]->activation(rows) == TensorActivation::bf16) {
                    const auto status = images[j]->project_fused(x, live, y, projection.outputs,
                        epilogue, work, stream, 0.0F);
                    if (status != success) return status;
                    continue;
                }
                const auto format = images[j]->activation(rows);
                if (prepared != format) {
                    const auto status = prepare_activations(format, x, live, width, work, stream);
                    if (status != success) return status;
                    prepared = format;
                }
                const auto status = images[j]->project_prepared(format, live, y, projection.outputs,
                    epilogue, work, stream);
                if (status != success) return status;
            }
            first += live;
        }
        start = i;
    }
    return run_bf16(start, projections.size() - start);
}

} // namespace strix::lowprec::resident_projection
