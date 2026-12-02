#pragma once

#include "core/resident_row_plan.hpp"
#include "core/row_weight_activations.hpp"
#include "core/row_transforms.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/q6p32_pack.hpp"
#include "strix/lowprec/row_weight.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/weight/source.hpp"

#if defined(__HIPCC__)
#include "core/lowprec_hip/row_weight_a8.hpp"
#else
#include "cuda/core/lowprec/row_weight.cuh"
#endif

#include <bit>
#include <cmath>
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

struct WorkspaceShape {
    std::size_t activations{}, partials{}, a8_codes{}, a8_scales{};

    [[nodiscard]] std::size_t bytes() const noexcept {
        return activations * sizeof(std::uint16_t) + (partials + a8_scales) * sizeof(float) + a8_codes;
    }
};

struct Workspace {
    explicit Workspace(WorkspaceShape shape)
        : activations(shape.activations), partials(shape.partials), a8_codes(shape.a8_codes), a8_scales(shape.a8_scales) {}

    [[nodiscard]] row_weight_activations::Rows narrow() noexcept { return {a8_codes.data(), a8_scales.data()}; }

    gpu::Buffer<std::uint16_t> activations;
    gpu::Buffer<float> partials;
    gpu::Buffer<std::uint8_t> a8_codes;
    gpu::Buffer<float> a8_scales;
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
        bool try_attention_candidate = false) {
        const auto* cap = tensor_projection_capability(format, device.caps, inputs);
        const bool candidate = try_attention_candidate && tensor_attention_schedule(schedule) &&
            (format == TensorWeight::w6_group32 || format == TensorWeight::e4m3_row);
        const auto a8 = tensor_w8a8_activation(format, device.caps, inputs);
        const bool native_fp8_attention = candidate && a8 == TensorActivation::e4m3_row && inputs % 32U == 0U;
        const bool cuda_fp8_attention = tensor_cuda_fp8_attention(format, schedule, device.caps, inputs);
        const auto wide = activation8 || native_fp8_attention || cuda_fp8_attention ? a8 : TensorActivation::bf16;
        const auto source_row = std::uint64_t{inputs} * sizeof(std::uint16_t);
        if (!cap || !source.source || outputs == 0U || source.range.bytes / source_row != outputs ||
            source.range.bytes % source_row != 0U)
            throw std::invalid_argument("unsupported tensor projection source or device");
        if (activation8 && wide == TensorActivation::bf16)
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
        const bool tiled = group6 && (tiled_candidate || (outputs >= w6::kTileOutputs &&
            envcfg::flag("STRIX_HIP_Q6P32_TILED", false, EnvFlagMatch::exact)));
        const auto tiled_bytes = tiled ? w6::storage_bytes(w6::tiled_outputs(outputs), inputs) : 0U;
        if (tiled && tiled_bytes == 0U) throw std::invalid_argument("invalid tiled Q6P32 image geometry");
        const auto sizes = group6 ? (tiled_bytes != 0U ? tiled_bytes : w6_bytes) :
            format == TensorWeight::w8_group32 ? std::size_t{outputs} * core::onfly::q8_row_bytes(inputs) : layout.bytes;
        auto image = std::unique_ptr<Image>(new Image(format, outputs, inputs,
            tensor_projection_splits(outputs, inputs, device.units, tile), sizes, schedule, candidate, false));
        if (group6) {
            image->tiled_w6_ = tiled_bytes != 0U;
            image->stage_group6(source, packed_w6, stream);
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
        const auto local_min_blocks = candidate ? device.units : 0U;
        if (group6) {
            gpu::check(body::prepare_q6p_row_weight(plan, device.caps, cap->pdl, image->launch_, reuse,
                           false, local_min_blocks),
                       "bind W6 tensor projection body");
            if (candidate)
                gpu::check(body::prepare_q6p_row_weight(plan, device.caps, cap->pdl, image->fused_launch_, 0U,
                               true, local_min_blocks),
                           "bind fused W6 tensor projection body");
            image->stage_group6(source, packed_w6, stream);
        } else if (native_fp8_attention) {
            gpu::check(body::prepare_fp8_attention(plan, device.caps, cap->pdl, image->launch_, reuse, local_min_blocks),
                       "bind native FP8 attention projection");
            image->stage_row_weight(operand, layout, source, stream);
        } else {
            const auto contract = GemmQContract{.a = {Format::bf16}, .b = operand, .output = Format::fp32};
            const bool tight = (cuda_fp8_attention || (format == TensorWeight::int8_row && activation8 &&
                device.caps.family == InstructionFamily::nv_blackwell)) && inputs % (plan.splits * 16U) == 0U;
            const auto status = tight
                ? body::prepare_tight_row_weight(contract, plan, device.caps, cap->pdl, image->launch_,
                                                 cuda_fp8_attention ? device.units : 0U)
                : body::prepare_row_weight(contract, plan, cap->pdl, image->launch_, reuse);
            gpu::check(status, "bind tensor projection body");
            if (wide != TensorActivation::bf16)
                gpu::check(body::prepare_row_weight_a8(operand, inputs, image->launch_.pdl, image->wide_launch_),
                           "bind W8A8 tensor projection body");
            image->stage_row_weight(operand, layout, source, stream);
            image->resolution_ = {{contract, cap->identity, MatrixClass::bf16, Tier::fast, true}, Body::native};
        }
#endif
        image->wide_activation_ = wide;
        return image;
    }

    [[nodiscard]] TensorActivation activation(unsigned rows) const noexcept {
        return tensor_projection_activation(wide_activation_, rows, native_fp8_attention_);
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
        const bool available = format_ == TensorWeight::w6_group32
#if defined(__HIPCC__)
            || format_ == TensorWeight::e4m3_row
#endif
            ;
        const bool fused = attention_candidate_
#if defined(__HIPCC__)
            || tiled_w6_
#endif
            ;
        return fused && rows != 0U && rows <= kTensorW6SmallRows &&
            activation(rows) == TensorActivation::bf16 && available &&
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
        const auto rows = std::min(max_rows, tensor_projection_chunk_rows(format));
        const bool wide = format != TensorActivation::bf16;
        const auto a16_rows = native_fp8_attention_ ? 0U : wide ? kTensorW8A16MaxRows : rows;
        const auto split_rows = schedule_ == TensorSchedule::w6_attention_output && !attention_candidate_
            ? std::min(a16_rows, kTensorW6SmallRows) : a16_rows;
        const auto planned_rows = native_fp8_attention_ ? rows : split_rows;
        const auto plan = row_weight_plan(planned_rows, outputs_, inputs_, splits(planned_rows));
        if (!plan) throw std::invalid_argument("invalid tensor projection workspace");
        shape.activations = std::max(shape.activations, std::size_t{a16_rows} * inputs_);
        shape.partials = std::max(shape.partials, plan.scratch_bytes / sizeof(float));
        if (wide) {
            shape.a8_codes = std::max(shape.a8_codes, std::size_t{rows} * inputs_);
            shape.a8_scales = std::max<std::size_t>(shape.a8_scales, rows);
        }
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
    }
#endif

    // The logical forward may be wider than the resident workspace. In
    // particular, attention can bind a 64-row workspace and run long prompts.
    [[nodiscard]] unsigned chunk_rows(TensorActivation format, const Workspace& work) const noexcept {
        const auto limit = tensor_projection_chunk_rows(format);
        if (format == TensorActivation::bf16)
            return static_cast<unsigned>(std::min<std::size_t>(limit, work.activations.span().size() / inputs_));
        auto rows = std::min({std::size_t{limit}, work.a8_codes.span().size() / inputs_, work.a8_scales.span().size()});
        if (native_fp8_attention_ && splits_ > 1U)
            rows = std::min(rows, work.partials.span().size() / outputs_ / splits_);
        return static_cast<unsigned>(rows);
    }

    [[nodiscard]] gpu::Status project_prepared(TensorActivation activation_format, unsigned rows, float* output,
        unsigned output_pitch, TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, float softcap = 0.0F) const {
        if (!output || rows == 0U || rows > tensor_projection_chunk_rows(activation_format) || output_pitch < outputs_ ||
            (epilogue == TensorEpilogue::bf16_softcap && (!(softcap > 0.0F) || !std::isfinite(softcap))))
            return core::row_transforms::invalid;
        const bool wide = activation_format != TensorActivation::bf16;
        if (wide ? activation_format != wide_activation_ || rows > work.a8_codes.span().size() / inputs_ ||
                       rows > work.a8_scales.span().size()
                 : native_fp8_attention_ || rows > work.activations.span().size() / inputs_)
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
            if (native_fp8_attention_) {
                auto launch = launch_;
                launch.plan = row_weight_plan(rows, outputs_, inputs_, splits(rows));
                return body::enqueue_fp8_attention(launch, args, work.partials.span(), stream, tail, softcap);
            }
            return body::enqueue_row_weight_a8(wide_launch_, args, stream, tail, softcap);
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
        constexpr bool mixed = false;
        if (wide && (!first_image.tiled_w6_ || rows > w6::kMaxRows)) return std::nullopt;
#else
        if (wide) return std::nullopt;
        const bool mixed = logical_rows <= kTensorW8A16MaxRows &&
            first_image.launch_.tight_mixed && first_image.launch_.local_producer;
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
            if ((!mixed && !grouped) || image.format_ != format || image.native_fp8_attention_ != fp8 ||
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
        const auto& first_launch = fp8 || mixed ? first_image.launch_ : first_image.fused_launch_;
        if (!first_launch.local_producer) return std::nullopt;
        constexpr unsigned max_grid = 0x7fffffffU;
        body::LocalRowWeightBatch batch{};
        batch.count = static_cast<unsigned>(images.size());
        unsigned tiles = 0U, max_splits = 0U;
        for (std::size_t i = 0U; i < images.size(); ++i) {
            const auto& image = *images[i];
            const auto& launch = fp8 || mixed ? image.launch_ : image.fused_launch_;
            const auto splits = image.splits(rows);
            if (launch.local_producer != first_launch.local_producer || launch.pdl != first_launch.pdl ||
                splits > kTensorAttentionMaxSplits) return std::nullopt;
            const auto columns = body::detail::ceil_div(image.outputs_, body::detail::kTileN);
            if (columns > max_grid - tiles) return std::nullopt;
            GemmQArgs args{{.data = input}, image.packed_, {.data = destination(i)}, rows, image.outputs_, image.inputs_};
            if (fp8) {
                const auto narrow = work.narrow();
                args.a = {.data = narrow.codes, .scales = narrow.scales};
            }
            if (mixed) args.a = {.data = work.activations.data()};
            const auto plan = row_weight_plan(rows, image.outputs_, image.inputs_, splits);
            const bool valid = mixed ? body::bind_tight_row_weight_args(launch, plan, args)
                : fp8 ? body::bind_fp8_attention_args(launch, plan, args)
                      : body::bind_q6p_row_weight_args(launch, plan, image.w6_weights(), args);
            if (!valid) return core::row_transforms::invalid;
            batch.members[i] = {args, tiles, splits};
            tiles += static_cast<unsigned>(columns);
            max_splits = std::max(max_splits, splits);
        }
        if (tiles < first_launch.local_min_blocks) return std::nullopt;
        if (fp8 || mixed) {
            const auto activation_format = fp8 ? TensorActivation::e4m3_row : TensorActivation::bf16;
            const auto status = prepare_activations(activation_format, input, rows, first_image.inputs_, work, stream);
            if (status != success) return status;
        }
        const auto tail = epilogue == TensorEpilogue::bf16 ? RowWeightEpilogue::bf16 : RowWeightEpilogue::raw;
        return body::enqueue_local_row_weight_batch(first_launch, batch, tiles, max_splits, stream, tail);
#endif
    }

    [[nodiscard]] gpu::Status project(const float* input, unsigned rows, float* output, unsigned output_pitch,
        TensorEpilogue epilogue, Workspace& work, gpu::Stream stream, float softcap = 0.0F) const {
        if (!input || !output || rows == 0U || output_pitch < outputs_) return core::row_transforms::invalid;
        const auto format = activation(rows);
        const auto limit = chunk_rows(format, work);
        if (limit == 0U) return core::row_transforms::invalid;
        for (unsigned first = 0; first < rows;) {
            const unsigned live = std::min(limit, rows - first);
            const auto* x = input + std::size_t{first} * inputs_;
            auto* y = output + std::size_t{first} * output_pitch;
            if (fuse_activation(x, y, output_pitch, live)) {
                if (const auto result = project_fused(x, live, y, output_pitch, epilogue, work, stream, softcap);
                    result != success) return result;
            } else {
                if (const auto result = prepare_activations(format, x, live, inputs_, work, stream); result != success)
                    return result;
                if (const auto result = project_prepared(format, live, y, output_pitch, epilogue, work, stream, softcap);
                    result != success) return result;
            }
            first += live;
        }
        return success;
    }

private:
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
    body::RowWeightLaunch launch_;
    body::RowWeightLaunch fused_launch_;
    body::RowWeightA8Launch wide_launch_;
    Resolution<GemmQContract> resolution_;
#endif
    OperandView packed_{};
    TensorActivation wide_activation_{};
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
