#pragma once

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/f16_tile_gemm.hpp"
#include "core/iu4_onfly.hpp"
#include "core/row_transforms.hpp"
#include "strix/device/runtime.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <bit>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace strix::lowprec::hip_backend::w6 {

namespace gpu = strix::device::native;
namespace tile = strix::core::f16_tile_gemm;
namespace policy = strix::lowprec::w6;

[[nodiscard]] inline bool available(TensorWeight format = TensorWeight::w6_group32) {
    const auto& device = hip::arch::detail::current_device_caps();
    return (tensor_weight_row_scaled(format) || q6p::kernels_enabled()) &&
        policy::supports_wmma(capabilities(device_for_gfx(device.arch)), device.rdna3_refusal.empty());
}

// The owner publishes a view only after the complete image is uploaded. The
// backing is immutable and can serve multiple consumers on the same device.
class ResidentImage {
public:
    [[nodiscard]] q6p::Tensor view() const noexcept {
        return {bytes_.data(), outputs_, inputs_, q6p::Kind::q6p32};
    }

    [[nodiscard]] static std::unique_ptr<ResidentImage> from_bf16_slice(const weight::Slice& tensor,
        unsigned outputs, unsigned inputs, gpu::Stream stream) {
        const auto row_bytes = std::uint64_t{inputs} * sizeof(std::uint16_t);
        if (!tensor.source || !policy::storage_bytes(outputs, inputs) ||
            tensor.range.bytes / row_bytes != outputs || tensor.range.bytes % row_bytes != 0U) return {};
        return upload<std::uint16_t>(outputs, inputs, inputs, stream,
            [&](unsigned first, std::span<std::uint16_t> host) {
                auto bytes = std::as_writable_bytes(host);
                weight::Slice rows;
                const auto offset = std::uint64_t{first} * inputs * sizeof(std::uint16_t);
                if (const auto status = weight::subslice(tensor, {offset, bytes.size()}, rows); !status)
                    throw std::runtime_error("slice W6 weights: " + status.detail);
                if (const auto status = weight::read_slice(rows, bytes); !status)
                    throw std::runtime_error("read W6 weights: " + status.detail);
                if constexpr (std::endian::native == std::endian::big) {
                    for (auto& bits : host) bits = static_cast<std::uint16_t>((bits << 8U) | (bits >> 8U));
                }
            });
    }

    [[nodiscard]] static std::unique_ptr<ResidentImage> from_device_bf16(std::span<const std::uint16_t> tensor,
        unsigned outputs, unsigned inputs, gpu::Stream stream) {
        if (inputs == 0U || tensor.size() / inputs < outputs) return {};
        return upload<std::uint16_t>(outputs, inputs, inputs, stream,
            [&](unsigned first, std::span<std::uint16_t> host) {
                gpu::copy(host.data(), tensor.data() + std::size_t{first} * inputs, host.size_bytes(),
                          gpu::device_to_host, stream);
                gpu::synchronize(stream);
            });
    }

    [[nodiscard]] static std::unique_ptr<ResidentImage> from_device_q8(std::span<const std::uint8_t> tensor,
        unsigned outputs, unsigned inputs, gpu::Stream stream) {
        const auto row_bytes = std::size_t{inputs / 32U} * 34U;
        if (row_bytes == 0U || tensor.size() / row_bytes < outputs) return {};
        return upload<std::uint8_t>(outputs, inputs, row_bytes, stream,
            [&](unsigned first, std::span<std::uint8_t> host) {
                gpu::copy(host.data(), tensor.data() + std::size_t{first} * row_bytes, host.size_bytes(),
                          gpu::device_to_host, stream);
                gpu::synchronize(stream);
            });
    }

private:
    ResidentImage(unsigned outputs, unsigned inputs, std::size_t bytes)
        : bytes_(bytes), outputs_(outputs), inputs_(inputs) {}

    template <class Scalar, class Read>
    [[nodiscard]] static std::unique_ptr<ResidentImage> upload(unsigned outputs, unsigned inputs,
        std::size_t source_row, gpu::Stream stream, Read read) {
        const auto bytes = policy::storage_bytes(outputs, inputs);
        if (bytes == 0U) return {};
        std::unique_ptr<ResidentImage> image;
        try {
            image.reset(new ResidentImage(outputs, inputs, bytes));
        } catch (const DeviceAllocationError&) {
            return {};
        }
        constexpr unsigned kChunkRows = 512U;
        const auto rows = std::min(kChunkRows, outputs);
        const auto dest_row = bytes / outputs;
        std::vector<Scalar> host(rows * source_row);
        std::vector<std::uint8_t> packed(rows * dest_row);
        for (unsigned first = 0U; first < outputs;) {
            const auto count = std::min(rows, outputs - first);
            const auto input = std::span(host).first(count * source_row);
            const auto output = std::span(packed).first(count * dest_row);
            read(first, input);
            if constexpr (std::is_same_v<Scalar, std::uint16_t>) {
                if (!q6p::quantize_bf16_q6p32(input, count, inputs, output)) return {};
            } else {
                // Nonfinite Q8_0 scales cannot be admitted as proposal weights.
                for (std::size_t b = 0U; b < input.size(); b += 34U)
                    if ((input[b + 1U] & 0x7cU) == 0x7cU) return {};
                q6p::requantize_q8_0_q6p32(input.data(), count, inputs, output.data());
            }
            gpu::copy(image->bytes_.data() + first * dest_row, output.data(), output.size(), gpu::host_to_device, stream);
            gpu::synchronize(stream);
            first += count;
        }
        return image;
    }

    gpu::Buffer<std::uint8_t> bytes_;
    unsigned outputs_, inputs_;
};

// A scalar consumer (such as a one-time affine fold) reads the same
// rounded W6 entries as WMMA. The Q6P32 planes may be unaligned.
struct ScalarMatrix {
    q6p::Tensor weights;

    __device__ float load(std::size_t row, unsigned column) const {
        if (weights.kind == q6p::Kind::q6p32_tiled)
            return policy::tiled_scalar_value(weights.base, weights.cols, static_cast<unsigned>(row), column);
        const auto* data = weights.base + row * (weights.cols / 32U) * 26U;
        return lowprec::w6::scalar_value(data, weights.cols, column);
    }
};

struct Projection {
    q6p::Tensor weights;
    float* output;
    bool round_bf16;
};

namespace detail {

template <TensorWeight Format, bool Tiled = false>
struct Operand {
    static_assert(!Tiled || Format == TensorWeight::w6_group32);
    static constexpr bool kNvfp4 = false;
    static constexpr bool kGroup6 = Format == TensorWeight::w6_group32;
    const std::uint8_t* bytes;
    unsigned width, first;

    struct Tile16 {
        std::uint32_t low[kGroup6 ? 2 : 4], high;
        std::uint16_t scale;
    };

    template <bool>
    __device__ __forceinline__ Tile16 load_tile16(unsigned column, unsigned k) const {
        k += first;
        const unsigned block = k / 32U;
        const unsigned half = (k / 16U) % 2U;
        Tile16 fragment{};
        if constexpr (tensor_weight_row_scaled(Format)) {
            const auto* row = bytes + std::size_t{column} * width;
            __builtin_memcpy(fragment.low, row + k, sizeof(fragment.low));
        } else if constexpr (Format == TensorWeight::w8_group32) {
            const auto* group = bytes + (std::size_t{column} * (width / 32U) + block) * 34U;
            __builtin_memcpy(&fragment.scale, group, sizeof(fragment.scale));
            __builtin_memcpy(fragment.low, group + 2U + 16U * half, sizeof(fragment.low));
        } else if constexpr (Tiled) {
            const auto offset = policy::tiled_block_offsets(width, column, block);
            __builtin_memcpy(fragment.low, __builtin_assume_aligned(bytes + offset.qs + 8U * half, 8U),
                             sizeof(fragment.low));
            __builtin_memcpy(&fragment.high, __builtin_assume_aligned(bytes + offset.qh + 4U * half, 4U),
                             sizeof(fragment.high));
            __builtin_memcpy(&fragment.scale, __builtin_assume_aligned(bytes + offset.d, 2U),
                             sizeof(fragment.scale));
        } else {
            const auto row_bytes = std::size_t{width / 32U} * 26U;
            const auto* row = bytes + column * row_bytes;
            const auto offset = q6p::block_offsets(width, block);
            __builtin_memcpy(fragment.low, row + offset.qs + 8U * half, sizeof(fragment.low));
            __builtin_memcpy(&fragment.high, row + offset.qh + 4U * half, sizeof(fragment.high));
            __builtin_memcpy(&fragment.scale, row + offset.d, sizeof(fragment.scale));
        }
        return fragment;
    }

    __device__ __forceinline__ void decode_bf16(const Tile16& fragment, std::uint32_t (&out)[8]) const {
        namespace bf16 = strix::attn_core::tile;
        const float d = tensor_weight_row_scaled(Format) ? 1.0F :
            static_cast<float>(__builtin_bit_cast(_Float16, fragment.scale));
#pragma unroll
        for (unsigned i = 0U; i < 8U; ++i) {
            if constexpr (Format == TensorWeight::e4m3_row) {
                namespace sf = weight::scalar_float;
                const auto pair = fragment.low[i / 2U] >> (16U * (i % 2U));
                const auto lo = sf::f2u(sf::e4m3(static_cast<std::uint8_t>(pair)));
                const auto hi = sf::f2u(sf::e4m3(static_cast<std::uint8_t>(pair >> 8U)));
                // Every E4M3 value widens exactly to BF16.
                out[i] = (lo >> 16U) | (hi & 0xffff0000U);
            } else {
                float lo, hi;
                if constexpr (!kGroup6) {
                    const auto pair = fragment.low[i / 2U] >> (16U * (i % 2U));
                    lo = static_cast<float>(static_cast<std::int8_t>(pair & 0xffU));
                    hi = static_cast<float>(static_cast<std::int8_t>((pair >> 8U) & 0xffU));
                } else {
                    lo = static_cast<float>(q6p::tile_code(fragment.low[i / 4U], fragment.high, 2U * i));
                    hi = static_cast<float>(q6p::tile_code(fragment.low[i / 4U], fragment.high, 2U * i + 1U));
                }
                out[i] = bf16::pack2<bf16::Operand::bf16>(d * lo, d * hi);
            }
        }
    }
};

struct PackedProjection {
    const std::uint8_t* bytes;
    unsigned outputs, width;
    float* output;
    unsigned pitch;
    TensorEpilogue epilogue;
    float softcap;
    const float* row_scales{};
};

__device__ __forceinline__ float finish(PackedProjection projection, float value) {
    if (projection.epilogue == TensorEpilogue::bf16_softcap)
        return core::row_transforms::bf16_softcap(value, projection.softcap);
    if (projection.epilogue == TensorEpilogue::bf16)
        return core::round_stored<core::RoundStore::separate>(value);
    return value;
}

template <bool RowScaled>
struct Store {
    PackedProjection projection;

    __device__ __forceinline__ void put(unsigned, unsigned row, unsigned column, float value) const {
        if (column >= projection.outputs) return;
        if constexpr (RowScaled) value = __fmul_rn(value, projection.row_scales[column]);
        projection.output[std::size_t{row} * projection.pitch + column] = finish(projection, value);
    }
};

struct Group {
    PackedProjection projections[3];
};

template <class Schedule, TensorWeight Format, bool Split, class Activation>
__device__ __forceinline__ void gemm_projection(PackedProjection projection, const Activation* activations,
    unsigned rows, unsigned splits, unsigned split, unsigned column_tile, float* partials,
    typename Schedule::Storage& stage) {
    const unsigned column = column_tile * Schedule::kColumns;
    if (column >= projection.outputs) return;
    unsigned first = 0U;
    tile::Args shape{};
    shape.K = projection.width;
    if constexpr (Split) {
        shape.K /= splits;
        first = split * shape.K;
        projection.output = partials + std::size_t{split} * rows * projection.outputs;
        projection.pitch = projection.outputs;
        projection.epilogue = TensorEpilogue::raw;
    }
    constexpr bool a16 = std::is_same_v<Activation, std::uint16_t>;
    if constexpr (a16) shape.a16 = activations + first;
    else shape.a = activations + first;
    shape.a_row = projection.width;
    shape.rows = rows;
    shape.N = projection.outputs;
    const tile::PackedTileOrigin origin{blockIdx.y * Schedule::kRows, column};
    using Epilogue = Store<tensor_weight_row_scaled(Format) && !Split>;
    using Weights = Operand<Format, Schedule::kWaveColumns == policy::kTileOutputs>;
    tile::core<tile::Layout::NK, Epilogue, a16, Weights, tile::UnpairedColumns, tile::DirectRows, Schedule, true>(
        shape, stage, Epilogue{projection}, Weights{projection.bytes, projection.width, first}, {}, {}, origin);
}

template <class Schedule, TensorWeight Format, bool Split, class Activation>
__global__ __launch_bounds__(Schedule::kThreads) void gemm(Group group, const Activation* activations,
                                                          unsigned rows, unsigned splits, float* partials) {
    __shared__ typename Schedule::Storage stage;
    gemm_projection<Schedule, Format, Split>(group.projections[Split ? 0U : blockIdx.z], activations,
        rows, splits, blockIdx.z, blockIdx.x, partials, stage);
}

template <TensorWeight Format>
struct Reduce {
    PackedProjection projection;
    const float* partials;
    std::size_t cells;
    unsigned splits;
    __device__ void operator()(std::size_t cell) const {
        float sum = partials[cell];
        for (unsigned split = 1U; split < splits; ++split)
            sum = __fadd_rn(sum, partials[std::size_t{split} * cells + cell]);
        const auto row = cell / projection.outputs;
        const auto column = cell % projection.outputs;
        if constexpr (tensor_weight_row_scaled(Format)) sum = __fmul_rn(sum, projection.row_scales[column]);
        projection.output[row * projection.pitch + column] = finish(projection, sum);
    }
};

struct AttentionJob {
    PackedProjection projection;
    unsigned splits;
    std::size_t offset;
};

struct AttentionBatch {
    AttentionJob jobs[kTensorAttentionGroupMax];
    unsigned count, max_splits;
    std::size_t max_split_cells;
};

template <class Schedule, TensorWeight Format, class Activation>
__global__ __launch_bounds__(Schedule::kThreads) void gemm_attention_batch(AttentionBatch batch,
    const Activation* input, unsigned rows, float* partials) {
    constexpr bool tiled = Schedule::kWaveColumns == policy::kTileOutputs;
    unsigned column_tile = blockIdx.x;
    unsigned member = 0U;
    unsigned split = blockIdx.z;
    if constexpr (tiled) {
        // Each projection contributes only its live N tiles. Q, K, V and
        // the smaller auxiliary projections can have very different widths.
        for (; member < batch.count; ++member) {
            const unsigned tiles = 1U + (batch.jobs[member].projection.outputs - 1U) / Schedule::kColumns;
            if (column_tile < tiles) break;
            column_tile -= tiles;
        }
        if (member == batch.count) return;
    } else {
        member = blockIdx.z / batch.max_splits;
        split = blockIdx.z % batch.max_splits;
    }
    const auto& job = batch.jobs[member];
    if (split >= job.splits) return;
    __shared__ typename Schedule::Storage stage;
    if (job.splits == 1U)
        gemm_projection<Schedule, Format, false>(job.projection, input, rows, 1U, 0U, column_tile, nullptr, stage);
    else
        gemm_projection<Schedule, Format, true>(job.projection, input, rows, job.splits, split, column_tile,
            partials + job.offset, stage);
}

template <TensorWeight Format>
struct ReduceAttentionBatch {
    AttentionBatch batch;
    const float* partials;
    unsigned rows;

    __device__ void operator()(std::size_t cell) const {
        const auto& job = batch.jobs[cell / batch.max_split_cells];
        const auto cells = std::size_t{rows} * job.projection.outputs;
        const auto index = cell % batch.max_split_cells;
        if (job.splits > 1U && index < cells)
            Reduce<Format>{job.projection, partials + job.offset, cells, job.splits}(index);
    }
};

template <class Schedule, TensorWeight Format, bool Split, class Activation>
hipError_t launch(Group group, const Activation* activations, unsigned rows, unsigned columns, unsigned count,
                  hipStream_t stream, unsigned splits, float* partials) {
    const dim3 grid(1U + (columns - 1U) / Schedule::kColumns, 1U + (rows - 1U) / Schedule::kRows, Split ? splits : count);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm<Schedule, Format, Split, Activation>), grid, dim3(Schedule::kThreads), 0U, stream,
                         group, activations, rows, splits, partials);
    return hipGetLastError();
}

template <TensorWeight Format, bool Split, class Activation>
hipError_t dispatch(Group group, const Activation* activations, unsigned rows, unsigned width,
                    unsigned columns, unsigned count, hipStream_t stream, unsigned splits = 1U,
                    float* partials = nullptr, bool narrow = false, bool tiled = false) {
    if constexpr (Format == TensorWeight::w6_group32) {
        if (tiled) {
            using Short = tile::ColumnWaveSchedule<1U>;
            if constexpr (std::is_same_v<Activation, float>) {
                return launch<Short, Format, Split>(group, activations, rows, columns, count, stream, splits, partials);
            } else {
                if (rows <= Short::kRows)
                    return launch<Short, Format, Split>(group, activations, rows, columns, count, stream, splits, partials);
                if (rows <= tile::ColumnWaveSchedule<2U>::kRows)
                    return launch<tile::ColumnWaveSchedule<2U>, Format, Split>(
                        group, activations, rows, columns, count, stream, splits, partials);
                return launch<tile::ColumnWaveSchedule<4U>, Format, Split>(
                    group, activations, rows, columns, count, stream, splits, partials);
            }
        }
    }
    const unsigned partition = width / splits;
    const auto launch_small = [&] {
        if (partition % 64U == 0U)
            return launch<tile::TileSchedule<1U, 1U, 64U, 64U>, Format, Split>(
                group, activations, rows, columns, count, stream, splits, partials);
        return launch<tile::TileSchedule<1U, 1U, 32U, 64U>, Format, Split>(
            group, activations, rows, columns, count, stream, splits, partials);
    };
    if constexpr (std::is_same_v<Activation, float>) {
        return launch_small();
    } else {
        if constexpr (Format == TensorWeight::w6_group32 || Format == TensorWeight::e4m3_row)
            if (narrow && rows <= kTensorW6SmallRows) return launch_small();
        if (rows <= 16U && partition % 64U == 0U)
            return launch<tile::TileSchedule<1U, 1U, 64U>, Format, Split>(
                group, activations, rows, columns, count, stream, splits, partials);
        if (rows <= 32U)
            return launch<tile::TileSchedule<2U, 1U>, Format, Split>(
                group, activations, rows, columns, count, stream, splits, partials);
        return launch<tile::TileSchedule<2U, 2U>, Format, Split>(
            group, activations, rows, columns, count, stream, splits, partials);
    }
}

}  // namespace detail

[[nodiscard]] inline std::optional<hipError_t> project_attention_batch(detail::AttentionBatch batch,
    const float* input, unsigned rows, TensorWeight format, std::span<float> partials, hipStream_t stream,
    bool tiled, std::span<std::uint16_t> activations) {
    const bool wide = rows > kTensorW6SmallRows;
    if (!input || (!wide && reinterpret_cast<std::uintptr_t>(input) % 16U != 0U) || !policy::rows_admitted(rows) ||
        batch.count < 2U || batch.count > kTensorAttentionGroupMax ||
        (format != TensorWeight::w6_group32 && format != TensorWeight::e4m3_row) ||
        (tiled && format != TensorWeight::w6_group32) || (wide && !tiled)) return hipErrorInvalidValue;
    unsigned columns = 0U;
    bool long_stage = true;
    std::size_t scratch = 0U;
    for (unsigned i = 0U; i < batch.count; ++i) {
        auto& job = batch.jobs[i];
        const auto& p = job.projection;
        const auto plan = row_weight_plan(rows, p.outputs, p.width, job.splits);
        if (!plan || !p.bytes || !p.output || p.pitch < p.outputs || (tensor_weight_row_scaled(format) && !p.row_scales) ||
            p.width % job.splits != 0U || p.width / job.splits % 32U != 0U ||
            (wide && p.width != batch.jobs[0].projection.width) ||
            (tiled && reinterpret_cast<std::uintptr_t>(p.bytes) % 8U != 0U)) return hipErrorInvalidValue;
        const auto needed = plan.scratch_bytes / sizeof(float);
        if (needed > partials.size() - scratch) return std::nullopt;
        job.offset = scratch;
        scratch += needed;
        columns = std::max(columns, p.outputs);
        batch.max_splits = std::max(batch.max_splits, job.splits);
        if (job.splits > 1U)
            batch.max_split_cells = std::max(batch.max_split_cells, std::size_t{rows} * p.outputs);
        long_stage &= p.width / job.splits % 64U == 0U;
    }
    const auto launch = [&]<TensorWeight Format>() {
        const auto body = [&]<class Schedule, class Activation>(const Activation* prepared) {
            constexpr bool tiled_schedule = Schedule::kWaveColumns == policy::kTileOutputs;
            unsigned column_tiles = 1U + (columns - 1U) / Schedule::kColumns;
            if constexpr (tiled_schedule) {
                column_tiles = 0U;
                for (unsigned i = 0U; i < batch.count; ++i)
                    column_tiles += 1U + (batch.jobs[i].projection.outputs - 1U) / Schedule::kColumns;
            }
            const dim3 grid(column_tiles, 1U + (rows - 1U) / Schedule::kRows,
                            tiled_schedule ? batch.max_splits : batch.count * batch.max_splits);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (detail::gemm_attention_batch<Schedule, Format, Activation>), grid,
                dim3(Schedule::kThreads), 0U, stream, batch, prepared, rows, partials.data());
            return hipGetLastError();
        };
        const auto status = [&] {
            if constexpr (Format == TensorWeight::w6_group32) {
                if (tiled) {
                    if (!wide) return body.template operator()<tile::ColumnWaveSchedule<1U>>(input);
                    const unsigned width = batch.jobs[0].projection.width;
                    if (rows > activations.size() / width ||
                        reinterpret_cast<std::uintptr_t>(activations.data()) % 16U != 0U)
                        return hipErrorInvalidValue;
                    const auto prepare = core::pointwise::elements(std::size_t{rows} * width,
                        core::row_transforms::StoreBf16Slice{input, activations.data(), width, width}, stream);
                    if (prepare != hipSuccess) return prepare;
                    if (rows <= tile::ColumnWaveSchedule<2U>::kRows)
                        return body.template operator()<tile::ColumnWaveSchedule<2U>>(activations.data());
                    return body.template operator()<tile::ColumnWaveSchedule<4U>>(activations.data());
                }
            }
            return long_stage ? body.template operator()<tile::TileSchedule<1U, 1U, 64U, 64U>>(input) :
                                body.template operator()<tile::TileSchedule<1U, 1U, 32U, 64U>>(input);
        }();
        if (status != hipSuccess || scratch == 0U) return status;
        return core::pointwise::elements(batch.count * batch.max_split_cells,
            detail::ReduceAttentionBatch<Format>{batch, partials.data(), rows}, stream);
    };
    return format == TensorWeight::w6_group32 ? launch.template operator()<TensorWeight::w6_group32>()
        : launch.template operator()<TensorWeight::e4m3_row>();
}

// The group may share one BF16 activation image (Q/K/V or gate/up). B stays
// packed in VRAM, unpacked only during the shared tile's staging step.
[[nodiscard]] inline hipError_t project(const float* input, unsigned rows, unsigned width,
    std::span<const Projection> projections, std::span<std::uint16_t> activations, hipStream_t stream) {
    detail::Group group{};
    if (!input || !policy::rows_admitted(rows) || width == 0U || rows > activations.size() / width ||
        !activations.data() || reinterpret_cast<std::uintptr_t>(activations.data()) % 16U != 0U ||
        projections.empty() || projections.size() > std::size(group.projections)) return hipErrorInvalidValue;

    unsigned columns = 0U;
    const bool tiled = projections.front().weights.kind == q6p::Kind::q6p32_tiled;
    for (std::size_t i = 0U; i < projections.size(); ++i) {
        const auto& projection = projections[i];
        if (!projection.output || !policy::matches(projection.weights, projection.weights.rows, width) ||
            projection.weights.kind != projections.front().weights.kind ||
            (tiled && reinterpret_cast<std::uintptr_t>(projection.weights.base) % 8U != 0U))
            return hipErrorInvalidValue;
        columns = std::max(columns, projection.weights.rows);
        group.projections[i] = {projection.weights.base, projection.weights.rows, width,
            projection.output, projection.weights.rows,
            projection.round_bf16 ? TensorEpilogue::bf16 : TensorEpilogue::raw, 0.0F};
    }
    if (!available()) return hipErrorNotSupported;
    const auto count = static_cast<unsigned>(projections.size());
    const auto status = core::pointwise::elements(std::size_t{rows} * width,
        core::row_transforms::StoreBf16Slice{input, activations.data(), width, width}, stream);
    if (status != hipSuccess) return status;
    return detail::dispatch<TensorWeight::w6_group32, false>(group, activations.data(), rows, width, columns, count, stream,
        1U, nullptr, false, tiled);
}

// One projection with optional split-K and an explicit destination row pitch.
template <class Activation>
[[nodiscard]] inline hipError_t project_packed(detail::PackedProjection projection,
    const Activation* activations, unsigned rows, unsigned splits, TensorWeight format,
    std::span<float> partials, hipStream_t stream, bool narrow = false, bool tiled = false) {
    const auto plan = row_weight_plan(rows, projection.outputs, projection.width, splits);
    if (!plan || !projection.bytes || !projection.output || projection.pitch < projection.outputs || !activations ||
        !policy::rows_admitted(rows) || projection.width % splits != 0U || projection.width / splits % 32U != 0U ||
        (tensor_weight_row_scaled(format) && !projection.row_scales) ||
        partials.size_bytes() < plan.scratch_bytes ||
        (tiled && (format != TensorWeight::w6_group32 || reinterpret_cast<std::uintptr_t>(projection.bytes) % 8U != 0U)))
        return hipErrorInvalidValue;
    if constexpr (std::is_same_v<Activation, float>) {
        if (rows > kTensorW6SmallRows || reinterpret_cast<std::uintptr_t>(activations) % 16U != 0U)
            return hipErrorInvalidValue;
    }
    const detail::Group group{{projection}};
    const auto launch = [&]<TensorWeight Format>() {
        if (splits == 1U)
            return detail::dispatch<Format, false>(group, activations, rows, projection.width,
                projection.outputs, 1U, stream, 1U, nullptr, narrow, tiled);
        const auto result = detail::dispatch<Format, true>(group, activations, rows, projection.width,
            projection.outputs, 1U, stream, splits, partials.data(), narrow, tiled);
        if (result != hipSuccess) return result;
        return core::pointwise::elements(std::size_t{rows} * projection.outputs,
            detail::Reduce<Format>{projection, partials.data(), std::size_t{rows} * projection.outputs, splits}, stream);
    };
    switch (format) {
        case TensorWeight::w6_group32: return launch.template operator()<TensorWeight::w6_group32>();
        case TensorWeight::e4m3_row: return launch.template operator()<TensorWeight::e4m3_row>();
        case TensorWeight::w8_group32:
            if constexpr (std::is_same_v<Activation, std::uint16_t>)
                return launch.template operator()<TensorWeight::w8_group32>();
            return hipErrorNotSupported;
        case TensorWeight::int8_row:
            if constexpr (std::is_same_v<Activation, std::uint16_t>)
                return launch.template operator()<TensorWeight::int8_row>();
            return hipErrorNotSupported;
        default: return hipErrorInvalidValue;
    }
}

}  // namespace strix::lowprec::hip_backend::w6
