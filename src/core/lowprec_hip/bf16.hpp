#pragma once

#include <hip/hip_runtime.h>

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/f16_tile_gemm.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strix::lowprec::hip_backend {

// Caller-owned device scratch. A and B are materialized in stream order and
// kept alive until the GEMM completes. The output never aliases either image.
struct Bf16Workspace {
    std::uint16_t* data = nullptr;
    std::size_t elements = 0U;
};

namespace bf16_detail {

inline constexpr unsigned kThreads = 256U;

struct Images {
    std::uint16_t* a;
    std::uint16_t* b;
    unsigned rows, columns, inner, pitch;
};

inline unsigned blocks(std::size_t count) {
    return static_cast<unsigned>(std::min<std::size_t>(1U + (count - 1U) / kThreads, 65535U));
}

template <class Decoder>
__global__ __launch_bounds__(kThreads) void materialize(Images images, Decoder decode) {
    const std::size_t a_count = std::size_t{images.rows} * images.pitch;
    const std::size_t end = a_count + std::size_t{images.columns} * images.pitch;
    const std::size_t step = std::size_t{gridDim.x} * blockDim.x;
    for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < end; i += step) {
        const bool left = i < a_count;
        const std::size_t index = left ? i : i - a_count;
        const auto row = static_cast<unsigned>(index / images.pitch);
        const auto k = static_cast<unsigned>(index % images.pitch);
        auto* const dest = left ? images.a : images.b;
        dest[index] = k < images.inner ? decode.bits(left, row, k) : std::uint16_t{0};
    }
}

// The fallback stays available on devices with no compatible BF16 fragment
// layout. Operands have already been rounded to BF16 by the same decoder.
template <class Store>
__global__ __launch_bounds__(kThreads) void portable(Images images, Store store) {
    const auto end = std::size_t{images.rows} * images.columns;
    const auto step = std::size_t{gridDim.x} * blockDim.x;
    for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < end; i += step) {
        const auto row = static_cast<unsigned>(i / images.columns);
        const auto column = static_cast<unsigned>(i % images.columns);
        const auto* a = images.a + std::size_t{row} * images.pitch;
        const auto* b = images.b + std::size_t{column} * images.pitch;
        float value = 0.0F;
        for (unsigned k = 0U; k < images.inner; ++k)
            value = fmaf(numeric::bf16_bits::bf16_to_float(a[k]), numeric::bf16_bits::bf16_to_float(b[k]), value);
        store.put(0U, row, column, value);
    }
}

template <class Schedule, class Store>
__global__ __launch_bounds__(Schedule::kThreads) void rdna(Images images, Store store) {
    namespace tile = core::f16_tile_gemm;
    tile::Args p{};
    p.a16 = images.a;
    p.a_row = images.pitch;
    p.rows = images.rows;
    p.K = images.pitch;
    p.N = images.columns;
    const tile::PackedTileOrigin origin{blockIdx.y * Schedule::kRows, blockIdx.x * tile::kBN};
    __shared__ typename Schedule::Storage stage;
    tile::core<tile::Layout::NK, Store, true, tile::Bf16RowsOperand, tile::UnpairedColumns,
               tile::DirectRows, Schedule, true>(p, stage, store, {images.b, images.pitch}, {}, {}, origin);
}

template <class Schedule, class Store>
hipError_t launch_rdna(Images images, Store store, hipStream_t stream) {
    constexpr unsigned columns_per_block = core::f16_tile_gemm::kBN;
    const unsigned x = 1U + (images.columns - 1U) / columns_per_block;
    const unsigned y = 1U + (images.rows - 1U) / Schedule::kRows;
    hipLaunchKernelGGL((rdna<Schedule, Store>), dim3(x, y), dim3(Schedule::kThreads), 0U, stream, images, store);
    return hipGetLastError();
}

}  // namespace bf16_detail

[[nodiscard]] inline std::size_t bf16_workspace_elements(unsigned rows, unsigned columns, unsigned inner) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    constexpr unsigned step = core::f16_tile_gemm::kBK;
    if (rows == 0U || columns == 0U || inner == 0U || inner > std::numeric_limits<unsigned>::max() - (step - 1U))
        return 0U;
    const auto pitch = (inner + step - 1U) / step * step;
    if (rows > limit / pitch || columns > limit / pitch - rows) return 0U;
    return (std::size_t{rows} + columns) * pitch;
}

template <class Decoder, class Store>
hipError_t launch_bf16(Decoder decode, Store store, unsigned rows, unsigned columns, unsigned inner,
                       Bf16Workspace workspace, bool rdna_layout, hipStream_t stream) {
    namespace tile = core::f16_tile_gemm;
    const auto elements = bf16_workspace_elements(rows, columns, inner);
    if (elements == 0U || !workspace.data || workspace.elements < elements ||
        reinterpret_cast<std::uintptr_t>(workspace.data) % 16U != 0U)
        return hipErrorInvalidValue;

    const unsigned pitch = (inner + tile::kBK - 1U) / tile::kBK * tile::kBK;
    const bf16_detail::Images images{workspace.data, workspace.data + std::size_t{rows} * pitch,
                                     rows, columns, inner, pitch};
    hipLaunchKernelGGL((bf16_detail::materialize<Decoder>), dim3(bf16_detail::blocks(elements)),
                       dim3(bf16_detail::kThreads), 0U, stream, images, decode);
    const auto status = hipGetLastError();
    if (status != hipSuccess) return status;

    // Large M outside a two-dimensional RDNA launch stays on the portable path.
    using Short = tile::TileSchedule<2U, 1U>;
    using Tall = tile::IncumbentSchedule;
    if (rdna_layout) {
        if (rows <= Short::kRows) return bf16_detail::launch_rdna<Short>(images, store, stream);
        if (1U + (rows - 1U) / Tall::kRows <= 65535U)
            return bf16_detail::launch_rdna<Tall>(images, store, stream);
    }
    hipLaunchKernelGGL((bf16_detail::portable<Store>),
                       dim3(bf16_detail::blocks(std::size_t{rows} * columns)), dim3(bf16_detail::kThreads),
                       0U, stream, images, store);
    return hipGetLastError();
}

}  // namespace strix::lowprec::hip_backend
