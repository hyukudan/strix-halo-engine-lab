#pragma once
// Shared HIP row gather along an inverse pair map: out[p * width + c] = src[inverse[p] * width + c].
// Used to restore slot order from expert-compacted MoE outputs (e.g., walk_a8 / compact_route_plan) into
// caller-owned slot buffers before family-specific combine epilogues. Zero scratch, coalesced float4 path.
// Home: shared (HIP core).

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::core {

namespace detail {

__global__ __launch_bounds__(256) void gather_rows_by_inverse_f32_kernel(
    const float* __restrict__ src, const std::uint32_t* __restrict__ inverse,
    std::uint32_t pairs, std::uint32_t width, float* __restrict__ out) {
    const std::uint32_t pair = blockIdx.y;
    if (pair >= pairs) return;
    const std::uint32_t src_pair = inverse[pair];
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if ((width & 3U) == 0U) {
        const std::uint32_t vecs = width >> 2U;
        if (col < vecs) {
            const auto* const s4 = reinterpret_cast<const float4*>(src + std::size_t{src_pair} * width);
            auto* const d4 = reinterpret_cast<float4*>(out + std::size_t{pair} * width);
            d4[col] = s4[col];
        }
    } else if (col < width) {
        out[std::size_t{pair} * width + col] = src[std::size_t{src_pair} * width + col];
    }
}

}  // namespace detail

inline void enqueue_gather_rows_by_inverse_f32(
    const float* src, const std::uint32_t* inverse, std::uint32_t pairs, std::uint32_t width,
    float* out, hipStream_t stream) {
    if (pairs == 0U || width == 0U) return;
    const std::uint32_t work = (width & 3U) == 0U ? (width >> 2U) : width;
    constexpr std::uint32_t kThreads = 256U;
    const dim3 grid((work + kThreads - 1U) / kThreads, pairs, 1U);
    hipLaunchKernelGGL(detail::gather_rows_by_inverse_f32_kernel, grid, dim3(kThreads), 0U, stream,
                       src, inverse, pairs, width, out);
}

}  // namespace strix::core
