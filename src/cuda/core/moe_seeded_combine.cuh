#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core {
namespace {

constexpr int kThreads = 256;

template <class View>
__device__ __forceinline__ const float* vector_of(const View& c, std::int32_t src) {
    return c.remote[static_cast<std::uint32_t>(src) >> 24U] + std::uint64_t(static_cast<std::uint32_t>(src) & 0xffffffU) * c.hidden;
}

template <class View>
__global__ __launch_bounds__(kThreads) void seeded_combine_kernel(View c) {
    const std::uint64_t i = std::uint64_t{blockIdx.x} * kThreads + threadIdx.x;
    if (i >= std::uint64_t{c.rows} * c.hidden) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i / c.hidden), o = static_cast<std::uint32_t>(i % c.hidden);
    const std::int32_t* seed = c.tables;
    const std::int32_t* start = c.tables + 2U * c.rows;
    const std::int32_t* source = c.tables + 4U * c.rows;
    const std::uint32_t low_count = c.low_counts[r], K = c.top_k;
    const std::uint32_t skip0 = static_cast<std::uint32_t>(start[r * 2U]), skip1 = static_cast<std::uint32_t>(start[r * 2U + 1U]);
    const std::int32_t sd0 = seed[r * 2U], sd1 = seed[r * 2U + 1U];
    // every load first (independent, so answers in mapped host memory are fetched concurrently), then the folds in
    // the declared order: low over positions [skip0, low_count), high over [low_count + skip1, top_k)
    float vals[16], wts[16];
#pragma unroll
    for (std::uint32_t j = 0; j < 16U; ++j) {
        vals[j] = 0.0F;
        wts[j] = 0.0F;
        const bool low = j < low_count;
        if (j < K && (low ? j >= skip0 : j >= low_count + skip1)) {
            const std::uint32_t slot = c.order[r * K + j];
            const std::int32_t src = source[slot];
            vals[j] = src >= 0 ? vector_of(c, src)[o] : c.raw[std::uint64_t{slot} * c.hidden + o];
            wts[j] = c.weights[slot];
        }
    }
    float half[2];
    half[0] = sd0 >= 0 ? vector_of(c, sd0)[o] : 0.0F;
    half[1] = sd1 >= 0 ? vector_of(c, sd1)[o] : 0.0F;
#pragma unroll
    for (std::uint32_t j = 0; j < 16U; ++j) {
        const bool low = j < low_count;
        if (j < K && (low ? j >= skip0 : j >= low_count + skip1)) {
            const float term = wts[j] * vals[j];
            if (low) half[0] = half[0] + term;
            else half[1] = half[1] + term;
        }
    }
    const float a = c.shared[i] + half[0];
    c.out[i] = a + half[1];
}

}  // namespace

template <class View>
cudaError_t launch_seeded_combine(const View& view, std::uint64_t elements, cudaStream_t stream) {
    seeded_combine_kernel<View><<<static_cast<unsigned>((elements + kThreads - 1U) / kThreads), kThreads, 0, stream>>>(view);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core
