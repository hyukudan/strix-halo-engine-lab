#pragma once

// MoE half sum (engine neutral): one half of every row's weighted routed slot vectors, in the row's slot order
// [first, end) where low_counts[r] splits the row's top_k ordered slots into a low half (0) and a high half (1).
// `order` holds absolute slots (raw / weights are indexed by them, never offset by a row view). One thread per output
// element, grid (ceil(hidden / 256), rows), 256 threads.
//
// Addend (optional epilogue): out = sum + addend[r][o], one fp32 rounding of the finished sum and the addend, the bits
// of the plain form followed by a separate elementwise in-place add (out[i] = out[i] + addend[i]). It saves that add's
// launch and its read-modify-write of out (an exchange TX row on a pair).

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::moe_core {

template <bool Addend = false>
__device__ __forceinline__ void half_sum_body(const float* __restrict__ raw, const float* __restrict__ weights,
                                              const std::uint32_t* __restrict__ order, const std::uint32_t* __restrict__ low_counts,
                                              unsigned top_k, unsigned hidden, unsigned half, float* __restrict__ out,
                                              const float* __restrict__ addend = nullptr) {
    const unsigned o = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (o >= hidden) return;
    const unsigned low = low_counts[r];
    const unsigned first = half == 0U ? 0U : low, end = half == 0U ? low : top_k;
    float sum = 0.0F;
    for (unsigned k = first; k < end; ++k) {
        const unsigned long long slot = order[r * top_k + k];
        sum = sum + weights[slot] * raw[slot * hidden + o];
    }
    if constexpr (Addend) {
        const unsigned long long at = static_cast<unsigned long long>(r) * hidden + o;
        out[at] = sum + addend[at];
    } else {
        out[static_cast<unsigned long long>(r) * hidden + o] = sum;
    }
}

// Launch with disjoint [rows, hidden] outputs. Each z plane owns one complete half.
inline constexpr unsigned half_sum_dual_threads = 256U;
inline dim3 half_sum_dual_grid(unsigned hidden, unsigned rows) {
    return dim3(hidden / half_sum_dual_threads + (hidden % half_sum_dual_threads != 0U), rows, 2U);
}

template <int = 0>
__global__ __launch_bounds__(half_sum_dual_threads) void half_sum_dual_kernel(
    const float* __restrict__ raw, const float* __restrict__ weights,
    const std::uint32_t* __restrict__ order, const std::uint32_t* __restrict__ low_counts,
    unsigned top_k, unsigned hidden, float* __restrict__ low_out, float* __restrict__ high_out) {
    const unsigned half = blockIdx.z;
    half_sum_body(raw, weights, order, low_counts, top_k, hidden, half, half == 0U ? low_out : high_out);
}

// The half sum with the addend epilogue as its own kernel (the plain form keeps each engine's existing kernel). A
// template so that several translation units may include it.
template <int = 0>
__global__ __launch_bounds__(256) void half_sum_add_kernel(const float* __restrict__ raw, const float* __restrict__ weights,
                                                           const std::uint32_t* __restrict__ order,
                                                           const std::uint32_t* __restrict__ low_counts, unsigned top_k,
                                                           unsigned hidden, unsigned half, float* __restrict__ out,
                                                           const float* __restrict__ addend) {
    half_sum_body<true>(raw, weights, order, low_counts, top_k, hidden, half, out, addend);
}

}  // namespace strix::moe_core
