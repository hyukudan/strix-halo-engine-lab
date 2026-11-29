#pragma once

#include <cstddef>
#include <cstdint>

#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::core {

static __device__ __forceinline__ float projection_input(float x) { return x; }
static __device__ __forceinline__ float projection_input(std::uint16_t x) { return numeric::bf16_bits::bf16_to_float(x); }

// Ascending-K FP32 accumulation, optionally scattering output rows.
// One 64 x 64 output tile per block, with 32-wide LDS stages.
template <class Input, unsigned FixedWidth = 0U>
__global__ void __launch_bounds__(256) dense_ascending_kernel(
    const Input* __restrict__ x, std::uint32_t m, const Input* __restrict__ w,
    const Input* __restrict__ b, std::uint32_t outputs, std::uint32_t k,
    std::uint16_t* __restrict__ y, const std::int32_t* __restrict__ dst_row) {
    constexpr bool Scatter = FixedWidth != 0U;
    const unsigned n = Scatter ? FixedWidth : outputs;
    __shared__ float xs[32][65];  // [kk][row]
    __shared__ float ws[32][65];  // [kk][col]
    const std::uint32_t r0 = blockIdx.y * 64U, c0 = blockIdx.x * 64U;
    const unsigned t = threadIdx.x, col = t & 63U, rg = (t >> 6U) * 16U;
    float acc[16];
    for (unsigned j = 0; j < 16U; ++j) acc[j] = 0.0F;
    for (std::uint32_t k0 = 0; k0 < k; k0 += 32U) {
        for (unsigned i = t; i < 64U * 32U; i += 256U) {
            const unsigned rr = i / 32U, kk = i % 32U;
            xs[kk][rr] = (r0 + rr < m && k0 + kk < k) ? projection_input(x[static_cast<std::size_t>(r0 + rr) * k + k0 + kk]) : 0.0F;
            ws[kk][rr] = (c0 + rr < n && k0 + kk < k) ? projection_input(w[static_cast<std::size_t>(c0 + rr) * k + k0 + kk]) : 0.0F;
        }
        __syncthreads();
        const unsigned kn = k - k0 < 32U ? k - k0 : 32U;
        for (unsigned kk = 0; kk < kn; ++kk) {
            const float wv = ws[kk][col];
            for (unsigned j = 0; j < 16U; ++j) acc[j] = acc[j] + xs[kk][rg + j] * wv;  // exact products: mul + add == fma
        }
        __syncthreads();
    }
    if (c0 + col >= n) return;
    const float bias = Scatter || b ? projection_input(b[c0 + col]) : 0.0F;
    for (unsigned j = 0; j < 16U; ++j) {
        const unsigned r = r0 + rg + j;
        if (r < m) {
            const auto dst = Scatter ? static_cast<std::size_t>(dst_row[r]) : static_cast<std::size_t>(r);
            y[dst * n + c0 + col] = weight::scalar_float::bf16_encode(acc[j] + bias);
        }
    }
}

static __global__ void __launch_bounds__(256) dense_fp64_accumulate_kernel(const float* __restrict__ x, std::uint32_t x_rs, std::uint32_t m,
    const float* __restrict__ w, const float* __restrict__ b, std::uint32_t n, std::uint32_t k, float* __restrict__ y) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::uint64_t>(m) * n) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i / n), c = static_cast<std::uint32_t>(i % n);
    const float* xr = x + static_cast<std::size_t>(r) * x_rs;
    const float* wr = w + static_cast<std::size_t>(c) * k;
    double s = 0.0;
    for (std::uint32_t j = 0; j < k; ++j) s += static_cast<double>(xr[j]) * static_cast<double>(wr[j]);
    y[i] = static_cast<float>(s + static_cast<double>(b[c]));
}

}  // namespace strix::core
