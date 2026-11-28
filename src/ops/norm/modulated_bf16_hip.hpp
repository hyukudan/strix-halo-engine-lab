#pragma once

#include <cstddef>
#include <cstdint>

#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::ops::norm {

// Lane t of a wave owns elements 32 i + t (i < size = n / 32) of a row; the reference sum of the squares: per lane a
// 4-level cascade (16-step levels for size < 2^16), then lanes l, l + 8, l + 16, l + 24 added in that order, then the
// 8 results in lane order. Returns the total on every lane. (n % 32 == 0.)
template <class Load>
__device__ float cascade_wave_sumsq(std::uint32_t n, Load&& load) {
    const unsigned t = threadIdx.x & 31U;
    const std::uint32_t size = n / 32U;
    unsigned cl = 0;
    while ((1U << cl) < size) ++cl;
    unsigned lp = cl / 4U;
    if (lp < 4U) lp = 4U;
    const std::uint32_t step = 1U << lp, mask = step - 1U;
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    std::uint32_t i = 0;
    while (i + step <= size) {
        for (std::uint32_t j = 0; j < step; ++j, ++i) {
            const float v = load(32U * i + t);
            acc[0] += v * v;
        }
        for (unsigned l = 1; l < 4U; ++l) {
            acc[l] += acc[l - 1];
            acc[l - 1] = 0.0F;
            if ((i & (mask << (l * lp))) != 0U) break;
        }
    }
    for (; i < size; ++i) {
        const float v = load(32U * i + t);
        acc[0] += v * v;
    }
    float a = acc[0];
    a += acc[1];
    a += acc[2];
    a += acc[3];
    // lanes l (< 8): a_l + a_{l+8} + a_{l+16} + a_{l+24}
    const float a8 = __shfl(a, (t + 8U) & 31U, 32), a16 = __shfl(a, (t + 16U) & 31U, 32), a24 = __shfl(a, (t + 24U) & 31U, 32);
    float p = a;
    p += a8;
    p += a16;
    p += a24;
    float fin = 0.0F;
    for (unsigned l = 0; l < 8U; ++l) fin += __shfl(p, l, 32);
    return fin;
}

__device__ __forceinline__ float rms_inv(float ss, std::uint32_t n, float eps) {
    const float ms = ss / static_cast<float>(n);
    return 1.0F / __builtin_sqrtf(ms + eps);  // llvm.sqrt: correctly rounded with -fhip-fp32-correctly-rounded-divide-sqrt
}

// one wave per row, 8 rows per block
static __global__ void __launch_bounds__(256) rmsnorm_mod_kernel(const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ w,
    const std::uint32_t* __restrict__ mod_row, const std::uint16_t* __restrict__ s1, const std::uint16_t* __restrict__ shift,
    std::uint32_t rows, std::uint32_t n, float eps, std::uint16_t* __restrict__ h) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (r >= rows) return;
    const unsigned t = threadIdx.x & 31U;
    const std::uint16_t* xr = x + static_cast<std::size_t>(r) * n;
    const float ss = wave_ref_sumsq(n, [&](std::uint32_t e) { return numeric::bf16_bits::bf16_to_float(xr[e]); });
    const float inv = rms_inv(ss, n, eps);
    std::uint16_t* hr = h + static_cast<std::size_t>(r) * n;
    const std::size_t mo = s1 ? static_cast<std::size_t>(mod_row[r]) * n : 0;
    for (std::uint32_t e = t; e < n; e += 32U) {
        std::uint16_t y = weight::scalar_float::bf16_encode((numeric::bf16_bits::bf16_to_float(xr[e]) * inv) * numeric::bf16_bits::bf16_to_float(w[e]));
        if (s1) y = weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(y) * numeric::bf16_bits::bf16_to_float(s1[mo + e]))) + numeric::bf16_bits::bf16_to_float(shift[mo + e]));
        hr[e] = y;
    }
}

template <unsigned Segments>
struct ModOut {
    std::uint16_t* p[Segments];
};
template <unsigned Width, unsigned Segments, unsigned ScaleMask>
__global__ void __launch_bounds__(256) modulation_vectors_kernel(const float* __restrict__ ada, std::uint32_t rows, ModOut<Segments> o) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::uint64_t>(rows) * Width) return;
    const std::uint32_t r = static_cast<std::uint32_t>(i / Width), c = static_cast<std::uint32_t>(i % Width);
    const float* row = ada + static_cast<std::size_t>(r) * Segments * Width;
    for (unsigned j = 0; j < Segments; ++j) {
        const float v = row[j * Width + c];
        o.p[j][i] = ((ScaleMask >> j) & 1U) ? weight::scalar_float::bf16_encode(1.0F + numeric::bf16_bits::bf16_to_float(weight::scalar_float::bf16_encode(v))) : weight::scalar_float::bf16_encode(v);
    }
}

template <unsigned Width>
__global__ void __launch_bounds__(256) final_modulation_kernel(const std::uint16_t* __restrict__ x, std::uint32_t row0, std::uint32_t m,
    const std::uint16_t* __restrict__ w, const float* __restrict__ shift, const float* __restrict__ scale, float eps, float* __restrict__ f) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (r >= m) return;
    const unsigned t = threadIdx.x & 31U;
    const std::uint16_t* xr = x + static_cast<std::size_t>(row0 + r) * Width;
    const float ss = cascade_wave_sumsq(Width, [&](std::uint32_t e) { return numeric::bf16_bits::bf16_to_float(xr[e]); });
    const float inv = rms_inv(ss, Width, eps);
    float* fr = f + static_cast<std::size_t>(r) * Width;
    for (std::uint32_t e = t; e < Width; e += 32U) {
        const std::uint16_t nv = weight::scalar_float::bf16_encode((numeric::bf16_bits::bf16_to_float(xr[e]) * inv) * numeric::bf16_bits::bf16_to_float(w[e]));
        fr[e] = (numeric::bf16_bits::bf16_to_float(nv) * (1.0F + scale[e])) + shift[e];
    }
}

static __global__ void __launch_bounds__(256) cascade_rms_debug_kernel(const std::uint16_t* __restrict__ x, std::uint32_t rows, std::uint32_t n, float eps,
    float* __restrict__ ss_out, float* __restrict__ inv_out) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (r >= rows) return;
    const std::uint16_t* xr = x + static_cast<std::size_t>(r) * n;
    const float ss = cascade_wave_sumsq(n, [&](std::uint32_t e) { return numeric::bf16_bits::bf16_to_float(xr[e]); });
    if ((threadIdx.x & 31U) == 0U) {
        ss_out[r] = ss;
        inv_out[r] = rms_inv(ss, n, eps);
    }
}

}  // namespace strix::ops::norm
