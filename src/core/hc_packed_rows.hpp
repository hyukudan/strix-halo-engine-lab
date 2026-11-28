#pragma once

#if defined(__HIPCC__)
#include "core/hc_core.hpp"
#include "core/ordered_reduce.hpp"
#include "ops/norm/row_reduction.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/numeric/declared.hpp"

namespace strix::core::hc {

// Project the normalized packed streams with one ascending FP32 FMA chain per mix.
template <class Policy, bool WaveMix>
static __global__ __launch_bounds__(256) void packed_pre_kernel(
    const float* X, const float* fn, const float* base, const float* scale, float* F, float* mix, float* xc) {
    using Form = typename Policy::Mix;
    constexpr unsigned hidden = Policy::hidden, n = Form::streams * hidden;
    __shared__ float s[256];
    __shared__ float z[Form::mixes];
    __shared__ float m[Form::mixes];
    const unsigned r = blockIdx.x, l = threadIdx.x;
    const float* Xr = X + static_cast<std::size_t>(r) * n;
    float* Fr = F + static_cast<std::size_t>(r) * n;
    float a = 0.0F;
    for (unsigned i = l; i < n; i += 256) a = __builtin_fmaf(Xr[i], Xr[i], a);
    float ss;
    if constexpr (WaveMix) ss = ops::norm::lds_halving_sum<256>(s, a);
    else ss = ordered_reduce::tree_broadcast<256>(s, a, l);
    const float rr = numeric::declared_rsqrt(ss / static_cast<float>(n) + Policy::norm_epsilon);
    for (unsigned i = l; i < n; i += 256) Fr[i] = Xr[i] * rr;
    __syncthreads();
    if (l < Form::mixes) {
        float acc = 0.0F;
        const float* row = fn + static_cast<std::size_t>(l) * n;
        for (unsigned i = 0; i < n; ++i) acc = __builtin_fmaf(Fr[i], row[i], acc);
        z[l] = acc;
    }
    __syncthreads();
    if constexpr (WaveMix) {
        mix_final_wave<Form>(z, base, scale, Policy::mix_epsilon, m);
        __syncthreads();
        if (l < Form::mixes) mix[static_cast<std::size_t>(r) * Form::mixes + l] = m[l];
    } else {
        if (l == 0) {
            mix_final_packed<Form>(z, scale, base, Policy::mix_epsilon, m);
            for (unsigned k = 0; k < Form::mixes; ++k) mix[static_cast<std::size_t>(r) * Form::mixes + k] = m[k];
        }
        __syncthreads();
    }
    float* xr = xc + static_cast<std::size_t>(r) * hidden;
    for (unsigned d = l; d < hidden; d += 256) xr[d] = packed_dot(m, Xr, d, hidden);
}

template <class Policy>
static __global__ __launch_bounds__(256) void packed_bracket_kernel(const float* X, const float* mix, float* B) {
    using Form = typename Policy::Mix;
    constexpr unsigned hidden = Policy::hidden, streams = Form::streams;
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= hidden) return;
    const float* c = mix + static_cast<std::size_t>(r) * Form::mixes + 2 * streams;
    const float* Xr = X + static_cast<std::size_t>(r) * streams * hidden;
    for (unsigned i = 0; i < streams; ++i)
        B[static_cast<std::size_t>(r) * streams * hidden + i * hidden + d] =
            packed_dot(c + i, Xr, d, hidden, streams);
}

template <class Policy>
static __global__ void packed_expand_checked_kernel(const float* X, const float* mix, const float* y, float* Xo,
                                                    unsigned* flag, unsigned flag_stride) {
    using Form = typename Policy::Mix;
    constexpr unsigned hidden = Policy::hidden, streams = Form::streams;
    static_assert(streams == 4);
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= hidden) return;
    if (flag) flag += static_cast<std::size_t>(r) * flag_stride;
    const float* m = mix + static_cast<std::size_t>(r) * Form::mixes;
    const float* Xr = X + static_cast<std::size_t>(r) * streams * hidden;
    const float yd = y[static_cast<std::size_t>(r) * hidden + d];
    for (unsigned i = 0; i < streams; ++i) {
        const float v = packed_expand(m, Xr, yd, i, d, hidden);
        if (flag && !attn::cache_rows::finite(v)) atomicOr(flag, 1U);
        Xo[static_cast<std::size_t>(r) * streams * hidden + i * hidden + d] = v;
    }
}

template <class Policy>
static __global__ void packed_mean_kernel(const float* X, float* h) {
    constexpr unsigned hidden = Policy::hidden;
    using Form = typename Policy::Mix;
    static_assert(Form::streams == 4);
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= hidden) return;
    const float* Xr = X + static_cast<std::size_t>(r) * Form::streams * hidden;
    h[static_cast<std::size_t>(r) * hidden + d] = packed_sum(Xr[d], Xr[hidden + d], Xr[2 * hidden + d], Xr[3 * hidden + d]) * 0.25F;
}

}  // namespace strix::core::hc
#endif
