#pragma once

#include "core/hc_core.hpp"
#include "trellis_math.cuh"

#include <cuda_runtime.h>

namespace strix::cuda::core::hc_serial {

// The ascending single-FMA-chain form of packed four-stream projection.
// Plan binds the width, the packed mix form and its two epsilon values.
inline constexpr unsigned kHc = 4;
inline constexpr unsigned kHcMix = 24;

struct PolynomialArithmetic {
    __host__ __device__ static float exp(float x) { return trellis_ops::declared_exp(x); }
    __host__ __device__ static float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
};

template <unsigned L>
__device__ float lds_tree(float* s, float a) {
    const unsigned l = threadIdx.x;
    s[l] = a;
    __syncthreads();
    for (unsigned h = L / 2; h; h /= 2) {
        if (l < h) s[l] += s[l + h];
        __syncthreads();
    }
    const float sum = s[0];
    __syncthreads();
    return sum;
}

__device__ inline float inv_sqrt(float x) { return 1.f / sqrtf(x); }

// The mix (lane 0, R6 in the host hc_mix order) and the collapsed row, shared by both hc_pre kernels.
template <class Plan>
__device__ void hc_mix_finish(const float* z, float* m, const float* base, const float* scale, const float* Xr, float* mix, float* xc,
                              unsigned r, unsigned l) {
    if (l == 0) {
        ::strix::core::hc::mix_final_packed<typename Plan::Form>(z, scale, base, Plan::mix_epsilon, m);
        for (unsigned k = 0; k < kHcMix; ++k) mix[static_cast<std::size_t>(r) * kHcMix + k] = m[k];
    }
    __syncthreads();
    float* xr = xc + static_cast<std::size_t>(r) * Plan::hidden;
    for (unsigned d = l; d < Plan::hidden; d += 256)
        xr[d] = ::strix::core::hc::packed_dot(m, Xr, d, Plan::hidden);
}
template <class Plan>
__global__ __launch_bounds__(256) void hc_pre_kernel(const float* X, const float* fn, const float* base,
                                                     const float* scale, float* F, float* mix, float* xc) {
    constexpr unsigned n = kHc * Plan::hidden;
    __shared__ float s[256];
    __shared__ float z[kHcMix];
    __shared__ float m[kHcMix];
    const unsigned r = blockIdx.x, l = threadIdx.x;
    const float* Xr = X + static_cast<std::size_t>(r) * n;
    float* Fr = F + static_cast<std::size_t>(r) * n;
    float a = 0.0F;
    for (unsigned i = l; i < n; i += 256) a = __fmaf_rn(Xr[i], Xr[i], a);
    const float ss = lds_tree<256>(s, a);
    const float rr = inv_sqrt(ss / static_cast<float>(n) + Plan::norm_epsilon);
    for (unsigned i = l; i < n; i += 256) Fr[i] = Xr[i] * rr;
    __syncthreads();
    if (l < kHcMix) {  // 24 chains over the normalized streams (each lane reads the F values it did not write: the
                       // __syncthreads above orders global writes within the block)
        float acc = 0.0F;
        const float* row = fn + static_cast<std::size_t>(l) * n;
        for (unsigned i = 0; i < n; ++i) acc = __fmaf_rn(Fr[i], row[i], acc);
        z[l] = acc;
    }
    __syncthreads();
    hc_mix_finish<Plan>(z, m, base, scale, Xr, mix, xc, r, l);
}

// hc_pre_kernel with the 24 chains fed from shared memory: all 256 threads stage F (recomputed as
// Xr[i]*rr, the value F holds) and the 24 rows in 256-column chunks, the next chunk in registers
// while lanes 0..23 run the same ascending __fmaf_rn chains. Every value is hc_pre_kernel's. V4 (row-kernels
// round 2, and the 2-4 row verify): rows padded to 260 floats, four operands per shared-memory read.
template <class Plan, bool V4>
__global__ __launch_bounds__(256) void hc_pre_staged(const float* X, const float* fn, const float* base,
                                                     const float* scale, float* F, float* mix, float* xc) {
    constexpr unsigned n = kHc * Plan::hidden, C = 256;
    __shared__ float s[256];
    __shared__ float z[kHcMix];
    __shared__ float m[kHcMix];
    __shared__ __align__(16) float sf[C];
    __shared__ __align__(16) float srow[kHcMix][V4 ? C + 4 : C + 1];  // V4 stride 260: 16-byte reads, conflict-free per quarter warp
    const unsigned r = blockIdx.x, l = threadIdx.x;
    const float* Xr = X + static_cast<std::size_t>(r) * n;
    float* Fr = F + static_cast<std::size_t>(r) * n;
    float a = 0.0F;
    for (unsigned i = l; i < n; i += 256) a = __fmaf_rn(Xr[i], Xr[i], a);
    const float ss = lds_tree<256>(s, a);
    const float rr = inv_sqrt(ss / static_cast<float>(n) + Plan::norm_epsilon);
    for (unsigned i = l; i < n; i += 256) Fr[i] = Xr[i] * rr;
    float pf = Xr[l] * rr, pr[kHcMix];
#pragma unroll
    for (unsigned q = 0; q < kHcMix; ++q) pr[q] = fn[static_cast<std::size_t>(q) * n + l];
    float acc = 0.0F;
    for (unsigned c = 0; c < n; c += C) {
        sf[l] = pf;
#pragma unroll
        for (unsigned q = 0; q < kHcMix; ++q) srow[q][l] = pr[q];
        __syncthreads();
        if (c + C < n) {
            pf = Xr[c + C + l] * rr;
#pragma unroll
            for (unsigned q = 0; q < kHcMix; ++q) pr[q] = fn[static_cast<std::size_t>(q) * n + c + C + l];
        }
        if (l < kHcMix) {  // the same ascending chain
            if constexpr (V4) {
                const float4* f4 = reinterpret_cast<const float4*>(sf);
                const float4* w4 = reinterpret_cast<const float4*>(srow[l]);
#pragma unroll 8
                for (unsigned i = 0; i < C / 4; ++i) {
                    const float4 f = f4[i], w = w4[i];
                    acc = __fmaf_rn(f.x, w.x, acc); acc = __fmaf_rn(f.y, w.y, acc);
                    acc = __fmaf_rn(f.z, w.z, acc); acc = __fmaf_rn(f.w, w.w, acc);
                }
            } else {
#pragma unroll 16
                for (unsigned i = 0; i < C; ++i) acc = __fmaf_rn(sf[i], srow[l][i], acc);
            }
        }
        __syncthreads();
    }
    if (l < kHcMix) z[l] = acc;
    __syncthreads();
    hc_mix_finish<Plan>(z, m, base, scale, Xr, mix, xc, r, l);
}

template <class Plan>
__global__ void hc_expand_kernel(const float* X, const float* mix, const float* y, float* Xo, unsigned* flag, unsigned flag_stride) {
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= Plan::hidden) return;
    if (flag) flag += static_cast<std::size_t>(r) * flag_stride;  // stride 0: one flag for the call; 1: per-row flags (spec)
    const float* m = mix + static_cast<std::size_t>(r) * kHcMix;
    const float* Xr = X + static_cast<std::size_t>(r) * kHc * Plan::hidden;
    const float yd = y[static_cast<std::size_t>(r) * Plan::hidden + d];
    for (unsigned i = 0; i < kHc; ++i) {
        const float v = ::strix::core::hc::packed_expand(m, Xr, yd, i, d, Plan::hidden);
        if (flag && !isfinite(v)) atomicOr(flag, 1u);
        Xo[static_cast<std::size_t>(r) * kHc * Plan::hidden + i * Plan::hidden + d] = v;
    }
}

template <class Plan>
__global__ void hc_final_kernel(const float* X, float* h) {
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= Plan::hidden) return;
    const float* Xr = X + static_cast<std::size_t>(r) * kHc * Plan::hidden;
    h[static_cast<std::size_t>(r) * Plan::hidden + d] = ::strix::core::hc::packed_sum(Xr[d], Xr[Plan::hidden + d], Xr[2 * Plan::hidden + d], Xr[3 * Plan::hidden + d]) * 0.25F;
}


}  // namespace strix::cuda::core::hc_serial
