#pragma once
// Deterministic Split-KV decode attention + online-softmax merge kernels for d == 256 (E4M3 KV cache).
//
// Designed for gfx1151 (wave32) decode where launching only 1 CTA per head (8 or 16 CTAs on TP2/TP1)
// underfills the GPU as context grows. Splits the KV range [0, n) into deterministic contiguous
// segments, merges warps 0..7 in ascending order per split, and merges splits 0..num_splits-1 in
// ascending order in a second kernel so repeated runs are bit-for-bit reproducible.
//
// Reads *d_pos0 on device so the launch grid is static and HIP graph capture-safe.

#include "strix/weight/formats/scalar_float.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::hip::core::attn_splitkv {

inline constexpr unsigned kHeadDim = 256U;
inline constexpr unsigned kWarpsPerBlock = 8U;
inline constexpr unsigned kThreadsPerBlock = 256U;
inline constexpr unsigned kDefaultSplits = 16U;
inline constexpr unsigned kMaxSplits = 32U;

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor(v, offset, 32);
    return v;
}

__device__ __forceinline__ float warp_bcast32(float v, int src = 0) {
    return __shfl(v, src, 32);
}

// Stage 1: Compute per-split online softmax state (m, l, o[256]) for one (head, split, token).
// Grid:  dim3(attn_heads, num_splits, T)
// Block: 256 threads (8 warps of 32 lanes; each lane owns 8 dims: lane + 32*k, k=0..7)
template <int = 0>
__global__ __launch_bounds__(kThreadsPerBlock) void attn_splitkv_d256_kernel(
    const std::uint8_t* __restrict__ kv,
    const float* __restrict__ kv_scales,
    const float* __restrict__ q_b,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const unsigned* __restrict__ d_pos0,
    unsigned attn_heads,
    unsigned num_splits) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned h = blockIdx.x;
    const unsigned s = blockIdx.y;
    const unsigned tok = blockIdx.z;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;

    const unsigned n = *d_pos0 + tok + 1U;
    const unsigned chunk = (n + num_splits - 1U) / num_splits;
    const unsigned t_begin = s * chunk;
    const unsigned t_end = (t_begin + chunk < n) ? (t_begin + chunk) : n;

    const size_t ml_idx = (size_t(tok) * attn_heads + h) * num_splits + s;
    const size_t o_base = ml_idx * kHeadDim;

    if (t_begin >= t_end) {
        if (tid == 0U) {
            partial_m[ml_idx] = -sf::u2f(0x7f800000U);
            partial_l[ml_idx] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) partial_o[o_base + lane + k * 32U] = 0.0f;
        return;
    }

    constexpr unsigned kDGroups = (kHeadDim + 127U) >> 7;  // 2
    constexpr float kInvSqrtD = 0.0625f;                    // 1 / sqrt(256)
    const float* q = q_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;

    float qv[8], ov[8]{};
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];

    float m_max = -sf::u2f(0x7f800000U);
    float l_sum = 0.0f;

    for (unsigned t = t_begin + wid; t < t_end; t += kWarpsPerBlock) {
        const std::uint8_t* k_row = kv + size_t(t) * 512U;
        const float* k_sc = kv_scales + size_t(t) * 2U * kDGroups;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned col = lane + k * 32U;
            dot = fmaf(qv[k], sf::e4m3(k_row[col]) * k_sc[col >> 7], dot);
        }
        const float score = warp_bcast32(warp_sum32(dot), 0) * kInvSqrtD;
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float beta = expf(score - new_max);
        const std::uint8_t* v_row = kv + (size_t(t) * 2U + 1U) * kHeadDim;
        const float* v_sc = kv_scales + (size_t(t) * 2U + 1U) * kDGroups;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned col = lane + k * 32U;
            const float v_val = sf::e4m3(v_row[col]) * v_sc[col >> 7];
            ov[k] = ov[k] * alpha + beta * v_val;
        }
        l_sum = l_sum * alpha + beta;
        m_max = new_max;
    }

    __shared__ float s_m[kWarpsPerBlock];
    __shared__ float s_l[kWarpsPerBlock];
    __shared__ float s_o[kWarpsPerBlock][kHeadDim];
    if (lane == 0U) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) s_o[wid][lane + k * 32U] = ov[k];
    __syncthreads();

    // Deterministic ascending warp merge (w = 0..7)
    if (wid == 0U) {
        float gm = -sf::u2f(0x7f800000U);
        for (unsigned w = 0U; w < kWarpsPerBlock; ++w) {
            if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
        }
        float gl = 0.0f;
        float go[8]{};
        for (unsigned w = 0U; w < kWarpsPerBlock; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - gm);
                gl += s_l[w] * sc;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    go[k] = fmaf(s_o[w][lane + k * 32U], sc, go[k]);
                }
            }
        }
        if (lane == 0U) {
            partial_m[ml_idx] = gm;
            partial_l[ml_idx] = gl;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) partial_o[o_base + lane + k * 32U] = go[k];
    }
}

// Stage 2: Deterministic ascending split merge (s = 0..num_splits-1) for online softmax.
// Grid:  dim3(attn_heads, T)
// Block: 256 threads (1 thread per head dimension col = threadIdx.x)
template <int = 0>
__global__ __launch_bounds__(kThreadsPerBlock) void attn_splitkv_merge_d256_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    float* __restrict__ out_b,
    unsigned attn_heads,
    unsigned num_splits) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    const unsigned col = threadIdx.x;

    const size_t ml_base = (size_t(tok) * attn_heads + h) * num_splits;
    const size_t o_base = ml_base * kHeadDim;

    float gm = -sf::u2f(0x7f800000U);
    for (unsigned s = 0U; s < num_splits; ++s) {
        if (partial_l[ml_base + s] > 0.0f) gm = fmaxf(gm, partial_m[ml_base + s]);
    }

    float gl = 0.0f;
    float go = 0.0f;
    for (unsigned s = 0U; s < num_splits; ++s) {
        const float ls = partial_l[ml_base + s];
        if (ls > 0.0f) {
            const float sc = expf(partial_m[ml_base + s] - gm);
            gl += ls * sc;
            go = fmaf(partial_o[o_base + size_t(s) * kHeadDim + col], sc, go);
        }
    }

    float* out = out_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;
    out[col] = (gl > 0.0f) ? (go / gl) : 0.0f;
}

inline void launch_splitkv_d256(
    const std::uint8_t* kv,
    const float* kv_scales,
    const float* q_b,
    float* out_b,
    float* partial_m,
    float* partial_l,
    float* partial_o,
    const unsigned* d_pos0,
    unsigned attn_heads,
    unsigned T,
    unsigned num_splits,
    hipStream_t stream) {
    if (num_splits == 0U) num_splits = kDefaultSplits;
    if (num_splits > kMaxSplits) num_splits = kMaxSplits;
    attn_splitkv_d256_kernel<0><<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
        kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    attn_splitkv_merge_d256_kernel<0><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
        partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
}

}  // namespace strix::hip::core::attn_splitkv
