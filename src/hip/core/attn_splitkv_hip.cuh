#pragma once
// Vectorized, deterministic Split-KV decode attention + online-softmax merge kernels for HIP
// (d == 256, E4M3 KV cache).
//
// Designed for gfx1151 (wave32) decode where launching only 1 CTA per head (8 or 16 CTAs on TP2/TP1)
// underfills the GPU as context grows. Splits the KV range [0, n) into deterministic contiguous
// segments, merges warps 0..7 in ascending order per split, and merges splits 0..num_splits-1 in
// ascending order in a second kernel so repeated runs are bit-for-bit reproducible.
//
// Key optimizations vs scalar online_e4m3_256:
//   - uint2 (8B/lane) coalesced K/V loads with hoisted k_sc/v_sc per lane (half = lane >> 4).
//   - V load issued before K warp reduction & __expf to overlap latency.
//   - Drops redundant __shfl(dot, 0, 32) after 5-step XOR butterfly reduction.
//   - Clean per-byte sf::e4m3 decode (no CUDA-only PTX).
//   - Caches partial_m/partial_l in LDS inside merge kernel so they are read once.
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
inline constexpr unsigned kDefaultSplits = 32U;
inline constexpr unsigned kMaxSplits = 32U;

// Stage 1: Compute per-split online softmax state (m, l, o[256]) for one (head, split, token).
// Grid:  dim3(attn_heads, num_splits, T)
// Block: 256 threads (8 warps of 32 lanes; each lane owns 8 contiguous dims: lane*8 + 0..7)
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
    const unsigned half = lane >> 4;  // 0: cols 0..127, 1: cols 128..255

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
        if (wid == 0U) {
            reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }

    __shared__ float s_m[kWarpsPerBlock];
    __shared__ float s_l[kWarpsPerBlock];
    __shared__ float s_o[kWarpsPerBlock][kHeadDim];

    const float* q = q_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;
    const float4 q0 = *reinterpret_cast<const float4*>(q + lane * 8U);
    const float4 q1 = *reinterpret_cast<const float4*>(q + lane * 8U + 4U);
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float ov[8]{};

    const float inv_sqrt_d = 0.0625f;
    float m_max = -sf::u2f(0x7f800000U);
    float l_sum = 0.0f;

    for (unsigned t = t_begin + wid; t < t_end; t += kWarpsPerBlock) {
        // Issue both K and V 64-bit loads + scales upfront to overlap V latency with K reduction & __expf.
        const uint2 k_u2 = *(reinterpret_cast<const uint2*>(kv + size_t(t) * 512U) + lane);
        const uint2 v_u2 = *(reinterpret_cast<const uint2*>(kv + size_t(t) * 512U + 256U) + lane);
        const float k_sc = kv_scales[size_t(t) * 4U + half];
        const float v_sc = kv_scales[size_t(t) * 4U + 2U + half];

        const std::uint8_t* kp = reinterpret_cast<const std::uint8_t*>(&k_u2);
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot = fmaf(qv[k], sf::e4m3(kp[k]), dot);
        }
        dot *= k_sc;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor(dot, offset, 32);
        }
        const float score = dot * inv_sqrt_d;
        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float beta = __expf(score - new_max);
        const float bs = beta * v_sc;

        const std::uint8_t* vp = reinterpret_cast<const std::uint8_t*>(&v_u2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov[k] = fmaf(bs, sf::e4m3(vp[k]), ov[k] * alpha);
        }
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = new_max;
    }

    if (lane == 0U) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) s_o[wid][lane * 8U + k] = ov[k];
    __syncthreads();

    if (wid == 0U) {
        float gm = -sf::u2f(0x7f800000U);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
        }
        float gl = 0.0f;
        float go[8]{};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = __expf(s_m[w] - gm);
                gl += s_l[w] * sc;
#pragma unroll
                for (int k = 0; k < 8; ++k) go[k] = fmaf(s_o[w][lane * 8U + k], sc, go[k]);
            }
        }
        if (lane == 0U) {
            partial_m[ml_idx] = gm;
            partial_l[ml_idx] = gl;
        }
        reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[0] = make_float4(go[0], go[1], go[2], go[3]);
        reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[1] = make_float4(go[4], go[5], go[6], go[7]);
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

    __shared__ float sm[kMaxSplits];
    __shared__ float sl[kMaxSplits];

    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    const unsigned col = threadIdx.x;

    const size_t ml_base = (size_t(tok) * attn_heads + h) * num_splits;
    const size_t o_base = ml_base * kHeadDim;

    if (col < num_splits) {
        sm[col] = partial_m[ml_base + col];
        sl[col] = partial_l[ml_base + col];
    }
    __syncthreads();

    float gm = -sf::u2f(0x7f800000U);
    for (unsigned s = 0U; s < num_splits; ++s) {
        if (sl[s] > 0.0f) gm = fmaxf(gm, sm[s]);
    }

    float gl = 0.0f;
    float go = 0.0f;
    for (unsigned s = 0U; s < num_splits; ++s) {
        const float ls = sl[s];
        if (ls > 0.0f) {
            const float sc = __expf(sm[s] - gm);
            gl += ls * sc;
            go = fmaf(partial_o[o_base + size_t(s) * kHeadDim + col], sc, go);
        }
    }

    float* out = out_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;
    out[col] = go / gl;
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
