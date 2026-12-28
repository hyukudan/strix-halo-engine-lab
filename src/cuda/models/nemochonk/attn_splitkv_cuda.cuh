#pragma once
// Vectorized, deterministic Split-KV decode attention + online-softmax merge kernels for CUDA
// (d == 256, E4M3 KV cache) tuned for wide NVIDIA GPUs (RTX PRO 6000 Blackwell, 188 SMs).
//
// Key optimizations vs scalar online_e4m3_256:
//   - uint2 (LDG.E.64) coalesced K/V loads (1 load/warp for each 256B row instead of 8x LDG.U8).
//   - Single K scale & V scale hoisted per lane (half = lane >> 4; lanes 0..15 / 16..31).
//   - Hardware FP8 decode via cvt.rn.f16x2.e4m3x2 + __half22float2 on SM89+ / Blackwell.
//   - V global load issued before K warp reduction & expf to overlap latency.
//   - Drops redundant __shfl_sync(dot, 0) after 5-step XOR butterfly reduction.
//   - kDefaultSplits = 64 (16 heads x 64 splits = 1024 CTAs) for smooth wave balance across 188 SMs.
//   - Static grid, reads *d_pos0 on device -> CUDA-Graph capture safe & deterministic.

#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::attn_splitkv {

inline constexpr unsigned kHeadDim = 256U;
inline constexpr unsigned kWarpsPerBlock = 8U;
inline constexpr unsigned kThreadsPerBlock = 256U;
inline constexpr unsigned kDefaultSplits = 64U;
inline constexpr unsigned kMaxSplits = 64U;

__device__ __forceinline__ void decode_e4m3x2(std::uint16_t raw2, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half2 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(reinterpret_cast<std::uint32_t&>(h2)) : "h"(raw2));
    const float2 f = __half22float2(h2);
    f0 = f.x;
    f1 = f.y;
#else
    namespace sf = ::strix::weight::scalar_float;
    f0 = sf::e4m3(static_cast<std::uint8_t>(raw2 & 0xffU));
    f1 = sf::e4m3(static_cast<std::uint8_t>(raw2 >> 8U));
#endif
}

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
        reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    __shared__ float s_m[kWarpsPerBlock];
    __shared__ float s_l[kWarpsPerBlock];
    __shared__ float s_o[kWarpsPerBlock][kHeadDim];

    const float* q = q_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q + lane * 8U));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q + lane * 8U + 4U));
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float ov[8]{};

    const float inv_sqrt_d = 0.0625f;
    float m_max = -sf::u2f(0x7f800000U);
    float l_sum = 0.0f;

    for (unsigned t = t_begin + wid; t < t_end; t += kWarpsPerBlock) {
        // Issue both K and V 64-bit loads + scales upfront to overlap V latency with K reduction & expf.
        const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(kv + size_t(t) * 512U) + lane);
        const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(kv + size_t(t) * 512U + 256U) + lane);
        const float k_sc = __ldg(kv_scales + size_t(t) * 4U + half);
        const float v_sc = __ldg(kv_scales + size_t(t) * 4U + 2U + half);

        const std::uint16_t* kp = reinterpret_cast<const std::uint16_t*>(&k_u2);
        float dot = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a, b;
            decode_e4m3x2(kp[p], a, b);
            dot = fmaf(qv[p * 2], a, dot);
            dot = fmaf(qv[p * 2 + 1], b, dot);
        }
        dot *= k_sc;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffU, dot, offset);
        }
        const float score = dot * inv_sqrt_d;
        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float beta = __expf(score - new_max);
        const float bs = beta * v_sc;

        const std::uint16_t* vp = reinterpret_cast<const std::uint16_t*>(&v_u2);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a, b;
            decode_e4m3x2(vp[p], a, b);
            ov[p * 2] = fmaf(bs, a, ov[p * 2] * alpha);
            ov[p * 2 + 1] = fmaf(bs, b, ov[p * 2 + 1] * alpha);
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

// MQA-grouped Split-KV kernel: G=4 query heads share 1 CTA and 1 K/V load (4x fewer KV loads).
// Grid:  dim3(attn_heads / 4, num_splits, T)
// Block: 256 threads (8 warps of 32 lanes; each lane owns 8 contiguous dims: lane*8 + 0..7)
// Writes the exact same partial_m/partial_l/partial_o layout as attn_splitkv_d256_kernel so
// attn_splitkv_merge_d256_kernel remains unchanged.
template <int = 0>
__global__ __launch_bounds__(kThreadsPerBlock) void attn_splitkv_mqa_g4_d256_kernel(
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

    constexpr unsigned kG = 4U;
    const unsigned h0 = blockIdx.x * kG;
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

    if (t_begin >= t_end) {
#pragma unroll
        for (unsigned g = 0U; g < kG; ++g) {
            const size_t ml_idx = (size_t(tok) * attn_heads + (h0 + g)) * num_splits + s;
            const size_t o_base = ml_idx * kHeadDim;
            if (tid == 0U) {
                partial_m[ml_idx] = -sf::u2f(0x7f800000U);
                partial_l[ml_idx] = 0.0f;
            }
            if (wid == 0U) {
                reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
                reinterpret_cast<float4*>(partial_o + o_base + lane * 8U)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        return;
    }

    __shared__ float s_m[kG][kWarpsPerBlock];
    __shared__ float s_l[kG][kWarpsPerBlock];
    __shared__ float s_o[kG][kWarpsPerBlock][kHeadDim];

    float qv[kG][8];
    float ov[kG][8]{};
    float m_max[kG];
    float l_sum[kG];
#pragma unroll
    for (unsigned g = 0U; g < kG; ++g) {
        const float* q = q_b + size_t(tok) * attn_heads * kHeadDim + (h0 + g) * kHeadDim;
        const float4 q0 = __ldg(reinterpret_cast<const float4*>(q + lane * 8U));
        const float4 q1 = __ldg(reinterpret_cast<const float4*>(q + lane * 8U + 4U));
        qv[g][0] = q0.x;
        qv[g][1] = q0.y;
        qv[g][2] = q0.z;
        qv[g][3] = q0.w;
        qv[g][4] = q1.x;
        qv[g][5] = q1.y;
        qv[g][6] = q1.z;
        qv[g][7] = q1.w;
        m_max[g] = -sf::u2f(0x7f800000U);
        l_sum[g] = 0.0f;
    }

    const float inv_sqrt_d = 0.0625f;

    for (unsigned t = t_begin + wid; t < t_end; t += kWarpsPerBlock) {
        // Issue both K and V 64-bit loads + scales upfront to overlap V latency with K reduction & expf.
        const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(kv + size_t(t) * 512U) + lane);
        const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(kv + size_t(t) * 512U + 256U) + lane);
        const float k_sc = __ldg(kv_scales + size_t(t) * 4U + half);
        const float v_sc = __ldg(kv_scales + size_t(t) * 4U + 2U + half);

        const std::uint16_t* kp = reinterpret_cast<const std::uint16_t*>(&k_u2);
        float dot[kG] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a, b;
            decode_e4m3x2(kp[p], a, b);
#pragma unroll
            for (unsigned g = 0U; g < kG; ++g) {
                dot[g] = fmaf(qv[g][p * 2], a, dot[g]);
                dot[g] = fmaf(qv[g][p * 2 + 1], b, dot[g]);
            }
        }
#pragma unroll
        for (unsigned g = 0U; g < kG; ++g) {
            dot[g] *= k_sc;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot[g] += __shfl_xor_sync(0xffffffffU, dot[g], offset);
            }
        }

        float alpha[kG];
        float bs[kG];
#pragma unroll
        for (unsigned g = 0U; g < kG; ++g) {
            const float score = dot[g] * inv_sqrt_d;
            const float new_max = fmaxf(m_max[g], score);
            alpha[g] = __expf(m_max[g] - new_max);
            const float beta = __expf(score - new_max);
            bs[g] = beta * v_sc;
            l_sum[g] = fmaf(l_sum[g], alpha[g], beta);
            m_max[g] = new_max;
        }

        const std::uint16_t* vp = reinterpret_cast<const std::uint16_t*>(&v_u2);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a, b;
            decode_e4m3x2(vp[p], a, b);
#pragma unroll
            for (unsigned g = 0U; g < kG; ++g) {
                ov[g][p * 2] = fmaf(bs[g], a, ov[g][p * 2] * alpha[g]);
                ov[g][p * 2 + 1] = fmaf(bs[g], b, ov[g][p * 2 + 1] * alpha[g]);
            }
        }
    }

    if (lane == 0U) {
#pragma unroll
        for (unsigned g = 0U; g < kG; ++g) {
            s_m[g][wid] = m_max[g];
            s_l[g][wid] = l_sum[g];
        }
    }
#pragma unroll
    for (unsigned g = 0U; g < kG; ++g) {
#pragma unroll
        for (int k = 0; k < 8; ++k) s_o[g][wid][lane * 8U + k] = ov[g][k];
    }
    __syncthreads();

    // Warps 0..3 merge one query head each in deterministic ascending warp order (0..7).
    if (wid < kG) {
        const unsigned g = wid;
        const size_t ml_idx = (size_t(tok) * attn_heads + (h0 + g)) * num_splits + s;
        const size_t o_base = ml_idx * kHeadDim;
        float gm = -sf::u2f(0x7f800000U);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[g][w] > 0.0f) gm = fmaxf(gm, s_m[g][w]);
        }
        float gl = 0.0f;
        float go[8]{};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[g][w] > 0.0f) {
                const float sc = __expf(s_m[g][w] - gm);
                gl += s_l[g][w] * sc;
#pragma unroll
                for (int k = 0; k < 8; ++k) go[k] = fmaf(s_o[g][w][lane * 8U + k], sc, go[k]);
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
    cudaStream_t stream) {
    if (num_splits == 0U) num_splits = kDefaultSplits;
    if (num_splits > kMaxSplits) num_splits = kMaxSplits;
    if ((attn_heads % 4U) == 0U) {
        attn_splitkv_mqa_g4_d256_kernel<0><<<dim3(attn_heads / 4U, num_splits, T), kThreadsPerBlock, 0, stream>>>(
            kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    } else {
        attn_splitkv_d256_kernel<0><<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
            kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    }
    attn_splitkv_merge_d256_kernel<0><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
        partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
}

}  // namespace strix::cuda::core::attn_splitkv
