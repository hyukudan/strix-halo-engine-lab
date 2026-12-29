#pragma once
#include "attn_core/alpha_skip_pv_share.hpp"
#include "strix/env_flags.hpp"
#include "strix/attn/splitkv_schedule.hpp"
#include <type_traits>
#include "strix/weight/formats/scalar_float.hpp"
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#elif defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/hip_wave32_dpp.hpp"
#endif

namespace strix::attn_core::split_decode {
namespace vec {
__device__ __forceinline__ void decode_e4m3x2(std::uint16_t raw2, float& f0, float& f1);
}

// Pair adjacent iterations, not adjacent columns: preserve the legacy lane reduction.
__device__ __forceinline__ void load_e4m3_pair_256(const std::uint8_t* p, float& a, float& b) {
    namespace sf = ::strix::weight::scalar_float;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned lo = __ldcs(p), hi = __ldcs(p + 32);
    vec::decode_e4m3x2(static_cast<std::uint16_t>(lo | (hi << 8)), a, b);
    // Hardware conversion can canonicalize NaNs. Match sf::e4m3 including sign.
    if ((lo & 127U) == 127U) a = sf::u2f(0x7fc00000U | ((lo & 128U) << 24));
    if ((hi & 127U) == 127U) b = sf::u2f(0x7fc00000U | ((hi & 128U) << 24));
#else
    a = sf::e4m3(p[0]);
    b = sf::e4m3(p[32]);
#endif
}

// One 256-thread block per local query head. Interleaved K,V rows have
// two scales each. The contiguous split schedule uses XOR and exports
// unnormalized partials. The whole-row schedule uses down + broadcast.
template<bool Partial, bool AlphaSkip = false>
__device__ __forceinline__ void online_e4m3_256(
    const std::uint8_t* __restrict__ kv, const float* __restrict__ kv_scales,
    const float* __restrict__ q, float* __restrict__ out,
    unsigned begin, unsigned end, float inv_sqrt_d,
    float* __restrict__ s_m, float* __restrict__ s_l, float (* __restrict__ s_o)[256],
    float* __restrict__ maximum = nullptr, float* __restrict__ mass = nullptr) {
    namespace sf = ::strix::weight::scalar_float;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    float qv[8], ov[8]{};
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];
    float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f;
    for (unsigned t = begin + wid; t < end; t += 8U) {
        const std::uint8_t *k_row = kv + size_t(t) * 512U;
        const float *k_sc = kv_scales + size_t(t) * 4U;
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const unsigned col = lane + k * 32U;
            float a, b;
            load_e4m3_pair_256(k_row + col, a, b);
            dot = fmaf(qv[k], a * k_sc[col >> 7], dot);
            dot = fmaf(qv[k + 1], b * k_sc[col >> 7], dot);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#ifdef __HIPCC__
            if constexpr (Partial) dot += __shfl_xor(dot, offset, 32);
            else dot += __shfl_down(dot, offset, 32);
#else
            if constexpr (Partial) dot += __shfl_xor_sync(0xffffffffU, dot, offset);
            else dot += __shfl_down_sync(0xffffffffU, dot, offset);
#endif
        }
#ifdef __HIPCC__
        const float score = __shfl(dot, 0, 32) * inv_sqrt_d;
#else
        const float score = __shfl_sync(0xffffffffU, dot, 0) * inv_sqrt_d;
#endif
        const float new_max = fmaxf(m_max, score);
        // The broadcast score makes this uniform. Keep the original max (including
        // signed zero) and arithmetic for exceptional scores and empty prefixes.
        float alpha;
        if constexpr (AlphaSkip) {
            const bool skip = alpha_skip_pv::can_skip_alpha(m_max, score);
            alpha = skip ? 1.f : expf(m_max - new_max);
        } else {
            alpha = expf(m_max - new_max);
        }
        const float beta = expf(score - new_max);
        const std::uint8_t *v_row = kv + (size_t(t) * 2U + 1U) * 256U;
        const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * 2U;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const unsigned col = lane + k * 32U;
            float a, b;
            load_e4m3_pair_256(v_row + col, a, b);
            ov[k] = ov[k] * alpha + beta * (a * v_sc[col >> 7]);
            ov[k + 1] = ov[k + 1] * alpha + beta * (b * v_sc[col >> 7]);
        }
        l_sum = l_sum * alpha + beta;
        m_max = new_max;
    }
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
    for (int k = 0; k < 8; ++k) s_o[wid][lane + k * 32U] = ov[k];
    __syncthreads();
    if (wid == 0) {
        float gm = -sf::u2f(0x7f800000U);
        for (int w = 0; w < 8; ++w) {
            if (!Partial || s_l[w] > 0.f) gm = fmaxf(gm, s_m[w]);
        }
        float gl = 0.f;
        float go[8]{};
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.f) {
                const float sc = __expf(s_m[w] - gm);
                gl += s_l[w] * sc;
#pragma unroll
                for (int k = 0; k < 8; ++k) go[k] = fmaf(s_o[w][lane + k * 32U], sc, go[k]);
            }
        }
        if constexpr (Partial) {
            if (!lane) {
                *maximum = gm;
                *mass = gl;
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) out[lane + k * 32U] = Partial ? go[k] : go[k] / gl;
    }
}

template<bool Partial, bool AlphaSkip = false>
__device__ __forceinline__ void online_e4m3_256(
    const std::uint8_t* __restrict__ kv, const float* __restrict__ kv_scales,
    const float* __restrict__ q, float* __restrict__ out,
    unsigned begin, unsigned end, float inv_sqrt_d,
    float* __restrict__ maximum = nullptr, float* __restrict__ mass = nullptr) {
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    online_e4m3_256<Partial, AlphaSkip>(kv, kv_scales, q, out, begin, end, inv_sqrt_d, s_m, s_l, s_o, maximum, mass);
}

inline constexpr unsigned kHeadDim = 256U;
inline constexpr unsigned kWarpsPerBlock = 8U;
inline constexpr unsigned kThreadsPerBlock = 256U;
inline constexpr unsigned kDefaultSplits = 16U;
inline constexpr unsigned kMaxSplits = 32U;

// Stage 1: Compute per-split online softmax state (m, l, o[256]) for one (head, split, token).
// Grid:  dim3(attn_heads, num_splits, T)
// Block: 256 threads (8 warps of 32 lanes; each lane owns 8 dims: lane + 32*k, k=0..7)
template <bool AlphaSkip>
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

    static_assert(kThreadsPerBlock == 256 && kWarpsPerBlock == 8 && kHeadDim == 256);
    const float* q = q_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;
    strix::attn_core::split_decode::online_e4m3_256<true, AlphaSkip>(
        kv, kv_scales, q, partial_o + o_base, t_begin, t_end, 0.0625f,
        partial_m + ml_idx, partial_l + ml_idx);
}

// Stage 2: Deterministic ascending split merge (s = 0..num_splits-1) for online softmax.
// Grid:  dim3(attn_heads, T)
// Block: 256 threads (1 thread per head dimension col = threadIdx.x)
template <unsigned MaxSplits, bool Share>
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

    // One producer per split. Share only the coefficient so each column
    // retains its ascending FP32 mass and numerator accumulation.
    __shared__ float coeff[MaxSplits];
    if constexpr (Share) {
        static_assert(MaxSplits <= kThreadsPerBlock);
        if (col < num_splits && partial_l[ml_base + col] > 0.0f)
            coeff[col] = expf(partial_m[ml_base + col] - gm);
        __syncthreads();
    }

    float gl = 0.0f;
    float go = 0.0f;
    for (unsigned s = 0U; s < num_splits; ++s) {
        const float ls = partial_l[ml_base + s];
        if (ls > 0.0f) {
            const float sc = Share ? coeff[s] : expf(partial_m[ml_base + s] - gm);
            gl += ls * sc;
            go = fmaf(partial_o[o_base + size_t(s) * kHeadDim + col], sc, go);
        }
    }

    float* out = out_b + size_t(tok) * attn_heads * kHeadDim + h * kHeadDim;
    out[col] = go / gl;
}

template <typename Stream>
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
    Stream stream) {
    if (num_splits == 0U) num_splits = kDefaultSplits;
    if (num_splits > kMaxSplits) num_splits = kMaxSplits;
    if (envcfg::attn_alpha_skip()) {
        attn_splitkv_d256_kernel<true><<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
            kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    } else {
        attn_splitkv_d256_kernel<false><<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
            kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    }
    if (envcfg::attn_split_merge_share()) {
        attn_splitkv_merge_d256_kernel<kMaxSplits, true><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
            partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
    } else {
        attn_splitkv_merge_d256_kernel<kMaxSplits, false><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
            partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
    }
}

// ============================================================================
// Consolidated vectorized Split-KV + MQA-G4 decode attention (d == 256, E4M3)
// Shared across CUDA (hw cvt.rn.f16x2.e4m3x2 on SM89+ / LDG.E.64) and HIP
// (sf::e4m3 decode / wave32 XOR butterfly).
//
// Key properties:
//   - uint2 (8B/lane) coalesced K/V loads with hoisted k_sc/v_sc (half = lane >> 4).
//   - V global load issued before K warp reduction & __expf to overlap latency.
//   - Drops redundant broadcast shuffle after 5-step XOR butterfly reduction.
//   - Deterministic ascending warp merge (0..7) in LDS/SMEM per split.
//   - Deterministic ascending split merge (0..num_splits-1) with sm/sl in LDS/SMEM.
//   - MQA-G4 shares 1 K/V load across 4 query heads (4x fewer KV loads).
//   - Static grid, reads *d_pos0 on device -> CUDA/HIP graph capture-safe.
// ============================================================================
namespace vec {

inline constexpr unsigned kHeadDim = 256U;
inline constexpr unsigned kWarpsPerBlock = 8U;
inline constexpr unsigned kThreadsPerBlock = 256U;
inline constexpr unsigned kMqaGroup = 4U;

__device__ __forceinline__ float ldg_f1(const float* p) {
#if defined(__CUDACC__)
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float4 ldg_f4(const float* p) {
#if defined(__CUDACC__)
    return __ldg(reinterpret_cast<const float4*>(p));
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ uint2 ldg_u2(const uint2* p) {
#if defined(__CUDACC__)
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float shfl_xor_f32(float v, int offset) {
#if defined(__HIPCC__)
    return ::strix::hip_wave32_dpp::xor32(v, offset);
#else
    return __shfl_xor_sync(0xffffffffU, v, offset);
#endif
}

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

// Stage 1 (single query head per CTA): compute per-split online softmax state (m, l, o[256]).
// Grid:  dim3(attn_heads, num_splits, T)
// Block: 256 threads (8 warps of 32 lanes; each lane owns 8 contiguous dims: lane*8 + 0..7)
template <int = 0, bool PerSlotPos = false, bool Verify2 = false>
__global__ __launch_bounds__(kThreadsPerBlock) void attn_splitkv_d256_kernel(
    const std::uint8_t* __restrict__ kv,
    const float* __restrict__ kv_scales,
    const float* __restrict__ q_b,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const unsigned* __restrict__ d_pos0,
    unsigned attn_heads,
    unsigned num_splits,
    size_t kv_stride = 0,
    size_t kv_sc_stride = 0) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned h = blockIdx.x;
    const unsigned s = blockIdx.y;
    const unsigned tok = blockIdx.z;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned half = lane >> 4;  // 0: cols 0..127, 1: cols 128..255

    unsigned slot = 0U;
    unsigned n;
    if constexpr (PerSlotPos) {
        if constexpr (Verify2) {
            slot = tok >> 1U;
            n = d_pos0[slot] + (tok & 1U) + 1U;
        } else {
            slot = tok;
            n = d_pos0[slot] + 1U;
        }
    } else {
        n = *d_pos0 + tok + 1U;
    }
    const std::uint8_t* kv_slot = kv + size_t(slot) * kv_stride;
    const float* kv_sc_slot = kv_scales + size_t(slot) * kv_sc_stride;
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
    const float4 q0 = ldg_f4(q + lane * 8U);
    const float4 q1 = ldg_f4(q + lane * 8U + 4U);
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float ov[8]{};

    const float inv_sqrt_d = 0.0625f;
    float m_max = -sf::u2f(0x7f800000U);
    float l_sum = 0.0f;

    for (unsigned t = t_begin + wid; t < t_end; t += kWarpsPerBlock) {
        const uint2 k_u2 = ldg_u2(reinterpret_cast<const uint2*>(kv_slot + size_t(t) * 512U) + lane);
        const uint2 v_u2 = ldg_u2(reinterpret_cast<const uint2*>(kv_slot + size_t(t) * 512U + 256U) + lane);
        const float k_sc = ldg_f1(kv_sc_slot + size_t(t) * 4U + half);
        const float v_sc = ldg_f1(kv_sc_slot + size_t(t) * 4U + 2U + half);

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
            dot += shfl_xor_f32(dot, offset);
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
    for (int k = 0; k < 8; ++k) s_o[wid][k * 32U + lane] = ov[k];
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
                for (int k = 0; k < 8; ++k) go[k] = fmaf(s_o[w][k * 32U + lane], sc, go[k]);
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

// Stage 1 (MQA-G4): 4 query heads share 1 CTA and 1 K/V load (4x fewer KV loads).
// Grid:  dim3(attn_heads / 4, num_splits, T)
// Block: 256 threads (8 warps of 32 lanes; each lane owns 8 contiguous dims: lane*8 + 0..7)
template <int = 0, bool PerSlotPos = false, bool Verify2 = false, bool Adaptive = false>
__global__ __launch_bounds__(kThreadsPerBlock) void attn_splitkv_mqa_g4_d256_kernel(
    const std::uint8_t* __restrict__ kv,
    const float* __restrict__ kv_scales,
    const float* __restrict__ q_b,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const unsigned* __restrict__ d_pos0,
    unsigned attn_heads,
    unsigned num_splits,
    size_t kv_stride = 0,
    size_t kv_sc_stride = 0) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned h0 = blockIdx.x * kMqaGroup;
    const unsigned s = blockIdx.y;
    const unsigned tok = blockIdx.z;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned half = lane >> 4;  // 0: cols 0..127, 1: cols 128..255

    unsigned slot = 0U;
    unsigned n;
    if constexpr (PerSlotPos) {
        if constexpr (Verify2) {
            slot = tok >> 1U;
            n = d_pos0[slot] + (tok & 1U) + 1U;
        } else {
            slot = tok;
            n = d_pos0[slot] + 1U;
        }
    } else {
        n = *d_pos0 + tok + 1U;
    }
    const std::uint8_t* kv_slot = kv + size_t(slot) * kv_stride;
    const float* kv_sc_slot = kv_scales + size_t(slot) * kv_sc_stride;
    if constexpr (Adaptive) {
        static_assert(!PerSlotPos);
        num_splits = attn::decode_splits(n);
        if (s >= num_splits) return;
    }
    const unsigned chunk = (n + num_splits - 1U) / num_splits;
    const unsigned t_begin = s * chunk;
    const unsigned t_end = (t_begin + chunk < n) ? (t_begin + chunk) : n;

    if (t_begin >= t_end) {
#pragma unroll
        for (unsigned g = 0U; g < kMqaGroup; ++g) {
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

    __shared__ float s_m[kMqaGroup][kWarpsPerBlock];
    __shared__ float s_l[kMqaGroup][kWarpsPerBlock];
    __shared__ float s_o[kMqaGroup][kWarpsPerBlock][kHeadDim];

    float qv[kMqaGroup][8];
    float ov[kMqaGroup][8]{};
    float m_max[kMqaGroup];
    float l_sum[kMqaGroup];
#pragma unroll
    for (unsigned g = 0U; g < kMqaGroup; ++g) {
        const float* q = q_b + size_t(tok) * attn_heads * kHeadDim + (h0 + g) * kHeadDim;
        const float4 q0 = ldg_f4(q + lane * 8U);
        const float4 q1 = ldg_f4(q + lane * 8U + 4U);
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
        const uint2 k_u2 = ldg_u2(reinterpret_cast<const uint2*>(kv_slot + size_t(t) * 512U) + lane);
        const uint2 v_u2 = ldg_u2(reinterpret_cast<const uint2*>(kv_slot + size_t(t) * 512U + 256U) + lane);
        const float k_sc = ldg_f1(kv_sc_slot + size_t(t) * 4U + half);
        const float v_sc = ldg_f1(kv_sc_slot + size_t(t) * 4U + 2U + half);

        const std::uint16_t* kp = reinterpret_cast<const std::uint16_t*>(&k_u2);
        float dot[kMqaGroup] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a, b;
            decode_e4m3x2(kp[p], a, b);
#pragma unroll
            for (unsigned g = 0U; g < kMqaGroup; ++g) {
                dot[g] = fmaf(qv[g][p * 2], a, dot[g]);
                dot[g] = fmaf(qv[g][p * 2 + 1], b, dot[g]);
            }
        }
#pragma unroll
        for (unsigned g = 0U; g < kMqaGroup; ++g) {
            dot[g] *= k_sc;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot[g] += shfl_xor_f32(dot[g], offset);
            }
        }

        float alpha[kMqaGroup];
        float bs[kMqaGroup];
#pragma unroll
        for (unsigned g = 0U; g < kMqaGroup; ++g) {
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
            for (unsigned g = 0U; g < kMqaGroup; ++g) {
                ov[g][p * 2] = fmaf(bs[g], a, ov[g][p * 2] * alpha[g]);
                ov[g][p * 2 + 1] = fmaf(bs[g], b, ov[g][p * 2 + 1] * alpha[g]);
            }
        }
    }

    if (lane == 0U) {
#pragma unroll
        for (unsigned g = 0U; g < kMqaGroup; ++g) {
            s_m[g][wid] = m_max[g];
            s_l[g][wid] = l_sum[g];
        }
    }
#pragma unroll
    for (unsigned g = 0U; g < kMqaGroup; ++g) {
#pragma unroll
        for (int k = 0; k < 8; ++k) s_o[g][wid][k * 32U + lane] = ov[g][k];
    }
    __syncthreads();

    // Warps 0..3 merge one query head each in deterministic ascending warp order (0..7).
    if (wid < kMqaGroup) {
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
                for (int k = 0; k < 8; ++k) go[k] = fmaf(s_o[g][w][k * 32U + lane], sc, go[k]);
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

// Stage 2: Deterministic ascending split merge (s = 0..num_splits-1) with LDS/SMEM staging.
// Grid:  dim3(attn_heads, T)
// Block: 256 threads (1 thread per head dimension col = threadIdx.x)
template <unsigned MaxSplits, typename SplitCount>
__global__ __launch_bounds__(kThreadsPerBlock) void attn_splitkv_merge_d256_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    float* __restrict__ out_b,
    unsigned attn_heads,
    SplitCount count) {
    unsigned num_splits;
    if constexpr (std::is_pointer_v<SplitCount>)
        num_splits = attn::decode_splits(*count + 1U);
    else
        num_splits = count;
    namespace sf = ::strix::weight::scalar_float;

    __shared__ float sm[MaxSplits];
    __shared__ float sl[MaxSplits];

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

#if defined(__CUDACC__) || defined(__HIPCC__)
template <unsigned DefaultSplits, unsigned MaxSplits, typename StreamT>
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
    StreamT stream) {
    if (num_splits == 0U) num_splits = DefaultSplits;
    if (num_splits > MaxSplits) num_splits = MaxSplits;
    if ((attn_heads % kMqaGroup) == 0U) {
        attn_splitkv_mqa_g4_d256_kernel<0><<<dim3(attn_heads / kMqaGroup, num_splits, T), kThreadsPerBlock, 0, stream>>>(
            kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    } else {
        attn_splitkv_d256_kernel<0><<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
            kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    }
    attn_splitkv_merge_d256_kernel<MaxSplits><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
        partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
}

template <unsigned DefaultSplits, unsigned MaxSplits, bool Verify2 = false, typename StreamT>
inline void launch_splitkv_multislot_d256(
    const std::uint8_t* kv,
    const float* kv_scales,
    const float* q_b,
    float* out_b,
    float* partial_m,
    float* partial_l,
    float* partial_o,
    const unsigned* d_pos_slots,
    unsigned attn_heads,
    unsigned T,
    unsigned num_splits,
    size_t kv_stride,
    size_t kv_sc_stride,
    StreamT stream) {
    if (num_splits == 0U) num_splits = DefaultSplits;
    if (num_splits > MaxSplits) num_splits = MaxSplits;
    if ((attn_heads % kMqaGroup) == 0U) {
        attn_splitkv_mqa_g4_d256_kernel<0, true, Verify2>
            <<<dim3(attn_heads / kMqaGroup, num_splits, T), kThreadsPerBlock, 0, stream>>>(
                kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos_slots,
                attn_heads, num_splits, kv_stride, kv_sc_stride);
    } else {
        attn_splitkv_d256_kernel<0, true, Verify2>
            <<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
                kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos_slots,
                attn_heads, num_splits, kv_stride, kv_sc_stride);
    }
    attn_splitkv_merge_d256_kernel<MaxSplits><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
        partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
}
#endif

}  // namespace vec

}  // namespace strix::attn_core::split_decode
