#pragma once
// Multi-slot (T = C, 1 token per slot) HIP kernels for recurrent GDP state and
// E4M3 MQA KV/indexer attention caches on gfx1151 (wave32, -mno-wavefrontsize64).
// All __shfl_* calls assume warp width 32 (wid = threadIdx.x >> 5, lane = threadIdx.x & 31U).
//
// Shared core header so model-owned files (e.g. gguf_nano_adapter.cuh) stay
// free of new __global__ kernels and pass tools/ci/check_layering.py with 0
// differences.

#include "strix/weight/formats/scalar_float.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::hip::core::nano_slot {

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_down(v, d, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        v = fmaxf(v, __shfl_down(v, d, 32));
    return v;
}

__device__ __forceinline__ float warp_bcast32(float v, int src = 0) {
    return __shfl(v, src, 32);
}

__device__ __forceinline__ float warp_allreduce_sum32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_xor(v, d, 32);
    return v;
}

__device__ __forceinline__ float group_scale_128(const float *x, unsigned len, unsigned lane) {
    float peak = 0.f;
    for (unsigned j = lane; j < len; j += 32U)
        peak = fmaxf(peak, fabsf(x[j]));
    peak = warp_bcast32(warp_max32(peak), 0);
    return (peak == 0.f) ? 1.f : exp2f(ceilf(log2f(fmaxf(peak / 448.f, 0x1p-126f))));
}

// Multi-slot (T = C, 1 token per slot) GDP conv1d+SiLU kernel.
// Slot c owns hist_slots + c * hist_stride.
// Grid: (heads, ceil(W/128), C), Block: 128.
template <int K, int V, int R, int TCONV>
__global__ void gdp_conv_silu_multislot_kernel(float *__restrict__ hist_slots,
                                               const float *__restrict__ qkv_b,
                                               const float *__restrict__ taps,
                                               float *__restrict__ x_conv_b,
                                               unsigned heads, size_t hist_stride) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned c = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned slot = blockIdx.z;
    if (c >= W) return;
    const unsigned ch = h * W + c;
    float *history = hist_slots + size_t(slot) * hist_stride;
    float p[TCONV];
    float w[TCONV];
#pragma unroll
    for (int t = 0; t < TCONV; ++t) {
        p[t] = history[ch * TCONV + t];
        w[t] = taps[ch * TCONV + t];
    }
#pragma unroll
    for (int t = 0; t < TCONV - 1; ++t)
        p[t] = p[t + 1];
    p[TCONV - 1] = qkv_b[size_t(slot) * heads * W + ch];
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < TCONV; ++t)
        a = fmaf(p[t], w[t], a);
    x_conv_b[size_t(slot) * heads * W + ch] = a / (1.f + expf(-a));
#pragma unroll
    for (int t = 0; t < TCONV; ++t)
        history[ch * TCONV + t] = p[t];
}

// Multi-slot (T = C, 1 token per slot) GDP register-resident state recurrence.
// Slot c owns mem_slots + c * mem_stride.
// Grid: (heads, V/WARPS_PER_BLK, C), Block: 256.
template <int K, int V, int R, int WARPS_PER_BLK = 8>
__global__ void gdp_state_recur_multislot_reg_kernel(float *__restrict__ mem_slots,
                                                     const float *__restrict__ x_b,
                                                     const float *__restrict__ inv_beta_b,
                                                     const float *__restrict__ retain_b,
                                                     const float *__restrict__ gate_b,
                                                     float *__restrict__ y_raw_b,
                                                     unsigned heads, size_t mem_stride) {
    constexpr int W = K + (K + V) * R;
    static_assert(K == 128, "specialized for K=128 (float4 per lane)");
    const unsigned h = blockIdx.x;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned v = blockIdx.y * WARPS_PER_BLK + wid;
    const unsigned slot = blockIdx.z;
    if (v >= V) return;

    const float inv_sqrt_k = 1.f / sqrtf(float(K));
    const size_t s_row_off = (size_t(h) * V + v) * K;
    float *memory = mem_slots + size_t(slot) * mem_stride;
    float4 s = reinterpret_cast<const float4 *>(memory + s_row_off)[lane];

    const float *x = x_b + size_t(slot) * heads * W + h * W;
    const float *ib = inv_beta_b + (size_t(slot) * heads + h) * R;
    const float retain = __ldg(retain_b + size_t(slot) * heads + h);
    const float *gate_p = gate_b + size_t(slot) * heads * V + h * V + v;
    float *y_p = y_raw_b + size_t(slot) * heads * V + h * V + v;

    s.x *= retain; s.y *= retain; s.z *= retain; s.w *= retain;
    const float4 q4 = __ldg(reinterpret_cast<const float4 *>(x) + lane);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 k4 = __ldg(reinterpret_cast<const float4 *>(x + (r + 1) * K) + lane);
        float dot = fmaf(k4.x, s.x, fmaf(k4.y, s.y, fmaf(k4.z, s.z, k4.w * s.w)));
        dot = warp_allreduce_sum32(dot);
        const float d = (__ldg(x + (1 + R) * K + r * V + v) - dot) * __ldg(ib + r);
        s.x = fmaf(k4.x, d, s.x);
        s.y = fmaf(k4.y, d, s.y);
        s.z = fmaf(k4.z, d, s.z);
        s.w = fmaf(k4.w, d, s.w);
    }
    float a = fmaf(q4.x, s.x, fmaf(q4.y, s.y, fmaf(q4.z, s.z, q4.w * s.w)));
    a = warp_sum32(a);
    if (lane == 0) {
        const float g = __ldg(gate_p);
        *y_p = a * inv_sqrt_k * (g / (1.f + __expf(-g)));
    }
    reinterpret_cast<float4 *>(memory + s_row_off)[lane] = s;
}

// Multi-slot (T = C, 1 token per slot) E4M3 KV + optional indexer cache append.
// Grid: C, Block: 96 (3 warps of 32 lanes: K, V, idx_k).
template <int = 0>
__global__ void attn_cache_append_multislot_dev_kernel(std::uint8_t *__restrict__ kv_all,
                                                       float *__restrict__ kv_scales_all,
                                                       std::uint8_t *__restrict__ idx_all,
                                                       float *__restrict__ idx_scales_all,
                                                       const float *__restrict__ k_b,
                                                       const float *__restrict__ v_b,
                                                       const float *__restrict__ idx_k_b,
                                                       const unsigned *__restrict__ d_pos_slots,
                                                       unsigned d, unsigned m,
                                                       size_t kv_stride, size_t kv_sc_stride,
                                                       size_t idx_stride, size_t idx_sc_stride) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned slot = blockIdx.x, pos = d_pos_slots[slot];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7, m_groups = (m + 127U) >> 7;
    std::uint8_t *kv = kv_all + size_t(slot) * kv_stride;
    float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    std::uint8_t *idx = idx_all + size_t(slot) * idx_stride;
    float *idx_scales = idx_scales_all + size_t(slot) * idx_sc_stride;
    const float *k = k_b + size_t(slot) * d;
    const float *v = v_b + size_t(slot) * d;
    const float *ik = idx_k_b + size_t(slot) * m;

    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = group_scale_128(k + off, len, lane);
            if (lane == 0) kv_scales[size_t(pos) * 2 * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                kv[size_t(pos) * 2 * d + off + j] = sf::e4m3_encode(k[off + j] / sc);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = group_scale_128(v + off, len, lane);
            if (lane == 0) kv_scales[(size_t(pos) * 2 + 1) * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                kv[(size_t(pos) * 2 + 1) * d + off + j] = sf::e4m3_encode(v[off + j] / sc);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, m - off);
            const float sc = group_scale_128(ik + off, len, lane);
            if (lane == 0) idx_scales[size_t(pos) * m_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                idx[size_t(pos) * m + off + j] = sf::e4m3_encode(ik[off + j] / sc);
        }
    }
}

// Multi-slot (T = C, 1 token per slot) E4M3 MQA online-softmax decode attention.
// Grid: dim3(attn_heads, C), Block: 256, smem: d * sizeof(float).
template <int = 0>
__global__ void attn_decode_mqa_multislot_dev_kernel(const std::uint8_t *__restrict__ kv_all,
                                                     const float *__restrict__ kv_scales_all,
                                                     const float *__restrict__ q_b,
                                                     float *__restrict__ out_b,
                                                     const unsigned *__restrict__ d_pos_slots,
                                                     unsigned attn_heads, unsigned d,
                                                     size_t kv_stride, size_t kv_sc_stride) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    const unsigned wid = tid >> 5, lane = tid & 31U;
    const unsigned n = d_pos_slots[slot] + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;
    const std::uint8_t *kv = kv_all + size_t(slot) * kv_stride;
    const float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    const float *q = q_b + size_t(slot) * attn_heads * d + h * d;
    float *out = out_b + size_t(slot) * attn_heads * d + h * d;

    if (d == 256U) {
        float qv[8], ov[8]{};
#pragma unroll
        for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];
        float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f;
        for (unsigned t = wid; t < n; t += 8U) {
            const std::uint8_t *k_row = kv + size_t(t) * 512U;
            const float *k_sc = kv_scales + size_t(t) * 2U * d_groups;
            float dot = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                dot = fmaf(qv[k], sf::e4m3(k_row[col]) * k_sc[col >> 7], dot);
            }
            const float score = warp_bcast32(warp_sum32(dot), 0) * inv_sqrt_d;
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float beta = expf(score - new_max);
            const std::uint8_t *v_row = kv + (size_t(t) * 2U + 1U) * 256U;
            const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * d_groups;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                const float v_val = sf::e4m3(v_row[col]) * v_sc[col >> 7];
                ov[k] = ov[k] * alpha + beta * v_val;
            }
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
        }
        __shared__ float s_m[8], s_l[8], s_o[8][256];
        if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
        for (int k = 0; k < 8; ++k) s_o[wid][lane + k * 32U] = ov[k];
        __syncthreads();
        if (wid == 0) {
            float gm = -sf::u2f(0x7f800000U);
            for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
            float gl = 0.f;
            float go[8]{};
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.f) {
                    const float sc = expf(s_m[w] - gm);
                    gl += s_l[w] * sc;
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        go[k] = fmaf(s_o[w][lane + k * 32U], sc, go[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) out[lane + k * 32U] = go[k] / gl;
        }
        return;
    }

    extern __shared__ float smem[];
    if (tid < d) smem[tid] = q[tid];
    __syncthreads();
    float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f, o_acc = 0.f;
    __shared__ float s_dot[32];
    const float q_j = (tid < d) ? smem[tid] : 0.f;
    for (unsigned t = 0; t < n; ++t) {
        const std::uint8_t *k_row = kv + size_t(t) * 2 * d;
        const float *k_sc = kv_scales + size_t(t) * 2 * d_groups;
        const float k_val = (tid < d) ? sf::e4m3(k_row[tid]) * k_sc[tid >> 7] : 0.f;
        const float partial = warp_sum32(q_j * k_val);
        if (lane == 0) s_dot[wid] = partial;
        __syncthreads();
        if (wid == 0) {
            const unsigned n_warps = (blockDim.x + 31U) >> 5;
            float val = (lane < n_warps) ? s_dot[lane] : 0.f;
            val = warp_sum32(val) * inv_sqrt_d;
            if (lane == 0) s_dot[0] = val;
        }
        __syncthreads();
        const float score = s_dot[0];
        if (tid < d) {
            const std::uint8_t *v_row = kv + (size_t(t) * 2 + 1) * d;
            const float *v_sc = kv_scales + (size_t(t) * 2 + 1) * d_groups;
            const float v_val = sf::e4m3(v_row[tid]) * v_sc[tid >> 7];
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float beta = expf(score - new_max);
            o_acc = o_acc * alpha + beta * v_val;
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
        }
    }
    if (tid < d) out[tid] = o_acc / l_sum;
}

}  // namespace strix::hip::core::nano_slot
