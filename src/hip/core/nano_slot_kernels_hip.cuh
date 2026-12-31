#pragma once
// Multi-slot (T = C, 1 token per slot) HIP kernels for recurrent GDP state and
// E4M3 MQA KV/indexer attention caches on gfx1151 (wave32, -mno-wavefrontsize64).
// All __shfl_* calls assume warp width 32 (wid = threadIdx.x >> 5, lane = threadIdx.x & 31U).
//
// Shared core header so model-owned files (e.g. gguf_nano_adapter.cuh) stay
// free of new __global__ kernels and pass tools/ci/check_layering.py with 0
// differences.

#include "strix/weight/formats/scalar_float.hpp"
#include "strix/moe/expert_row_dot.hpp"

#include <hip/hip_runtime.h>
#include "attn_core/split_decode.hpp"
#include "moe_core/route_cached.cuh"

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

__device__ __forceinline__ void encode_e4m3_group_128(const float *__restrict__ src,
                                                      std::uint8_t *__restrict__ dst,
                                                      float *__restrict__ dst_scale,
                                                      unsigned len, unsigned lane) {
    namespace sf = ::strix::weight::scalar_float;
    float vals[4]{};
    float peak = 0.f;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const unsigned j = lane + i * 32U;
        if (j < len) {
            const float x = src[j];
            vals[i] = x;
            peak = fmaxf(peak, fabsf(x));
        }
    }
    peak = warp_bcast32(warp_max32(peak), 0);
    const float sc = (peak == 0.f) ? 1.f : exp2f(ceilf(log2f(fmaxf(peak / 448.f, 0x1p-126f))));
    if (lane == 0U) *dst_scale = sc;
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const unsigned j = lane + i * 32U;
        if (j < len) dst[j] = sf::e4m3_encode(vals[i] / sc);
    }
}

template <int TCONV>
__device__ __forceinline__ void load_tconv(const float *__restrict__ base, unsigned ch, float (&dst)[TCONV]) {
    const float *ptr = base + size_t(ch) * TCONV;
    if constexpr (TCONV == 4) {
        if ((reinterpret_cast<std::uintptr_t>(base) & 15U) == 0U) {
            const float4 v = *reinterpret_cast<const float4 *>(ptr);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
            return;
        }
    }
#pragma unroll
    for (int t = 0; t < TCONV; ++t) dst[t] = ptr[t];
}

template <int TCONV>
__device__ __forceinline__ void store_tconv(float *__restrict__ base, unsigned ch, const float (&src)[TCONV]) {
    float *ptr = base + size_t(ch) * TCONV;
    if constexpr (TCONV == 4) {
        if ((reinterpret_cast<std::uintptr_t>(base) & 15U) == 0U) {
            *reinterpret_cast<float4 *>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
            return;
        }
    }
#pragma unroll
    for (int t = 0; t < TCONV; ++t) ptr[t] = src[t];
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
    load_tconv<TCONV>(history, ch, p);
    load_tconv<TCONV>(taps, ch, w);
#pragma unroll
    for (int t = 0; t < TCONV - 1; ++t)
        p[t] = p[t + 1];
    p[TCONV - 1] = qkv_b[size_t(slot) * heads * W + ch];
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < TCONV; ++t)
        a = fmaf(p[t], w[t], a);
    x_conv_b[size_t(slot) * heads * W + ch] = a / (1.f + expf(-a));
    store_tconv<TCONV>(history, ch, p);
}

// State strides count scalar elements. Each lane owns one aligned group of four.
template <typename StateT>
struct GdpStateLane;

template <>
struct GdpStateLane<float> {
    using Pack = float4;
    __device__ static __forceinline__ Pack pack(float4 s) { return s; }
    __device__ static __forceinline__ float4 unpack(Pack s) { return s; }
};

template <>
struct GdpStateLane<_Float16> {
    using Half4 = _Float16 __attribute__((ext_vector_type(4)));
    using Pack = Half4;
    static_assert(sizeof(Pack) == 8 && alignof(Pack) == 8);

    __device__ static __forceinline__ Pack pack(float4 s) {
        Half4 bits = {static_cast<_Float16>(s.x), static_cast<_Float16>(s.y),
                      static_cast<_Float16>(s.z), static_cast<_Float16>(s.w)};
        // Make the RNE result opaque to LLVM before widening it for the next token.
        asm volatile("" : "+v"(bits));
        return bits;
    }
    __device__ static __forceinline__ float4 unpack(Pack s) {
        return make_float4(float(s.x), float(s.y), float(s.z), float(s.w));
    }
};

// Multi-slot (T = C, 1 token per slot) GDP register-resident state recurrence.
// Slot c owns mem_slots + c * mem_stride.
// Grid: (heads, V/WARPS_PER_BLK, C), Block: 256.
template <int K, int V, int R, int WARPS_PER_BLK = 8, typename StateT = float>
__global__ void gdp_state_recur_multislot_reg_kernel(StateT *__restrict__ mem_slots,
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
    using Lane = GdpStateLane<StateT>;
    using Pack = typename Lane::Pack;
    auto *memory = reinterpret_cast<Pack *>(mem_slots + size_t(slot) * mem_stride + s_row_off);
    float4 s = Lane::unpack(memory[lane]);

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
    memory[lane] = Lane::pack(s);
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
                                                       size_t idx_stride, size_t idx_sc_stride,
                                                       const unsigned *accept = nullptr) {
    if (accept && !accept[blockIdx.x]) return;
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
            encode_e4m3_group_128(k + off, kv + size_t(pos) * 2 * d + off,
                                  kv_scales + size_t(pos) * 2 * d_groups + g, len, lane);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            encode_e4m3_group_128(v + off, kv + (size_t(pos) * 2 + 1) * d + off,
                                  kv_scales + (size_t(pos) * 2 + 1) * d_groups + g, len, lane);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, m - off);
            encode_e4m3_group_128(ik + off, idx + size_t(pos) * m + off,
                                  idx_scales + size_t(pos) * m_groups + g, len, lane);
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
        __shared__ float s_m[8], s_l[8], s_o[8][256];
        const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(kv) & 3U) == 0U) &&
                              ((kv_stride & 3U) == 0U);
        if (aligned4) {
            float qv[8], ov[8]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];
            const unsigned bshift = (lane & 3U) * 8U;
            const unsigned base_src = lane >> 2;
            float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f;
            for (unsigned t = wid; t < n; t += 8U) {
                const auto *k_u32 = reinterpret_cast<const std::uint32_t *>(kv + size_t(t) * 512U);
                const std::uint32_t k0 = k_u32[lane];
                const std::uint32_t k1 = k_u32[lane + 32U];
                const float *k_sc = kv_scales + size_t(t) * 2U * d_groups;
                const float ks0 = k_sc[0];
                const float ks1 = k_sc[1];
                float dot = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::uint32_t w = __shfl(k0, static_cast<int>(base_src + unsigned(k) * 8U), 32);
                    const std::uint8_t kb = static_cast<std::uint8_t>((w >> bshift) & 0xffU);
                    dot = fmaf(qv[k], sf::e4m3(kb) * ks0, dot);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::uint32_t w = __shfl(k1, static_cast<int>(base_src + unsigned(k) * 8U), 32);
                    const std::uint8_t kb = static_cast<std::uint8_t>((w >> bshift) & 0xffU);
                    dot = fmaf(qv[4 + k], sf::e4m3(kb) * ks1, dot);
                }
                const float score = warp_bcast32(warp_sum32(dot), 0) * inv_sqrt_d;
                const float new_max = fmaxf(m_max, score);
                const float alpha = expf(m_max - new_max);
                const float beta = expf(score - new_max);
                const auto *v_u32 = reinterpret_cast<const std::uint32_t *>(kv + (size_t(t) * 2U + 1U) * 256U);
                const std::uint32_t v0 = v_u32[lane];
                const std::uint32_t v1 = v_u32[lane + 32U];
                const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * d_groups;
                const float vs0 = v_sc[0];
                const float vs1 = v_sc[1];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const std::uint8_t vb0 = static_cast<std::uint8_t>((v0 >> (b * 8)) & 0xffU);
                    const float v_val0 = sf::e4m3(vb0) * vs0;
                    ov[b] = ov[b] * alpha + beta * v_val0;
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const std::uint8_t vb1 = static_cast<std::uint8_t>((v1 >> (b * 8)) & 0xffU);
                    const float v_val1 = sf::e4m3(vb1) * vs1;
                    ov[4 + b] = ov[4 + b] * alpha + beta * v_val1;
                }
                l_sum = l_sum * alpha + beta;
                m_max = new_max;
            }
            if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                s_o[wid][lane * 4U + b] = ov[b];
                s_o[wid][128U + lane * 4U + b] = ov[4 + b];
            }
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
                        for (int b = 0; b < 4; ++b) {
                            go[b] = fmaf(s_o[w][lane * 4U + b], sc, go[b]);
                            go[4 + b] = fmaf(s_o[w][128U + lane * 4U + b], sc, go[4 + b]);
                        }
                    }
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    out[lane * 4U + b] = go[b] / gl;
                    out[128U + lane * 4U + b] = go[4 + b] / gl;
                }
            }
            return;
        }
        strix::attn_core::split_decode::online_e4m3_256<false>(kv, kv_scales, q, out, 0U, n, inv_sqrt_d, s_m, s_l, s_o);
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

__device__ __forceinline__ float apply_sq_clamp(float v, float clamp) {
    if (clamp >= 0.f) {
        v = fmaxf(v, 0.f);
        if (clamp > 0.f)
            v = clamp * tanhf(v / clamp);
        v *= v;
    }
    return v;
}

__device__ __forceinline__ float e2m1_lut(unsigned c) {
    static constexpr float kTab[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kTab[c & 15U];
}

__device__ __forceinline__ float b17_dot32(const std::uint8_t *p, const float *x) {
    namespace sf = ::strix::weight::scalar_float;
    const float scale = sf::e8m0(p[0]);
    std::uint8_t bytes[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        std::uint32_t w;
        __builtin_memcpy(&w, p + 1 + i * 4, 4);
        __builtin_memcpy(bytes + i * 4, &w, 4);
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xl = *reinterpret_cast<const float4 *>(x + i * 4);
        const float4 xh = *reinterpret_cast<const float4 *>(x + 16 + i * 4);
        const std::uint8_t b0 = bytes[i * 4 + 0];
        const std::uint8_t b1 = bytes[i * 4 + 1];
        const std::uint8_t b2 = bytes[i * 4 + 2];
        const std::uint8_t b3 = bytes[i * 4 + 3];
        acc = fmaf(e2m1_lut(b0 & 15U), xl.x, acc);
        acc = fmaf(e2m1_lut(b1 & 15U), xl.y, acc);
        acc = fmaf(e2m1_lut(b2 & 15U), xl.z, acc);
        acc = fmaf(e2m1_lut(b3 & 15U), xl.w, acc);
        acc = fmaf(e2m1_lut(b0 >> 4), xh.x, acc);
        acc = fmaf(e2m1_lut(b1 >> 4), xh.y, acc);
        acc = fmaf(e2m1_lut(b2 >> 4), xh.z, acc);
        acc = fmaf(e2m1_lut(b3 >> 4), xh.w, acc);
    }
    return acc * scale;
}

__device__ __forceinline__ float mxfp4_soa_dot32_hip(const uint4 *__restrict__ code_ptr,
                                                     std::uint8_t e8m0, const float *__restrict__ x) {
    namespace sf = ::strix::weight::scalar_float;
    const float scale = sf::e8m0(e8m0);
    const uint4 q4 = *code_ptr;
    const std::uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t w = words[i];
        const float4 xl = *reinterpret_cast<const float4 *>(x + i * 4);
        const float4 xh = *reinterpret_cast<const float4 *>(x + 16 + i * 4);
        const std::uint8_t b0 = std::uint8_t(w);
        const std::uint8_t b1 = std::uint8_t(w >> 8U);
        const std::uint8_t b2 = std::uint8_t(w >> 16U);
        const std::uint8_t b3 = std::uint8_t(w >> 24U);
        acc = fmaf(e2m1_lut(b0 & 15U), xl.x, acc);
        acc = fmaf(e2m1_lut(b1 & 15U), xl.y, acc);
        acc = fmaf(e2m1_lut(b2 & 15U), xl.z, acc);
        acc = fmaf(e2m1_lut(b3 & 15U), xl.w, acc);
        acc = fmaf(e2m1_lut(b0 >> 4), xh.x, acc);
        acc = fmaf(e2m1_lut(b1 >> 4), xh.y, acc);
        acc = fmaf(e2m1_lut(b2 >> 4), xh.z, acc);
        acc = fmaf(e2m1_lut(b3 >> 4), xh.w, acc);
    }
    return acc * scale;
}

// On-device deduplication of active experts for C5..C8 (T <= 8, total_slots <= 128).
// Uses two uint64_t mask words per unique expert (d_uniq_mask[u * 2 + 0..1], 256 words max).
// Launch: <<<1, 128, 0, stream>>>. Wave32 ballot prefix-sum assigns unique indices in exact
// first-seen slot order; mask words are built without atomics for bit-identical parity.
// Static launch grid + grid-stride loop over u < *d_uniq_count => 100% HIP Graph capturable!
// The fused producer has eight waves. All participate in both barriers,
// but only the first four can lead slots or contribute prefix counts.
__device__ __forceinline__ void emit_slots128(const unsigned *s_ids, unsigned n, unsigned *d_uniq_eid,
                                               std::uint64_t *d_uniq_mask, unsigned *d_uniq_count) {
    const unsigned s = threadIdx.x;
    __shared__ unsigned s_uniq_eid[128];
    __shared__ unsigned s_leader_slot[128];
    __shared__ unsigned s_wave_cnt[4];

    unsigned active_leader = 0U;
    unsigned e_self = 0U;
    if (s < n) {
        e_self = s_ids[s];
        active_leader = 1U;
        for (unsigned j = 0; j < s; ++j) {
            if (s_ids[j] == e_self) {
                active_leader = 0U;
                break;
            }
        }
    }

    // All 32 lanes of each wave participate in __ballot (outside divergent s < n).
    const unsigned wid = s >> 5U;
    const unsigned lane = s & 31U;
    const std::uint64_t wmask = static_cast<std::uint64_t>(__ballot(active_leader != 0U));
    const unsigned before_in_wave = static_cast<unsigned>(__popcll(wmask & ((1ULL << lane) - 1ULL)));
    if (lane == 0U && wid < 4U) {
        s_wave_cnt[wid] = static_cast<unsigned>(__popcll(wmask));
    }
    __syncthreads();

    unsigned wave_off = 0U;
    for (unsigned w = 0; w < wid && w < 4U; ++w) wave_off += s_wave_cnt[w];
    const unsigned u_leader = wave_off + before_in_wave;
    if (active_leader != 0U) {
        d_uniq_eid[u_leader] = e_self;
        s_uniq_eid[u_leader] = e_self;
        s_leader_slot[u_leader] = s;
    }
    const unsigned ucount = s_wave_cnt[0] + s_wave_cnt[1] + s_wave_cnt[2] + s_wave_cnt[3];
    if (s == 0U) *d_uniq_count = ucount;
    __syncthreads();

    if (s < ucount) {
        const unsigned e = s_uniq_eid[s];
        const unsigned first_s = s_leader_slot[s];
        std::uint64_t m0 = 0ULL;
        std::uint64_t m1 = 0ULL;
        for (unsigned j = first_s; j < n; ++j) {
            if (s_ids[j] == e) {
                if (j < 64U)
                    m0 |= (1ULL << j);
                else
                    m1 |= (1ULL << (j - 64U));
            }
        }
        d_uniq_mask[s * 2U + 0U] = m0;
        d_uniq_mask[s * 2U + 1U] = m1;
    }
}

template <int = 0>
__global__ void moe_dedup_slots128_kernel(const unsigned *__restrict__ d_ids, unsigned total_slots,
                                          unsigned *__restrict__ d_uniq_eid,
                                          std::uint64_t *__restrict__ d_uniq_mask,
                                          unsigned *__restrict__ d_uniq_count) {
    const unsigned n = (total_slots < 128U) ? total_slots : 128U;
    const unsigned s = threadIdx.x;
    if (blockIdx.x != 0 || s >= 128U) return;

    __shared__ unsigned s_ids[128];
    if (s < n) s_ids[s] = d_ids[s];
    __syncthreads();

    emit_slots128(s_ids, n, d_uniq_eid, d_uniq_mask, d_uniq_count);
}

// One block, eight wave32 groups. Inactive rows still join the block.
template<bool ScoreBias>
__global__ void route_dedup128_kernel(const float *logits, const float *bias, unsigned n, unsigned k,
                                      unsigned rows, unsigned *ids, float *weights, unsigned *eid,
                                      std::uint64_t *mask, unsigned *count) {
    __shared__ unsigned staged[128];
    const unsigned row = threadIdx.x >> 5U;
    if (row < rows) {
        const unsigned off = row * k;
        strix::moe::route512::cached_row<ScoreBias, true>(
            logits + row * n, bias, n, k, ids + off, weights + off, threadIdx.x & 31U,
            -strix::weight::scalar_float::u2f(0x7f800000U), staged + off);
    }
    __syncthreads();
    emit_slots128(staged, rows * k, eid, mask, count);
}

template <int NS, int MAX_T>
__device__ __forceinline__ void mxfp4_soa_compact_dedup_accum(
    const uint4 *__restrict__ codes, const std::uint8_t *__restrict__ scales,
    const float *__restrict__ x_base, const unsigned *__restrict__ row_idx,
    unsigned row_stride, unsigned nblocks, unsigned lane, int ns_runtime,
    float (&sums)[MAX_T]) {
    namespace sf = ::strix::weight::scalar_float;
    const float4 *x4_ptrs[MAX_T];
#pragma unroll
    for (int t = 0; t < ((NS > 0) ? NS : MAX_T); ++t) {
        if constexpr (NS == 0) {
            if (t >= ns_runtime) break;
        }
        x4_ptrs[t] = reinterpret_cast<const float4 *>(x_base + size_t(row_idx[t]) * row_stride);
    }
    for (unsigned b = lane; b < nblocks; b += 32U) {
        const float scale = sf::e8m0(scales[b]);
        const uint4 q4 = codes[b];
        const std::uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
        const unsigned blk_f4 = b * 8U;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t w = words[g];
            const std::uint8_t b0 = std::uint8_t(w), b1 = std::uint8_t(w >> 8U),
                               b2 = std::uint8_t(w >> 16U), b3 = std::uint8_t(w >> 24U);
            const float wl0 = e2m1_lut(b0 & 15U), wl1 = e2m1_lut(b1 & 15U),
                        wl2 = e2m1_lut(b2 & 15U), wl3 = e2m1_lut(b3 & 15U);
            const float wh0 = e2m1_lut(b0 >> 4U), wh1 = e2m1_lut(b1 >> 4U),
                        wh2 = e2m1_lut(b2 >> 4U), wh3 = e2m1_lut(b3 >> 4U);
            if constexpr (NS > 0) {
#pragma unroll
                for (int t = 0; t < NS; ++t) {
                    const float4 *x4 = x4_ptrs[t] + blk_f4;
                    const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                    float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                    acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                    sums[t] = fmaf(acc, scale, sums[t]);
                }
            } else {
                for (int t = 0; t < ns_runtime; ++t) {
                    const float4 *x4 = x4_ptrs[t] + blk_f4;
                    const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                    float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                    acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                    sums[t] = fmaf(acc, scale, sums[t]);
                }
            }
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void mxfp4_soa_compact_dedup_dispatch(
    const uint4 *__restrict__ codes, const std::uint8_t *__restrict__ scales,
    const float *__restrict__ x_base, const unsigned *__restrict__ row_idx,
    unsigned row_stride, unsigned nblocks, unsigned lane, int ns,
    float (&sums)[MAX_T]) {
    switch (ns) {
    case 2:
        mxfp4_soa_compact_dedup_accum<2, MAX_T>(codes, scales, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    case 3:
        mxfp4_soa_compact_dedup_accum<3, MAX_T>(codes, scales, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    case 4:
        mxfp4_soa_compact_dedup_accum<4, MAX_T>(codes, scales, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    case 8:
        if constexpr (MAX_T >= 8) {
            mxfp4_soa_compact_dedup_accum<8, MAX_T>(codes, scales, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
            break;
        }
        [[fallthrough]];
    default:
        mxfp4_soa_compact_dedup_accum<0, MAX_T>(codes, scales, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    }
}

template <int NS, int MAX_T>
__device__ __forceinline__ void b17_compact_dedup_accum(
    const std::uint8_t *__restrict__ wrow,
    const float *__restrict__ x_base, const unsigned *__restrict__ row_idx,
    unsigned row_stride, unsigned nblocks, unsigned lane, int ns_runtime,
    float (&sums)[MAX_T]) {
    namespace sf = ::strix::weight::scalar_float;
    const float4 *x4_ptrs[MAX_T];
#pragma unroll
    for (int t = 0; t < ((NS > 0) ? NS : MAX_T); ++t) {
        if constexpr (NS == 0) {
            if (t >= ns_runtime) break;
        }
        x4_ptrs[t] = reinterpret_cast<const float4 *>(x_base + size_t(row_idx[t]) * row_stride);
    }
    for (unsigned b = lane; b < nblocks; b += 32U) {
        const std::uint8_t *blk = wrow + b * 17U;
        const float scale = sf::e8m0(blk[0]);
        const std::uint8_t *q = blk + 1;
        const unsigned blk_f4 = b * 8U;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            std::uint32_t w;
            __builtin_memcpy(&w, q + g * 4, 4);
            const std::uint8_t b0 = std::uint8_t(w), b1 = std::uint8_t(w >> 8U),
                               b2 = std::uint8_t(w >> 16U), b3 = std::uint8_t(w >> 24U);
            const float wl0 = e2m1_lut(b0 & 15U), wl1 = e2m1_lut(b1 & 15U),
                        wl2 = e2m1_lut(b2 & 15U), wl3 = e2m1_lut(b3 & 15U);
            const float wh0 = e2m1_lut(b0 >> 4U), wh1 = e2m1_lut(b1 >> 4U),
                        wh2 = e2m1_lut(b2 >> 4U), wh3 = e2m1_lut(b3 >> 4U);
            if constexpr (NS > 0) {
#pragma unroll
                for (int t = 0; t < NS; ++t) {
                    const float4 *x4 = x4_ptrs[t] + blk_f4;
                    const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                    float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                    acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                    sums[t] = fmaf(acc, scale, sums[t]);
                }
            } else {
                for (int t = 0; t < ns_runtime; ++t) {
                    const float4 *x4 = x4_ptrs[t] + blk_f4;
                    const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                    float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                    acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                    sums[t] = fmaf(acc, scale, sums[t]);
                }
            }
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void b17_compact_dedup_dispatch(
    const std::uint8_t *__restrict__ wrow,
    const float *__restrict__ x_base, const unsigned *__restrict__ row_idx,
    unsigned row_stride, unsigned nblocks, unsigned lane, int ns,
    float (&sums)[MAX_T]) {
    switch (ns) {
    case 2:
        b17_compact_dedup_accum<2, MAX_T>(wrow, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    case 3:
        b17_compact_dedup_accum<3, MAX_T>(wrow, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    case 4:
        b17_compact_dedup_accum<4, MAX_T>(wrow, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    case 8:
        if constexpr (MAX_T >= 8) {
            b17_compact_dedup_accum<8, MAX_T>(wrow, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
            break;
        }
        [[fallthrough]];
    default:
        b17_compact_dedup_accum<0, MAX_T>(wrow, x_base, row_idx, row_stride, nblocks, lane, ns, sums);
        break;
    }
}

template <int RPB = 4, int MAX_T = 8>
__global__ __launch_bounds__(RPB * 32) void moe_mxfp4_soa_up_compact_dedup128_kernel(const std::uint8_t *__restrict__ up_exps,
                                                         const unsigned *__restrict__ d_uniq_eid,
                                                         const std::uint64_t *__restrict__ d_uniq_mask,
                                                         const unsigned *__restrict__ d_uniq_count,
                                                         const float *__restrict__ z_b,
                                                         float *__restrict__ d_act_orig,
                                                         unsigned experts, unsigned latent, unsigned inter,
                                                         unsigned top_k, float clamp) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned nblocks = latent >> 5;
    const size_t exp_blocks = size_t(inter) * nblocks;
    const std::uint8_t *scales_base = up_exps + size_t(experts) * exp_blocks * 16U;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        unsigned toks[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                toks[ns] = unsigned(s) / top_k;
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;
        const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
        const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
        const std::uint8_t *scales = scales_base + row_blk;
        if (ns == 1) {
            const float *z = z_b + size_t(toks[0]) * latent;
            float sum = 0.f;
            for (unsigned b = lane; b < nblocks; b += 32U)
                sum += mxfp4_soa_dot32_hip(codes + b, scales[b], z + b * 32U);
            sum = warp_sum32(sum);
            if (lane == 0) d_act_orig[size_t(slots[0]) * inter + r] = apply_sq_clamp(sum, clamp);
            continue;
        }
        mxfp4_soa_compact_dedup_dispatch<MAX_T>(codes, scales, z_b, toks, latent, nblocks, lane, ns, sums);
        for (int t = 0; t < ns; ++t) {
            const float v = warp_sum32(sums[t]);
            if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(v, clamp);
        }
    }
}

template <int RPB = 4, int MAX_T = 8>
__global__ __launch_bounds__(RPB * 32) void moe_mxfp4_soa_down_compact_dedup128_kernel(const std::uint8_t *__restrict__ dn_exps,
                                                           const unsigned *__restrict__ d_uniq_eid,
                                                           const std::uint64_t *__restrict__ d_uniq_mask,
                                                           const unsigned *__restrict__ d_uniq_count,
                                                           const float *__restrict__ d_act_orig,
                                                           float *__restrict__ d_slots_orig,
                                                           unsigned experts, unsigned inter, unsigned latent) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned nblocks = inter >> 5;
    const size_t exp_blocks = size_t(latent) * nblocks;
    const std::uint8_t *scales_base = dn_exps + size_t(experts) * exp_blocks * 16U;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;
        const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
        const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
        const std::uint8_t *scales = scales_base + row_blk;
        if (ns == 1) {
            const float *act_row = d_act_orig + size_t(slots[0]) * inter;
            float sum = 0.f;
            for (unsigned b = lane; b < nblocks; b += 32U)
                sum += mxfp4_soa_dot32_hip(codes + b, scales[b], act_row + b * 32U);
            sum = warp_sum32(sum);
            if (lane == 0) d_slots_orig[size_t(slots[0]) * latent + r] = sum;
            continue;
        }
        mxfp4_soa_compact_dedup_dispatch<MAX_T>(codes, scales, d_act_orig, slots, inter, nblocks, lane, ns, sums);
        for (int t = 0; t < ns; ++t) {
            const float v = warp_sum32(sums[t]);
            if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = v;
        }
    }
}

// The compact W1 binding admits 4096 rows of 24 B17 blocks per expert.
namespace row_w1 {
using moe::ExpertRowPack;
inline constexpr unsigned rows = 4096, latent = 768, blocks = latent / 32;
inline constexpr size_t stride = size_t(rows) * blocks * 17;

__global__ void pack(ExpertRowPack layout, const std::uint8_t* src, std::uint8_t* dst) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t base = size_t(blockIdx.y) * stride;
    const auto* p = src + base + i * 17;
    layout.store_block(dst + base, i / blocks, i % blocks, {p + 1, *p});
}

inline hipError_t prepare(const std::uint8_t* src, std::uint8_t* dst, unsigned experts, hipStream_t stream) {
    static_assert(rows * blocks % 256 == 0);
    pack<<<dim3(rows * blocks / 256, experts), 256, 0, stream>>>(
        ExpertRowPack::make(rows, latent), src, dst);
    return hipGetLastError();
}

// One lane owns the entire XOR tree for a row. Both mask words participate
// in selecting the singleton arithmetic, including slots above 63.
__global__ void up(ExpertRowPack layout, const std::uint8_t* images, const unsigned* ids,
                   const std::uint64_t* masks, const unsigned* count, const float* z,
                   float* out, unsigned top_k, float clamp) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned u = blockIdx.y; u < *count; u += gridDim.y) {
        const auto row = layout.row(images + size_t(ids[u]) * stride, r);
        const auto* mask = masks + 2 * u;
        static_assert(stride % 16 == 0);
        unsigned remaining = __popcll(mask[0]) + __popcll(mask[1]);
        const bool shared = remaining > 1;
        // Match compact dedup's eight-token tile. Drain both mask words
        // across tile boundaries, retaining shared rounding even for a tail of one.
        constexpr unsigned tile = 8;
        unsigned word = 0;
        auto bits = mask[0];
        while (remaining) {
            unsigned slots[tile];
            moe::ExpertRowDot<true, tile> dot{row, {}, 0};
            const unsigned n = remaining < tile ? remaining : tile;
            for (unsigned t = 0; t < n; ++t) {
                if (!bits) bits = mask[++word];
                const unsigned slot = 64 * word + unsigned(__ffsll(static_cast<long long>(bits)) - 1);
                bits &= bits - 1;
                slots[t] = slot;
                dot.input[t] = z + size_t(slot / top_k) * latent;
            }
            if (shared) {
                dot.count = n;
                const auto sums = layout.sum<moe::ExpertRowSums<tile>>(dot);
                for (unsigned t = 0; t < n; ++t)
                    out[size_t(slots[t]) * rows + r] = moe::expert_row_activation(sums.value[t], clamp);
            } else {
                const float sum = layout.sum(moe::ExpertRowDot<false>{row, {dot.input[0]}});
                out[size_t(slots[0]) * rows + r] = moe::expert_row_activation(sum, clamp);
            }
            remaining -= n;
        }
    }
}

inline hipError_t launch(const std::uint8_t* images, const unsigned* ids, const std::uint64_t* masks,
                         const unsigned* count, const float* z, float* out, unsigned top_k,
                         float clamp, unsigned grid_y, hipStream_t stream) {
    static_assert(rows % 128 == 0);
    up<<<dim3(rows / 128, grid_y), 128, 0, stream>>>(
        ExpertRowPack::make(rows, latent), images, ids, masks, count, z, out, top_k, clamp);
    return hipGetLastError();
}
} // namespace row_w1

template <int RPB = 4, int MAX_T = 8>
__global__ __launch_bounds__(RPB * 32) void moe_b17_up_compact_dedup128_kernel(const std::uint8_t *__restrict__ up_exps,
                                                   const unsigned *__restrict__ d_uniq_eid,
                                                   const std::uint64_t *__restrict__ d_uniq_mask,
                                                   const unsigned *__restrict__ d_uniq_count,
                                                   const float *__restrict__ z_b,
                                                   float *__restrict__ d_act_orig,
                                                   unsigned latent, unsigned inter, unsigned top_k,
                                                   float clamp) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned nblocks = latent >> 5;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        unsigned toks[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                toks[ns] = unsigned(s) / top_k;
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;
        const std::uint8_t *wrow = up_exps + (size_t(eid) * inter + r) * nblocks * 17U;
        if (ns == 1) {
            const float *z = z_b + size_t(toks[0]) * latent;
            float sum = 0.f;
            for (unsigned b = lane; b < nblocks; b += 32U)
                sum += b17_dot32(wrow + b * 17U, z + b * 32U);
            sum = warp_sum32(sum);
            if (lane == 0) d_act_orig[size_t(slots[0]) * inter + r] = apply_sq_clamp(sum, clamp);
            continue;
        }
        b17_compact_dedup_dispatch<MAX_T>(wrow, z_b, toks, latent, nblocks, lane, ns, sums);
        for (int t = 0; t < ns; ++t) {
            const float v = warp_sum32(sums[t]);
            if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(v, clamp);
        }
    }
}

template <int RPB = 4, int MAX_T = 8>
__global__ __launch_bounds__(RPB * 32) void moe_b17_down_compact_dedup128_kernel(const std::uint8_t *__restrict__ dn_exps,
                                                     const unsigned *__restrict__ d_uniq_eid,
                                                     const std::uint64_t *__restrict__ d_uniq_mask,
                                                     const unsigned *__restrict__ d_uniq_count,
                                                     const float *__restrict__ d_act_orig,
                                                     float *__restrict__ d_slots_orig,
                                                     unsigned inter, unsigned latent) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned nblocks = inter >> 5;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;
        const std::uint8_t *wrow = dn_exps + (size_t(eid) * latent + r) * nblocks * 17U;
        if (ns == 1) {
            const float *act_row = d_act_orig + size_t(slots[0]) * inter;
            float sum = 0.f;
            for (unsigned b = lane; b < nblocks; b += 32U)
                sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
            sum = warp_sum32(sum);
            if (lane == 0) d_slots_orig[size_t(slots[0]) * latent + r] = sum;
            continue;
        }
        b17_compact_dedup_dispatch<MAX_T>(wrow, d_act_orig, slots, inter, nblocks, lane, ns, sums);
        for (int t = 0; t < ns; ++t) {
            const float v = warp_sum32(sums[t]);
            if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-slot MTP K=1 (T = 2*C, interleaved [slot*2+0, slot*2+1]) kernels
// ---------------------------------------------------------------------------

// GDP conv1d+SiLU verify2 with post-t0 snapshot.
// Grid: (heads, ceil(W/128), C), Block: 128.
template <int K, int V, int R, int TCONV>
__global__ void gdp_conv_silu_multislot_verify2_kernel(float *__restrict__ hist_slots,
                                                       float *__restrict__ hist_snap_slots,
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
    float *snap = hist_snap_slots + size_t(slot) * hist_stride;
    float p[TCONV];
    float w[TCONV];
    load_tconv<TCONV>(history, ch, p);
    load_tconv<TCONV>(taps, ch, w);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const size_t tok = size_t(slot) * 2U + unsigned(sub);
#pragma unroll
        for (int t = 0; t < TCONV - 1; ++t) p[t] = p[t + 1];
        p[TCONV - 1] = qkv_b[tok * heads * W + ch];
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < TCONV; ++t) a = fmaf(p[t], w[t], a);
        x_conv_b[tok * heads * W + ch] = a / (1.f + expf(-a));
        if (sub == 0) {
            store_tconv<TCONV>(snap, ch, p);
        } else {
            store_tconv<TCONV>(history, ch, p);
        }
    }
}

// GDP register-resident state recurrence verify2 with post-t0 snapshot.
// Grid: (heads, V/WARPS_PER_BLK, C), Block: 256.
template <int K, int V, int R, int WARPS_PER_BLK = 8, typename StateT = float>
__global__ void gdp_state_recur_multislot_verify2_reg_kernel(StateT *__restrict__ mem_slots,
                                                             StateT *__restrict__ mem_snap_slots,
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
    using Lane = GdpStateLane<StateT>;
    using Pack = typename Lane::Pack;
    auto *memory = reinterpret_cast<Pack *>(mem_slots + size_t(slot) * mem_stride + s_row_off);
    auto *snap = reinterpret_cast<Pack *>(mem_snap_slots + size_t(slot) * mem_stride + s_row_off);
    float4 s = Lane::unpack(memory[lane]);

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const size_t tok = size_t(slot) * 2U + unsigned(sub);
        const float *x = x_b + tok * heads * W + h * W;
        const float *ib = inv_beta_b + (tok * heads + h) * R;
        const float retain = __ldg(retain_b + tok * heads + h);
        const float *gate_p = gate_b + tok * heads * V + h * V + v;
        float *y_p = y_raw_b + tok * heads * V + h * V + v;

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
        if (sub == 0) {
            // Continue from exactly the state a rejected draft would reload.
            const Pack snapshot = Lane::pack(s);
            snap[lane] = snapshot;
            s = Lane::unpack(snapshot);
        }
    }
    memory[lane] = Lane::pack(s);
}

// Multi-slot verify2 E4M3 KV + optional indexer cache append (T = 2*C).
// Grid: 2*C, Block: 96 (3 warps of 32 lanes: K, V, idx_k).
template <int = 0>
__global__ void attn_cache_append_multislot_verify2_dev_kernel(std::uint8_t *__restrict__ kv_all,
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
    const unsigned tok = blockIdx.x, slot = tok >> 1U, sub = tok & 1U;
    const unsigned pos = d_pos_slots[slot] + sub;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7, m_groups = (m + 127U) >> 7;
    std::uint8_t *kv = kv_all + size_t(slot) * kv_stride;
    float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    std::uint8_t *idx = idx_all + size_t(slot) * idx_stride;
    float *idx_scales = idx_scales_all + size_t(slot) * idx_sc_stride;
    const float *k = k_b + size_t(tok) * d;
    const float *v = v_b + size_t(tok) * d;
    const float *ik = idx_k_b + size_t(tok) * m;

    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            encode_e4m3_group_128(k + off, kv + size_t(pos) * 2 * d + off,
                                  kv_scales + size_t(pos) * 2 * d_groups + g, len, lane);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            encode_e4m3_group_128(v + off, kv + (size_t(pos) * 2 + 1) * d + off,
                                  kv_scales + (size_t(pos) * 2 + 1) * d_groups + g, len, lane);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, m - off);
            encode_e4m3_group_128(ik + off, idx + size_t(pos) * m + off,
                                  idx_scales + size_t(pos) * m_groups + g, len, lane);
        }
    }
}

// Multi-slot verify2 E4M3 MQA online-softmax decode attention (T = 2*C).
// Based on attn_decode_mqa_multislot_dev_kernel's aligned uint32_t wave32 fast path.
// Grid: dim3(attn_heads, 2*C), Block: 256, smem: d * sizeof(float).
template <int = 0>
__global__ void attn_decode_mqa_multislot_verify2_dev_kernel(const std::uint8_t *__restrict__ kv_all,
                                                             const float *__restrict__ kv_scales_all,
                                                             const float *__restrict__ q_b,
                                                             float *__restrict__ out_b,
                                                             const unsigned *__restrict__ d_pos_slots,
                                                             unsigned attn_heads, unsigned d,
                                                             size_t kv_stride, size_t kv_sc_stride) {
    namespace sf = ::strix::weight::scalar_float;

    const unsigned h = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const unsigned slot = tok >> 1U, sub = tok & 1U;
    const unsigned wid = tid >> 5, lane = tid & 31U;
    const unsigned n = d_pos_slots[slot] + sub + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;
    const std::uint8_t *kv = kv_all + size_t(slot) * kv_stride;
    const float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    const float *q = q_b + size_t(tok) * attn_heads * d + h * d;
    float *out = out_b + size_t(tok) * attn_heads * d + h * d;

    if (d == 256U) {
        __shared__ float s_m[8], s_l[8], s_o[8][256];
        const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(kv) & 3U) == 0U) &&
                              ((kv_stride & 3U) == 0U);
        if (aligned4) {
            float qv[8], ov[8]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];
            const unsigned bshift = (lane & 3U) * 8U;
            const unsigned base_src = lane >> 2;
            float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f;
            for (unsigned t = wid; t < n; t += 8U) {
                const auto *k_u32 = reinterpret_cast<const std::uint32_t *>(kv + size_t(t) * 512U);
                const std::uint32_t k0 = k_u32[lane];
                const std::uint32_t k1 = k_u32[lane + 32U];
                const float *k_sc = kv_scales + size_t(t) * 2U * d_groups;
                const float ks0 = k_sc[0];
                const float ks1 = k_sc[1];
                float dot = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::uint32_t w = __shfl(k0, static_cast<int>(base_src + unsigned(k) * 8U), 32);
                    const std::uint8_t kb = static_cast<std::uint8_t>((w >> bshift) & 0xffU);
                    dot = fmaf(qv[k], sf::e4m3(kb) * ks0, dot);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::uint32_t w = __shfl(k1, static_cast<int>(base_src + unsigned(k) * 8U), 32);
                    const std::uint8_t kb = static_cast<std::uint8_t>((w >> bshift) & 0xffU);
                    dot = fmaf(qv[4 + k], sf::e4m3(kb) * ks1, dot);
                }
                const float score = warp_bcast32(warp_sum32(dot), 0) * inv_sqrt_d;
                const float new_max = fmaxf(m_max, score);
                const float alpha = expf(m_max - new_max);
                const float beta = expf(score - new_max);
                const auto *v_u32 = reinterpret_cast<const std::uint32_t *>(kv + (size_t(t) * 2U + 1U) * 256U);
                const std::uint32_t v0 = v_u32[lane];
                const std::uint32_t v1 = v_u32[lane + 32U];
                const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * d_groups;
                const float vs0 = v_sc[0];
                const float vs1 = v_sc[1];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const std::uint8_t vb0 = static_cast<std::uint8_t>((v0 >> (b * 8)) & 0xffU);
                    const float v_val0 = sf::e4m3(vb0) * vs0;
                    ov[b] = ov[b] * alpha + beta * v_val0;
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const std::uint8_t vb1 = static_cast<std::uint8_t>((v1 >> (b * 8)) & 0xffU);
                    const float v_val1 = sf::e4m3(vb1) * vs1;
                    ov[4 + b] = ov[4 + b] * alpha + beta * v_val1;
                }
                l_sum = l_sum * alpha + beta;
                m_max = new_max;
            }
            if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                s_o[wid][lane * 4U + b] = ov[b];
                s_o[wid][128U + lane * 4U + b] = ov[4 + b];
            }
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
                        for (int b = 0; b < 4; ++b) {
                            go[b] = fmaf(s_o[w][lane * 4U + b], sc, go[b]);
                            go[4 + b] = fmaf(s_o[w][128U + lane * 4U + b], sc, go[4 + b]);
                        }
                    }
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    out[lane * 4U + b] = go[b] / gl;
                    out[128U + lane * 4U + b] = go[4 + b] / gl;
                }
            }
            return;
        }
        strix::attn_core::split_decode::online_e4m3_256<false>(kv, kv_scales, q, out, 0U, n, inv_sqrt_d, s_m, s_l, s_o);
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

template <int = 0, typename StateT = float>
__global__ void gdp_restore_slot_snap_kernel(StateT *__restrict__ state_slots,
                                             const StateT *__restrict__ snap_slots,
                                             const unsigned *__restrict__ d_accept,
                                             size_t stride) {
    const unsigned slot = blockIdx.y;
    if (d_accept[slot] != 0U) return;
    using Pack = typename GdpStateLane<StateT>::Pack;
    const size_t n4 = stride >> 2U;
    Pack *dst = reinterpret_cast<Pack *>(state_slots + size_t(slot) * stride);
    const Pack *src = reinterpret_cast<const Pack *>(snap_slots + size_t(slot) * stride);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = src[i];
}

template <int = 0>
__global__ void mtp_dec_pos_slots_kernel(const unsigned *__restrict__ d_pos_slots,
                                         unsigned *__restrict__ d_mtp_pos_slots, unsigned C) {
    const unsigned c = threadIdx.x;
    if (c < C) d_mtp_pos_slots[c] = d_pos_slots[c] - 1U;
}

template <int = 0>
__global__ void mtp_interleave_verify_ids_kernel(const unsigned *__restrict__ d_tok_slots,
                                                 const unsigned *__restrict__ d_draft_slots,
                                                 unsigned *__restrict__ d_out_ids, unsigned C) {
    const unsigned c = threadIdx.x;
    if (c < C) {
        d_out_ids[c * 2U + 0U] = d_tok_slots[c];
        d_out_ids[c * 2U + 1U] = d_draft_slots[c];
    }
}

template <int = 0>
__global__ void mtp_concat_norm_batch_kernel(const float *__restrict__ emb_b,
                                             const float *__restrict__ prev_h_b,
                                             const float *__restrict__ enorm,
                                             const float *__restrict__ hnorm,
                                             float *__restrict__ out_b,
                                             unsigned H, float eps, bool h_first) {
    const unsigned tok = blockIdx.x;
    const float *emb = emb_b + size_t(tok) * H;
    const float *prev_h = prev_h_b + size_t(tok) * H;
    float *out = out_b + size_t(tok) * (H * 2U);
    __shared__ float se[8], sh[8];
    const unsigned tid = threadIdx.x, wid = tid >> 5, lane = tid & 31U;
    float sse = 0.f, ssh = 0.f;
    for (unsigned i = tid; i < H; i += blockDim.x) {
        const float ve = emb[i], vh = prev_h[i];
        sse = fmaf(ve, ve, sse);
        ssh = fmaf(vh, vh, ssh);
    }
    sse = warp_sum32(sse);
    ssh = warp_sum32(ssh);
    if (lane == 0) { se[wid] = sse; sh[wid] = ssh; }
    __syncthreads();
    if (tid == 0) {
        float te = 0.f, th = 0.f;
        for (int w = 0; w < 8; ++w) { te += se[w]; th += sh[w]; }
        se[0] = rsqrtf(te / float(H) + eps);
        sh[0] = rsqrtf(th / float(H) + eps);
    }
    __syncthreads();
    const float ie = se[0], ih = sh[0];
    float *oe = h_first ? (out + H) : out;
    float *oh = h_first ? out : (out + H);
    for (unsigned i = tid; i < H; i += blockDim.x) {
        oe[i] = emb[i] * ie * enorm[i];
        oh[i] = prev_h[i] * ih * hnorm[i];
    }
}

template <int = 0>
__global__ void rmsnorm_rows_kernel(const float *__restrict__ src_b, float *__restrict__ dst_b,
                                    const float *__restrict__ gain, unsigned n, float eps) {
    __shared__ float smem[8];
    const unsigned tok = blockIdx.x;
    const unsigned tid = threadIdx.x, wid = tid >> 5, lane = tid & 31U;
    const float *src = src_b + size_t(tok) * n;
    float *dst = dst_b + size_t(tok) * n;
    float ss = 0.f;
    for (unsigned j = tid; j < n; j += blockDim.x) {
        const float v = src[j];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum32(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += smem[w];
        smem[0] = rsqrtf(total / float(n) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (unsigned j = tid; j < n; j += blockDim.x)
        dst[j] = src[j] * gain[j] * inv;
}

template <int = 0>
__global__ void mtp_add2_batch_kernel(float *__restrict__ h_b, const float *__restrict__ a_b,
                                      const float *__restrict__ b_b, unsigned n_total) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_total) h_b[i] += a_b[i] + (b_b ? b_b[i] : 0.f);
}

template <int = 0>
__global__ void map_shortlist_ids_batch_kernel(unsigned *__restrict__ ids,
                                               const unsigned *__restrict__ to_vocab,
                                               unsigned n) {
    const unsigned i = threadIdx.x;
    if (i < n) ids[i] = to_vocab[ids[i]];
}

template <int = 0>
__global__ void mtp_copy_prev_h_slots_kernel(float *__restrict__ prev_h_slots,
                                             const float *__restrict__ h_verify_b,
                                             const unsigned *__restrict__ d_accept,
                                             unsigned H) {
    const unsigned slot = blockIdx.y;
    const unsigned acc = d_accept[slot] ? 1U : 0U;
    const float *src = h_verify_b + size_t(slot * 2U + acc) * H;
    float *dst = prev_h_slots + size_t(slot) * H;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

}  // namespace strix::hip::core::nano_slot
