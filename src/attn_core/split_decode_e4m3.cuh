#pragma once
#include "strix/weight/formats/scalar_float.hpp"
#include <cstddef>
#include <cstdint>

namespace strix::attn_core::split_decode {
// One 256-thread block per local query head. Interleaved K,V rows have
// two scales each. The contiguous split schedule uses XOR and exports
// unnormalized partials. The whole-row schedule uses down + broadcast.
template<bool Partial>
__device__ __forceinline__ void online_e4m3_256(
    const std::uint8_t* kv, const float* kv_scales, const float* q, float* out,
    unsigned begin, unsigned end, float inv_sqrt_d,
    float* s_m, float* s_l, float (*s_o)[256],
    float* maximum = nullptr, float* mass = nullptr) {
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
        for (int k = 0; k < 8; ++k) {
            const unsigned col = lane + k * 32U;
            dot = fmaf(qv[k], sf::e4m3(k_row[col]) * k_sc[col >> 7], dot);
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
        const float alpha = expf(m_max - new_max);
        const float beta = expf(score - new_max);
        const std::uint8_t *v_row = kv + (size_t(t) * 2U + 1U) * 256U;
        const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * 2U;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned col = lane + k * 32U;
            const float v_val = sf::e4m3(v_row[col]) * v_sc[col >> 7];
            ov[k] = ov[k] * alpha + beta * v_val;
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
                const float sc = expf(s_m[w] - gm);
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

template<bool Partial>
__device__ __forceinline__ void online_e4m3_256(
    const std::uint8_t* kv, const float* kv_scales, const float* q, float* out,
    unsigned begin, unsigned end, float inv_sqrt_d, float* maximum = nullptr, float* mass = nullptr) {
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    online_e4m3_256<Partial>(kv, kv_scales, q, out, begin, end, inv_sqrt_d, s_m, s_l, s_o, maximum, mass);
}

}  // namespace strix::attn_core::split_decode
