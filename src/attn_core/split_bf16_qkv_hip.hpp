#pragma once

#include <cstddef>
#include <cstdint>

#include "../ops/norm/modulated_bf16_hip.hpp"

namespace strix::attn_core {

// one wave per (row, head, q|k): 8 waves per block, grid (rows, 2 * Heads / 8)
template <unsigned Heads, unsigned HeadDim, unsigned RotaryHalf>
__global__ void __launch_bounds__(256) split_qk_norm_rope_kernel(const std::uint16_t* __restrict__ qkv, std::uint32_t S,
    const std::uint16_t* __restrict__ qw, const std::uint16_t* __restrict__ kw, const std::uint16_t* __restrict__ cs,
    const std::uint16_t* __restrict__ sn, float eps, std::uint16_t* __restrict__ q, std::uint16_t* __restrict__ k,
    std::uint32_t* __restrict__ head_sumsq_max) {
    __shared__ std::uint16_t lds[8][HeadDim];
    const std::uint32_t r = blockIdx.x;
    const unsigned wv = threadIdx.x >> 5U, t = threadIdx.x & 31U;
    const std::uint32_t hk = blockIdx.y * 8U + wv;  // Q heads followed by K heads.
    const bool is_k = hk >= Heads;
    const std::uint32_t head = is_k ? hk - Heads : hk;
    const std::uint16_t* src = qkv + static_cast<std::size_t>(r) * 3U * (Heads * HeadDim) + (is_k ? (Heads * HeadDim) : 0U) + head * HeadDim;
    const std::uint16_t* w = is_k ? kw : qw;
    const float ss = ops::norm::cascade_wave_sumsq(HeadDim, [&](std::uint32_t e) { return numeric::bf16_bits::bf16_to_float(src[e]); });
    const float inv = ops::norm::rms_inv(ss, HeadDim, eps);
    for (std::uint32_t e = t; e < HeadDim; e += 32U) lds[wv][e] = weight::scalar_float::bf16_encode((numeric::bf16_bits::bf16_to_float(src[e]) * inv) * numeric::bf16_bits::bf16_to_float(w[e]));
    __syncthreads();
    std::uint16_t* dst = (is_k ? k : q) + (static_cast<std::size_t>(r) * Heads + head) * HeadDim;
    float osq = 0.0F;
    for (std::uint32_t e = t; e < HeadDim; e += 32U) {
        std::uint16_t o = lds[wv][e];
        if (cs && e < 2U * RotaryHalf) {
            const std::uint32_t i = e < RotaryHalf ? e : e - RotaryHalf;
            const float a = numeric::bf16_bits::bf16_to_float(lds[wv][i]), b = numeric::bf16_bits::bf16_to_float(lds[wv][RotaryHalf + i]);
            const float c = numeric::bf16_bits::bf16_to_float(cs[static_cast<std::size_t>(r) * RotaryHalf + i]), s = numeric::bf16_bits::bf16_to_float(sn[static_cast<std::size_t>(r) * RotaryHalf + i]);
            o = e < RotaryHalf ? weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(weight::scalar_float::bf16_encode(a * c)) + b * (-s)) : weight::scalar_float::bf16_encode(numeric::bf16_bits::bf16_to_float(weight::scalar_float::bf16_encode(b * c)) + a * s);
        }
        dst[e] = o;
        osq += numeric::bf16_bits::bf16_to_float(o) * numeric::bf16_bits::bf16_to_float(o);
    }
    if (head_sumsq_max) {
        for (unsigned d = 16U; d > 0U; d >>= 1U) osq += __shfl_xor(osq, d, 32);
        // non-negative floats order as their bits; read first so that only increases take the atomic
        const std::uint32_t bits = __float_as_uint(osq);
        if (t == 0U && bits > *static_cast<volatile const std::uint32_t*>(head_sumsq_max + hk)) atomicMax(head_sumsq_max + hk, bits);
    }
}

// V^T: block = Rows rows x one head (128 dims) through LDS; 256 threads; 32-bit loads, contiguous V^T stores.
template <unsigned Heads, unsigned HeadDim, unsigned Rows = 128>
__global__ void __launch_bounds__(256) transpose_packed_v_kernel(const std::uint16_t* __restrict__ qkv, std::uint32_t S, std::uint16_t* __restrict__ vt,
    std::uint64_t pitch) {
    static_assert(Rows == 64 || Rows == 128);
    __shared__ std::uint16_t tile[Rows][HeadDim + 2];
    const std::uint32_t r0 = blockIdx.x * Rows, head = blockIdx.y;
    for (std::uint32_t i = threadIdx.x; i < Rows * (HeadDim / 2U); i += 256U) {
        const std::uint32_t rr = i / (HeadDim / 2U), d2 = i % (HeadDim / 2U);
        if (r0 + rr < S) {
            const std::uint32_t v = *reinterpret_cast<const std::uint32_t*>(
                qkv + static_cast<std::size_t>(r0 + rr) * 3U * (Heads * HeadDim) + 2U * (Heads * HeadDim) + head * HeadDim + 2U * d2);
            tile[rr][2U * d2] = static_cast<std::uint16_t>(v & 0xffffU);
            tile[rr][2U * d2 + 1U] = static_cast<std::uint16_t>(v >> 16U);
        }
    }
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < Rows * HeadDim; i += 256U) {
        const std::uint32_t d = i / Rows, rr = i % Rows;
        if (r0 + rr < S) vt[(static_cast<std::size_t>(head) * HeadDim + d) * pitch + r0 + rr] = tile[rr][d];
    }
}

}  // namespace strix::attn_core
