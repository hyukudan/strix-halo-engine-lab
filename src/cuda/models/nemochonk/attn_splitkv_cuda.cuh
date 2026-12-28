#pragma once
// Deterministic Split-KV decode attention + online-softmax merge kernels for CUDA (d == 256, E4M3 KV cache).
//
// Mirror of src/hip/core/attn_splitkv_hip.cuh for wide NVIDIA GPUs (e.g. RTX PRO 6000 Blackwell, 188 SMs).
// Without split-KV, decode (T=1..2) launches only `attn_heads` (16) CTAs — leaving >90% of the GPU idle
// as context grows past 2K tokens. Splitting [0, n) into 32 contiguous segments launches 512 CTAs (16x32),
// saturating all SMs while staying static-grid, CUDA-Graph safe, and bit-for-bit deterministic.

#include "attn_core/split_decode_e4m3.cuh"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::attn_splitkv {

inline constexpr unsigned kHeadDim = 256U;
inline constexpr unsigned kWarpsPerBlock = 8U;
inline constexpr unsigned kThreadsPerBlock = 256U;
inline constexpr unsigned kDefaultSplits = 32U;
inline constexpr unsigned kMaxSplits = 64U;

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
    strix::attn_core::split_decode::online_e4m3_256<true>(
        kv, kv_scales, q, partial_o + o_base, t_begin, t_end, 0.0625f,
        partial_m + ml_idx, partial_l + ml_idx);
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
    attn_splitkv_d256_kernel<0><<<dim3(attn_heads, num_splits, T), kThreadsPerBlock, 0, stream>>>(
        kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, num_splits);
    attn_splitkv_merge_d256_kernel<0><<<dim3(attn_heads, T), kThreadsPerBlock, 0, stream>>>(
        partial_m, partial_l, partial_o, out_b, attn_heads, num_splits);
}

}  // namespace strix::cuda::core::attn_splitkv
