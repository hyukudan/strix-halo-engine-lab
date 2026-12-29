#pragma once
// Thin CUDA wrapper over the shared vectorized Split-KV + MQA-G4 kernel in
// src/attn_core/split_decode_e4m3.cuh (d == 256, E4M3 KV cache).
//
// Keeps kDefaultSplits = kMaxSplits = 64 for wide NVIDIA GPUs (16 heads x 64 splits = 1024 CTAs;
// 4 MQA-G4 groups x 64 splits = 256 CTAs across 188 SMs on RTX PRO 6000 Blackwell).

#include "attn_core/split_decode_e4m3.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core::attn_splitkv {

namespace shared = ::strix::attn_core::split_decode::vec;

inline constexpr unsigned kHeadDim = shared::kHeadDim;
inline constexpr unsigned kWarpsPerBlock = shared::kWarpsPerBlock;
inline constexpr unsigned kThreadsPerBlock = shared::kThreadsPerBlock;
inline constexpr unsigned kDefaultSplits = 64U;
inline constexpr unsigned kMaxSplits = 64U;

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
    shared::launch_splitkv_d256<kDefaultSplits, kMaxSplits>(
        kv, kv_scales, q_b, out_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, T, num_splits, stream);
}

template <bool Verify2 = false>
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
    cudaStream_t stream) {
    shared::launch_splitkv_multislot_d256<kDefaultSplits, kMaxSplits, Verify2>(
        kv, kv_scales, q_b, out_b, partial_m, partial_l, partial_o, d_pos_slots,
        attn_heads, T, num_splits, kv_stride, kv_sc_stride, stream);
}

}  // namespace strix::cuda::core::attn_splitkv
