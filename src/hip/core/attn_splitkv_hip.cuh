#pragma once
// Thin HIP wrapper over the shared vectorized Split-KV + MQA-G4 kernel in
// src/attn_core/split_decode_e4m3.cuh (d == 256, E4M3 KV cache).
//
// Keeps kDefaultSplits = kMaxSplits = 32 for gfx1151 (wave32) decode; automatically uses
// the MQA-G4 path when (attn_heads % 4) == 0 for 4x fewer KV loads.

#include "attn_core/split_decode_e4m3.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::hip::core::attn_splitkv {

namespace shared = ::strix::attn_core::split_decode::vec;

inline constexpr unsigned kHeadDim = shared::kHeadDim;
inline constexpr unsigned kWarpsPerBlock = shared::kWarpsPerBlock;
inline constexpr unsigned kThreadsPerBlock = shared::kThreadsPerBlock;
inline constexpr unsigned kDefaultSplits = 32U;
inline constexpr unsigned kMaxSplits = 32U;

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
    hipStream_t stream, bool adaptive = false) {
    // Capture a fixed grid. Inactive split CTAs return before touching scratch.
    if (adaptive && T == 1U && num_splits == kDefaultSplits && attn_heads % shared::kMqaGroup == 0U) {
        static_assert(kMaxSplits == attn::decode_splits(1025U));
        shared::attn_splitkv_mqa_g4_d256_kernel<0, false, false, true>
            <<<dim3(attn_heads / shared::kMqaGroup, kMaxSplits), kThreadsPerBlock, 0, stream>>>(
                kv, kv_scales, q_b, partial_m, partial_l, partial_o, d_pos0, attn_heads, kMaxSplits);
        shared::attn_splitkv_merge_d256_kernel<kMaxSplits><<<attn_heads, kThreadsPerBlock, 0, stream>>>(
            partial_m, partial_l, partial_o, out_b, attn_heads, d_pos0);
        return;
    }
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
    hipStream_t stream) {
    shared::launch_splitkv_multislot_d256<kDefaultSplits, kMaxSplits, Verify2>(
        kv, kv_scales, q_b, out_b, partial_m, partial_l, partial_o, d_pos_slots,
        attn_heads, T, num_splits, kv_stride, kv_sc_stride, stream);
}

}  // namespace strix::hip::core::attn_splitkv
