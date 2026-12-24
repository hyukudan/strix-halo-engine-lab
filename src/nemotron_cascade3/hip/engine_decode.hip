#include "engine_internal.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strix::nemotron_cascade3::hip_detail {
namespace {

__global__ void set_decode_scalars_kernel(std::uint32_t* __restrict__ d_tok, std::uint32_t tok,
                                          std::uint32_t* __restrict__ d_pos, std::uint32_t pos) {
    d_tok[0] = tok;
    d_pos[0] = pos;
}

// 2-row/Wave32 exact FP32 router GEMV (halves x reads across 128 experts).
__global__ __launch_bounds__(128) void fp32_router_gemv_2row_kernel(const float* __restrict__ weight,
                                                                    const float* __restrict__ x,
                                                                    float* __restrict__ y,
                                                                    std::uint32_t n_experts,
                                                                    std::uint32_t hidden) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row0 = (static_cast<std::uint32_t>(blockIdx.x) * 4U + wave) * 2U;
    if (row0 >= n_experts) return;
    const bool has_r1 = (row0 + 1U < n_experts);

    const float* w0 = weight + static_cast<std::size_t>(row0) * hidden;
    const float* w1 = has_r1 ? (weight + static_cast<std::size_t>(row0 + 1U) * hidden) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((hidden & 3U) == 0U) {
        const float4* w0_4 = reinterpret_cast<const float4*>(w0);
        const float4* w1_4 = reinterpret_cast<const float4*>(w1);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const std::uint32_t chunks = hidden >> 2U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const float4 xv = x4[c];
            const float4 v0 = w0_4[c];
            acc0 = fmaf(v0.x, xv.x, acc0);
            acc0 = fmaf(v0.y, xv.y, acc0);
            acc0 = fmaf(v0.z, xv.z, acc0);
            acc0 = fmaf(v0.w, xv.w, acc0);
            if (has_r1) {
                const float4 v1 = w1_4[c];
                acc1 = fmaf(v1.x, xv.x, acc1);
                acc1 = fmaf(v1.y, xv.y, acc1);
                acc1 = fmaf(v1.z, xv.z, acc1);
                acc1 = fmaf(v1.w, xv.w, acc1);
            }
        }
    } else {
        for (std::uint32_t k = lane; k < hidden; k += 32U) {
            const float xv = x[k];
            acc0 = fmaf(w0[k], xv, acc0);
            if (has_r1) acc1 = fmaf(w1[k], xv, acc1);
        }
    }
    acc0 = c3_wave32_sum(acc0);
    if (has_r1) acc1 = c3_wave32_sum(acc1);
    if (lane == 0U) {
        y[row0] = acc0;
        if (has_r1) y[row0 + 1U] = acc1;
    }
}

// ============================================================================
// High-bandwidth 2-row/Wave32 dot helper (SoA 16B-aligned + native v_dot2_f32_f16)
// ============================================================================

template <WeightFormat Fmt>
__device__ __forceinline__ void wave32_dot_2rows(const std::uint8_t* w_row0, const std::uint8_t* w_row1,
                                                 const std::uint16_t* s_row0, const std::uint16_t* s_row1,
                                                 bool has_r1,
                                                 const float* x_f32, const std::uint16_t* x_f16,
                                                 std::uint32_t in_dim, std::uint32_t lane,
                                                 float& out0, float& out1) noexcept {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if constexpr (Fmt == WeightFormat::bf16) {
        const auto* wb0 = reinterpret_cast<const std::uint16_t*>(w_row0);
        const auto* wb1 = reinterpret_cast<const std::uint16_t*>(w_row1);
        if ((in_dim & 7U) == 0U && ((reinterpret_cast<std::uintptr_t>(wb0) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f32) & 15U) == 0U)) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(wb0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wb1);
            const float4* xv = reinterpret_cast<const float4*>(x_f32);
            const std::uint32_t chunks = in_dim >> 3U;
            for (std::uint32_t c = lane; c < chunks; c += 32U) {
                const uint4 q0 = wv0[c];
                const uint4 q1 = has_r1 ? wv1[c] : uint4{0, 0, 0, 0};
                const float4 x0 = xv[c * 2U + 0U];
                const float4 x1 = xv[c * 2U + 1U];
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.x & 0xFFFFU)), x0.x, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.x >> 16U)), x0.y, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.y & 0xFFFFU)), x0.z, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.y >> 16U)), x0.w, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.z & 0xFFFFU)), x1.x, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.z >> 16U)), x1.y, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.w & 0xFFFFU)), x1.z, acc0);
                acc0 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q0.w >> 16U)), x1.w, acc0);
                if (has_r1) {
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.x & 0xFFFFU)), x0.x, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.x >> 16U)), x0.y, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.y & 0xFFFFU)), x0.z, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.y >> 16U)), x0.w, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.z & 0xFFFFU)), x1.x, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.z >> 16U)), x1.y, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.w & 0xFFFFU)), x1.z, acc1);
                    acc1 = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(q1.w >> 16U)), x1.w, acc1);
                }
            }
        } else {
            for (std::uint32_t k = lane; k < in_dim; k += 32U) {
                const float xv = x_f32[k];
                acc0 = fmaf(c3_bf16_to_f32(wb0[k]), xv, acc0);
                if (has_r1) acc1 = fmaf(c3_bf16_to_f32(wb1[k]), xv, acc1);
            }
        }
    } else if constexpr (Fmt == WeightFormat::fp16) {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if (x_f16 != nullptr && (in_dim & 7U) == 0U &&
            ((reinterpret_cast<std::uintptr_t>(w_row0) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U)) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_row0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(w_row1);
            const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
            const std::uint32_t chunks = in_dim >> 3U;
            for (std::uint32_t c = lane; c < chunks; c += 32U) {
                const uint4 q0 = wv0[c];
                const uint4 q1 = has_r1 ? wv1[c] : uint4{0, 0, 0, 0};
                const uint4 xq = xv[c];
                const auto xh0 = __builtin_bit_cast(Half2, xq.x);
                const auto xh1 = __builtin_bit_cast(Half2, xq.y);
                const auto xh2 = __builtin_bit_cast(Half2, xq.z);
                const auto xh3 = __builtin_bit_cast(Half2, xq.w);
                acc0 = c3_fdot2(__builtin_bit_cast(Half2, q0.x), xh0, acc0);
                acc0 = c3_fdot2(__builtin_bit_cast(Half2, q0.y), xh1, acc0);
                acc0 = c3_fdot2(__builtin_bit_cast(Half2, q0.z), xh2, acc0);
                acc0 = c3_fdot2(__builtin_bit_cast(Half2, q0.w), xh3, acc0);
                if (has_r1) {
                    acc1 = c3_fdot2(__builtin_bit_cast(Half2, q1.x), xh0, acc1);
                    acc1 = c3_fdot2(__builtin_bit_cast(Half2, q1.y), xh1, acc1);
                    acc1 = c3_fdot2(__builtin_bit_cast(Half2, q1.z), xh2, acc1);
                    acc1 = c3_fdot2(__builtin_bit_cast(Half2, q1.w), xh3, acc1);
                }
            }
        } else
#endif
        {
            const auto* wh0 = reinterpret_cast<const std::uint16_t*>(w_row0);
            const auto* wh1 = reinterpret_cast<const std::uint16_t*>(w_row1);
            for (std::uint32_t k = lane; k < in_dim; k += 32U) {
                const float xv = x_f16 ? c3_fp16_to_f32(x_f16[k]) : x_f32[k];
                acc0 = fmaf(c3_fp16_to_f32(wh0[k]), xv, acc0);
                if (has_r1) acc1 = fmaf(c3_fp16_to_f32(wh1[k]), xv, acc1);
            }
        }
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        const std::uint32_t num_blocks = in_dim >> 5U;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if (x_f16 != nullptr && ((reinterpret_cast<std::uintptr_t>(w_row0) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U)) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_row0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(w_row1);
            const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
            const std::uint32_t half = lane & 1U;
            for (std::uint32_t blk = lane >> 1U; blk < num_blocks; blk += 16U) {
                const std::uint32_t c_idx = blk * 2U + half;
                const uint4 q0 = wv0[c_idx];
                const uint4 q1 = has_r1 ? wv1[c_idx] : uint4{0, 0, 0, 0};
                const float d0 = c3_fp16_to_f32(s_row0[blk]);
                const float d1 = has_r1 ? c3_fp16_to_f32(s_row1[blk]) : 0.0f;
                const uint4 xa = xv[c_idx * 2U + 0U];
                const uint4 xb = xv[c_idx * 2U + 1U];
                const auto xh0 = __builtin_bit_cast(Half2, xa.x);
                const auto xh1 = __builtin_bit_cast(Half2, xa.y);
                const auto xh2 = __builtin_bit_cast(Half2, xa.z);
                const auto xh3 = __builtin_bit_cast(Half2, xa.w);
                const auto xh4 = __builtin_bit_cast(Half2, xb.x);
                const auto xh5 = __builtin_bit_cast(Half2, xb.y);
                const auto xh6 = __builtin_bit_cast(Half2, xb.z);
                const auto xh7 = __builtin_bit_cast(Half2, xb.w);
                {
                    const std::uint32_t b0 = q0.x ^ 0x80808080U;
                    const std::uint32_t b1 = q0.y ^ 0x80808080U;
                    const std::uint32_t b2 = q0.z ^ 0x80808080U;
                    const std::uint32_t b3 = q0.w ^ 0x80808080U;
                    float dot = 0.0f;
                    dot = c3_fdot2(c3_q8_pair_to_half2(b0, 0U), xh0, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b0, 1U), xh1, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b1, 0U), xh2, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b1, 1U), xh3, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b2, 0U), xh4, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b2, 1U), xh5, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b3, 0U), xh6, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b3, 1U), xh7, dot);
                    acc0 = fmaf(d0, dot, acc0);
                }
                if (has_r1) {
                    const std::uint32_t b0 = q1.x ^ 0x80808080U;
                    const std::uint32_t b1 = q1.y ^ 0x80808080U;
                    const std::uint32_t b2 = q1.z ^ 0x80808080U;
                    const std::uint32_t b3 = q1.w ^ 0x80808080U;
                    float dot = 0.0f;
                    dot = c3_fdot2(c3_q8_pair_to_half2(b0, 0U), xh0, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b0, 1U), xh1, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b1, 0U), xh2, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b1, 1U), xh3, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b2, 0U), xh4, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b2, 1U), xh5, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b3, 0U), xh6, dot);
                    dot = c3_fdot2(c3_q8_pair_to_half2(b3, 1U), xh7, dot);
                    acc1 = fmaf(d1, dot, acc1);
                }
            }
        } else
#endif
        {
            for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
                const float xv = x_f16 ? c3_fp16_to_f32(x_f16[blk * 32U + lane]) : x_f32[blk * 32U + lane];
                acc0 = fmaf(c3_fp16_to_f32(s_row0[blk]) * static_cast<float>(static_cast<std::int8_t>(w_row0[blk * 32U + lane])), xv, acc0);
                if (has_r1) {
                    acc1 = fmaf(c3_fp16_to_f32(s_row1[blk]) * static_cast<float>(static_cast<std::int8_t>(w_row1[blk * 32U + lane])), xv, acc1);
                }
            }
        }
    } else {  // WeightFormat::int4 (SoA interleaved, 1 lane/block -> 16B uint4 global_load_b128!)
        const std::uint32_t num_blocks = in_dim >> 5U;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if (x_f16 != nullptr && ((reinterpret_cast<std::uintptr_t>(w_row0) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x_f16) & 15U) == 0U)) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_row0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(w_row1);
            const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
            for (std::uint32_t blk = lane; blk < num_blocks; blk += 32U) {
                const uint4 q0 = wv0[blk];
                const uint4 q1 = has_r1 ? wv1[blk] : uint4{0, 0, 0, 0};
                const float d0 = c3_fp16_to_f32(s_row0[blk]);
                const float d1 = has_r1 ? c3_fp16_to_f32(s_row1[blk]) : 0.0f;
                const uint4 x0 = xv[blk * 4U + 0U];
                const uint4 x1 = xv[blk * 4U + 1U];
                const uint4 x2 = xv[blk * 4U + 2U];
                const uint4 x3 = xv[blk * 4U + 3U];
                auto dot_u4 = [&](const uint4& q) -> float {
                    float dot = 0.0f;
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.x, 0U), __builtin_bit_cast(Half2, x0.x), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.x, 1U), __builtin_bit_cast(Half2, x0.y), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.x, 2U), __builtin_bit_cast(Half2, x0.z), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.x, 3U), __builtin_bit_cast(Half2, x0.w), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.y, 0U), __builtin_bit_cast(Half2, x1.x), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.y, 1U), __builtin_bit_cast(Half2, x1.y), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.y, 2U), __builtin_bit_cast(Half2, x1.z), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.y, 3U), __builtin_bit_cast(Half2, x1.w), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.z, 0U), __builtin_bit_cast(Half2, x2.x), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.z, 1U), __builtin_bit_cast(Half2, x2.y), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.z, 2U), __builtin_bit_cast(Half2, x2.z), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.z, 3U), __builtin_bit_cast(Half2, x2.w), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.w, 0U), __builtin_bit_cast(Half2, x3.x), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.w, 1U), __builtin_bit_cast(Half2, x3.y), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.w, 2U), __builtin_bit_cast(Half2, x3.z), dot);
                    dot = c3_fdot2(c3_int4_byte_to_half2(q.w, 3U), __builtin_bit_cast(Half2, x3.w), dot);
                    return dot;
                };
                acc0 = fmaf(d0, dot_u4(q0), acc0);
                if (has_r1) acc1 = fmaf(d1, dot_u4(q1), acc1);
            }
        } else
#endif
        {
            for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
                const float xv = x_f16 ? c3_fp16_to_f32(x_f16[blk * 32U + lane]) : x_f32[blk * 32U + lane];
                const std::uint8_t p0 = w_row0[blk * 16U + (lane >> 1U)];
                const int q0 = ((lane & 1U) == 0U) ? static_cast<int>(p0 & 0x0FU) : static_cast<int>(p0 >> 4U);
                acc0 = fmaf(c3_fp16_to_f32(s_row0[blk]) * static_cast<float>(q0 - 8), xv, acc0);
                if (has_r1) {
                    const std::uint8_t p1 = w_row1[blk * 16U + (lane >> 1U)];
                    const int q1 = ((lane & 1U) == 0U) ? static_cast<int>(p1 & 0x0FU) : static_cast<int>(p1 >> 4U);
                    acc1 = fmaf(c3_fp16_to_f32(s_row1[blk]) * static_cast<float>(q1 - 8), xv, acc1);
                }
            }
        }
    }
    out0 = c3_wave32_sum(acc0);
    out1 = has_r1 ? c3_wave32_sum(acc1) : 0.0f;
}

// ============================================================================
// Fused Shared + Routed MoE Decode Kernels (100% HIP-Graph capturable)
// ============================================================================

// Single launch computes BOTH routed experts (blockIdx.y = 0..top_k-1) AND shared expert
// (blockIdx.y >= top_k, sliced in chunks of local_moe_inter), applying ReLU^2 and writing
// FP16 activations (for fp16/q8_0/int4) or FP32 activations (for bf16).
template <WeightFormat Fmt>
__global__ __launch_bounds__(128) void moe_fused_up_relu2_decode_kernel(
    const std::uint8_t* __restrict__ experts_up, const std::uint16_t* __restrict__ experts_up_scales,
    std::size_t expert_bytes, std::size_t expert_scale_elems, std::size_t row_bytes, std::size_t scale_row_elems,
    const std::uint8_t* __restrict__ shared_up, const std::uint16_t* __restrict__ shared_up_scales,
    std::uint32_t local_shared_inter,
    const float* __restrict__ x_f32, const std::uint16_t* __restrict__ x_f16,
    const std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ routed_act_f32, std::uint16_t* __restrict__ routed_act_f16,
    float* __restrict__ shared_act_f32, std::uint16_t* __restrict__ shared_act_f16,
    std::uint32_t local_moe_inter, std::uint32_t hidden, std::uint32_t top_k,
    std::uint32_t expert_begin, std::uint32_t local_n_experts) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t local_row0 = (static_cast<std::uint32_t>(blockIdx.x) * 4U + wave) * 2U;
    const std::uint32_t slice = static_cast<std::uint32_t>(blockIdx.y);

    if (slice < top_k) {
        if (local_row0 >= local_moe_inter) return;
        const std::uint32_t expert = topk_ids[slice];
        if (expert < expert_begin || expert >= expert_begin + local_n_experts) return;
        const std::uint32_t local_e = expert - expert_begin;
        const bool has_r1 = (local_row0 + 1U < local_moe_inter);

        const std::uint8_t* base_w = experts_up + static_cast<std::size_t>(local_e) * expert_bytes;
        const std::uint16_t* base_s = experts_up_scales ? (experts_up_scales + static_cast<std::size_t>(local_e) * expert_scale_elems) : nullptr;
        const std::uint8_t* w0 = base_w + static_cast<std::size_t>(local_row0) * row_bytes;
        const std::uint8_t* w1 = has_r1 ? (w0 + row_bytes) : w0;
        const std::uint16_t* s0 = base_s ? (base_s + static_cast<std::size_t>(local_row0) * scale_row_elems) : nullptr;
        const std::uint16_t* s1 = (base_s && has_r1) ? (s0 + scale_row_elems) : s0;

        float acc0 = 0.0f, acc1 = 0.0f;
        wave32_dot_2rows<Fmt>(w0, w1, s0, s1, has_r1, x_f32, x_f16, hidden, lane, acc0, acc1);
        if (lane == 0U) {
            const float a0 = c3_relu2(acc0);
            const float a1 = has_r1 ? c3_relu2(acc1) : 0.0f;
            const std::size_t dst_off = static_cast<std::size_t>(slice) * local_moe_inter + local_row0;
            if constexpr (Fmt == WeightFormat::bf16) {
                routed_act_f32[dst_off] = a0;
                if (has_r1) routed_act_f32[dst_off + 1U] = a1;
            } else {
                routed_act_f16[dst_off] = c3_f32_to_fp16(a0);
                if (has_r1) routed_act_f16[dst_off + 1U] = c3_f32_to_fp16(a1);
            }
        }
        return;
    }

    // Shared expert slice
    const std::uint32_t s_row0 = (slice - top_k) * local_moe_inter + local_row0;
    if (local_row0 >= local_moe_inter || s_row0 >= local_shared_inter) return;
    const bool has_r1 = (local_row0 + 1U < local_moe_inter) && (s_row0 + 1U < local_shared_inter);

    const std::uint8_t* w0 = shared_up + static_cast<std::size_t>(s_row0) * row_bytes;
    const std::uint8_t* w1 = has_r1 ? (w0 + row_bytes) : w0;
    const std::uint16_t* s0 = shared_up_scales ? (shared_up_scales + static_cast<std::size_t>(s_row0) * scale_row_elems) : nullptr;
    const std::uint16_t* s1 = (shared_up_scales && has_r1) ? (s0 + scale_row_elems) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    wave32_dot_2rows<Fmt>(w0, w1, s0, s1, has_r1, x_f32, x_f16, hidden, lane, acc0, acc1);
    if (lane == 0U) {
        const float a0 = c3_relu2(acc0);
        const float a1 = has_r1 ? c3_relu2(acc1) : 0.0f;
        if constexpr (Fmt == WeightFormat::bf16) {
            shared_act_f32[s_row0] = a0;
            if (has_r1) shared_act_f32[s_row0 + 1U] = a1;
        } else {
            shared_act_f16[s_row0] = c3_f32_to_fp16(a0);
            if (has_r1) shared_act_f16[s_row0 + 1U] = c3_f32_to_fp16(a1);
        }
    }
}

// Single launch computes BOTH shared_down + weighted sum of all owned routed experts_down (+ optional residual add).
// 1 row/Wave32 (4 rows/block, 672 blocks = 2688 waves) maximizes CU occupancy across 7 sequential experts!
template <WeightFormat Fmt>
__global__ __launch_bounds__(128) void moe_fused_down_decode_kernel(
    const std::uint8_t* __restrict__ experts_down, const std::uint16_t* __restrict__ experts_down_scales,
    std::size_t expert_bytes, std::size_t expert_scale_elems, std::size_t routed_row_bytes, std::size_t routed_scale_elems,
    const std::uint8_t* __restrict__ shared_down, const std::uint16_t* __restrict__ shared_down_scales,
    std::size_t shared_row_bytes, std::size_t shared_scale_elems, std::uint32_t local_shared_inter,
    const float* __restrict__ routed_act_f32, const std::uint16_t* __restrict__ routed_act_f16,
    const float* __restrict__ shared_act_f32, const std::uint16_t* __restrict__ shared_act_f16,
    const std::uint32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    float* __restrict__ dst_inout,
    std::uint32_t hidden, std::uint32_t local_moe_inter, std::uint32_t top_k,
    std::uint32_t expert_begin, std::uint32_t local_n_experts, bool add_to_dst) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row0 = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row0 >= hidden) return;

    float total0 = 0.0f;
    float dummy = 0.0f;

    // 1. Shared expert down_proj
    if (shared_down != nullptr && local_shared_inter > 0U) {
        const std::uint8_t* w0 = shared_down + static_cast<std::size_t>(row0) * shared_row_bytes;
        const std::uint16_t* s0 = shared_down_scales ? (shared_down_scales + static_cast<std::size_t>(row0) * shared_scale_elems) : nullptr;
        float sh0 = 0.0f;
        wave32_dot_2rows<Fmt>(w0, w0, s0, s0, false, shared_act_f32, shared_act_f16, local_shared_inter, lane, sh0, dummy);
        if (lane == 0U) total0 += sh0;
    }

    // 2. Routed top-K experts down_proj
    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = topk_ids[slot];
        if (expert < expert_begin || expert >= expert_begin + local_n_experts) continue;
        const std::uint32_t local_e = expert - expert_begin;
        const float wt = topk_weights[slot];

        const std::uint8_t* base_w = experts_down + static_cast<std::size_t>(local_e) * expert_bytes;
        const std::uint16_t* base_s = experts_down_scales ? (experts_down_scales + static_cast<std::size_t>(local_e) * expert_scale_elems) : nullptr;
        const std::uint8_t* w0 = base_w + static_cast<std::size_t>(row0) * routed_row_bytes;
        const std::uint16_t* s0 = base_s ? (base_s + static_cast<std::size_t>(row0) * routed_scale_elems) : nullptr;

        const float* a_f32 = routed_act_f32 ? (routed_act_f32 + static_cast<std::size_t>(slot) * local_moe_inter) : nullptr;
        const std::uint16_t* a_f16 = routed_act_f16 ? (routed_act_f16 + static_cast<std::size_t>(slot) * local_moe_inter) : nullptr;

        float acc0 = 0.0f;
        wave32_dot_2rows<Fmt>(w0, w0, s0, s0, false, a_f32, a_f16, local_moe_inter, lane, acc0, dummy);
        if (lane == 0U) total0 = fmaf(wt, acc0, total0);
    }

    if (lane == 0U) {
        if (add_to_dst) dst_inout[row0] += total0;
        else dst_inout[row0] = total0;
    }
}

hipError_t launch_moe_fused_up_decode(const MoeLayerDevice& moe, bool has_shared,
                                      const float* x_f32, const std::uint16_t* x_f16,
                                      const std::uint32_t* topk_ids,
                                      float* routed_act_f32, std::uint16_t* routed_act_f16,
                                      float* shared_act_f32, std::uint16_t* shared_act_f16,
                                      std::uint32_t top_k, std::uint32_t expert_begin,
                                      hipStream_t stream) {
    const auto& bank = moe.experts_up;
    const std::uint32_t local_shared_inter = has_shared ? moe.shared_up.out_dim : 0U;
    const std::uint32_t shared_slices =
        (has_shared && local_shared_inter > 0U) ? ((local_shared_inter + bank.out_dim - 1U) / bank.out_dim) : 0U;
    const dim3 grid((bank.out_dim + 7U) / 8U, top_k + shared_slices);

    auto launch_fmt = [&]<WeightFormat Fmt>() -> hipError_t {
        hipLaunchKernelGGL((moe_fused_up_relu2_decode_kernel<Fmt>), grid, dim3(128U), 0, stream,
                           bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                           bank.row_bytes, bank.scale_row_elems,
                           has_shared ? moe.shared_up.data : nullptr,
                           has_shared ? moe.shared_up.scales : nullptr,
                           local_shared_inter,
                           x_f32, x_f16, topk_ids,
                           routed_act_f32, routed_act_f16, shared_act_f32, shared_act_f16,
                           bank.out_dim, bank.in_dim, top_k, expert_begin, bank.num_experts);
        return hipGetLastError();
    };
    switch (bank.format) {
    case WeightFormat::bf16: return launch_fmt.template operator()<WeightFormat::bf16>();
    case WeightFormat::fp16: return launch_fmt.template operator()<WeightFormat::fp16>();
    case WeightFormat::q8_0: return launch_fmt.template operator()<WeightFormat::q8_0>();
    case WeightFormat::int4: return launch_fmt.template operator()<WeightFormat::int4>();
    }
    return hipErrorInvalidValue;
}

hipError_t launch_moe_fused_down_decode(const MoeLayerDevice& moe, bool has_shared,
                                        const float* routed_act_f32, const std::uint16_t* routed_act_f16,
                                        const float* shared_act_f32, const std::uint16_t* shared_act_f16,
                                        const std::uint32_t* topk_ids, const float* topk_weights,
                                        float* dst_inout, std::uint32_t top_k, std::uint32_t expert_begin,
                                        bool add_to_dst, hipStream_t stream) {
    const auto& bank = moe.experts_down;
    const dim3 grid((bank.out_dim + 3U) / 4U);
    const bool fuse_shared = has_shared && moe.shared_down.data != nullptr && moe.shared_down.format == bank.format;

    auto launch_fmt = [&]<WeightFormat Fmt>() -> hipError_t {
        hipLaunchKernelGGL((moe_fused_down_decode_kernel<Fmt>), grid, dim3(128U), 0, stream,
                           bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                           bank.row_bytes, bank.scale_row_elems,
                           fuse_shared ? moe.shared_down.data : nullptr,
                           fuse_shared ? moe.shared_down.scales : nullptr,
                           fuse_shared ? moe.shared_down.row_bytes : 0U,
                           fuse_shared ? moe.shared_down.scale_row_elems : 0U,
                           fuse_shared ? moe.shared_down.in_dim : 0U,
                           routed_act_f32, routed_act_f16, shared_act_f32, shared_act_f16,
                           topk_ids, topk_weights, dst_inout,
                           bank.out_dim, bank.in_dim, top_k, expert_begin, bank.num_experts, add_to_dst);
        return hipGetLastError();
    };
    switch (bank.format) {
    case WeightFormat::bf16: return launch_fmt.template operator()<WeightFormat::bf16>();
    case WeightFormat::fp16: return launch_fmt.template operator()<WeightFormat::fp16>();
    case WeightFormat::q8_0: return launch_fmt.template operator()<WeightFormat::q8_0>();
    case WeightFormat::int4: return launch_fmt.template operator()<WeightFormat::int4>();
    }
    return hipErrorInvalidValue;
}

// Appends single decode token's K and V into separate BF16 caches at *d_pos.
__global__ __launch_bounds__(128) void kv_append_decode_kernel(const float* __restrict__ qkv_f32,
                                                               std::uint16_t* __restrict__ k_cache,
                                                               std::uint16_t* __restrict__ v_cache,
                                                               const std::uint32_t* __restrict__ d_pos,
                                                               std::uint32_t local_q_w,
                                                               std::uint32_t local_kv_w) {
    const std::uint32_t idx = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= local_kv_w) return;

    const std::uint32_t pos = d_pos[0];
    const std::size_t dst_off = static_cast<std::size_t>(pos) * local_kv_w + idx;
    k_cache[dst_off] = c3_f32_to_bf16(qkv_f32[local_q_w + idx]);
    v_cache[dst_off] = c3_f32_to_bf16(qkv_f32[local_q_w + local_kv_w + idx]);
}

// NoPE GQA Attention decode kernel for C=1 (gfx1151 Wave32 DPP + coalesced BF16 loads).
__global__ __launch_bounds__(256) void nope_gqa_decode_kernel(const float* __restrict__ q_f32,
                                                              const std::uint16_t* __restrict__ k_cache,
                                                              const std::uint16_t* __restrict__ v_cache,
                                                              const std::uint32_t* __restrict__ d_pos,
                                                              std::uint32_t local_q_heads,
                                                              std::uint32_t local_kv_heads,
                                                              std::uint32_t head_dim,
                                                              float* __restrict__ out_f32) {
    const std::uint32_t q_h = static_cast<std::uint32_t>(blockIdx.x);
    if (q_h >= local_q_heads) return;

    const std::uint32_t group = local_q_heads / local_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t seq_len = d_pos[0] + 1U;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWaves = 8U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves * kMaxHeadDim];

    const float* q_ptr = q_f32 + static_cast<std::size_t>(q_h) * head_dim;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(local_kv_heads) * head_dim;
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * head_dim;

    float m_val = c3_neg_inf();
    float l_val = 0.0f;

    if (head_dim == 128U) {
        const std::uint32_t d0 = lane * 4U;
        const float4 q4 = *reinterpret_cast<const float4*>(q_ptr + d0);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (std::uint32_t pos = wave; pos < seq_len; pos += kWaves) {
            const std::size_t base = pos * kv_stride_pos + kv_head_off + d0;
            const uint2 k2 = *reinterpret_cast<const uint2*>(k_cache + base);
            const uint2 v2 = *reinterpret_cast<const uint2*>(v_cache + base);

            float dot = 0.0f;
            dot = fmaf(q4.x, c3_bf16_to_f32(static_cast<std::uint16_t>(k2.x & 0xFFFFU)), dot);
            dot = fmaf(q4.y, c3_bf16_to_f32(static_cast<std::uint16_t>(k2.x >> 16U)), dot);
            dot = fmaf(q4.z, c3_bf16_to_f32(static_cast<std::uint16_t>(k2.y & 0xFFFFU)), dot);
            dot = fmaf(q4.w, c3_bf16_to_f32(static_cast<std::uint16_t>(k2.y >> 16U)), dot);
            dot = c3_wave32_sum(dot) * scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
            const float p = expf(dot - m_new);
            l_val = l_val * alpha + p;
            m_val = m_new;

            o0 = fmaf(p, c3_bf16_to_f32(static_cast<std::uint16_t>(v2.x & 0xFFFFU)), o0 * alpha);
            o1 = fmaf(p, c3_bf16_to_f32(static_cast<std::uint16_t>(v2.x >> 16U)), o1 * alpha);
            o2 = fmaf(p, c3_bf16_to_f32(static_cast<std::uint16_t>(v2.y & 0xFFFFU)), o2 * alpha);
            o3 = fmaf(p, c3_bf16_to_f32(static_cast<std::uint16_t>(v2.y >> 16U)), o3 * alpha);
        }

        if (lane == 0U) {
            s_m[wave] = m_val;
            s_l[wave] = l_val;
        }
        s_o[wave * 128U + d0 + 0U] = o0;
        s_o[wave * 128U + d0 + 1U] = o1;
        s_o[wave * 128U + d0 + 2U] = o2;
        s_o[wave * 128U + d0 + 3U] = o3;
    } else {
        float q_reg[8];
        float o_reg[8];
        const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            q_reg[it] = (d < head_dim) ? q_ptr[d] : 0.0f;
            o_reg[it] = 0.0f;
        }

        for (std::uint32_t pos = wave; pos < seq_len; pos += kWaves) {
            const std::uint16_t* k_ptr = k_cache + pos * kv_stride_pos + kv_head_off;
            const std::uint16_t* v_ptr = v_cache + pos * kv_stride_pos + kv_head_off;

            float dot = 0.0f;
            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) dot = fmaf(q_reg[it], c3_bf16_to_f32(k_ptr[d]), dot);
            }
            dot = c3_wave32_sum(dot) * scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
            const float p = expf(dot - m_new);
            l_val = l_val * alpha + p;
            m_val = m_new;

            for (std::uint32_t it = 0U; it < n_iters; ++it) {
                const std::uint32_t d = lane + it * 32U;
                if (d < head_dim) o_reg[it] = fmaf(p, c3_bf16_to_f32(v_ptr[d]), o_reg[it] * alpha);
            }
        }

        if (lane == 0U) {
            s_m[wave] = m_val;
            s_l[wave] = l_val;
        }
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) s_o[wave * head_dim + d] = o_reg[it];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        const std::uint32_t d = tid;
        float global_m = c3_neg_inf();
        for (std::uint32_t w = 0U; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) global_m = fmaxf(global_m, s_m[w]);
        }
        float total_l = 0.0f;
        float total_o = 0.0f;
        for (std::uint32_t w = 0U; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - global_m);
                total_l += s_l[w] * scale_w;
                total_o += s_o[w * head_dim + d] * scale_w;
            }
        }
        out_f32[static_cast<std::size_t>(q_h) * head_dim + d] = total_o / total_l;
    }
}

inline HipNextNormHint make_next_norm_hint(HipEngine::Impl& impl, std::uint32_t layer_idx,
                                             std::uint32_t rows, bool compute_logits,
                                             bool use_f16_act) noexcept {
    HipNextNormHint hint{};
    const Config& c = impl.config;
    if (layer_idx + 1U < c.layers) {
        const LayerDevice& next_ld = impl.layers[layer_idx + 1U];
        hint.norm_weight = next_ld.norm_weight;
        hint.eps = c.rms_eps;
        hint.rows = rows;
        hint.hidden = c.hidden;
        hint.out_f32 = impl.d_normed_f32;
        hint.out_16 = use_f16_act ? impl.d_normed_16 : nullptr;
        hint.emit_f32 = (next_ld.kind == LayerKind::moe) || !use_f16_act;
        hint.emit_16 = use_f16_act;
        hint.out_is_f16 = true;
    } else if (compute_logits) {
        const bool lm_f16 = format_uses_fp16_act(impl.lm_head.format);
        hint.norm_weight = impl.norm_f;
        hint.eps = c.rms_eps;
        hint.rows = 1U;
        hint.hidden = c.hidden;
        hint.out_f32 = impl.d_normed_f32;
        hint.out_16 = lm_f16 ? impl.d_normed_f16_lm : nullptr;
        hint.emit_f32 = true;
        hint.emit_16 = lm_f16;
        hint.out_is_f16 = true;
    }
    return hint;
}

void enqueue_decode_layer_compute(HipEngine::Impl& impl, std::uint32_t l, bool norm_already_done) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const std::uint32_t H = c.hidden;
    const bool is_tp = (tp.world_size > 1U);
    const bool use_f16_act = format_uses_fp16_act(impl.options.weight_format);
    hipStream_t stream = impl.stream;
    const LayerDevice& ld = impl.layers[l];
    const bool need_f32_norm = (ld.kind == LayerKind::moe) || !use_f16_act;

    if (!norm_already_done) {
        // Single-launch RMSNorm emits FP16 (and FP32 only for MoE or BF16 weights).
        C3_HIP_CK(launch_rmsnorm_bf16_gain(impl.d_h, ld.norm_weight, c.rms_eps, 1U, H,
                                           need_f32_norm ? impl.d_normed_f32 : nullptr,
                                           use_f16_act ? impl.d_normed_16 : nullptr,
                                           true, stream, need_f32_norm));
    }
    const std::uint16_t* normed_f16 = use_f16_act ? impl.d_normed_16 : nullptr;

    switch (ld.kind) {
    case LayerKind::mamba2: {
        const std::uint32_t m = ld.kind_index;
        C3_HIP_CK(launch_matrix_gemv(ld.mamba.in_proj, impl.d_normed_f32, normed_f16,
                                     impl.d_mamba_in_proj, GemvEpilogue::none, stream));

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        C3_HIP_CK(m2::enqueue_step(tp.mamba_local, ld.mamba.weights_view(), impl.d_mamba_in_proj,
                                   impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                                   impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                                   impl.d_mamba_y_scratch, impl.d_mamba_out_f32, stream));
#else
        m2::host::step(tp.mamba_local, ld.mamba.weights_view(), impl.d_mamba_in_proj,
                       impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                       impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                       impl.d_mamba_y_scratch, impl.d_mamba_out_f32);
#endif

        const std::uint16_t* out_act_f16 = nullptr;
        if (format_uses_fp16_act(ld.mamba.out_proj.format)) {
            C3_HIP_CK(launch_f32_to_f16(impl.d_mamba_out_f32, impl.d_act_16, tp.mamba_local.d_inner(), stream));
            out_act_f16 = impl.d_act_16;
        }

        if (is_tp) {
            C3_HIP_CK(launch_matrix_gemv(ld.mamba.out_proj, impl.d_mamba_out_f32, out_act_f16,
                                         impl.d_tp_partial, GemvEpilogue::none, stream));
        } else {
            C3_HIP_CK(launch_matrix_gemv(ld.mamba.out_proj, impl.d_mamba_out_f32, out_act_f16,
                                         impl.d_h, GemvEpilogue::add_inplace, stream));
        }
        break;
    }
    case LayerKind::attention: {
        const std::uint32_t a = ld.kind_index;
        C3_HIP_CK(launch_matrix_gemv(ld.attn.qkv_proj, impl.d_normed_f32, normed_f16,
                                     impl.d_attn_qkv_f32, GemvEpilogue::none, stream));

        const std::uint32_t kv_blocks = (tp.local_kv_w + 127U) / 128U;
        hipLaunchKernelGGL(kv_append_decode_kernel, dim3(kv_blocks), dim3(128U), 0, stream,
                           impl.d_attn_qkv_f32, impl.attn_k_caches[a], impl.attn_v_caches[a],
                           impl.d_decode_pos, tp.local_q_w, tp.local_kv_w);
        C3_HIP_CK(hipGetLastError());

        hipLaunchKernelGGL(nope_gqa_decode_kernel, dim3(tp.local_q_heads), dim3(256U), 0, stream,
                           impl.d_attn_qkv_f32, impl.attn_k_caches[a], impl.attn_v_caches[a],
                           impl.d_decode_pos, tp.local_q_heads, tp.local_kv_heads, c.head_dim,
                           impl.d_attn_out_f32);
        C3_HIP_CK(hipGetLastError());

        const std::uint16_t* o_act_f16 = nullptr;
        if (format_uses_fp16_act(ld.attn.o_proj.format)) {
            C3_HIP_CK(launch_f32_to_f16(impl.d_attn_out_f32, impl.d_act_16, tp.local_q_w, stream));
            o_act_f16 = impl.d_act_16;
        }

        if (is_tp) {
            C3_HIP_CK(launch_matrix_gemv(ld.attn.o_proj, impl.d_attn_out_f32, o_act_f16,
                                         impl.d_tp_partial, GemvEpilogue::none, stream));
        } else {
            C3_HIP_CK(launch_matrix_gemv(ld.attn.o_proj, impl.d_attn_out_f32, o_act_f16,
                                         impl.d_h, GemvEpilogue::add_inplace, stream));
        }
        break;
    }
    case LayerKind::moe: {
        // 1. Exact FP32 router logits -> device top-K (replicated identically across TP ranks)
        const std::uint32_t r_blocks = (c.n_routed_experts + 7U) / 8U;
        hipLaunchKernelGGL(fp32_router_gemv_2row_kernel, dim3(r_blocks), dim3(128U), 0, stream,
                           ld.moe.router_weight, impl.d_normed_f32, impl.d_router_logits,
                           c.n_routed_experts, H);
        C3_HIP_CK(hipGetLastError());

        C3_HIP_CK(launch_moe_router_topk_from_logits(
            impl.d_router_logits, ld.moe.router_bias, 1U, c.n_routed_experts, c.num_experts_per_tok,
            c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
            impl.d_topk_ids, impl.d_topk_weights, stream));

        float* moe_dst = is_tp ? impl.d_tp_partial : impl.d_h;
        const bool has_shared = (c.n_shared_experts > 0U);
        const bool can_fuse_shared =
            has_shared && (ld.moe.shared_up.format == ld.moe.experts_up.format) &&
            (ld.moe.shared_down.format == ld.moe.experts_down.format);

        // 2. Fused shared + routed up_proj + ReLU^2 -> FP16/FP32 activations (1 kernel launch!)
        C3_HIP_CK(launch_moe_fused_up_decode(
            ld.moe, can_fuse_shared, impl.d_normed_f32, normed_f16, impl.d_topk_ids,
            impl.d_routed_decode_act, impl.d_routed_decode_act_16,
            impl.d_shared_act_f32, impl.d_shared_act_16,
            c.num_experts_per_tok, tp.expert_begin, stream));

        bool add_routed = !is_tp;
        if (has_shared && !can_fuse_shared) {
            C3_HIP_CK(launch_matrix_gemv(ld.moe.shared_up, impl.d_normed_f32, normed_f16,
                                         impl.d_shared_act_f32, GemvEpilogue::relu2, stream));
            const std::uint16_t* sh_f16 = nullptr;
            if (format_uses_fp16_act(ld.moe.shared_down.format)) {
                C3_HIP_CK(launch_f32_to_f16(impl.d_shared_act_f32, impl.d_shared_act_16, tp.local_shared_inter, stream));
                sh_f16 = impl.d_shared_act_16;
            }
            C3_HIP_CK(launch_matrix_gemv(ld.moe.shared_down, impl.d_shared_act_f32, sh_f16, moe_dst,
                                         is_tp ? GemvEpilogue::none : GemvEpilogue::add_inplace, stream));
            add_routed = true;
        }

        // 3. Fused shared + routed down_proj + weighted sum (+ residual add) (1 kernel launch!)
        C3_HIP_CK(launch_moe_fused_down_decode(
            ld.moe, can_fuse_shared,
            impl.d_routed_decode_act, impl.d_routed_decode_act_16,
            impl.d_shared_act_f32, impl.d_shared_act_16,
            impl.d_topk_ids, impl.d_topk_weights, moe_dst,
            c.num_experts_per_tok, tp.expert_begin, add_routed, stream));
        break;
    }
    }
}

std::uint32_t layer_all_reduce_tag(LayerKind kind) noexcept {
    switch (kind) {
    case LayerKind::mamba2: return kAllReduceTagMamba;
    case LayerKind::attention: return kAllReduceTagAttn;
    case LayerKind::moe: return kAllReduceTagMoe;
    }
    return kAllReduceTagMoe;
}

void enqueue_decode_head_local(HipEngine::Impl& impl, bool norm_already_done) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const std::uint32_t H = c.hidden;
    hipStream_t stream = impl.stream;
    const bool lm_f16 = format_uses_fp16_act(impl.lm_head.format);
    if (!norm_already_done) {
        C3_HIP_CK(launch_rmsnorm_bf16_gain(impl.d_h, impl.norm_f, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, lm_f16 ? impl.d_normed_f16_lm : nullptr,
                                           true, stream, true));
    }
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if (!tp.lm_head_sharded && impl.screened_head && impl.screened_head->usable() &&
        impl.lm_head.format == WeightFormat::bf16) {
        C3_HIP_CK(impl.screened_head->enqueue(impl.d_normed_f32, impl.d_screened_reply, stream));
        return;
    }
#endif
    C3_HIP_CK(launch_matrix_gemv(impl.lm_head, impl.d_normed_f32, lm_f16 ? impl.d_normed_f16_lm : nullptr,
                                 impl.d_logits, GemvEpilogue::none, stream));
    if (tp.lm_head_sharded) {
        C3_HIP_CK(launch_argmax_f32(impl.d_logits, tp.local_vocab, tp.vocab_begin,
                                    impl.d_argmax_vals, impl.d_argmax_ids,
                                    nullptr, impl.d_argmax_pair, stream));
    } else {
        C3_HIP_CK(launch_argmax_f32(impl.d_logits, c.vocab, 0U,
                                    impl.d_argmax_vals, impl.d_argmax_ids,
                                    impl.d_out_token, nullptr, stream));
    }
}

void enqueue_decode_body(HipEngine::Impl& impl, bool compute_logits) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const std::uint32_t H = c.hidden;
    const bool is_tp = (tp.world_size > 1U);
    const bool use_f16_act = format_uses_fp16_act(impl.options.weight_format);
    hipStream_t stream = impl.stream;

    // 1. Embedding lookup from d_token_ids[0] -> d_h[H]
    C3_HIP_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, 1U, H, impl.d_h, stream));

    // 2. Hybrid 52-layer stack
    bool norm_already_done = false;
    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const LayerDevice& ld = impl.layers[l];
        const bool has_next_layer = (l + 1U < c.layers);
        enqueue_decode_layer_compute(impl, l, norm_already_done);
        norm_already_done = false;
        if (is_tp) {
            const HipNextNormHint hint = make_next_norm_hint(impl, l, 1U, compute_logits, use_f16_act);
            tp_all_reduce_and_add(impl, 1U, l, layer_all_reduce_tag(ld.kind), has_next_layer,
                                  hint.norm_weight ? &hint : nullptr, &norm_already_done);
        }
    }

    // 3. Final RMSNorm + LM Head + greedy argmax (vocab-sharded in TP2 when enabled!)
    if (compute_logits) {
        enqueue_decode_head_local(impl, norm_already_done);
        if (tp.lm_head_sharded) {
            impl.options.exchange_bytes(impl.d_argmax_pair, impl.d_argmax_pair_peer, sizeof(ArgmaxPair),
                                        static_cast<void*>(stream), c.layers, kExchangeTagArgmax);
            C3_HIP_CK(launch_argmax_pair_reduce(impl.d_argmax_pair, impl.d_argmax_pair_peer,
                                                impl.d_out_token, stream));
        }
    }
}

void run_decode_tp2_segmented_graph(HipEngine::Impl& impl) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const bool use_f16_act = format_uses_fp16_act(impl.options.weight_format);
    hipStream_t stream = impl.stream;

    // 4-phase / per-collective segmented HIP Graph capture for TP2 decode:
    //   segment 0: embed + layer 0 compute (up to d_tp_partial)
    //   segment l: layer l compute (after fused reduce+add+norm)
    //   segment c.layers: final head local (lm_head + local argmax)
    const std::size_t n_segs = static_cast<std::size_t>(c.layers) + 1U;
    if (!impl.tp_seg_captured) {
        impl.tp_seg_graphs.assign(n_segs, nullptr);
        impl.tp_seg_execs.assign(n_segs, nullptr);
        bool norm_already_done = false;
        for (std::uint32_t l = 0U; l < c.layers; ++l) {
            const LayerDevice& ld = impl.layers[l];
            const bool has_next_layer = (l + 1U < c.layers);
            C3_HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            if (l == 0U) {
                C3_HIP_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, 1U, c.hidden, impl.d_h, stream));
            }
            enqueue_decode_layer_compute(impl, l, norm_already_done);
            C3_HIP_CK(hipStreamEndCapture(stream, &impl.tp_seg_graphs[l]));
            C3_HIP_CK(hipGraphInstantiate(&impl.tp_seg_execs[l], impl.tp_seg_graphs[l], nullptr, nullptr, 0U));
            C3_HIP_CK(hipGraphLaunch(impl.tp_seg_execs[l], stream));

            norm_already_done = false;
            const HipNextNormHint hint = make_next_norm_hint(impl, l, 1U, true, use_f16_act);
            tp_all_reduce_and_add(impl, 1U, l, layer_all_reduce_tag(ld.kind), has_next_layer,
                                  hint.norm_weight ? &hint : nullptr, &norm_already_done);
        }
        C3_HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        enqueue_decode_head_local(impl, norm_already_done);
        C3_HIP_CK(hipStreamEndCapture(stream, &impl.tp_seg_graphs[c.layers]));
        C3_HIP_CK(hipGraphInstantiate(&impl.tp_seg_execs[c.layers], impl.tp_seg_graphs[c.layers], nullptr, nullptr, 0U));
        C3_HIP_CK(hipGraphLaunch(impl.tp_seg_execs[c.layers], stream));
        impl.tp_seg_captured = true;
    } else {
        bool norm_already_done = false;
        for (std::uint32_t l = 0U; l < c.layers; ++l) {
            const LayerDevice& ld = impl.layers[l];
            const bool has_next_layer = (l + 1U < c.layers);
            C3_HIP_CK(hipGraphLaunch(impl.tp_seg_execs[l], stream));
            norm_already_done = false;
            const HipNextNormHint hint = make_next_norm_hint(impl, l, 1U, true, use_f16_act);
            tp_all_reduce_and_add(impl, 1U, l, layer_all_reduce_tag(ld.kind), has_next_layer,
                                  hint.norm_weight ? &hint : nullptr, &norm_already_done);
        }
        C3_HIP_CK(hipGraphLaunch(impl.tp_seg_execs[c.layers], stream));
    }

    if (tp.lm_head_sharded) {
        impl.options.exchange_bytes(impl.d_argmax_pair, impl.d_argmax_pair_peer, sizeof(ArgmaxPair),
                                    static_cast<void*>(stream), c.layers, kExchangeTagArgmax);
        C3_HIP_CK(launch_argmax_pair_reduce(impl.d_argmax_pair, impl.d_argmax_pair_peer,
                                            impl.d_out_token, stream));
    }
}

}  // namespace

std::uint32_t run_decode_step(HipEngine::Impl& impl, std::uint32_t token_id, bool compute_logits) {
    if (token_id >= impl.config.vocab) {
        throw std::out_of_range("nemotron_cascade3 HIP: decode_step token_id out of vocab range");
    }
    if (impl.position >= impl.options.max_positions) {
        throw std::runtime_error("nemotron_cascade3 HIP: decode_step exceeded max_positions");
    }

    C3_HIP_CK(hipSetDevice(impl.options.device_index));

    hipLaunchKernelGGL(set_decode_scalars_kernel, dim3(1U), dim3(1U), 0, impl.stream,
                       impl.d_token_ids, token_id, impl.d_decode_pos, impl.position);
    C3_HIP_CK(hipGetLastError());

    const bool graph_ok = impl.options.use_hip_graph && impl.tp.world_size == 1U && compute_logits;
    const bool tp2_graph_ok = impl.options.use_tp2_graph && impl.tp.world_size == 2U && compute_logits;
    if (graph_ok) {
        if (!impl.decode_graph_captured) {
            C3_HIP_CK(hipStreamBeginCapture(impl.stream, hipStreamCaptureModeThreadLocal));
            enqueue_decode_body(impl, true);
            C3_HIP_CK(hipStreamEndCapture(impl.stream, &impl.decode_graph));
            C3_HIP_CK(hipGraphInstantiate(&impl.decode_graph_exec, impl.decode_graph, nullptr, nullptr, 0U));
            impl.decode_graph_captured = true;
        }
        C3_HIP_CK(hipGraphLaunch(impl.decode_graph_exec, impl.stream));
    } else if (tp2_graph_ok) {
        run_decode_tp2_segmented_graph(impl);
    } else {
        enqueue_decode_body(impl, compute_logits);
    }

    std::uint32_t next_token = 0xFFFFFFFFU;
    if (compute_logits) {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        const bool used_screened = !impl.tp.lm_head_sharded && impl.screened_head && impl.screened_head->usable() &&
                                   impl.lm_head.format == WeightFormat::bf16;
        impl.last_step_screened = used_screened;
        if (used_screened) {
            C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_screened_reply, impl.d_screened_reply,
                                     sizeof(HipGreedyRowsReply), hipMemcpyDeviceToHost, impl.stream));
            C3_HIP_CK(hipStreamSynchronize(impl.stream));
            next_token = impl.h_pinned_screened_reply->status == 0U
                             ? impl.h_pinned_screened_reply->token
                             : 0xFFFFFFFFU;
        } else {
            C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                                     hipMemcpyDeviceToHost, impl.stream));
            C3_HIP_CK(hipStreamSynchronize(impl.stream));
            next_token = *impl.h_pinned_out_token;
        }
#else
        impl.last_step_screened = false;
        C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                                 hipMemcpyDeviceToHost, impl.stream));
        C3_HIP_CK(hipStreamSynchronize(impl.stream));
        next_token = *impl.h_pinned_out_token;
#endif
    } else {
        impl.last_step_screened = false;
        C3_HIP_CK(hipStreamSynchronize(impl.stream));
    }

    ++impl.position;
    return next_token;
}

}  // namespace strix::nemotron_cascade3::hip_detail
