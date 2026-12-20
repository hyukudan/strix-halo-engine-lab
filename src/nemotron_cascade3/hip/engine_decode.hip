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

__global__ __launch_bounds__(128) void fp32_router_gemv_kernel(const float* __restrict__ weight,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y,
                                                               std::uint32_t n_experts,
                                                               std::uint32_t hidden) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= n_experts) return;

    const float* w_row = weight + static_cast<std::size_t>(row) * hidden;
    float acc = 0.0f;
    if ((hidden & 3U) == 0U) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const std::uint32_t chunks = hidden >> 2U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const float4 wv = w4[c];
            const float4 xv = x4[c];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (std::uint32_t k = lane; k < hidden; k += 32U) {
            acc = fmaf(w_row[k], x[k], acc);
        }
    }
    acc = c3_wave32_sum(acc);
    if (lane == 0U) y[row] = acc;
}

// Helper: Wave32 dot product of one encoded weight row [in_dim] with FP32 vector x[in_dim].
template <WeightFormat Fmt>
__device__ __forceinline__ float wave32_dot_row(const std::uint8_t* w_row, const float* x,
                                                std::uint32_t in_dim, std::uint32_t lane) noexcept {
    float acc = 0.0f;
    if constexpr (Fmt == WeightFormat::bf16) {
        const auto* wb = reinterpret_cast<const std::uint16_t*>(w_row);
        if ((in_dim & 7U) == 0U && ((reinterpret_cast<std::uintptr_t>(w_row) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U)) {
            const uint4* wv = reinterpret_cast<const uint4*>(wb);
            const float4* xv = reinterpret_cast<const float4*>(x);
            const std::uint32_t chunks = in_dim >> 3U;
            for (std::uint32_t c = lane; c < chunks; c += 32U) {
                const uint4 wq = wv[c];
                const float4 x0 = xv[c * 2U + 0U];
                const float4 x1 = xv[c * 2U + 1U];
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.x & 0xFFFFU)), x0.x, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.x >> 16U)), x0.y, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.y & 0xFFFFU)), x0.z, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.y >> 16U)), x0.w, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.z & 0xFFFFU)), x1.x, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.z >> 16U)), x1.y, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.w & 0xFFFFU)), x1.z, acc);
                acc = fmaf(c3_bf16_to_f32(static_cast<std::uint16_t>(wq.w >> 16U)), x1.w, acc);
            }
        } else {
            for (std::uint32_t k = lane; k < in_dim; k += 32U) {
                acc = fmaf(c3_bf16_to_f32(wb[k]), x[k], acc);
            }
        }
    } else if constexpr (Fmt == WeightFormat::fp16) {
        const auto* wh = reinterpret_cast<const std::uint16_t*>(w_row);
        if ((in_dim & 7U) == 0U && ((reinterpret_cast<std::uintptr_t>(w_row) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U)) {
            const uint4* wv = reinterpret_cast<const uint4*>(wh);
            const float4* xv = reinterpret_cast<const float4*>(x);
            const std::uint32_t chunks = in_dim >> 3U;
            for (std::uint32_t c = lane; c < chunks; c += 32U) {
                const uint4 wq = wv[c];
                const float4 x0 = xv[c * 2U + 0U];
                const float4 x1 = xv[c * 2U + 1U];
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.x & 0xFFFFU)), x0.x, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.x >> 16U)), x0.y, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.y & 0xFFFFU)), x0.z, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.y >> 16U)), x0.w, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.z & 0xFFFFU)), x1.x, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.z >> 16U)), x1.y, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.w & 0xFFFFU)), x1.z, acc);
                acc = fmaf(c3_fp16_to_f32(static_cast<std::uint16_t>(wq.w >> 16U)), x1.w, acc);
            }
        } else {
            for (std::uint32_t k = lane; k < in_dim; k += 32U) {
                acc = fmaf(c3_fp16_to_f32(wh[k]), x[k], acc);
            }
        }
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        const std::uint32_t num_blocks = in_dim >> 5U;
        const std::uint32_t blk_lane = lane >> 2U;
        const std::uint32_t sub = lane & 3U;
        const float4* xv = reinterpret_cast<const float4*>(x);
        for (std::uint32_t blk = blk_lane; blk < num_blocks; blk += 8U) {
            const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * kQ8_0BlockBytes;
            std::uint16_t d_bits = 0U;
            std::memcpy(&d_bits, bp, sizeof(d_bits));
            const float d = c3_fp16_to_f32(d_bits);
            std::uint32_t q_lo = 0U, q_hi = 0U;
            std::memcpy(&q_lo, bp + 2U + sub * 8U, sizeof(q_lo));
            std::memcpy(&q_hi, bp + 2U + sub * 8U + 4U, sizeof(q_hi));
            const float4 x0 = xv[blk * 8U + sub * 2U + 0U];
            const float4 x1 = xv[blk * 8U + sub * 2U + 1U];
            float dot = 0.0f;
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>(q_lo & 0xFFU)), x0.x, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>((q_lo >> 8U) & 0xFFU)), x0.y, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>((q_lo >> 16U) & 0xFFU)), x0.z, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>((q_lo >> 24U) & 0xFFU)), x0.w, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>(q_hi & 0xFFU)), x1.x, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>((q_hi >> 8U) & 0xFFU)), x1.y, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>((q_hi >> 16U) & 0xFFU)), x1.z, dot);
            dot = fmaf(static_cast<float>(static_cast<std::int8_t>((q_hi >> 24U) & 0xFFU)), x1.w, dot);
            acc = fmaf(d, dot, acc);
        }
    } else {  // WeightFormat::int4 (Q4_0)
        const std::uint32_t num_blocks = in_dim >> 5U;
        const std::uint32_t blk_lane = lane >> 2U;
        const std::uint32_t sub = lane & 3U;
        const float4* xv = reinterpret_cast<const float4*>(x);
        for (std::uint32_t blk = blk_lane; blk < num_blocks; blk += 8U) {
            const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * kInt4BlockBytes;
            std::uint16_t d_bits = 0U;
            std::memcpy(&d_bits, bp, sizeof(d_bits));
            const float d = c3_fp16_to_f32(d_bits);
            std::uint32_t packed = 0U;
            std::memcpy(&packed, bp + 2U + sub * 4U, sizeof(packed));
            const float4 x_lo = xv[blk * 8U + sub];
            const float4 x_hi = xv[blk * 8U + 4U + sub];
            float dot = 0.0f;
            dot = fmaf(static_cast<float>(static_cast<int>(packed & 0x0FU) - 8), x_lo.x, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 4U) & 0x0FU) - 8), x_hi.x, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 8U) & 0x0FU) - 8), x_lo.y, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 12U) & 0x0FU) - 8), x_hi.y, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 16U) & 0x0FU) - 8), x_lo.z, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 20U) & 0x0FU) - 8), x_hi.z, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 24U) & 0x0FU) - 8), x_lo.w, dot);
            dot = fmaf(static_cast<float>(static_cast<int>((packed >> 28U) & 0x0FU) - 8), x_hi.w, dot);
            acc = fmaf(d, dot, acc);
        }
    }
    return c3_wave32_sum(acc);
}

// Device-side MoE routed up_proj + unary ReLU^2 for C=1 decode (100% HIP-Graph capturable).
// Supports both TP2 intermediate split (expert_begin=0, local_n_experts=E) and EP2 expert sharding.
template <WeightFormat Fmt>
__global__ __launch_bounds__(128) void moe_routed_up_relu2_decode_kernel(
    const std::uint8_t* __restrict__ experts_up, std::size_t expert_bytes, std::size_t row_bytes,
    const float* __restrict__ x, const std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ act_out, std::uint32_t local_moe_inter, std::uint32_t hidden,
    std::uint32_t expert_begin, std::uint32_t local_n_experts) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    const std::uint32_t slot = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= local_moe_inter) return;

    const std::uint32_t expert = topk_ids[slot];
    if (expert < expert_begin || expert >= expert_begin + local_n_experts) return;
    const std::uint32_t local_e = expert - expert_begin;

    const std::uint8_t* w_row =
        experts_up + static_cast<std::size_t>(local_e) * expert_bytes + static_cast<std::size_t>(row) * row_bytes;
    const float acc = wave32_dot_row<Fmt>(w_row, x, hidden, lane);
    if (lane == 0U) {
        act_out[static_cast<std::size_t>(slot) * local_moe_inter + row] = c3_relu2(acc);
    }
}

// Device-side MoE routed down_proj + weighted sum (+ optional add into h/partial) for C=1 decode.
template <WeightFormat Fmt>
__global__ __launch_bounds__(128) void moe_routed_down_decode_kernel(
    const std::uint8_t* __restrict__ experts_down, std::size_t expert_bytes, std::size_t row_bytes,
    const float* __restrict__ act_in, const std::uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, float* __restrict__ dst_inout,
    std::uint32_t hidden, std::uint32_t local_moe_inter, std::uint32_t top_k,
    std::uint32_t expert_begin, std::uint32_t local_n_experts, bool add_to_dst) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= hidden) return;

    float total = 0.0f;
    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = topk_ids[slot];
        if (expert < expert_begin || expert >= expert_begin + local_n_experts) continue;
        const std::uint32_t local_e = expert - expert_begin;
        const float wt = topk_weights[slot];

        const std::uint8_t* w_row =
            experts_down + static_cast<std::size_t>(local_e) * expert_bytes + static_cast<std::size_t>(row) * row_bytes;
        const float* a_row = act_in + static_cast<std::size_t>(slot) * local_moe_inter;
        const float acc = wave32_dot_row<Fmt>(w_row, a_row, local_moe_inter, lane);
        if (lane == 0U) {
            total = fmaf(wt, acc, total);
        }
    }

    if (lane == 0U) {
        if (add_to_dst) {
            dst_inout[row] += total;
        } else {
            dst_inout[row] = total;
        }
    }
}

hipError_t launch_moe_routed_up_decode(const ExpertBankWeight& bank, const float* x,
                                       const std::uint32_t* topk_ids, float* act_out,
                                       std::uint32_t top_k, std::uint32_t expert_begin,
                                       hipStream_t stream) {
    const dim3 grid((bank.out_dim + 3U) / 4U, top_k);
    switch (bank.format) {
    case WeightFormat::bf16:
        hipLaunchKernelGGL((moe_routed_up_relu2_decode_kernel<WeightFormat::bf16>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, x, topk_ids, act_out,
                           bank.out_dim, bank.in_dim, expert_begin, bank.num_experts);
        return hipGetLastError();
    case WeightFormat::fp16:
        hipLaunchKernelGGL((moe_routed_up_relu2_decode_kernel<WeightFormat::fp16>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, x, topk_ids, act_out,
                           bank.out_dim, bank.in_dim, expert_begin, bank.num_experts);
        return hipGetLastError();
    case WeightFormat::q8_0:
        hipLaunchKernelGGL((moe_routed_up_relu2_decode_kernel<WeightFormat::q8_0>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, x, topk_ids, act_out,
                           bank.out_dim, bank.in_dim, expert_begin, bank.num_experts);
        return hipGetLastError();
    case WeightFormat::int4:
        hipLaunchKernelGGL((moe_routed_up_relu2_decode_kernel<WeightFormat::int4>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, x, topk_ids, act_out,
                           bank.out_dim, bank.in_dim, expert_begin, bank.num_experts);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

hipError_t launch_moe_routed_down_decode(const ExpertBankWeight& bank, const float* act_in,
                                         const std::uint32_t* topk_ids, const float* topk_weights,
                                         float* dst_inout, std::uint32_t top_k, std::uint32_t expert_begin,
                                         bool add_to_dst, hipStream_t stream) {
    const dim3 grid((bank.out_dim + 3U) / 4U);
    switch (bank.format) {
    case WeightFormat::bf16:
        hipLaunchKernelGGL((moe_routed_down_decode_kernel<WeightFormat::bf16>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, act_in, topk_ids, topk_weights,
                           dst_inout, bank.out_dim, bank.in_dim, top_k, expert_begin, bank.num_experts, add_to_dst);
        return hipGetLastError();
    case WeightFormat::fp16:
        hipLaunchKernelGGL((moe_routed_down_decode_kernel<WeightFormat::fp16>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, act_in, topk_ids, topk_weights,
                           dst_inout, bank.out_dim, bank.in_dim, top_k, expert_begin, bank.num_experts, add_to_dst);
        return hipGetLastError();
    case WeightFormat::q8_0:
        hipLaunchKernelGGL((moe_routed_down_decode_kernel<WeightFormat::q8_0>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, act_in, topk_ids, topk_weights,
                           dst_inout, bank.out_dim, bank.in_dim, top_k, expert_begin, bank.num_experts, add_to_dst);
        return hipGetLastError();
    case WeightFormat::int4:
        hipLaunchKernelGGL((moe_routed_down_decode_kernel<WeightFormat::int4>), grid, dim3(128U), 0, stream,
                           bank.data, bank.expert_bytes, bank.row_bytes, act_in, topk_ids, topk_weights,
                           dst_inout, bank.out_dim, bank.in_dim, top_k, expert_begin, bank.num_experts, add_to_dst);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

// Appends single decode token's K and V into separate BF16 caches at *d_pos.
// Layout matches attn_core dense_decode / dense_flash_prefill: [position][local_kv_head][head_dim] BF16.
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
// 1 block (256 threads = 8 Wave32s) per local Q head; reads *d_pos on device (100% HIP Graph capturable).
// Matches dense_decode BF16 KV cache layout [position][local_kv_head][head_dim]; supports D=128 (4 BF16/lane
// coalesced uint2 loads) and general D <= 256 (micro-shape fixtures).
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
        // Fast coalesced path for Cascade-3 D=128: each lane owns 4 contiguous dims [4*lane .. 4*lane+3].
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
        // General head_dim <= 256 path (covers D=32 micro-fixtures).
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

void enqueue_decode_body(HipEngine::Impl& impl, bool compute_logits) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const std::uint32_t H = c.hidden;
    const bool is_tp = (tp.world_size > 1U);
    hipStream_t stream = impl.stream;

    // 1. Embedding lookup from d_token_ids[0] -> d_h[H]
    C3_HIP_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, 1U, H, impl.d_h, stream));

    // 2. Hybrid 52-layer stack
    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const LayerDevice& ld = impl.layers[l];
        C3_HIP_CK(launch_rmsnorm_bf16_gain(impl.d_h, ld.norm_weight, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, nullptr, stream));

        switch (ld.kind) {
        case LayerKind::mamba2: {
            const std::uint32_t m = ld.kind_index;
            C3_HIP_CK(launch_matrix_gemv(ld.mamba.in_proj, impl.d_normed_f32, impl.d_mamba_in_proj,
                                         GemvEpilogue::none, stream));

            // Shared Wave32 Mamba-2 decode kernel (256 WGs TP1 / 128 WGs TP2, zero comms inside Mamba-2!).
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

            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemv(ld.mamba.out_proj, impl.d_mamba_out_f32, impl.d_tp_partial,
                                             GemvEpilogue::none, stream));
                tp_all_reduce_and_add(impl, 1U, l, kAllReduceTagMamba);
            } else {
                C3_HIP_CK(launch_matrix_gemv(ld.mamba.out_proj, impl.d_mamba_out_f32, impl.d_h,
                                             GemvEpilogue::add_inplace, stream));
            }
            break;
        }
        case LayerKind::attention: {
            const std::uint32_t a = ld.kind_index;
            C3_HIP_CK(launch_matrix_gemv(ld.attn.qkv_proj, impl.d_normed_f32, impl.d_attn_qkv_f32,
                                         GemvEpilogue::none, stream));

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

            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemv(ld.attn.o_proj, impl.d_attn_out_f32, impl.d_tp_partial,
                                             GemvEpilogue::none, stream));
                tp_all_reduce_and_add(impl, 1U, l, kAllReduceTagAttn);
            } else {
                C3_HIP_CK(launch_matrix_gemv(ld.attn.o_proj, impl.d_attn_out_f32, impl.d_h,
                                             GemvEpilogue::add_inplace, stream));
            }
            break;
        }
        case LayerKind::moe: {
            // Exact FP32 router logits -> device-side top-K (replicated identically on both TP ranks).
            const std::uint32_t r_blocks = (c.n_routed_experts + 3U) / 4U;
            hipLaunchKernelGGL(fp32_router_gemv_kernel, dim3(r_blocks), dim3(128U), 0, stream,
                               ld.moe.router_weight, impl.d_normed_f32, impl.d_router_logits,
                               c.n_routed_experts, H);
            C3_HIP_CK(hipGetLastError());

            C3_HIP_CK(launch_moe_router_topk_from_logits(
                impl.d_router_logits, ld.moe.router_bias, 1U, c.n_routed_experts, c.num_experts_per_tok,
                c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                impl.d_topk_ids, impl.d_topk_weights, stream));

            float* moe_dst = is_tp ? impl.d_tp_partial : impl.d_h;
            bool add_routed = !is_tp;

            // Shared expert (split 3712 -> 1856 in TP2)
            if (c.n_shared_experts > 0U) {
                C3_HIP_CK(launch_matrix_gemv(ld.moe.shared_up, impl.d_normed_f32, impl.d_shared_act_f32,
                                             GemvEpilogue::relu2, stream));
                C3_HIP_CK(launch_matrix_gemv(ld.moe.shared_down, impl.d_shared_act_f32, moe_dst,
                                             is_tp ? GemvEpilogue::none : GemvEpilogue::add_inplace, stream));
                add_routed = true;
            }

            // Routed top-K experts (zero host syncs, 100% HIP-Graph capturable)
            C3_HIP_CK(launch_moe_routed_up_decode(ld.moe.experts_up, impl.d_normed_f32, impl.d_topk_ids,
                                                  impl.d_routed_decode_act, c.num_experts_per_tok,
                                                  tp.expert_begin, stream));
            C3_HIP_CK(launch_moe_routed_down_decode(ld.moe.experts_down, impl.d_routed_decode_act,
                                                    impl.d_topk_ids, impl.d_topk_weights, moe_dst,
                                                    c.num_experts_per_tok, tp.expert_begin, add_routed, stream));

            if (is_tp) {
                tp_all_reduce_and_add(impl, 1U, l, kAllReduceTagMoe);
            }
            break;
        }
        }
    }

    // 3. Final RMSNorm + LM Head + greedy argmax (replicated identical logits on all ranks)
    if (compute_logits) {
        C3_HIP_CK(launch_rmsnorm_bf16_gain(impl.d_h, impl.norm_f, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, nullptr, stream));
        C3_HIP_CK(launch_matrix_gemv(impl.lm_head, impl.d_normed_f32, impl.d_logits,
                                     GemvEpilogue::none, stream));
        C3_HIP_CK(launch_argmax_f32(impl.d_logits, c.vocab, impl.d_argmax_vals, impl.d_argmax_ids,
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

    // Update device token & position scalars before graph launch / eager execution.
    hipLaunchKernelGGL(set_decode_scalars_kernel, dim3(1U), dim3(1U), 0, impl.stream,
                       impl.d_token_ids, token_id, impl.d_decode_pos, impl.position);
    C3_HIP_CK(hipGetLastError());

    const bool graph_ok = impl.options.use_hip_graph && impl.tp.world_size == 1U && compute_logits;
    if (graph_ok) {
        if (!impl.decode_graph_captured) {
            C3_HIP_CK(hipStreamBeginCapture(impl.stream, hipStreamCaptureModeThreadLocal));
            enqueue_decode_body(impl, true);
            C3_HIP_CK(hipStreamEndCapture(impl.stream, &impl.decode_graph));
            C3_HIP_CK(hipGraphInstantiate(&impl.decode_graph_exec, impl.decode_graph, nullptr, nullptr, 0U));
            impl.decode_graph_captured = true;
        }
        C3_HIP_CK(hipGraphLaunch(impl.decode_graph_exec, impl.stream));
    } else {
        enqueue_decode_body(impl, compute_logits);
    }

    std::uint32_t next_token = 0xFFFFFFFFU;
    if (compute_logits) {
        C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                                 hipMemcpyDeviceToHost, impl.stream));
        C3_HIP_CK(hipStreamSynchronize(impl.stream));
        next_token = *impl.h_pinned_out_token;
    } else {
        C3_HIP_CK(hipStreamSynchronize(impl.stream));
    }

    ++impl.position;
    return next_token;
}

}  // namespace strix::nemotron_cascade3::hip_detail
