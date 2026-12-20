#include "engine_internal.hpp"

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
#include "ops/norm/rms_bf16_rows.hpp"
#endif

#include "strix/serve/json.hpp"
#include "strix/weight/admission.hpp"
#include "strix/weight/nemotron_h_adapter.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemotron_cascade3 {

using hip_detail::AttentionLayerDevice;
using hip_detail::ExpertBankWeight;
using hip_detail::GemvEpilogue;
using hip_detail::LayerDevice;
using hip_detail::MambaLayerDevice;
using hip_detail::MatrixWeight;
using hip_detail::MoeLayerDevice;
using hip_detail::TpGeometry;

namespace {

// ============================================================================
// Shared HIP Wave32 kernels (embedding, RMSNorm, FP32->BF16, add, GEMV, argmax, router top-K)
// ============================================================================

__global__ void embedding_lookup_batch_kernel(const std::uint16_t* __restrict__ table_bf16,
                                              const std::uint32_t* __restrict__ token_ids,
                                              std::uint32_t rows, std::uint32_t hidden,
                                              float* __restrict__ out) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::uint32_t tok = token_ids[row];
    const std::uint16_t* src = table_bf16 + static_cast<std::size_t>(tok) * hidden;
    float* dst = out + static_cast<std::size_t>(row) * hidden;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         i < hidden; i += stride) {
        dst[i] = hip_detail::c3_bf16_to_f32(src[i]);
    }
}

__global__ void rmsnorm_bf16_gain_fallback_kernel(const float* __restrict__ x,
                                                  const std::uint16_t* __restrict__ gain_bf16,
                                                  float eps, std::uint32_t rows, std::uint32_t hidden,
                                                  float* __restrict__ out_f32,
                                                  std::uint16_t* __restrict__ out_bf16) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= rows) return;
    const float* xr = x + static_cast<std::size_t>(row) * hidden;
    float* yr = out_f32 + static_cast<std::size_t>(row) * hidden;
    std::uint16_t* ybf = out_bf16 ? (out_bf16 + static_cast<std::size_t>(row) * hidden) : nullptr;

    float sum_sq = 0.0f;
    for (std::uint32_t i = static_cast<std::uint32_t>(threadIdx.x); i < hidden;
         i += static_cast<std::uint32_t>(blockDim.x)) {
        const float v = xr[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = hip_detail::c3_wave32_sum(sum_sq);

    __shared__ float wave_sums[8];
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    if (lane == 0U) wave_sums[wave] = sum_sq;
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (threadIdx.x == 0U) {
        float total = 0.0f;
        const std::uint32_t nwaves = static_cast<std::uint32_t>(blockDim.x) >> 5U;
        for (std::uint32_t w = 0U; w < nwaves; ++w) total += wave_sums[w];
        inv_rms_shared = 1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    for (std::uint32_t i = static_cast<std::uint32_t>(threadIdx.x); i < hidden;
         i += static_cast<std::uint32_t>(blockDim.x)) {
        const float v = xr[i] * inv_rms * hip_detail::c3_bf16_to_f32(gain_bf16[i]);
        yr[i] = v;
        if (ybf != nullptr) ybf[i] = hip_detail::c3_f32_to_bf16(v);
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                   std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] = hip_detail::c3_f32_to_bf16(src[i]);
    }
}

__global__ void add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                       std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] += src[i];
    }
}

template <GemvEpilogue Epilogue>
__device__ __forceinline__ void apply_gemv_epilogue(float* y, std::uint32_t row, float acc) noexcept {
    if constexpr (Epilogue == GemvEpilogue::add_inplace) {
        y[row] += acc;
    } else if constexpr (Epilogue == GemvEpilogue::relu2) {
        y[row] = hip_detail::c3_relu2(acc);
    } else {
        y[row] = acc;
    }
}

// Vectorized BF16 GEMV (gfx1151 Wave32): 4 waves/block (128 threads), 1 output row per Wave32.
// 16B coalesced uint4 loads of W (8 BF16 elements/lane = 256 elements/wave step).
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_vec8_kernel(const std::uint16_t* __restrict__ weight,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ y,
                                                             std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint16_t* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    const std::uint32_t chunks = in_dim >> 3U;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq = w_vec[c];
        const float4 x0 = x_vec[c * 2U + 0U];
        const float4 x1 = x_vec[c * 2U + 1U];

        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.x & 0xFFFFU)), x0.x, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.x >> 16U)), x0.y, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.y & 0xFFFFU)), x0.z, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.y >> 16U)), x0.w, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.z & 0xFFFFU)), x1.x, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.z >> 16U)), x1.y, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.w & 0xFFFFU)), x1.z, acc);
        acc = fmaf(hip_detail::c3_bf16_to_f32(static_cast<std::uint16_t>(wq.w >> 16U)), x1.w, acc);
    }

    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_scalar_kernel(const std::uint16_t* __restrict__ weight,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y,
                                                               std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint16_t* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < in_dim; k += 32U) {
        acc = fmaf(hip_detail::c3_bf16_to_f32(w_row[k]), x[k], acc);
    }
    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

// Vectorized FP16 GEMV (gfx1151 Wave32): 16B coalesced uint4 loads (8 FP16s/lane).
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void fp16_gemv_vec8_kernel(const std::uint16_t* __restrict__ weight,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ y,
                                                             std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint16_t* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    const std::uint32_t chunks = in_dim >> 3U;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq = w_vec[c];
        const float4 x0 = x_vec[c * 2U + 0U];
        const float4 x1 = x_vec[c * 2U + 1U];

        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.x & 0xFFFFU)), x0.x, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.x >> 16U)), x0.y, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.y & 0xFFFFU)), x0.z, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.y >> 16U)), x0.w, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.z & 0xFFFFU)), x1.x, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.z >> 16U)), x1.y, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.w & 0xFFFFU)), x1.z, acc);
        acc = fmaf(hip_detail::c3_fp16_to_f32(static_cast<std::uint16_t>(wq.w >> 16U)), x1.w, acc);
    }

    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void fp16_gemv_scalar_kernel(const std::uint16_t* __restrict__ weight,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y,
                                                               std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint16_t* w_row = weight + static_cast<std::size_t>(row) * in_dim;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < in_dim; k += 32U) {
        acc = fmaf(hip_detail::c3_fp16_to_f32(w_row[k]), x[k], acc);
    }
    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

// Q8_0 GEMV (gfx1151 Wave32): 4 lanes cooperatively process one 34-byte Q8_0 block (8 int8 weights/lane = 256/wave).
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void q8_0_gemv_kernel(const std::uint8_t* __restrict__ weight,
                                                        std::size_t row_bytes,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y,
                                                        std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint8_t* w_row = weight + static_cast<std::size_t>(row) * row_bytes;
    const std::uint32_t num_blocks = in_dim >> 5U;
    const std::uint32_t blk_lane = lane >> 2U;  // 0..7
    const std::uint32_t sub = lane & 3U;        // 0..3 (8 weights per lane)
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (std::uint32_t blk = blk_lane; blk < num_blocks; blk += 8U) {
        const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * hip_detail::kQ8_0BlockBytes;
        std::uint16_t d_bits = 0U;
        std::memcpy(&d_bits, bp, sizeof(d_bits));
        const float d = hip_detail::c3_fp16_to_f32(d_bits);

        std::uint32_t q_lo = 0U;
        std::uint32_t q_hi = 0U;
        std::memcpy(&q_lo, bp + 2U + sub * 8U, sizeof(q_lo));
        std::memcpy(&q_hi, bp + 2U + sub * 8U + 4U, sizeof(q_hi));

        const float4 x0 = x_vec[blk * 8U + sub * 2U + 0U];
        const float4 x1 = x_vec[blk * 8U + sub * 2U + 1U];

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

    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

// Symmetric INT4 (Q4_0) GEMV (gfx1151 Wave32): 4 lanes per 18-byte Q4_0 block (8 nibbles/lane = 256 weights/wave).
template <GemvEpilogue Epilogue>
__global__ __launch_bounds__(128) void int4_gemv_kernel(const std::uint8_t* __restrict__ weight,
                                                        std::size_t row_bytes,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y,
                                                        std::uint32_t out_dim, std::uint32_t in_dim) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    if (row >= out_dim) return;

    const std::uint8_t* w_row = weight + static_cast<std::size_t>(row) * row_bytes;
    const std::uint32_t num_blocks = in_dim >> 5U;
    const std::uint32_t blk_lane = lane >> 2U;  // 0..7
    const std::uint32_t sub = lane & 3U;        // 0..3 (4 packed bytes -> 4 low + 4 high weights)
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (std::uint32_t blk = blk_lane; blk < num_blocks; blk += 8U) {
        const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * hip_detail::kInt4BlockBytes;
        std::uint16_t d_bits = 0U;
        std::memcpy(&d_bits, bp, sizeof(d_bits));
        const float d = hip_detail::c3_fp16_to_f32(d_bits);

        std::uint32_t packed = 0U;
        std::memcpy(&packed, bp + 2U + sub * 4U, sizeof(packed));

        const float4 x_lo = x_vec[blk * 8U + sub];
        const float4 x_hi = x_vec[blk * 8U + 4U + sub];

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

    acc = hip_detail::c3_wave32_sum(acc);
    if (lane == 0U) apply_gemv_epilogue<Epilogue>(y, row, acc);
}

__global__ __launch_bounds__(256) void argmax_stage1_kernel(const float* __restrict__ logits, std::uint32_t vocab,
                                                            float* __restrict__ partial_vals,
                                                            std::uint32_t* __restrict__ partial_ids) {
    float best_v = hip_detail::c3_neg_inf();
    std::uint32_t best_i = 0xFFFFFFFFU;

    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         i < vocab; i += stride) {
        const float v = logits[i];
        if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }

    // Wave32 DPP butterfly reduction
    auto merge_xor = [&](float ov, std::uint32_t oi) {
        if (oi != 0xFFFFFFFFU && (best_i == 0xFFFFFFFFU || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    };
    merge_xor(::strix::hip_wave32_dpp::xor32<16U>(best_v), ::strix::hip_wave32_dpp::xor32<16U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<8U>(best_v), ::strix::hip_wave32_dpp::xor32<8U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<4U>(best_v), ::strix::hip_wave32_dpp::xor32<4U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<2U>(best_v), ::strix::hip_wave32_dpp::xor32<2U>(best_i));
    merge_xor(::strix::hip_wave32_dpp::xor32<1U>(best_v), ::strix::hip_wave32_dpp::xor32<1U>(best_i));

    __shared__ float s_vals[8];
    __shared__ std::uint32_t s_ids[8];
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    if (lane == 0U) {
        s_vals[wave] = best_v;
        s_ids[wave] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float bv = hip_detail::c3_neg_inf();
        std::uint32_t bi = 0xFFFFFFFFU;
        const std::uint32_t nwaves = static_cast<std::uint32_t>(blockDim.x) >> 5U;
        for (std::uint32_t w = 0U; w < nwaves; ++w) {
            const float ov = s_vals[w];
            const std::uint32_t oi = s_ids[w];
            if (oi != 0xFFFFFFFFU && (bi == 0xFFFFFFFFU || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        partial_vals[blockIdx.x] = bv;
        partial_ids[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(32) void argmax_stage2_kernel(const float* __restrict__ partial_vals,
                                                           const std::uint32_t* __restrict__ partial_ids,
                                                           std::uint32_t n_blocks,
                                                           std::uint32_t* __restrict__ out_id) {
    if (threadIdx.x != 0U) return;
    float bv = hip_detail::c3_neg_inf();
    std::uint32_t bi = 0xFFFFFFFFU;
    for (std::uint32_t b = 0U; b < n_blocks; ++b) {
        const float ov = partial_vals[b];
        const std::uint32_t oi = partial_ids[b];
        if (oi != 0xFFFFFFFFU && (bi == 0xFFFFFFFFU || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    out_id[0] = bi;
}

// Device-side NemotronHTopkRouter selection matching reference_cpu.cpp::moe_route_token.
// 1 block (128 threads) per token row; supports n_experts <= 512, top_k <= 16.
__global__ __launch_bounds__(128) void moe_router_topk_from_logits_kernel(
    const float* __restrict__ router_logits, const float* __restrict__ router_bias,
    std::uint32_t rows, std::uint32_t n_experts, std::uint32_t top_k,
    std::uint32_t n_group, std::uint32_t topk_group, bool norm_topk_prob,
    float routed_scaling_factor, std::uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float s_scores[512];
    __shared__ float s_choice[512];

    const float* l_row = router_logits + static_cast<std::size_t>(row) * n_experts;
    for (std::uint32_t e = static_cast<std::uint32_t>(threadIdx.x); e < n_experts;
         e += static_cast<std::uint32_t>(blockDim.x)) {
        const float sc = hip_detail::c3_sigmoid(l_row[e]);
        s_scores[e] = sc;
        s_choice[e] = sc + router_bias[e];
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        if (topk_group < n_group && n_group > 1U) {
            const std::uint32_t epg = n_experts / n_group;
            float g_scores[64];
            bool keep_group[64];
            for (std::uint32_t g = 0U; g < n_group; ++g) {
                float t1 = hip_detail::c3_neg_inf();
                float t2 = hip_detail::c3_neg_inf();
                for (std::uint32_t j = 0U; j < epg; ++j) {
                    const float v = s_choice[g * epg + j];
                    if (v > t1) {
                        t2 = t1;
                        t1 = v;
                    } else if (v > t2) {
                        t2 = v;
                    }
                }
                g_scores[g] = (epg >= 2U) ? (t1 + t2) : t1;
                keep_group[g] = false;
            }
            for (std::uint32_t k = 0U; k < topk_group; ++k) {
                float best_v = hip_detail::c3_neg_inf();
                std::uint32_t best_g = 0U;
                for (std::uint32_t g = 0U; g < n_group; ++g) {
                    if (!keep_group[g] && g_scores[g] > best_v) {
                        best_v = g_scores[g];
                        best_g = g;
                    }
                }
                keep_group[best_g] = true;
            }
            for (std::uint32_t g = 0U; g < n_group; ++g) {
                if (!keep_group[g]) {
                    for (std::uint32_t j = 0U; j < epg; ++j) s_choice[g * epg + j] = 0.0f;
                }
            }
        }

        std::uint32_t* ids_dst = out_ids + static_cast<std::size_t>(row) * top_k;
        float* w_dst = out_weights + static_cast<std::size_t>(row) * top_k;
        float sum_w = 0.0f;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            float best_v = hip_detail::c3_neg_inf();
            std::uint32_t best_e = 0U;
            for (std::uint32_t e = 0U; e < n_experts; ++e) {
                const float v = s_choice[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            ids_dst[k] = best_e;
            s_choice[best_e] = hip_detail::c3_neg_inf();
            const float uw = s_scores[best_e];
            w_dst[k] = uw;
            sum_w += uw;
        }
        const float scale = norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            w_dst[k] *= scale;
        }
    }
}

// ============================================================================
// Host conversion, load-time quantization (BF16 / FP16 / Q8_0 / INT4), & TP2 slicing
// ============================================================================

void encode_f32_row_to_format(const float* src, std::uint32_t in_dim, WeightFormat fmt, std::uint8_t* dst) {
    switch (fmt) {
    case WeightFormat::bf16: {
        auto* out = reinterpret_cast<std::uint16_t*>(dst);
        for (std::uint32_t i = 0U; i < in_dim; ++i) {
            out[i] = hip_detail::c3_f32_to_bf16(src[i]);
        }
        return;
    }
    case WeightFormat::fp16: {
        auto* out = reinterpret_cast<std::uint16_t*>(dst);
        for (std::uint32_t i = 0U; i < in_dim; ++i) {
            out[i] = hip_detail::c3_f32_to_fp16(src[i]);
        }
        return;
    }
    case WeightFormat::q8_0: {
        const std::uint32_t nb = in_dim / hip_detail::kQuantBlockElems;
        for (std::uint32_t b = 0U; b < nb; ++b) {
            const float* sb = src + static_cast<std::size_t>(b) * 32U;
            float amax = 0.0f;
            for (std::uint32_t j = 0U; j < 32U; ++j) amax = std::max(amax, std::fabs(sb[j]));
            const float d = amax / 127.0f;
            const std::uint16_t d_f16 = hip_detail::c3_f32_to_fp16(d);
            const float d_eff = hip_detail::c3_fp16_to_f32(d_f16);
            const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
            std::uint8_t* bd = dst + static_cast<std::size_t>(b) * hip_detail::kQ8_0BlockBytes;
            std::memcpy(bd, &d_f16, sizeof(d_f16));
            for (std::uint32_t j = 0U; j < 32U; ++j) {
                const int q = std::clamp(static_cast<int>(std::lrintf(sb[j] * inv_d)), -127, 127);
                bd[2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
        return;
    }
    case WeightFormat::int4: {
        const std::uint32_t nb = in_dim / hip_detail::kQuantBlockElems;
        for (std::uint32_t b = 0U; b < nb; ++b) {
            const float* sb = src + static_cast<std::size_t>(b) * 32U;
            float amax = 0.0f;
            float vmax = 0.0f;
            for (std::uint32_t j = 0U; j < 32U; ++j) {
                const float av = std::fabs(sb[j]);
                if (av > amax) {
                    amax = av;
                    vmax = sb[j];
                }
            }
            const float d = vmax / -8.0f;
            const std::uint16_t d_f16 = hip_detail::c3_f32_to_fp16(d);
            const float d_eff = hip_detail::c3_fp16_to_f32(d_f16);
            const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
            std::uint8_t* bd = dst + static_cast<std::size_t>(b) * hip_detail::kInt4BlockBytes;
            std::memcpy(bd, &d_f16, sizeof(d_f16));
            for (std::uint32_t j = 0U; j < 16U; ++j) {
                const auto q0 =
                    static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::floor(sb[j] * inv_d + 8.5f)), 0, 15));
                const auto q1 = static_cast<std::uint8_t>(
                    std::clamp(static_cast<int>(std::floor(sb[16U + j] * inv_d + 8.5f)), 0, 15));
                bd[2U + j] = static_cast<std::uint8_t>(q0 | static_cast<std::uint8_t>(q1 << 4U));
            }
        }
        return;
    }
    }
}

std::vector<float> decode_wire_to_f32(std::span<const std::byte> bytes, std::string_view wire_dtype,
                                      std::size_t expected_elems) {
    std::vector<float> out(expected_elems);
    if (wire_dtype == "F32") {
        if (bytes.size() != expected_elems * 4U)
            throw std::runtime_error("nemotron_cascade3 HIP: F32 byte size mismatch");
        std::memcpy(out.data(), bytes.data(), bytes.size());
    } else if (wire_dtype == "BF16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3 HIP: BF16 byte size mismatch");
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0U; i < expected_elems; ++i) out[i] = hip_detail::c3_bf16_to_f32(src[i]);
    } else if (wire_dtype == "F16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3 HIP: F16 byte size mismatch");
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data());
        for (std::size_t i = 0U; i < expected_elems; ++i) out[i] = hip_detail::c3_fp16_to_f32(src[i]);
    } else {
        throw std::runtime_error("nemotron_cascade3 HIP: unsupported safetensors dtype " + std::string(wire_dtype));
    }
    return out;
}

void decode_wire_slice_to_f32(std::span<const std::byte> bytes, std::string_view wire_dtype,
                              std::size_t elem_offset, std::size_t count, float* dst) {
    if (wire_dtype == "F32") {
        std::memcpy(dst, bytes.data() + elem_offset * 4U, count * 4U);
    } else if (wire_dtype == "BF16") {
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data()) + elem_offset;
        for (std::size_t i = 0U; i < count; ++i) dst[i] = hip_detail::c3_bf16_to_f32(src[i]);
    } else if (wire_dtype == "F16") {
        const auto* src = reinterpret_cast<const std::uint16_t*>(bytes.data()) + elem_offset;
        for (std::size_t i = 0U; i < count; ++i) dst[i] = hip_detail::c3_fp16_to_f32(src[i]);
    } else {
        throw std::runtime_error("nemotron_cascade3 HIP: unsupported safetensors dtype " + std::string(wire_dtype));
    }
}

std::size_t wire_elem_bytes(std::string_view wire_dtype) {
    if (wire_dtype == "F32") return 4U;
    if (wire_dtype == "BF16" || wire_dtype == "F16") return 2U;
    throw std::runtime_error("nemotron_cascade3 HIP: unsupported safetensors dtype " + std::string(wire_dtype));
}

void upload_bf16_vec_from_wire(std::uint16_t* dst_dev, std::span<const std::byte> bytes, std::string_view wire_dtype,
                               std::size_t expected_elems, hipStream_t stream) {
    if (wire_dtype == "BF16") {
        if (bytes.size() != expected_elems * 2U)
            throw std::runtime_error("nemotron_cascade3 HIP: BF16 vector byte size mismatch");
        C3_HIP_CK(hipMemcpyAsync(dst_dev, bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream));
        C3_HIP_CK(hipStreamSynchronize(stream));
        return;
    }
    const auto f32 = decode_wire_to_f32(bytes, wire_dtype, expected_elems);
    std::vector<std::uint16_t> bf(expected_elems);
    for (std::size_t i = 0U; i < expected_elems; ++i) bf[i] = hip_detail::c3_f32_to_bf16(f32[i]);
    C3_HIP_CK(hipMemcpyAsync(dst_dev, bf.data(), bf.size() * 2U, hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_bf16_vec_from_f32(std::uint16_t* dst_dev, std::span<const float> src, hipStream_t stream) {
    std::vector<std::uint16_t> bf(src.size());
    for (std::size_t i = 0U; i < src.size(); ++i) bf[i] = hip_detail::c3_f32_to_bf16(src[i]);
    C3_HIP_CK(hipMemcpyAsync(dst_dev, bf.data(), bf.size() * 2U, hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_f32(float* dst_dev, std::span<const float> src, hipStream_t stream) {
    C3_HIP_CK(hipMemcpyAsync(dst_dev, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

// Uploads a 2D slice [row_begin..row_begin+row_count, col_begin..col_begin+col_count] of a full wire matrix
// [full_rows, full_cols] into destination MatrixWeight (starting at dst_row_offset), quantizing on the fly.
void upload_matrix_slice_from_wire(const MatrixWeight& dst, std::uint32_t dst_row_offset,
                                   std::span<const std::byte> wire_bytes, std::string_view wire_dtype,
                                   std::uint32_t full_rows, std::uint32_t full_cols,
                                   std::uint32_t row_begin, std::uint32_t row_count,
                                   std::uint32_t col_begin, std::uint32_t col_count,
                                   hipStream_t stream) {
    const std::size_t eb = wire_elem_bytes(wire_dtype);
    if (wire_bytes.size() != static_cast<std::size_t>(full_rows) * full_cols * eb) {
        throw std::runtime_error("nemotron_cascade3 HIP: matrix wire byte size mismatch");
    }
    if (col_count != dst.in_dim || dst_row_offset + row_count > dst.out_dim) {
        throw std::runtime_error("nemotron_cascade3 HIP: matrix slice bounds mismatch");
    }

    std::uint8_t* dst_ptr = dst.data + static_cast<std::size_t>(dst_row_offset) * dst.row_bytes;

    // Zero-copy fast path: BF16 wire -> BF16 device with full row width.
    if (dst.format == WeightFormat::bf16 && wire_dtype == "BF16" && col_begin == 0U && col_count == full_cols) {
        const std::size_t src_off = static_cast<std::size_t>(row_begin) * full_cols * 2U;
        const std::size_t copy_bytes = static_cast<std::size_t>(row_count) * dst.row_bytes;
        C3_HIP_CK(hipMemcpyAsync(dst_ptr, wire_bytes.data() + src_off, copy_bytes, hipMemcpyHostToDevice, stream));
        C3_HIP_CK(hipStreamSynchronize(stream));
        return;
    }

    std::vector<std::uint8_t> packed(static_cast<std::size_t>(row_count) * dst.row_bytes);
    if (dst.format == WeightFormat::bf16 && wire_dtype == "BF16") {
        // Column-sharded BF16 copy without float decode.
        for (std::uint32_t r = 0U; r < row_count; ++r) {
            const std::size_t src_off =
                (static_cast<std::size_t>(row_begin + r) * full_cols + col_begin) * 2U;
            std::memcpy(packed.data() + static_cast<std::size_t>(r) * dst.row_bytes,
                        wire_bytes.data() + src_off, dst.row_bytes);
        }
    } else {
        std::vector<float> row_f32(col_count);
        for (std::uint32_t r = 0U; r < row_count; ++r) {
            const std::size_t elem_off = static_cast<std::size_t>(row_begin + r) * full_cols + col_begin;
            decode_wire_slice_to_f32(wire_bytes, wire_dtype, elem_off, col_count, row_f32.data());
            encode_f32_row_to_format(row_f32.data(), col_count, dst.format,
                                     packed.data() + static_cast<std::size_t>(r) * dst.row_bytes);
        }
    }

    C3_HIP_CK(hipMemcpyAsync(dst_ptr, packed.data(), packed.size(), hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

void upload_matrix_slice_from_f32(const MatrixWeight& dst, std::uint32_t dst_row_offset,
                                  std::span<const float> src_f32,
                                  std::uint32_t full_rows, std::uint32_t full_cols,
                                  std::uint32_t row_begin, std::uint32_t row_count,
                                  std::uint32_t col_begin, std::uint32_t col_count,
                                  hipStream_t stream) {
    if (src_f32.size() != static_cast<std::size_t>(full_rows) * full_cols) {
        throw std::runtime_error("nemotron_cascade3 HIP: host FP32 matrix size mismatch");
    }
    if (col_count != dst.in_dim || dst_row_offset + row_count > dst.out_dim) {
        throw std::runtime_error("nemotron_cascade3 HIP: host FP32 slice bounds mismatch");
    }
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(row_count) * dst.row_bytes);
    for (std::uint32_t r = 0U; r < row_count; ++r) {
        const float* row_ptr = src_f32.data() + static_cast<std::size_t>(row_begin + r) * full_cols + col_begin;
        encode_f32_row_to_format(row_ptr, col_count, dst.format,
                                 packed.data() + static_cast<std::size_t>(r) * dst.row_bytes);
    }
    std::uint8_t* dst_ptr = dst.data + static_cast<std::size_t>(dst_row_offset) * dst.row_bytes;
    C3_HIP_CK(hipMemcpyAsync(dst_ptr, packed.data(), packed.size(), hipMemcpyHostToDevice, stream));
    C3_HIP_CK(hipStreamSynchronize(stream));
}

// Slices full Mamba-2 interleaved in_proj [z | x | B | C | dt] into rank-local [z_r | x_r | B_r | C_r | dt_r].
void upload_mamba_in_proj_from_wire(const MatrixWeight& dst, std::span<const std::byte> wire_bytes,
                                    std::string_view wire_dtype, const TpGeometry& tp, std::uint32_t hidden,
                                    hipStream_t stream) {
    const auto& full = tp.mamba_full;
    const auto& loc = tp.mamba_local;
    const auto& sl = tp.mamba_slice;
    const std::uint32_t full_w = full.in_proj_width();

    if (tp.world_size == 1U) {
        upload_matrix_slice_from_wire(dst, 0U, wire_bytes, wire_dtype, full_w, hidden, 0U, full_w, 0U, hidden, stream);
        return;
    }

    const std::uint32_t fd = full.d_inner();
    const std::uint32_t fg = full.gn();
    const std::uint32_t ld = loc.d_inner();
    const std::uint32_t lg = loc.gn();
    const std::uint32_t lh = loc.local_heads;

    std::uint32_t dst_r = 0U;
    // 1. z_r
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, sl.d_inner_begin, ld, 0U, hidden, stream);
    dst_r += ld;
    // 2. x_r
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, fd + sl.d_inner_begin, ld, 0U, hidden, stream);
    dst_r += ld;
    // 3. B_r
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, 2U * fd + sl.gn_begin, lg, 0U, hidden, stream);
    dst_r += lg;
    // 4. C_r
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, 2U * fd + fg + sl.gn_begin, lg, 0U, hidden, stream);
    dst_r += lg;
    // 5. dt_r
    upload_matrix_slice_from_wire(dst, dst_r, wire_bytes, wire_dtype, full_w, hidden, 2U * fd + 2U * fg + sl.head_begin, lh, 0U, hidden, stream);
}

void upload_mamba_in_proj_from_f32(const MatrixWeight& dst, std::span<const float> src_f32,
                                   const TpGeometry& tp, std::uint32_t hidden, hipStream_t stream) {
    const auto& full = tp.mamba_full;
    const auto& loc = tp.mamba_local;
    const auto& sl = tp.mamba_slice;
    const std::uint32_t full_w = full.in_proj_width();

    if (tp.world_size == 1U) {
        upload_matrix_slice_from_f32(dst, 0U, src_f32, full_w, hidden, 0U, full_w, 0U, hidden, stream);
        return;
    }

    const std::uint32_t fd = full.d_inner();
    const std::uint32_t fg = full.gn();
    const std::uint32_t ld = loc.d_inner();
    const std::uint32_t lg = loc.gn();
    const std::uint32_t lh = loc.local_heads;

    std::uint32_t dst_r = 0U;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, sl.d_inner_begin, ld, 0U, hidden, stream);
    dst_r += ld;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, fd + sl.d_inner_begin, ld, 0U, hidden, stream);
    dst_r += ld;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, 2U * fd + sl.gn_begin, lg, 0U, hidden, stream);
    dst_r += lg;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, 2U * fd + fg + sl.gn_begin, lg, 0U, hidden, stream);
    dst_r += lg;
    upload_matrix_slice_from_f32(dst, dst_r, src_f32, full_w, hidden, 2U * fd + 2U * fg + sl.head_begin, lh, 0U, hidden, stream);
}

// Slices full Mamba-2 conv [x | B | C] (with `row_width` floats per channel: conv_kernel or 1) into [x_r | B_r | C_r].
std::vector<float> slice_mamba_conv_f32(std::span<const float> full_src, const TpGeometry& tp,
                                        std::uint32_t row_width) {
    const auto& full = tp.mamba_full;
    const auto& loc = tp.mamba_local;
    const auto& sl = tp.mamba_slice;
    if (tp.world_size == 1U) {
        return std::vector<float>(full_src.begin(), full_src.end());
    }
    const std::size_t rw = row_width;
    const std::size_t fd = full.d_inner();
    const std::size_t fg = full.gn();
    const std::size_t ld = loc.d_inner();
    const std::size_t lg = loc.gn();

    std::vector<float> out(static_cast<std::size_t>(loc.conv_channels()) * rw);
    std::size_t dst_ch = 0U;
    // x_r
    std::memcpy(out.data() + dst_ch * rw, full_src.data() + static_cast<std::size_t>(sl.d_inner_begin) * rw,
                ld * rw * sizeof(float));
    dst_ch += ld;
    // B_r
    std::memcpy(out.data() + dst_ch * rw, full_src.data() + (fd + sl.gn_begin) * rw, lg * rw * sizeof(float));
    dst_ch += lg;
    // C_r
    std::memcpy(out.data() + dst_ch * rw, full_src.data() + (fd + fg + sl.gn_begin) * rw, lg * rw * sizeof(float));
    return out;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("nemotron_cascade3 HIP: cannot open " + path.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::uint32_t json_u32_or(const serve::Json& obj, const char* key, std::uint32_t fallback) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return static_cast<std::uint32_t>(v->as_int());
}

float json_f32_or(const serve::Json& obj, const char* key, float fallback) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return static_cast<float>(v->as_double());
}

bool json_bool_or(const serve::Json& obj, const char* key, bool fallback) {
    const auto* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return v->as_bool();
}

void allocate_engine_storage(HipEngine::Impl& impl) {
    const Config& c = impl.config;
    validate_config(c);
    impl.tp = hip_detail::make_tp_geometry(c, impl.options);
    const auto pat = c.pattern();

    C3_HIP_CK(hipSetDevice(impl.options.device_index));
    hipDeviceProp_t prop{};
    C3_HIP_CK(hipGetDeviceProperties(&prop, impl.options.device_index));
    impl.stats.device_name = prop.name;
    impl.stats.gcn_arch_name = prop.gcnArchName;
    impl.stats.compute_units = prop.multiProcessorCount;
    impl.stats.weight_format = impl.options.weight_format;
    impl.stats.world_size = impl.tp.world_size;
    impl.stats.rank = impl.tp.rank;

    C3_HIP_CK(hipStreamCreateWithFlags(&impl.stream, hipStreamNonBlocking));

    const std::uint32_t H = c.hidden;
    const std::uint32_t V = c.vocab;
    const WeightFormat req_fmt = impl.options.weight_format;

    std::uint64_t weight_bytes = 0ULL;
    auto alloc_w_u16 = [&](std::size_t elems) -> std::uint16_t* {
        weight_bytes += elems * sizeof(std::uint16_t);
        return impl.alloc_device_typed<std::uint16_t>(elems);
    };
    auto alloc_w_f32 = [&](std::size_t elems) -> float* {
        weight_bytes += elems * sizeof(float);
        return impl.alloc_device_typed<float>(elems);
    };
    auto alloc_w_matrix = [&](std::uint32_t out_dim, std::uint32_t in_dim, WeightFormat fmt_req) -> MatrixWeight {
        const WeightFormat eff = hip_detail::effective_weight_format(fmt_req, in_dim);
        const std::size_t rb = hip_detail::matrix_row_bytes(eff, in_dim);
        const std::size_t tb = static_cast<std::size_t>(out_dim) * rb;
        weight_bytes += tb;
        return MatrixWeight{
            static_cast<std::uint8_t*>(impl.alloc_device(tb)),
            out_dim,
            in_dim,
            eff,
            rb,
            tb,
        };
    };
    auto alloc_w_expert_bank = [&](std::uint32_t num_experts, std::uint32_t out_dim, std::uint32_t in_dim,
                                   WeightFormat fmt_req) -> ExpertBankWeight {
        const WeightFormat eff = hip_detail::effective_weight_format(fmt_req, in_dim);
        const std::size_t rb = hip_detail::matrix_row_bytes(eff, in_dim);
        const std::size_t eb = static_cast<std::size_t>(out_dim) * rb;
        const std::size_t tb = static_cast<std::size_t>(num_experts) * eb;
        weight_bytes += tb;
        return ExpertBankWeight{
            static_cast<std::uint8_t*>(impl.alloc_device(tb)),
            num_experts,
            out_dim,
            in_dim,
            eff,
            rb,
            eb,
            tb,
        };
    };

    // Global weights (embeddings in BF16; lm_head BF16 unless quantize_lm_head requested)
    impl.embeddings = alloc_w_u16(static_cast<std::size_t>(V) * H);
    impl.norm_f = alloc_w_u16(H);
    const WeightFormat lm_head_fmt = impl.options.quantize_lm_head ? req_fmt : WeightFormat::bf16;
    if (c.tie_word_embeddings && hip_detail::effective_weight_format(lm_head_fmt, H) == WeightFormat::bf16) {
        impl.lm_head = MatrixWeight{
            reinterpret_cast<std::uint8_t*>(impl.embeddings),
            V,
            H,
            WeightFormat::bf16,
            static_cast<std::size_t>(H) * 2U,
            static_cast<std::size_t>(V) * H * 2U,
        };
        impl.lm_head_owned = false;
    } else {
        impl.lm_head = alloc_w_matrix(V, H, lm_head_fmt);
        impl.lm_head_owned = true;
    }

    // Per-layer weights (rank-local TP shard)
    impl.layers.resize(c.layers);
    std::uint32_t m_idx = 0U, a_idx = 0U, e_idx = 0U;
    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        LayerDevice& ld = impl.layers[l];
        ld.kind = pat.kinds[l];
        ld.norm_weight = alloc_w_u16(H);
        switch (ld.kind) {
        case LayerKind::mamba2: {
            ld.kind_index = m_idx++;
            const auto& loc = impl.tp.mamba_local;
            ld.mamba.in_proj = alloc_w_matrix(loc.in_proj_width(), H, req_fmt);
            ld.mamba.out_proj = alloc_w_matrix(H, loc.d_inner(), req_fmt);
            ld.mamba.conv_weight = alloc_w_f32(static_cast<std::size_t>(loc.conv_channels()) * loc.conv_kernel);
            if (c.conv_bias) ld.mamba.conv_bias = alloc_w_f32(loc.conv_channels());
            ld.mamba.dt_bias = alloc_w_f32(loc.local_heads);
            ld.mamba.a_log = alloc_w_f32(loc.local_heads);
            ld.mamba.ssm_d = alloc_w_f32(loc.local_heads);
            ld.mamba.norm_weight = alloc_w_f32(loc.d_inner());
            break;
        }
        case LayerKind::attention: {
            ld.kind_index = a_idx++;
            ld.attn.qkv_proj = alloc_w_matrix(impl.tp.local_qkv_w, H, req_fmt);
            ld.attn.o_proj = alloc_w_matrix(H, impl.tp.local_q_w, req_fmt);
            break;
        }
        case LayerKind::moe: {
            ld.kind_index = e_idx++;
            ld.moe.router_weight = alloc_w_f32(static_cast<std::size_t>(c.n_routed_experts) * H);
            ld.moe.router_bias = alloc_w_f32(c.n_routed_experts);
            if (c.n_shared_experts > 0U) {
                ld.moe.shared_up = alloc_w_matrix(impl.tp.local_shared_inter, H, req_fmt);
                ld.moe.shared_down = alloc_w_matrix(H, impl.tp.local_shared_inter, req_fmt);
            }
            ld.moe.experts_up =
                alloc_w_expert_bank(impl.tp.local_n_experts, impl.tp.local_moe_inter, H, req_fmt);
            ld.moe.experts_down =
                alloc_w_expert_bank(impl.tp.local_n_experts, H, impl.tp.local_moe_inter, req_fmt);
            break;
        }
        }
    }
    impl.stats.weight_bytes = weight_bytes;

    // Persistent recurrent & KV states (rank-local TP shard -> zero KV replication!)
    std::uint64_t state_bytes = 0ULL;
    if (pat.mamba_count() > 0U) {
        const std::size_t ssm_elems = static_cast<std::size_t>(impl.tp.mamba_local.ssm_state_elements());
        const std::size_t conv_elems = static_cast<std::size_t>(impl.tp.mamba_local.conv_state_elements());
        impl.mamba_ssm_states.resize(pat.mamba_count());
        impl.mamba_conv_states.resize(pat.mamba_count());
        for (std::uint32_t m = 0U; m < pat.mamba_count(); ++m) {
            impl.mamba_ssm_states[m] = impl.alloc_device_typed<float>(ssm_elems);
            impl.mamba_conv_states[m] = impl.alloc_device_typed<float>(conv_elems);
            state_bytes += (ssm_elems + conv_elems) * sizeof(float);
        }
    }

    if (pat.attention_count() > 0U) {
        const std::size_t kv_plane_elems =
            static_cast<std::size_t>(impl.tp.kv_cache_positions) * impl.tp.local_kv_heads * c.head_dim;
        impl.attn_k_caches.resize(pat.attention_count());
        impl.attn_v_caches.resize(pat.attention_count());
        for (std::uint32_t a = 0U; a < pat.attention_count(); ++a) {
            impl.attn_k_caches[a] = impl.alloc_device_typed<std::uint16_t>(kv_plane_elems);
            impl.attn_v_caches[a] = impl.alloc_device_typed<std::uint16_t>(kv_plane_elems);
            state_bytes += 2ULL * kv_plane_elems * sizeof(std::uint16_t);
        }
    }
    impl.stats.state_bytes = state_bytes;

    // Reusable activation & scratch workspace
    const std::uint32_t chunk = std::max(1U, impl.options.max_prefill_chunk);
    const std::size_t chunk_sz = chunk;
    const std::size_t K = c.num_experts_per_tok;
    std::uint64_t ws_bytes = 0ULL;
    auto alloc_ws_raw = [&](std::size_t bytes) -> void* {
        ws_bytes += bytes;
        return impl.alloc_device(bytes);
    };
    auto alloc_ws_f32 = [&](std::size_t elems) -> float* {
        return static_cast<float*>(alloc_ws_raw(elems * sizeof(float)));
    };
    auto alloc_ws_u16 = [&](std::size_t elems) -> std::uint16_t* {
        return static_cast<std::uint16_t*>(alloc_ws_raw(elems * sizeof(std::uint16_t)));
    };
    auto alloc_ws_u32 = [&](std::size_t elems) -> std::uint32_t* {
        return static_cast<std::uint32_t*>(alloc_ws_raw(elems * sizeof(std::uint32_t)));
    };

    impl.d_h = alloc_ws_f32(chunk_sz * H);
    if (impl.tp.world_size > 1U) {
        impl.d_tp_partial = alloc_ws_f32(chunk_sz * H);
    }
    impl.d_normed_f32 = alloc_ws_f32(chunk_sz * H);
    impl.d_normed_bf16 = alloc_ws_u16(chunk_sz * H);

    if (pat.mamba_count() > 0U) {
        const auto& loc = impl.tp.mamba_local;
        impl.d_mamba_in_proj = alloc_ws_f32(chunk_sz * loc.in_proj_width());
        impl.d_mamba_y_scratch = alloc_ws_f32(loc.d_inner());
        impl.d_mamba_out_f32 = alloc_ws_f32(chunk_sz * loc.d_inner());
        const auto chunk_layout = hip_detail::m2::make_chunk_workspace_layout(loc, chunk, true);
        impl.mamba_chunk_ws_bytes = static_cast<std::size_t>(chunk_layout.total_bytes());
        impl.d_mamba_chunk_ws = static_cast<float*>(alloc_ws_raw(impl.mamba_chunk_ws_bytes));
    }

    if (pat.attention_count() > 0U) {
        impl.d_attn_qkv_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_qkv_w);
        impl.d_attn_q_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_q_w);
        impl.d_attn_out_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_q_w);
        // Reserve split-K workspace for dense_flash_prefill (up to 8 splits when chunk is small & ctx is long).
        // Per split-row-head: (head_dim + 2) floats. Cap at 32 MiB so workspace stays modest.
        const std::size_t max_ws_floats = static_cast<std::size_t>(8U) * 1024U * 1024U;
        const std::size_t need_floats = std::min<std::size_t>(
            max_ws_floats, static_cast<std::size_t>(8U) * chunk_sz * impl.tp.local_q_heads * (c.head_dim + 2U));
        impl.attn_flash_ws_floats = need_floats;
        impl.d_attn_flash_ws = alloc_ws_f32(need_floats);
        impl.d_attn_flash_fail = alloc_ws_u32(1U);
    }

    if (pat.moe_count() > 0U) {
        impl.d_router_logits = alloc_ws_f32(chunk_sz * c.n_routed_experts);
        impl.d_topk_ids = alloc_ws_u32(chunk_sz * K);
        impl.d_topk_weights = alloc_ws_f32(chunk_sz * K);
        if (c.n_shared_experts > 0U) {
            impl.d_shared_act_f32 = alloc_ws_f32(chunk_sz * impl.tp.local_shared_inter);
            impl.d_shared_act_bf16 = alloc_ws_u16(chunk_sz * impl.tp.local_shared_inter);
        }
        impl.d_routed_decode_act = alloc_ws_f32(K * impl.tp.local_moe_inter);
        impl.d_sorted_tok_idx = alloc_ws_u32(chunk_sz * K);
        impl.d_tok_to_sorted = alloc_ws_u32(chunk_sz * K);
        impl.d_moe_gathered_x = alloc_ws_u16(chunk_sz * K * H);
        impl.d_moe_up_f32 = alloc_ws_f32(chunk_sz * K * impl.tp.local_moe_inter);
        impl.d_moe_act_bf16 = alloc_ws_u16(chunk_sz * K * impl.tp.local_moe_inter);
        impl.d_moe_down_f32 = alloc_ws_f32(chunk_sz * K * H);
    }

    impl.d_logits = alloc_ws_f32(V);
    impl.d_argmax_vals = alloc_ws_f32(256U);
    impl.d_argmax_ids = alloc_ws_u32(256U);
    impl.d_out_token = alloc_ws_u32(1U);
    impl.d_token_ids = alloc_ws_u32(chunk_sz);
    impl.d_decode_pos = alloc_ws_u32(1U);
    impl.stats.workspace_bytes = ws_bytes;

    // Pinned host buffers
    C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_out_token), sizeof(std::uint32_t), 0U));
    if (pat.moe_count() > 0U) {
        const std::size_t tk_bytes = chunk_sz * K * sizeof(std::uint32_t);
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_topk_ids), tk_bytes, 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_sorted_tok_idx), tk_bytes, 0U));
        C3_HIP_CK(hipHostMalloc(reinterpret_cast<void**>(&impl.h_pinned_tok_to_sorted), tk_bytes, 0U));
    }
}

template <GemvEpilogue Epilogue>
hipError_t dispatch_matrix_gemv_epilogue(const MatrixWeight& weight, const float* x, float* y, hipStream_t stream) {
    const std::uint32_t blocks = (weight.out_dim + 3U) / 4U;
    const bool vec8_ok = ((weight.in_dim & 7U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(weight.data) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U);
    switch (weight.format) {
    case WeightFormat::bf16:
        if (vec8_ok) {
            hipLaunchKernelGGL((bf16_gemv_vec8_kernel<Epilogue>), dim3(blocks), dim3(128U), 0, stream,
                               weight.as_u16(), x, y, weight.out_dim, weight.in_dim);
        } else {
            hipLaunchKernelGGL((bf16_gemv_scalar_kernel<Epilogue>), dim3(blocks), dim3(128U), 0, stream,
                               weight.as_u16(), x, y, weight.out_dim, weight.in_dim);
        }
        return hipGetLastError();
    case WeightFormat::fp16:
        if (vec8_ok) {
            hipLaunchKernelGGL((fp16_gemv_vec8_kernel<Epilogue>), dim3(blocks), dim3(128U), 0, stream,
                               weight.as_u16(), x, y, weight.out_dim, weight.in_dim);
        } else {
            hipLaunchKernelGGL((fp16_gemv_scalar_kernel<Epilogue>), dim3(blocks), dim3(128U), 0, stream,
                               weight.as_u16(), x, y, weight.out_dim, weight.in_dim);
        }
        return hipGetLastError();
    case WeightFormat::q8_0:
        hipLaunchKernelGGL((q8_0_gemv_kernel<Epilogue>), dim3(blocks), dim3(128U), 0, stream,
                           weight.data, weight.row_bytes, x, y, weight.out_dim, weight.in_dim);
        return hipGetLastError();
    case WeightFormat::int4:
        hipLaunchKernelGGL((int4_gemv_kernel<Epilogue>), dim3(blocks), dim3(128U), 0, stream,
                           weight.data, weight.row_bytes, x, y, weight.out_dim, weight.in_dim);
        return hipGetLastError();
    }
    return hipErrorInvalidValue;
}

}  // namespace

// ============================================================================
// Shared HIP launch wrappers (declared in engine_internal.hpp)
// ============================================================================

namespace hip_detail {

hipError_t launch_embedding_lookup_batch(const std::uint16_t* table_bf16, const std::uint32_t* token_ids,
                                         std::uint32_t rows, std::uint32_t hidden, float* out,
                                         hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const dim3 grid((hidden + kThreads - 1U) / kThreads, rows);
    hipLaunchKernelGGL(embedding_lookup_batch_kernel, grid, dim3(kThreads), 0, stream,
                       table_bf16, token_ids, rows, hidden, out);
    return hipGetLastError();
}

hipError_t launch_rmsnorm_bf16_gain(const float* x, const std::uint16_t* gain_bf16, float eps,
                                    std::uint32_t rows, std::uint32_t hidden,
                                    float* out_f32, std::uint16_t* out_bf16, hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    // Reuse shared ops/norm/rms_bf16_rows.hpp (plain FP32 output, BF16 gain, exact 1/sqrt).
    ::strix::ops::norm::Bf16RmsRows args{};
    args.input = x;
    args.scale = gain_bf16;
    args.output = out_f32;
    args.rows = rows;
    args.width = hidden;
    args.input_row = hidden;
    args.output_row = hidden;
    if (const hipError_t err =
            ::strix::ops::norm::enqueue_rms_bf16_rows<::strix::ops::norm::Bf16ScaleSqrtDivPlainTraits>(
                args, eps, ::strix::ops::norm::RmsRowsReduction::parallel, stream);
        err != hipSuccess) {
        return err;
    }
    if (out_bf16 != nullptr) {
        return launch_f32_to_bf16(out_f32, out_bf16, static_cast<std::size_t>(rows) * hidden, stream);
    }
    return hipSuccess;
#else
    constexpr std::uint32_t kThreads = 256U;
    hipLaunchKernelGGL(rmsnorm_bf16_gain_fallback_kernel, dim3(rows), dim3(kThreads), 0, stream,
                       x, gain_bf16, eps, rows, hidden, out_f32, out_bf16);
    return hipGetLastError();
#endif
}

hipError_t launch_f32_to_bf16(const float* src, std::uint16_t* dst, std::size_t count, hipStream_t stream) {
    if (count == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((count + kThreads - 1U) / kThreads, 65535U));
    hipLaunchKernelGGL(f32_to_bf16_kernel, dim3(blocks), dim3(kThreads), 0, stream, src, dst, count);
    return hipGetLastError();
}

hipError_t launch_add_f32_inplace(float* dst, const float* src, std::size_t count, hipStream_t stream) {
    if (count == 0U) return hipSuccess;
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((count + kThreads - 1U) / kThreads, 65535U));
    hipLaunchKernelGGL(add_f32_inplace_kernel, dim3(blocks), dim3(kThreads), 0, stream, dst, src, count);
    return hipGetLastError();
}

hipError_t launch_matrix_gemv(const MatrixWeight& weight, const float* x, float* y,
                              GemvEpilogue epilogue, hipStream_t stream) {
    if (weight.out_dim == 0U) return hipSuccess;
    switch (epilogue) {
    case GemvEpilogue::none:
        return dispatch_matrix_gemv_epilogue<GemvEpilogue::none>(weight, x, y, stream);
    case GemvEpilogue::add_inplace:
        return dispatch_matrix_gemv_epilogue<GemvEpilogue::add_inplace>(weight, x, y, stream);
    case GemvEpilogue::relu2:
        return dispatch_matrix_gemv_epilogue<GemvEpilogue::relu2>(weight, x, y, stream);
    }
    return hipErrorInvalidValue;
}

hipError_t launch_argmax_f32(const float* logits, std::uint32_t vocab,
                             float* partial_vals, std::uint32_t* partial_ids,
                             std::uint32_t* out_id, hipStream_t stream) {
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks =
        std::min<std::uint32_t>(256U, std::max<std::uint32_t>(1U, (vocab + kThreads - 1U) / kThreads));
    hipLaunchKernelGGL(argmax_stage1_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       logits, vocab, partial_vals, partial_ids);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;
    hipLaunchKernelGGL(argmax_stage2_kernel, dim3(1U), dim3(32U), 0, stream,
                       partial_vals, partial_ids, blocks, out_id);
    return hipGetLastError();
}

hipError_t launch_moe_router_topk_from_logits(const float* router_logits, const float* router_bias,
                                              std::uint32_t rows, std::uint32_t n_experts,
                                              std::uint32_t top_k, std::uint32_t n_group,
                                              std::uint32_t topk_group, bool norm_topk_prob,
                                              float routed_scaling_factor,
                                              std::uint32_t* out_ids, float* out_weights,
                                              hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    if (n_experts > 512U || top_k > 16U) return hipErrorInvalidValue;
    hipLaunchKernelGGL(moe_router_topk_from_logits_kernel, dim3(rows), dim3(128U), 0, stream,
                       router_logits, router_bias, rows, n_experts, top_k, n_group, topk_group,
                       norm_topk_prob, routed_scaling_factor, out_ids, out_weights);
    return hipGetLastError();
}

void invalidate_decode_graph(HipEngine::Impl& impl) noexcept {
    if (impl.decode_graph_exec != nullptr) {
        (void)hipGraphExecDestroy(impl.decode_graph_exec);
        impl.decode_graph_exec = nullptr;
    }
    if (impl.decode_graph != nullptr) {
        (void)hipGraphDestroy(impl.decode_graph);
        impl.decode_graph = nullptr;
    }
    impl.decode_graph_captured = false;
}

void tp_all_reduce_and_add(HipEngine::Impl& impl, std::uint32_t rows, std::uint32_t layer_idx,
                           std::uint32_t tag_kind) {
    const std::size_t count = static_cast<std::size_t>(rows) * impl.config.hidden;
    impl.options.all_reduce(impl.d_tp_partial, count, static_cast<void*>(impl.stream), layer_idx, tag_kind);
    ++impl.stats.all_reduces;
    C3_HIP_CK(launch_add_f32_inplace(impl.d_h, impl.d_tp_partial, count, impl.stream));
}

}  // namespace hip_detail

// ============================================================================
// Public HipEngine API
// ============================================================================

Config HipEngine::config_from_hf_json(const std::filesystem::path& config_json_path) {
    const auto text = read_text_file(config_json_path);
    const auto root = serve::parse_json(text);
    if (!root.is_object()) {
        throw std::invalid_argument("nemotron_cascade3 HIP: config.json root is not an object");
    }

    Config c{};
    c.layers = json_u32_or(root, "num_hidden_layers", c.layers);
    c.hidden = json_u32_or(root, "hidden_size", c.hidden);
    c.vocab = json_u32_or(root, "vocab_size", c.vocab);
    c.context = json_u32_or(root, "max_position_embeddings", c.context);
    c.rms_eps = json_f32_or(root, "layer_norm_epsilon", json_f32_or(root, "norm_eps", c.rms_eps));
    c.tie_word_embeddings = json_bool_or(root, "tie_word_embeddings", c.tie_word_embeddings);
    c.residual_in_fp32 = json_bool_or(root, "residual_in_fp32", c.residual_in_fp32);
    c.rescale_prenorm_residual = json_bool_or(root, "rescale_prenorm_residual", c.rescale_prenorm_residual);
    if (const auto* pat = root.find("hybrid_override_pattern"); pat && pat->is_string()) {
        c.hybrid_override_pattern = pat->as_string();
    }

    c.mamba_num_heads = json_u32_or(root, "mamba_num_heads", c.mamba_num_heads);
    c.mamba_head_dim = json_u32_or(root, "mamba_head_dim", c.mamba_head_dim);
    c.ssm_state_size = json_u32_or(root, "ssm_state_size", c.ssm_state_size);
    c.n_groups = json_u32_or(root, "n_groups", c.n_groups);
    c.conv_kernel = json_u32_or(root, "conv_kernel", c.conv_kernel);
    c.conv_bias = json_bool_or(root, "use_conv_bias", c.conv_bias);
    c.mamba_proj_bias = json_bool_or(root, "mamba_proj_bias", c.mamba_proj_bias);
    c.chunk_size = json_u32_or(root, "chunk_size", c.chunk_size);
    c.time_step_min = json_f32_or(root, "time_step_min", c.time_step_min);
    c.time_step_max = json_f32_or(root, "time_step_max", c.time_step_max);
    c.time_step_floor = json_f32_or(root, "time_step_floor", c.time_step_floor);

    c.n_routed_experts = json_u32_or(root, "n_routed_experts", c.n_routed_experts);
    c.num_experts_per_tok = json_u32_or(root, "num_experts_per_tok", c.num_experts_per_tok);
    c.n_shared_experts = json_u32_or(root, "n_shared_experts", c.n_shared_experts);
    c.moe_intermediate_size = json_u32_or(root, "moe_intermediate_size", c.moe_intermediate_size);
    c.shared_intermediate_size =
        json_u32_or(root, "moe_shared_expert_intermediate_size", c.shared_intermediate_size);
    c.n_group = json_u32_or(root, "n_group", c.n_group);
    c.topk_group = json_u32_or(root, "topk_group", c.topk_group);
    c.norm_topk_prob = json_bool_or(root, "norm_topk_prob", c.norm_topk_prob);
    c.routed_scaling_factor = json_f32_or(root, "routed_scaling_factor", c.routed_scaling_factor);

    c.num_attention_heads = json_u32_or(root, "num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = json_u32_or(root, "num_key_value_heads", c.num_key_value_heads);
    c.head_dim = json_u32_or(root, "head_dim", c.head_dim);
    c.attention_bias = json_bool_or(root, "attention_bias", c.attention_bias);

    validate_config(c);
    return c;
}

HipEngine::HipEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HipEngine::~HipEngine() = default;
HipEngine::HipEngine(HipEngine&&) noexcept = default;
HipEngine& HipEngine::operator=(HipEngine&&) noexcept = default;

std::unique_ptr<HipEngine> HipEngine::load_safetensors(const std::filesystem::path& model_dir,
                                                       const HipEngineOptions& options) {
    namespace fs = std::filesystem;
    const auto t0 = std::chrono::steady_clock::now();

    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->config = config_from_hf_json(model_dir / "config.json");
    allocate_engine_storage(*impl);

    std::vector<fs::path> shards;
    const fs::path index_path = model_dir / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        const auto idx_json = serve::parse_json(read_text_file(index_path));
        const auto* wm = idx_json.find("weight_map");
        if (!wm || !wm->is_object()) {
            throw std::runtime_error("nemotron_cascade3 HIP: model.safetensors.index.json missing weight_map");
        }
        std::set<std::string> uniq;
        for (const auto& [tensor_name, shard_val] : wm->as_object()) {
            (void)tensor_name;
            uniq.insert(shard_val.as_string());
        }
        for (const auto& s : uniq) shards.push_back(model_dir / s);
    } else if (fs::exists(model_dir / "model.safetensors")) {
        shards.push_back(model_dir / "model.safetensors");
    } else {
        throw std::runtime_error("nemotron_cascade3 HIP: no safetensors files found in " + model_dir.string());
    }

    const Config& c = impl->config;
    const TpGeometry& tp = impl->tp;
    const std::uint32_t H = c.hidden;
    const std::uint32_t V = c.vocab;

    std::size_t loaded_tensors = 0U;
    std::vector<std::byte> host_buf;

    for (std::size_t si = 0U; si < shards.size(); ++si) {
        std::shared_ptr<const weight::Source> src;
        if (const auto st = weight::open_source_path(shards[si], src); !st) {
            throw std::runtime_error("nemotron_cascade3 HIP: failed to open " + shards[si].string() + ": " + st.detail);
        }
        weight::TensorIndex idx;
        weight::SafetensorsIndexLimits limits{};
        limits.max_tensors = 65536U;
        if (const auto st = weight::index_safetensors(src, idx, limits); !st) {
            throw std::runtime_error("nemotron_cascade3 HIP: failed to index " + shards[si].string() + ": " + st.detail);
        }

        if (!options.quiet) {
            std::fprintf(stderr, "[cascade3-hip r%u/%u %s] loading shard %zu/%zu: %s (%zu tensors)\n",
                         tp.rank, tp.world_size, weight_format_name(options.weight_format),
                         si + 1U, shards.size(), shards[si].filename().string().c_str(), idx.tensors.size());
        }

        for (const auto& t : idx.tensors) {
            const auto canon = weight::canonicalize_nemotron_h_tensor(t.name);
            if (!canon.has_value()) {
                throw std::runtime_error("nemotron_cascade3 HIP: unrecognized tensor in checkpoint: " + t.name);
            }

            using C = weight::NemotronHComponent;
            const auto comp = canon->component;

            // Under EP2 expert sharding, skip reading experts that belong to another rank.
            if ((comp == C::moe_expert_up || comp == C::moe_expert_down) &&
                tp.world_size > 1U && tp.moe_strategy == MoeTpStrategy::ep_experts) {
                const auto e = static_cast<std::uint32_t>(canon->expert);
                if (e < tp.expert_begin || e >= tp.expert_begin + tp.local_n_experts) {
                    ++loaded_tensors;
                    continue;
                }
            }

            host_buf.resize(static_cast<std::size_t>(t.payload.range.bytes));
            if (const auto st = weight::read_slice(t.payload, host_buf); !st) {
                throw std::runtime_error("nemotron_cascade3 HIP: read failed for " + t.name + ": " + st.detail);
            }

            if (comp == C::embedding) {
                upload_bf16_vec_from_wire(impl->embeddings, host_buf, t.wire_dtype,
                                          static_cast<std::size_t>(V) * H, impl->stream);
                if (c.tie_word_embeddings && impl->lm_head_owned) {
                    upload_matrix_slice_from_wire(impl->lm_head, 0U, host_buf, t.wire_dtype, V, H, 0U, V, 0U, H,
                                                  impl->stream);
                }
            } else if (comp == C::output_norm) {
                upload_bf16_vec_from_wire(impl->norm_f, host_buf, t.wire_dtype, H, impl->stream);
            } else if (comp == C::lm_head) {
                if (!c.tie_word_embeddings) {
                    upload_matrix_slice_from_wire(impl->lm_head, 0U, host_buf, t.wire_dtype, V, H, 0U, V, 0U, H,
                                                  impl->stream);
                }
            } else {
                const auto layer = static_cast<std::uint32_t>(canon->layer);
                if (layer >= c.layers) {
                    throw std::runtime_error("nemotron_cascade3 HIP: layer index out of range for " + t.name);
                }
                LayerDevice& ld = impl->layers[layer];
                switch (comp) {
                case C::layer_norm:
                    upload_bf16_vec_from_wire(ld.norm_weight, host_buf, t.wire_dtype, H, impl->stream);
                    break;
                case C::ssm_in:
                    upload_mamba_in_proj_from_wire(ld.mamba.in_proj, host_buf, t.wire_dtype, tp, H, impl->stream);
                    break;
                case C::ssm_out:
                    upload_matrix_slice_from_wire(ld.mamba.out_proj, 0U, host_buf, t.wire_dtype,
                                                  H, tp.mamba_full.d_inner(),
                                                  0U, H, tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner(),
                                                  impl->stream);
                    break;
                case C::ssm_conv1d_weight: {
                    const auto full = decode_wire_to_f32(
                        host_buf, t.wire_dtype, static_cast<std::size_t>(tp.mamba_full.conv_channels()) * c.conv_kernel);
                    const auto sliced = slice_mamba_conv_f32(full, tp, c.conv_kernel);
                    upload_f32(ld.mamba.conv_weight, sliced, impl->stream);
                    break;
                }
                case C::ssm_conv1d_bias: {
                    if (ld.mamba.conv_bias != nullptr) {
                        const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, tp.mamba_full.conv_channels());
                        const auto sliced = slice_mamba_conv_f32(full, tp, 1U);
                        upload_f32(ld.mamba.conv_bias, sliced, impl->stream);
                    }
                    break;
                }
                case C::ssm_dt_bias: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.dt_bias,
                               std::span<const float>(full).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                               impl->stream);
                    break;
                }
                case C::ssm_a: {
                    // mamba2_{step,chunk}_hip expects raw A_log (computes -expf(a_log) internally).
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.a_log,
                               std::span<const float>(full).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                               impl->stream);
                    break;
                }
                case C::ssm_d: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, c.mamba_num_heads);
                    upload_f32(ld.mamba.ssm_d,
                               std::span<const float>(full).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                               impl->stream);
                    break;
                }
                case C::ssm_norm: {
                    const auto full = decode_wire_to_f32(host_buf, t.wire_dtype, tp.mamba_full.d_inner());
                    upload_f32(ld.mamba.norm_weight,
                               std::span<const float>(full).subspan(tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner()),
                               impl->stream);
                    break;
                }
                case C::attn_q:
                    upload_matrix_slice_from_wire(ld.attn.qkv_proj, 0U, host_buf, t.wire_dtype,
                                                  c.attn_q_width(), H,
                                                  tp.q_head_begin * c.head_dim, tp.local_q_w, 0U, H, impl->stream);
                    break;
                case C::attn_k:
                    upload_matrix_slice_from_wire(ld.attn.qkv_proj, tp.local_q_w, host_buf, t.wire_dtype,
                                                  c.attn_kv_width(), H,
                                                  tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H, impl->stream);
                    break;
                case C::attn_v:
                    upload_matrix_slice_from_wire(ld.attn.qkv_proj, tp.local_q_w + tp.local_kv_w, host_buf, t.wire_dtype,
                                                  c.attn_kv_width(), H,
                                                  tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H, impl->stream);
                    break;
                case C::attn_o:
                    upload_matrix_slice_from_wire(ld.attn.o_proj, 0U, host_buf, t.wire_dtype,
                                                  H, c.attn_q_width(),
                                                  0U, H, tp.q_head_begin * c.head_dim, tp.local_q_w, impl->stream);
                    break;
                case C::moe_router: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype,
                                                      static_cast<std::size_t>(c.n_routed_experts) * H);
                    upload_f32(ld.moe.router_weight, f, impl->stream);
                    break;
                }
                case C::moe_router_bias: {
                    const auto f = decode_wire_to_f32(host_buf, t.wire_dtype, c.n_routed_experts);
                    upload_f32(ld.moe.router_bias, f, impl->stream);
                    break;
                }
                case C::moe_shared_up:
                    upload_matrix_slice_from_wire(ld.moe.shared_up, 0U, host_buf, t.wire_dtype,
                                                  c.shared_intermediate_size, H,
                                                  tp.shared_inter_begin, tp.local_shared_inter, 0U, H, impl->stream);
                    break;
                case C::moe_shared_down:
                    upload_matrix_slice_from_wire(ld.moe.shared_down, 0U, host_buf, t.wire_dtype,
                                                  H, c.shared_intermediate_size,
                                                  0U, H, tp.shared_inter_begin, tp.local_shared_inter, impl->stream);
                    break;
                case C::moe_expert_up: {
                    const auto local_e = static_cast<std::uint32_t>(canon->expert) - tp.expert_begin;
                    upload_matrix_slice_from_wire(ld.moe.experts_up.expert_view(local_e), 0U, host_buf, t.wire_dtype,
                                                  c.moe_intermediate_size, H,
                                                  tp.moe_inter_begin, tp.local_moe_inter, 0U, H, impl->stream);
                    break;
                }
                case C::moe_expert_down: {
                    const auto local_e = static_cast<std::uint32_t>(canon->expert) - tp.expert_begin;
                    upload_matrix_slice_from_wire(ld.moe.experts_down.expert_view(local_e), 0U, host_buf, t.wire_dtype,
                                                  H, c.moe_intermediate_size,
                                                  0U, H, tp.moe_inter_begin, tp.local_moe_inter, impl->stream);
                    break;
                }
                default:
                    throw std::runtime_error("nemotron_cascade3 HIP: unhandled component for " + t.name);
                }
            }
            ++loaded_tensors;
        }
    }

    const auto pat = c.pattern();
    const std::size_t expected_count =
        (c.tie_word_embeddings ? 2U : 3U) +
        pat.mamba_count() * (c.conv_bias ? 9U : 8U) +
        pat.attention_count() * 5U +
        pat.moe_count() * (3U + (c.n_shared_experts > 0U ? 2U : 0U) + 2U * c.n_routed_experts);
    if (loaded_tensors != expected_count) {
        throw std::runtime_error("nemotron_cascade3 HIP: expected " + std::to_string(expected_count) +
                                 " tensors, loaded " + std::to_string(loaded_tensors));
    }

    impl->stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto engine = std::unique_ptr<HipEngine>(new HipEngine(std::move(impl)));
    engine->reset();

    if (!options.quiet) {
        std::fprintf(stderr,
                     "[cascade3-hip r%u/%u %s] ready on GPU %d (%s, %s, %d CUs): %.2f GiB weights, "
                     "%.1f MiB state, %.1f MiB ws in %.2f s\n",
                     engine->rank(), engine->world_size(), weight_format_name(engine->stats().weight_format),
                     options.device_index, engine->stats().device_name.c_str(),
                     engine->stats().gcn_arch_name.c_str(), engine->stats().compute_units,
                     static_cast<double>(engine->stats().weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(engine->stats().state_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(engine->stats().workspace_bytes) / (1024.0 * 1024.0),
                     engine->stats().load_seconds);
    }
    return engine;
}

std::unique_ptr<HipEngine> HipEngine::from_host_weights(const Config& config,
                                                        const ref::BackboneWeights& weights,
                                                        const HipEngineOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    auto impl = std::make_unique<Impl>();
    impl->options = options;
    impl->config = config;
    allocate_engine_storage(*impl);

    const Config& c = impl->config;
    const TpGeometry& tp = impl->tp;
    const std::uint32_t H = c.hidden;
    const std::uint32_t V = c.vocab;

    upload_bf16_vec_from_f32(impl->embeddings, weights.embeddings, impl->stream);
    upload_bf16_vec_from_f32(impl->norm_f, weights.norm_f, impl->stream);
    if (!c.tie_word_embeddings) {
        upload_matrix_slice_from_f32(impl->lm_head, 0U, weights.lm_head, V, H, 0U, V, 0U, H, impl->stream);
    } else if (impl->lm_head_owned) {
        upload_matrix_slice_from_f32(impl->lm_head, 0U, weights.embeddings, V, H, 0U, V, 0U, H, impl->stream);
    }

    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const auto& src = weights.layers[l];
        LayerDevice& dst = impl->layers[l];
        upload_bf16_vec_from_f32(dst.norm_weight, src.norm_weight, impl->stream);
        switch (dst.kind) {
        case LayerKind::mamba2: {
            upload_mamba_in_proj_from_f32(dst.mamba.in_proj, src.mamba2.in_proj, tp, H, impl->stream);
            upload_matrix_slice_from_f32(dst.mamba.out_proj, 0U, src.mamba2.out_proj,
                                         H, tp.mamba_full.d_inner(),
                                         0U, H, tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner(), impl->stream);
            const auto cw = slice_mamba_conv_f32(src.mamba2.conv_weight, tp, c.conv_kernel);
            upload_f32(dst.mamba.conv_weight, cw, impl->stream);
            if (dst.mamba.conv_bias != nullptr) {
                const auto cb = slice_mamba_conv_f32(src.mamba2.conv_bias, tp, 1U);
                upload_f32(dst.mamba.conv_bias, cb, impl->stream);
            }
            upload_f32(dst.mamba.dt_bias,
                       std::span<const float>(src.mamba2.dt_bias).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                       impl->stream);
            upload_f32(dst.mamba.a_log,
                       std::span<const float>(src.mamba2.a_log).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                       impl->stream);
            upload_f32(dst.mamba.ssm_d,
                       std::span<const float>(src.mamba2.d).subspan(tp.mamba_slice.head_begin, tp.mamba_local.local_heads),
                       impl->stream);
            upload_f32(dst.mamba.norm_weight,
                       std::span<const float>(src.mamba2.norm_weight).subspan(tp.mamba_slice.d_inner_begin, tp.mamba_local.d_inner()),
                       impl->stream);
            break;
        }
        case LayerKind::attention: {
            upload_matrix_slice_from_f32(dst.attn.qkv_proj, 0U, src.attention.q_proj,
                                         c.attn_q_width(), H,
                                         tp.q_head_begin * c.head_dim, tp.local_q_w, 0U, H, impl->stream);
            upload_matrix_slice_from_f32(dst.attn.qkv_proj, tp.local_q_w, src.attention.k_proj,
                                         c.attn_kv_width(), H,
                                         tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H, impl->stream);
            upload_matrix_slice_from_f32(dst.attn.qkv_proj, tp.local_q_w + tp.local_kv_w, src.attention.v_proj,
                                         c.attn_kv_width(), H,
                                         tp.kv_head_begin * c.head_dim, tp.local_kv_w, 0U, H, impl->stream);
            upload_matrix_slice_from_f32(dst.attn.o_proj, 0U, src.attention.o_proj,
                                         H, c.attn_q_width(),
                                         0U, H, tp.q_head_begin * c.head_dim, tp.local_q_w, impl->stream);
            break;
        }
        case LayerKind::moe: {
            upload_f32(dst.moe.router_weight, src.moe.router_weight, impl->stream);
            upload_f32(dst.moe.router_bias, src.moe.e_score_correction_bias, impl->stream);
            if (c.n_shared_experts > 0U) {
                upload_matrix_slice_from_f32(dst.moe.shared_up, 0U, src.moe.shared_expert.up_proj,
                                             c.shared_intermediate_size, H,
                                             tp.shared_inter_begin, tp.local_shared_inter, 0U, H, impl->stream);
                upload_matrix_slice_from_f32(dst.moe.shared_down, 0U, src.moe.shared_expert.down_proj,
                                             H, c.shared_intermediate_size,
                                             0U, H, tp.shared_inter_begin, tp.local_shared_inter, impl->stream);
            }
            for (std::uint32_t le = 0U; le < tp.local_n_experts; ++le) {
                const std::uint32_t ge = tp.expert_begin + le;
                upload_matrix_slice_from_f32(dst.moe.experts_up.expert_view(le), 0U, src.moe.experts[ge].up_proj,
                                             c.moe_intermediate_size, H,
                                             tp.moe_inter_begin, tp.local_moe_inter, 0U, H, impl->stream);
                upload_matrix_slice_from_f32(dst.moe.experts_down.expert_view(le), 0U, src.moe.experts[ge].down_proj,
                                             H, c.moe_intermediate_size,
                                             0U, H, tp.moe_inter_begin, tp.local_moe_inter, impl->stream);
            }
            break;
        }
        }
    }

    impl->stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto engine = std::unique_ptr<HipEngine>(new HipEngine(std::move(impl)));
    engine->reset();
    return engine;
}

void HipEngine::reset() {
    C3_HIP_CK(hipSetDevice(impl_->options.device_index));
    if (!impl_->mamba_ssm_states.empty()) {
        const std::size_t ssm_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.ssm_state_elements()) * sizeof(float);
        const std::size_t conv_bytes =
            static_cast<std::size_t>(impl_->tp.mamba_local.conv_state_elements()) * sizeof(float);
        for (float* p : impl_->mamba_ssm_states) C3_HIP_CK(hipMemsetAsync(p, 0, ssm_bytes, impl_->stream));
        for (float* p : impl_->mamba_conv_states) C3_HIP_CK(hipMemsetAsync(p, 0, conv_bytes, impl_->stream));
    }

    if (!impl_->attn_k_caches.empty()) {
        const std::size_t kv_plane_bytes = static_cast<std::size_t>(impl_->tp.kv_cache_positions) *
                                           impl_->tp.local_kv_heads * impl_->config.head_dim * sizeof(std::uint16_t);
        for (std::uint16_t* p : impl_->attn_k_caches) C3_HIP_CK(hipMemsetAsync(p, 0, kv_plane_bytes, impl_->stream));
        for (std::uint16_t* p : impl_->attn_v_caches) C3_HIP_CK(hipMemsetAsync(p, 0, kv_plane_bytes, impl_->stream));
    }
    if (impl_->d_attn_flash_fail != nullptr) {
        C3_HIP_CK(hipMemsetAsync(impl_->d_attn_flash_fail, 0, sizeof(unsigned), impl_->stream));
    }
    C3_HIP_CK(hipStreamSynchronize(impl_->stream));
    impl_->position = 0U;
}

std::uint32_t HipEngine::prefill(std::span<const std::uint32_t> token_ids, bool compute_logits) {
    return hip_detail::run_prefill(*impl_, token_ids, compute_logits);
}

std::uint32_t HipEngine::decode_step(std::uint32_t token_id, bool compute_logits) {
    return hip_detail::run_decode_step(*impl_, token_id, compute_logits);
}

void HipEngine::copy_last_logits(std::span<float> dst) const {
    if (dst.size() != impl_->config.vocab) {
        throw std::invalid_argument("nemotron_cascade3 HIP: copy_last_logits size mismatch");
    }
    C3_HIP_CK(hipSetDevice(impl_->options.device_index));
    C3_HIP_CK(hipMemcpyAsync(dst.data(), impl_->d_logits, dst.size() * sizeof(float),
                             hipMemcpyDeviceToHost, impl_->stream));
    C3_HIP_CK(hipStreamSynchronize(impl_->stream));
}

void HipEngine::set_use_hip_graph(bool enabled) {
    impl_->options.use_hip_graph = enabled;
    if (!enabled) {
        hip_detail::invalidate_decode_graph(*impl_);
    }
}

const Config& HipEngine::config() const noexcept { return impl_->config; }
const HipEngineStats& HipEngine::stats() const noexcept { return impl_->stats; }
std::uint32_t HipEngine::position() const noexcept { return impl_->position; }
bool HipEngine::using_hip_graph() const noexcept {
    return impl_->options.use_hip_graph && impl_->tp.world_size == 1U;
}
std::uint32_t HipEngine::world_size() const noexcept { return impl_->tp.world_size; }
std::uint32_t HipEngine::rank() const noexcept { return impl_->tp.rank; }

}  // namespace strix::nemotron_cascade3
