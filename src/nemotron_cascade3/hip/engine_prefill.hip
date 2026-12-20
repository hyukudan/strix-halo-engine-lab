#include "engine_internal.hpp"

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
#include "attn_core/dense_flash_prefill.hpp"
#include "moe_core/expert_activation.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strix::nemotron_cascade3::hip_detail {
namespace {

// ============================================================================
// Multi-row GEMM kernels: C[M, N] = A[M, K] @ W[N, K]^T (+ C if Accumulate)
// Supports BF16 / FP16 / Q8_0 / INT4 weights + FP32 or BF16 activations.
// ============================================================================

template <bool AIsBf16>
__device__ __forceinline__ float load_a_f32(const void* a_ptr, std::size_t idx) noexcept {
    if constexpr (AIsBf16) {
        return c3_bf16_to_f32(static_cast<const std::uint16_t*>(a_ptr)[idx]);
    } else {
        return static_cast<const float*>(a_ptr)[idx];
    }
}

template <WeightFormat Fmt>
__device__ __forceinline__ float load_w_f32_elem(const std::uint8_t* w_row, std::uint32_t k) noexcept {
    if constexpr (Fmt == WeightFormat::bf16) {
        return c3_bf16_to_f32(reinterpret_cast<const std::uint16_t*>(w_row)[k]);
    } else if constexpr (Fmt == WeightFormat::fp16) {
        return c3_fp16_to_f32(reinterpret_cast<const std::uint16_t*>(w_row)[k]);
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        const std::uint32_t blk = k >> 5U;
        const std::uint32_t off = k & 31U;
        const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * kQ8_0BlockBytes;
        std::uint16_t d_bits = 0U;
        std::memcpy(&d_bits, bp, sizeof(d_bits));
        const float d = c3_fp16_to_f32(d_bits);
        const auto q = static_cast<std::int8_t>(bp[2U + off]);
        return d * static_cast<float>(q);
    } else {  // WeightFormat::int4 (Q4_0)
        const std::uint32_t blk = k >> 5U;
        const std::uint32_t off = k & 31U;
        const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * kInt4BlockBytes;
        std::uint16_t d_bits = 0U;
        std::memcpy(&d_bits, bp, sizeof(d_bits));
        const float d = c3_fp16_to_f32(d_bits);
        const std::uint8_t packed = bp[2U + (off & 15U)];
        const int q = (off < 16U) ? static_cast<int>(packed & 0x0FU) : static_cast<int>(packed >> 4U);
        return d * static_cast<float>(q - 8);
    }
}

// Small-M / general fallback multi-row GEMM (grid = ((N + 3) / 4, M), block = 128 = 4 Wave32s).
// Used for small expert buckets (M < 8) and non-multiple-of-16 K micro-shapes.
template <WeightFormat Fmt, bool AIsBf16, bool Accumulate>
__global__ __launch_bounds__(128) void matrix_gemm_small_m_kernel(
    const void* __restrict__ a_ptr, const std::uint8_t* __restrict__ w_data, std::size_t w_row_bytes,
    float* __restrict__ c_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (col >= N || row >= M) return;

    const std::size_t a_row_off = static_cast<std::size_t>(row) * K;
    const std::uint8_t* w_row = w_data + static_cast<std::size_t>(col) * w_row_bytes;

    float acc = 0.0f;
    if constexpr (Fmt == WeightFormat::q8_0) {
        const std::uint32_t num_blocks = K >> 5U;
        const std::uint32_t blk_lane = lane >> 2U;
        const std::uint32_t sub = lane & 3U;
        for (std::uint32_t blk = blk_lane; blk < num_blocks; blk += 8U) {
            const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * kQ8_0BlockBytes;
            std::uint16_t d_bits = 0U;
            std::memcpy(&d_bits, bp, sizeof(d_bits));
            const float d = c3_fp16_to_f32(d_bits);
            float dot = 0.0f;
            const std::uint32_t k0 = blk * 32U + sub * 8U;
            for (std::uint32_t j = 0U; j < 8U; ++j) {
                const auto q = static_cast<std::int8_t>(bp[2U + sub * 8U + j]);
                dot = fmaf(static_cast<float>(q), load_a_f32<AIsBf16>(a_ptr, a_row_off + k0 + j), dot);
            }
            acc = fmaf(d, dot, acc);
        }
    } else if constexpr (Fmt == WeightFormat::int4) {
        const std::uint32_t num_blocks = K >> 5U;
        const std::uint32_t blk_lane = lane >> 2U;
        const std::uint32_t sub = lane & 3U;
        for (std::uint32_t blk = blk_lane; blk < num_blocks; blk += 8U) {
            const std::uint8_t* bp = w_row + static_cast<std::size_t>(blk) * kInt4BlockBytes;
            std::uint16_t d_bits = 0U;
            std::memcpy(&d_bits, bp, sizeof(d_bits));
            const float d = c3_fp16_to_f32(d_bits);
            float dot = 0.0f;
            const std::uint32_t k_lo = blk * 32U + sub * 4U;
            const std::uint32_t k_hi = k_lo + 16U;
            for (std::uint32_t j = 0U; j < 4U; ++j) {
                const std::uint8_t p = bp[2U + sub * 4U + j];
                dot = fmaf(static_cast<float>(static_cast<int>(p & 0x0FU) - 8),
                           load_a_f32<AIsBf16>(a_ptr, a_row_off + k_lo + j), dot);
                dot = fmaf(static_cast<float>(static_cast<int>(p >> 4U) - 8),
                           load_a_f32<AIsBf16>(a_ptr, a_row_off + k_hi + j), dot);
            }
            acc = fmaf(d, dot, acc);
        }
    } else {
        for (std::uint32_t k = lane; k < K; k += 32U) {
            acc = fmaf(load_w_f32_elem<Fmt>(w_row, k), load_a_f32<AIsBf16>(a_ptr, a_row_off + k), acc);
        }
    }

    acc = c3_wave32_sum(acc);
    if (lane == 0U) {
        const std::size_t idx = static_cast<std::size_t>(row) * N + col;
        if constexpr (Accumulate) {
            c_f32[idx] += acc;
        } else {
            c_f32[idx] = acc;
        }
    }
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
// High-throughput gfx1151 Wave32 WMMA 64x64x16 GEMM with on-the-fly weight dequantization into LDS.
// 4 Wave32s/block (128 threads), 2x2 warps of 32x32, FP32 accumulation.
// Uses v_wmma_f32_16x16x16_f16_w32 for FP16 weights and v_wmma_f32_16x16x16_bf16_w32 for BF16/Q8_0/INT4.
template <WeightFormat Fmt, bool AIsBf16, bool Accumulate>
__global__ __launch_bounds__(128) void matrix_gemm_wmma64_kernel(
    const void* __restrict__ a_ptr, const std::uint8_t* __restrict__ w_data, std::size_t w_row_bytes,
    float* __restrict__ c_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    using tile_ns = ::strix::attn_core::tile::Frag;
    (void)sizeof(tile_ns);
    constexpr auto kOp = (Fmt == WeightFormat::fp16) ? ::strix::attn_core::tile::Operand::f16
                                                     : ::strix::attn_core::tile::Operand::bf16;
    constexpr std::uint32_t kLdsPitch = 24U;  // 16 elements + 8 pad (48B = 16B aligned, avoids LDS bank conflicts)

    __shared__ __align__(16) std::uint16_t a_lds[64U * kLdsPitch];
    __shared__ __align__(16) std::uint16_t b_lds[64U * kLdsPitch];

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t r0 = static_cast<std::uint32_t>(blockIdx.y) * 64U;
    const std::uint32_t c0 = static_cast<std::uint32_t>(blockIdx.x) * 64U;
    const std::uint32_t wm = (wave >> 1U) * 32U;
    const std::uint32_t wn = (wave & 1U) * 32U;

    ::strix::attn_core::tile::Acc acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = ::strix::attn_core::tile::acc_zero();
        }
    }

    for (std::uint32_t k_base = 0U; k_base < K; k_base += 16U) {
        // Cooperatively load 64x16 tile of A and 64x16 tile of W into LDS (1024 elems / 128 threads = 8/thread).
        for (std::uint32_t idx = tid; idx < 64U * 16U; idx += 128U) {
            const std::uint32_t lr = idx >> 4U;
            const std::uint32_t lc = idx & 15U;
            const std::uint32_t gr = r0 + lr;
            const std::uint32_t gc = c0 + lr;

            std::uint16_t a_bits = 0U;
            if (gr < M) {
                if constexpr (AIsBf16 && kOp == ::strix::attn_core::tile::Operand::bf16) {
                    a_bits = static_cast<const std::uint16_t*>(a_ptr)[static_cast<std::size_t>(gr) * K + k_base + lc];
                } else {
                    const float av = load_a_f32<AIsBf16>(a_ptr, static_cast<std::size_t>(gr) * K + k_base + lc);
                    a_bits = (kOp == ::strix::attn_core::tile::Operand::f16) ? c3_f32_to_fp16(av) : c3_f32_to_bf16(av);
                }
            }
            a_lds[lr * kLdsPitch + lc] = a_bits;

            std::uint16_t b_bits = 0U;
            if (gc < N) {
                const std::uint8_t* w_row = w_data + static_cast<std::size_t>(gc) * w_row_bytes;
                if constexpr (Fmt == WeightFormat::bf16 || Fmt == WeightFormat::fp16) {
                    b_bits = reinterpret_cast<const std::uint16_t*>(w_row)[k_base + lc];
                } else {
                    b_bits = c3_f32_to_bf16(load_w_f32_elem<Fmt>(w_row, k_base + lc));
                }
            }
            b_lds[lr * kLdsPitch + lc] = b_bits;
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t i = 0U; i < 2U; ++i) {
            const auto av = ::strix::attn_core::tile::frag32(a_lds + (wm + i * 16U + (lane & 15U)) * kLdsPitch);
#pragma unroll
            for (std::uint32_t j = 0U; j < 2U; ++j) {
                const auto bv = ::strix::attn_core::tile::frag32(b_lds + (wn + j * 16U + (lane & 15U)) * kLdsPitch);
                acc[i][j] = ::strix::attn_core::tile::mma<kOp>(av, bv, acc[i][j]);
            }
        }
        __syncthreads();
    }

    const std::uint32_t half_wave = lane >> 4U;
    const std::uint32_t lane16 = lane & 15U;
#pragma unroll
    for (std::uint32_t i = 0U; i < 2U; ++i) {
#pragma unroll
        for (std::uint32_t j = 0U; j < 2U; ++j) {
#pragma unroll
            for (std::uint32_t e = 0U; e < 8U; ++e) {
                const std::uint32_t r = r0 + wm + i * 16U + 2U * e + half_wave;
                const std::uint32_t c = c0 + wn + j * 16U + lane16;
                if (r < M && c < N) {
                    const std::size_t dst_idx = static_cast<std::size_t>(r) * N + c;
                    if constexpr (Accumulate) {
                        c_f32[dst_idx] += acc[i][j][e];
                    } else {
                        c_f32[dst_idx] = acc[i][j][e];
                    }
                }
            }
        }
    }
}
#endif

template <WeightFormat Fmt, bool AIsBf16, bool Accumulate>
hipError_t dispatch_gemm_typed(const MatrixWeight& weight, const void* a_ptr, float* c_f32,
                               std::uint32_t M, hipStream_t stream) {
    const std::uint32_t N = weight.out_dim;
    const std::uint32_t K = weight.in_dim;
    if (M == 0U || N == 0U) return hipSuccess;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if (M >= 8U && (K & 15U) == 0U) {
        const dim3 grid((N + 63U) / 64U, (M + 63U) / 64U);
        hipLaunchKernelGGL((matrix_gemm_wmma64_kernel<Fmt, AIsBf16, Accumulate>), grid, dim3(128U), 0, stream,
                           a_ptr, weight.data, weight.row_bytes, c_f32, M, N, K);
        return hipGetLastError();
    }
#endif
    const dim3 grid((N + 3U) / 4U, M);
    hipLaunchKernelGGL((matrix_gemm_small_m_kernel<Fmt, AIsBf16, Accumulate>), grid, dim3(128U), 0, stream,
                       a_ptr, weight.data, weight.row_bytes, c_f32, M, N, K);
    return hipGetLastError();
}

template <bool AIsBf16>
hipError_t dispatch_gemm(const MatrixWeight& weight, const void* a_ptr, float* c_f32,
                         std::uint32_t M, bool accumulate, hipStream_t stream) {
    if (accumulate) {
        switch (weight.format) {
        case WeightFormat::bf16: return dispatch_gemm_typed<WeightFormat::bf16, AIsBf16, true>(weight, a_ptr, c_f32, M, stream);
        case WeightFormat::fp16: return dispatch_gemm_typed<WeightFormat::fp16, AIsBf16, true>(weight, a_ptr, c_f32, M, stream);
        case WeightFormat::q8_0: return dispatch_gemm_typed<WeightFormat::q8_0, AIsBf16, true>(weight, a_ptr, c_f32, M, stream);
        case WeightFormat::int4: return dispatch_gemm_typed<WeightFormat::int4, AIsBf16, true>(weight, a_ptr, c_f32, M, stream);
        }
    } else {
        switch (weight.format) {
        case WeightFormat::bf16: return dispatch_gemm_typed<WeightFormat::bf16, AIsBf16, false>(weight, a_ptr, c_f32, M, stream);
        case WeightFormat::fp16: return dispatch_gemm_typed<WeightFormat::fp16, AIsBf16, false>(weight, a_ptr, c_f32, M, stream);
        case WeightFormat::q8_0: return dispatch_gemm_typed<WeightFormat::q8_0, AIsBf16, false>(weight, a_ptr, c_f32, M, stream);
        case WeightFormat::int4: return dispatch_gemm_typed<WeightFormat::int4, AIsBf16, false>(weight, a_ptr, c_f32, M, stream);
        }
    }
    return hipErrorInvalidValue;
}

// Exact FP32 router GEMM for prefill: logits[rows, E] = x[rows, H] @ router_weight[E, H]^T.
__global__ __launch_bounds__(128) void fp32_router_gemm_kernel(const float* __restrict__ router_weight,
                                                               const float* __restrict__ x_f32,
                                                               float* __restrict__ logits_out,
                                                               std::uint32_t rows, std::uint32_t n_experts,
                                                               std::uint32_t hidden) {
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t e = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (e >= n_experts || row >= rows) return;

    const float* w_row = router_weight + static_cast<std::size_t>(e) * hidden;
    const float* x_row = x_f32 + static_cast<std::size_t>(row) * hidden;
    float acc = 0.0f;
    if ((hidden & 3U) == 0U) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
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
            acc = fmaf(w_row[k], x_row[k], acc);
        }
    }
    acc = c3_wave32_sum(acc);
    if (lane == 0U) {
        logits_out[static_cast<std::size_t>(row) * n_experts + e] = acc;
    }
}

// ============================================================================
// Attention prefill: QKV unpack + BF16 KV append + shared dense_flash_prefill
// ============================================================================

__global__ __launch_bounds__(256) void unpack_qkv_and_kv_append_batch_kernel(
    const float* __restrict__ qkv_f32, float* __restrict__ q_f32,
    std::uint16_t* __restrict__ k_cache, std::uint16_t* __restrict__ v_cache,
    std::uint32_t start_pos, std::uint32_t rows, std::uint32_t local_q_w, std::uint32_t local_kv_w) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::uint32_t local_qkv_w = local_q_w + 2U * local_kv_w;
    const float* src = qkv_f32 + static_cast<std::size_t>(row) * local_qkv_w;
    float* q_dst = q_f32 + static_cast<std::size_t>(row) * local_q_w;

    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = col; i < local_q_w; i += stride) {
        q_dst[i] = src[i];
    }
    const std::size_t kv_row_off = static_cast<std::size_t>(start_pos + row) * local_kv_w;
    for (std::uint32_t i = col; i < local_kv_w; i += stride) {
        k_cache[kv_row_off + i] = c3_f32_to_bf16(src[local_q_w + i]);
        v_cache[kv_row_off + i] = c3_f32_to_bf16(src[local_q_w + local_kv_w + i]);
    }
}

// Generic causal NoPE GQA prefill kernel for small chunks (< 16) or non-(D=128, G=16) micro-fixtures.
__global__ __launch_bounds__(128) void nope_gqa_prefill_generic_kernel(
    const float* __restrict__ q_f32, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, std::uint32_t start_pos, std::uint32_t rows,
    std::uint32_t local_q_heads, std::uint32_t local_kv_heads, std::uint32_t head_dim,
    float* __restrict__ out_f32) {
    const std::uint32_t q_h = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (q_h >= local_q_heads || row >= rows) return;

    const std::uint32_t group = local_q_heads / local_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t seq_len = start_pos + row + 1U;
    const std::uint32_t local_q_w = local_q_heads * head_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWaves = 4U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves * kMaxHeadDim];

    const float* q_ptr = q_f32 + static_cast<std::size_t>(row) * local_q_w + static_cast<std::size_t>(q_h) * head_dim;
    float q_reg[8];
    float o_reg[8];
    const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        q_reg[it] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_val = c3_neg_inf();
    float l_val = 0.0f;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(local_kv_heads) * head_dim;
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * head_dim;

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
    __syncthreads();

    float* o_dst = out_f32 + static_cast<std::size_t>(row) * local_q_w + static_cast<std::size_t>(q_h) * head_dim;
    for (std::uint32_t d = tid; d < head_dim; d += static_cast<std::uint32_t>(blockDim.x)) {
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
        o_dst[d] = total_o / total_l;
    }
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
// Shared dense_flash_prefill policy for Cascade-3 NoPE GQA (D=128, Group=16, TP1 32Q/2KV & TP2 16Q/1KV).
// Uses kValueRows = true so K and V caches stay in simple row-major BF16 [pos][kv_head][128] with zero V^T copy!
struct Cascade3FlashArgs {
    const float* q;
    float* out;
    unsigned* failure;
    const std::uint16_t* k_cache;
    const std::uint16_t* v_cache;
    unsigned rows;
    unsigned heads;
    unsigned kv_heads;
    unsigned pos0;
    unsigned capacity;
};

struct Cascade3FlashPolicy {
    using Args = Cascade3FlashArgs;
    using Shape = ::strix::attn_core::dense::Shape<128U, 16U, 1U, 16U>;
    static constexpr float kScaleLog2 = 0.088388347648318440F * 1.44269504088896341F;  // 1/sqrt(128) * log2(e)
    static constexpr ::strix::attn_core::tile::Operand kOp = ::strix::attn_core::tile::Operand::bf16;
    static constexpr bool kValueRows = true;

    __device__ static bool valid(const Args& a) {
        return a.rows != 0U && a.heads == a.kv_heads * 16U && a.pos0 + a.rows <= a.capacity;
    }
    __host__ __device__ static unsigned rows(const Args& a) { return a.rows; }
    __device__ static unsigned position(const Args& a) { return a.pos0; }
    __device__ static unsigned window(const Args&) { return 0U; }
    __device__ static const float* query(const Args& a, unsigned row, unsigned h) {
        return a.q + (static_cast<std::size_t>(row) * a.heads + h) * 128U;
    }
    __device__ static float* out(const Args& a, unsigned row, unsigned h) {
        return a.out + (static_cast<std::size_t>(row) * a.heads + h) * 128U;
    }
    __device__ static const std::uint16_t* key(const Args& a, unsigned p, unsigned kvh) {
        return a.k_cache + (static_cast<std::size_t>(p) * a.kv_heads + kvh) * 128U;
    }
    __device__ static const std::uint16_t* value(const Args& a, unsigned p, unsigned kvh) {
        return a.v_cache + (static_cast<std::size_t>(p) * a.kv_heads + kvh) * 128U;
    }
    __device__ static unsigned* failure(const Args& a) { return a.failure; }
};

unsigned flash_splits_for(unsigned rows, unsigned heads, unsigned kv_heads, unsigned context,
                          std::size_t ws_floats) {
    const unsigned groups = ((rows + 15U) / 16U) * kv_heads;
    const unsigned tiles = context / 16U;
    unsigned s = std::max(1U, std::min({8U, (160U + groups - 1U) / groups, tiles / 32U}));
    while (s > 1U && ::strix::attn_core::dense::workspace_floats(rows, heads, 128U, s) > ws_floats) {
        --s;
    }
    return s;
}
#endif

// ============================================================================
// MoE prefill gather / unary ReLU^2 fallback / deterministic weighted add
// ============================================================================

__global__ __launch_bounds__(256) void gather_bf16_rows_kernel(const std::uint16_t* __restrict__ src,
                                                               const std::uint32_t* __restrict__ tok_indices,
                                                               std::uint16_t* __restrict__ dst,
                                                               std::uint32_t total_rows, std::uint32_t hidden) {
    const std::uint32_t out_row = static_cast<std::uint32_t>(blockIdx.y);
    if (out_row >= total_rows) return;
    const std::uint32_t src_row = tok_indices[out_row];
    const std::uint16_t* s_ptr = src + static_cast<std::size_t>(src_row) * hidden;
    std::uint16_t* d_ptr = dst + static_cast<std::size_t>(out_row) * hidden;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         i < hidden; i += stride) {
        d_ptr[i] = s_ptr[i];
    }
}

__global__ __launch_bounds__(256) void unary_relu2_f32_to_bf16_fallback_kernel(
    const float* __restrict__ src_f32, std::uint16_t* __restrict__ dst_bf16, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) {
        dst_bf16[i] = c3_f32_to_bf16(c3_relu2(src_f32[i]));
    }
}

hipError_t launch_unary_relu2_to_bf16(const float* src_f32, std::uint16_t* dst_bf16,
                                      std::uint32_t rows, std::uint32_t width, hipStream_t stream) {
    if (rows == 0U || width == 0U) return hipSuccess;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    ::strix::moe_core::expert_activation::Args act_args{};
    act_args.gate_up = src_f32;
    act_args.output = dst_bf16;
    act_args.rows = rows;
    act_args.width = width;
    act_args.gate_up_row = width;
    act_args.output_row = width;
    act_args.form = ::strix::moe::ExpertActivation::relu2;
    return ::strix::moe_core::expert_activation::launch(act_args, 0.0f, 0.0f, stream);
#else
    const std::size_t count = static_cast<std::size_t>(rows) * width;
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>((count + kThreads - 1U) / kThreads, 65535U));
    hipLaunchKernelGGL(unary_relu2_f32_to_bf16_fallback_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       src_f32, dst_bf16, count);
    return hipGetLastError();
#endif
}

// Deterministic, atomic-free MoE routed gather + weighted sum (+ optional residual add into dst).
// Slots belonging to another rank in EP2 have tok_to_sorted[...] == 0xFFFFFFFFU and are skipped.
__global__ __launch_bounds__(256) void moe_gather_weighted_add_kernel(
    const float* __restrict__ sorted_down_f32, const std::uint32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ topk_weights, float* __restrict__ dst_inout,
    std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden, bool add_to_dst) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= hidden) return;

    float acc = 0.0f;
    const std::size_t base_k = static_cast<std::size_t>(row) * top_k;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const std::uint32_t sorted_slot = tok_to_sorted[base_k + k];
        if (sorted_slot == 0xFFFFFFFFU) continue;
        const float wt = topk_weights[base_k + k];
        acc = fmaf(wt, sorted_down_f32[static_cast<std::size_t>(sorted_slot) * hidden + col], acc);
    }
    const std::size_t out_idx = static_cast<std::size_t>(row) * hidden + col;
    if (add_to_dst) {
        dst_inout[out_idx] += acc;
    } else {
        dst_inout[out_idx] = acc;
    }
}

void run_prefill_chunk(HipEngine::Impl& impl, std::span<const std::uint32_t> chunk_tokens,
                       std::uint32_t start_pos, bool compute_logits) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const auto rows = static_cast<std::uint32_t>(chunk_tokens.size());
    const std::uint32_t H = c.hidden;
    const std::uint32_t E = c.n_routed_experts;
    const std::uint32_t K = c.num_experts_per_tok;
    const bool is_tp = (tp.world_size > 1U);
    hipStream_t stream = impl.stream;

    // Upload token IDs and run embedding lookup.
    C3_HIP_CK(hipMemcpyAsync(impl.d_token_ids, chunk_tokens.data(),
                             static_cast<std::size_t>(rows) * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream));
    C3_HIP_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, rows, H, impl.d_h, stream));

    // Precompute CSR bucketing arrays on host for MoE layers (sized for local owned experts).
    std::vector<std::uint32_t> expert_counts(tp.local_n_experts, 0U);
    std::vector<std::uint32_t> expert_offsets(tp.local_n_experts + 1U, 0U);
    std::vector<std::uint32_t> expert_cursor(tp.local_n_experts, 0U);

    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const LayerDevice& ld = impl.layers[l];
        C3_HIP_CK(launch_rmsnorm_bf16_gain(impl.d_h, ld.norm_weight, c.rms_eps, rows, H,
                                           impl.d_normed_f32, impl.d_normed_bf16, stream));

        switch (ld.kind) {
        case LayerKind::mamba2: {
            const std::uint32_t m = ld.kind_index;
            C3_HIP_CK(launch_matrix_gemm_bf16_a(ld.mamba.in_proj, impl.d_normed_bf16,
                                                impl.d_mamba_in_proj, rows, false, stream));

            // Shared Wave32 Mamba-2 chunked SSD prefill (zero comms inside Mamba-2!).
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            C3_HIP_CK(m2::enqueue_chunk_prefill(
                tp.mamba_local, ld.mamba.weights_view(), rows, impl.d_mamba_in_proj, 0U,
                impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                impl.d_mamba_out_f32, 0U, impl.d_mamba_chunk_ws, stream));
#else
            m2::host::chunk_prefill(
                tp.mamba_local, ld.mamba.weights_view(), rows, impl.d_mamba_in_proj, 0U,
                impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                impl.d_mamba_out_f32, 0U, impl.d_mamba_chunk_ws);
#endif

            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemm_f32_a(ld.mamba.out_proj, impl.d_mamba_out_f32,
                                                   impl.d_tp_partial, rows, false, stream));
                tp_all_reduce_and_add(impl, rows, l, kAllReduceTagMamba);
            } else {
                C3_HIP_CK(launch_matrix_gemm_f32_a(ld.mamba.out_proj, impl.d_mamba_out_f32,
                                                   impl.d_h, rows, true, stream));
            }
            break;
        }
        case LayerKind::attention: {
            const std::uint32_t a = ld.kind_index;
            C3_HIP_CK(launch_matrix_gemm_bf16_a(ld.attn.qkv_proj, impl.d_normed_bf16,
                                                impl.d_attn_qkv_f32, rows, false, stream));

            const std::uint32_t max_w = std::max(tp.local_q_w, tp.local_kv_w);
            const dim3 unpack_grid((max_w + 255U) / 256U, rows);
            hipLaunchKernelGGL(unpack_qkv_and_kv_append_batch_kernel, unpack_grid, dim3(256U), 0, stream,
                               impl.d_attn_qkv_f32, impl.d_attn_q_f32,
                               impl.attn_k_caches[a], impl.attn_v_caches[a],
                               start_pos, rows, tp.local_q_w, tp.local_kv_w);
            C3_HIP_CK(hipGetLastError());

            const std::uint32_t gqa = tp.local_q_heads / tp.local_kv_heads;
            bool used_flash = false;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (c.head_dim == 128U && gqa == 16U && rows >= 16U) {
                Cascade3FlashArgs fa{};
                fa.q = impl.d_attn_q_f32;
                fa.out = impl.d_attn_out_f32;
                fa.failure = impl.d_attn_flash_fail;
                fa.k_cache = impl.attn_k_caches[a];
                fa.v_cache = impl.attn_v_caches[a];
                fa.rows = rows;
                fa.heads = tp.local_q_heads;
                fa.kv_heads = tp.local_kv_heads;
                fa.pos0 = start_pos;
                fa.capacity = tp.kv_cache_positions;
                const unsigned splits = flash_splits_for(rows, tp.local_q_heads, tp.local_kv_heads,
                                                         start_pos + rows, impl.attn_flash_ws_floats);
                C3_HIP_CK(::strix::attn_core::dense::launch<Cascade3FlashPolicy, true>(
                    fa, tp.local_q_heads, stream, splits > 1U ? impl.d_attn_flash_ws : nullptr, splits));
                used_flash = true;
            }
#else
            (void)gqa;
#endif
            if (!used_flash) {
                const dim3 attn_grid(tp.local_q_heads, rows);
                hipLaunchKernelGGL(nope_gqa_prefill_generic_kernel, attn_grid, dim3(128U), 0, stream,
                                   impl.d_attn_q_f32, impl.attn_k_caches[a], impl.attn_v_caches[a],
                                   start_pos, rows, tp.local_q_heads, tp.local_kv_heads, c.head_dim,
                                   impl.d_attn_out_f32);
                C3_HIP_CK(hipGetLastError());
            }

            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemm_f32_a(ld.attn.o_proj, impl.d_attn_out_f32,
                                                   impl.d_tp_partial, rows, false, stream));
                tp_all_reduce_and_add(impl, rows, l, kAllReduceTagAttn);
            } else {
                C3_HIP_CK(launch_matrix_gemm_f32_a(ld.attn.o_proj, impl.d_attn_out_f32,
                                                   impl.d_h, rows, true, stream));
            }
            break;
        }
        case LayerKind::moe: {
            float* moe_dst = is_tp ? impl.d_tp_partial : impl.d_h;
            bool add_routed = !is_tp;

            // 1. Shared expert (unary ReLU^2 via shared moe_core::expert_activation)
            if (c.n_shared_experts > 0U) {
                C3_HIP_CK(launch_matrix_gemm_bf16_a(ld.moe.shared_up, impl.d_normed_bf16,
                                                    impl.d_shared_act_f32, rows, false, stream));
                C3_HIP_CK(launch_unary_relu2_to_bf16(impl.d_shared_act_f32, impl.d_shared_act_bf16,
                                                     rows, tp.local_shared_inter, stream));
                C3_HIP_CK(launch_matrix_gemm_bf16_a(ld.moe.shared_down, impl.d_shared_act_bf16,
                                                    moe_dst, rows, !is_tp, stream));
                add_routed = true;
            }

            // 2. Exact FP32 router logits + device top-K (replicated identically across TP ranks)
            const dim3 r_grid((E + 3U) / 4U, rows);
            hipLaunchKernelGGL(fp32_router_gemm_kernel, r_grid, dim3(128U), 0, stream,
                               ld.moe.router_weight, impl.d_normed_f32, impl.d_router_logits, rows, E, H);
            C3_HIP_CK(hipGetLastError());

            C3_HIP_CK(launch_moe_router_topk_from_logits(
                impl.d_router_logits, ld.moe.router_bias, rows, E, K,
                c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                impl.d_topk_ids, impl.d_topk_weights, stream));

            // 3. Bucket token-expert pairs for locally owned experts on host (tiny pinned D2H)
            const std::uint32_t total_slots = rows * K;
            const std::size_t tk_bytes = static_cast<std::size_t>(total_slots) * sizeof(std::uint32_t);
            C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_topk_ids, impl.d_topk_ids, tk_bytes,
                                     hipMemcpyDeviceToHost, stream));
            C3_HIP_CK(hipStreamSynchronize(stream));

            std::fill(expert_counts.begin(), expert_counts.end(), 0U);
            for (std::uint32_t i = 0U; i < total_slots; ++i) {
                const std::uint32_t ge = impl.h_pinned_topk_ids[i];
                if (ge >= tp.expert_begin && ge < tp.expert_begin + tp.local_n_experts) {
                    ++expert_counts[ge - tp.expert_begin];
                }
            }
            expert_offsets[0] = 0U;
            for (std::uint32_t le = 0U; le < tp.local_n_experts; ++le) {
                expert_offsets[le + 1U] = expert_offsets[le] + expert_counts[le];
                expert_cursor[le] = expert_offsets[le];
            }
            const std::uint32_t local_slots = expert_offsets[tp.local_n_experts];

            for (std::uint32_t r = 0U; r < rows; ++r) {
                for (std::uint32_t k = 0U; k < K; ++k) {
                    const std::uint32_t flat = r * K + k;
                    const std::uint32_t ge = impl.h_pinned_topk_ids[flat];
                    if (ge >= tp.expert_begin && ge < tp.expert_begin + tp.local_n_experts) {
                        const std::uint32_t le = ge - tp.expert_begin;
                        const std::uint32_t dst = expert_cursor[le]++;
                        impl.h_pinned_sorted_tok_idx[dst] = r;
                        impl.h_pinned_tok_to_sorted[flat] = dst;
                    } else {
                        impl.h_pinned_tok_to_sorted[flat] = 0xFFFFFFFFU;
                    }
                }
            }

            if (local_slots > 0U) {
                C3_HIP_CK(hipMemcpyAsync(impl.d_sorted_tok_idx, impl.h_pinned_sorted_tok_idx,
                                         static_cast<std::size_t>(local_slots) * sizeof(std::uint32_t),
                                         hipMemcpyHostToDevice, stream));
            }
            C3_HIP_CK(hipMemcpyAsync(impl.d_tok_to_sorted, impl.h_pinned_tok_to_sorted, tk_bytes,
                                     hipMemcpyHostToDevice, stream));

            if (local_slots > 0U) {
                // 4. Gather normalized BF16 inputs per owned expert bucket
                const dim3 gather_grid((H + 255U) / 256U, local_slots);
                hipLaunchKernelGGL(gather_bf16_rows_kernel, gather_grid, dim3(256U), 0, stream,
                                   impl.d_normed_bf16, impl.d_sorted_tok_idx, impl.d_moe_gathered_x, local_slots, H);
                C3_HIP_CK(hipGetLastError());

                // 5. Batched per-expert up_proj GEMMs (WMMA / small-M)
                for (std::uint32_t le = 0U; le < tp.local_n_experts; ++le) {
                    const std::uint32_t cnt = expert_counts[le];
                    if (cnt == 0U) continue;
                    const std::uint32_t off = expert_offsets[le];
                    C3_HIP_CK(launch_matrix_gemm_bf16_a(
                        ld.moe.experts_up.expert_view(le),
                        impl.d_moe_gathered_x + static_cast<std::size_t>(off) * H,
                        impl.d_moe_up_f32 + static_cast<std::size_t>(off) * tp.local_moe_inter,
                        cnt, false, stream));
                }

                // 6. One fused unary ReLU^2 activation launch across all local_slots rows
                C3_HIP_CK(launch_unary_relu2_to_bf16(impl.d_moe_up_f32, impl.d_moe_act_bf16,
                                                     local_slots, tp.local_moe_inter, stream));

                // 7. Batched per-expert down_proj GEMMs (WMMA / small-M)
                for (std::uint32_t le = 0U; le < tp.local_n_experts; ++le) {
                    const std::uint32_t cnt = expert_counts[le];
                    if (cnt == 0U) continue;
                    const std::uint32_t off = expert_offsets[le];
                    C3_HIP_CK(launch_matrix_gemm_bf16_a(
                        ld.moe.experts_down.expert_view(le),
                        impl.d_moe_act_bf16 + static_cast<std::size_t>(off) * tp.local_moe_inter,
                        impl.d_moe_down_f32 + static_cast<std::size_t>(off) * H,
                        cnt, false, stream));
                }
            }

            // 8. Deterministic atomic-free weighted sum (+ residual add into d_h or d_tp_partial)
            const dim3 add_grid((H + 255U) / 256U, rows);
            hipLaunchKernelGGL(moe_gather_weighted_add_kernel, add_grid, dim3(256U), 0, stream,
                               impl.d_moe_down_f32, impl.d_tok_to_sorted, impl.d_topk_weights,
                               moe_dst, rows, K, H, add_routed);
            C3_HIP_CK(hipGetLastError());

            if (is_tp) {
                tp_all_reduce_and_add(impl, rows, l, kAllReduceTagMoe);
            }
            break;
        }
        }
    }

    if (compute_logits) {
        const float* last_h = impl.d_h + static_cast<std::size_t>(rows - 1U) * H;
        C3_HIP_CK(launch_rmsnorm_bf16_gain(last_h, impl.norm_f, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, nullptr, stream));
        C3_HIP_CK(launch_matrix_gemv(impl.lm_head, impl.d_normed_f32, impl.d_logits,
                                     GemvEpilogue::none, stream));
        C3_HIP_CK(launch_argmax_f32(impl.d_logits, c.vocab, impl.d_argmax_vals, impl.d_argmax_ids,
                                    impl.d_out_token, stream));
    }
}

}  // namespace

hipError_t launch_matrix_gemm_f32_a(const MatrixWeight& weight, const float* a_f32, float* c_f32,
                                    std::uint32_t M, bool accumulate, hipStream_t stream) {
    return dispatch_gemm<false>(weight, a_f32, c_f32, M, accumulate, stream);
}

hipError_t launch_matrix_gemm_bf16_a(const MatrixWeight& weight, const std::uint16_t* a_bf16, float* c_f32,
                                     std::uint32_t M, bool accumulate, hipStream_t stream) {
    return dispatch_gemm<true>(weight, a_bf16, c_f32, M, accumulate, stream);
}

std::uint32_t run_prefill(HipEngine::Impl& impl, std::span<const std::uint32_t> token_ids, bool compute_logits) {
    if (token_ids.empty()) return 0xFFFFFFFFU;
    if (impl.position + token_ids.size() > impl.options.max_positions) {
        throw std::runtime_error("nemotron_cascade3 HIP: prefill exceeded max_positions");
    }
    for (const std::uint32_t tok : token_ids) {
        if (tok >= impl.config.vocab) {
            throw std::out_of_range("nemotron_cascade3 HIP: prefill token_id out of vocab range");
        }
    }

    C3_HIP_CK(hipSetDevice(impl.options.device_index));

    const std::uint32_t max_chunk = std::max(1U, impl.options.max_prefill_chunk);
    std::size_t offset = 0U;
    while (offset < token_ids.size()) {
        const std::size_t n = std::min<std::size_t>(max_chunk, token_ids.size() - offset);
        const bool is_last = (offset + n == token_ids.size());
        run_prefill_chunk(impl, token_ids.subspan(offset, n), impl.position, compute_logits && is_last);
        impl.position += static_cast<std::uint32_t>(n);
        offset += n;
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
    return next_token;
}

}  // namespace strix::nemotron_cascade3::hip_detail
