#pragma once
// Shared single-source GPU device kernels for TinyASR Zipformer2 (HIP gfx1151 & CUDA sm_120a).
//
// P1 #16 & #26 fixes vs legacy duplicated .hip/.cu kernels:
//   1. Row-padded TZF INT4 group-64 stride + FP16 scale support (K padded to multiple of group_size;
//      e.g. K=48 -> padded_k=64 -> 32 bytes/row, NOT 24 bytes/row) + register-tiled warp-cooperative
//      linear (TileM=8 rows per warp -> 8x fewer global weight reads, 0 B local scratch target).
//   2. Split attention: attn_weights(q, k, p) -> A[B, H, T, S] with key mask -1000.0f, followed by
//      attn_apply(A, V) supporting distinct v_dim vs qk_dim and head_offset/active_heads so weights
//      can be computed once and reused across NLA (head 0), SA1, and SA2 (NOT Flash-style!).
//   3. Causal + chunkwise depthwise Conv1d over [B, T, C] with left/right edge scales and SwooshR
//      activation (NOT SiLU!).

#include "strix/tinyasr/backend.hpp"
#include "strix/core/warp_reduce_inline.cuh"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strix::tinyasr::device {

// Host+device helper: compute TZF row-padded K and packed byte stride.
inline constexpr std::uint32_t tzf_int4_padded_k(std::uint32_t K, std::uint32_t group_size) noexcept {
    if (group_size == 0U) return K;
    const std::uint32_t num_groups = (K + group_size - 1U) / group_size;
    return num_groups * group_size;
}

inline constexpr std::uint32_t tzf_int4_row_bytes(std::uint32_t K, std::uint32_t group_size) noexcept {
    return tzf_int4_padded_k(K, group_size) >> 1;
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// =============================================================================
// Shared inline device helpers
// =============================================================================

__device__ __forceinline__ float eval_activation(float x, std::uint32_t act) {
    if (act == static_cast<std::uint32_t>(ActivationKind::SwooshR)) {
        // log(1 + exp(x - 1)) - 0.08 * x - 0.313261687
        const float z = x - 1.0f;
        const float softplus = (z > 20.0f) ? z : log1pf(expf(z));
        return softplus - 0.08f * x - 0.313261687f;
    }
    if (act == static_cast<std::uint32_t>(ActivationKind::SwooshL)) {
        // log(1 + exp(x - 4)) - 0.08 * x - 0.035
        const float z = x - 4.0f;
        const float softplus = (z > 20.0f) ? z : log1pf(expf(z));
        return softplus - 0.08f * x - 0.035f;
    }
    // SiLU: x * sigmoid(x)
    return x / (1.0f + expf(-x));
}

template <bool Fp16Scales>
__device__ __forceinline__ float load_scale(const void* scales, std::size_t g_idx) {
    if constexpr (Fp16Scales) {
        return __half2float(static_cast<const __half*>(scales)[g_idx]);
    } else {
        return static_cast<const float*>(scales)[g_idx];
    }
}

template <bool Fp16Scales>
__device__ __forceinline__ float dequant_nibble(std::uint8_t nibble,
                                                std::size_t  g_idx,
                                                const void*  scales,
                                                const float* zeros) {
    const float q = static_cast<float>(nibble & 0x0FU);
    const float z = zeros ? zeros[g_idx] : 8.0f;
    return (q - z) * load_scale<Fp16Scales>(scales, g_idx);
}

// =============================================================================
// Kernel 1: Tiled warp-cooperative INT4 linear (TZF row-padded + FP16/FP32 scale)
//   Each warp handles 1 output column n across up to TileM rows m0..m0+TileM-1,
//   dequantizing each packed weight byte ONCE per TileM rows (8x fewer weight reads
//   than row-by-row, 0 B local scratch target).
//
//   Grid:  (ceil(N / 4), ceil(M / TileM))
//   Block: (128, 1, 1) -> 4 warps/waves of 32 lanes
// =============================================================================
template <bool Fp16Out, bool Fp16Scales, std::uint32_t TileM = 8U>
__global__ __launch_bounds__(128, 4)
void linear_int4_tiled_kernel(const float* __restrict__        x,
                              const std::uint8_t* __restrict__ w_packed,
                              const void* __restrict__         scales,
                              const float* __restrict__        zeros,
                              const float* __restrict__        bias,
                              void* __restrict__               y_out,
                              std::uint32_t                    M,
                              std::uint32_t                    N,
                              std::uint32_t                    K,
                              std::uint32_t                    group_size) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t n       = blockIdx.x * 4U + warp_id;
    const std::uint32_t m0      = blockIdx.y * TileM;
    if (m0 >= M || n >= N) return;

    // TZF row-padded stride: K padded up to a multiple of group_size (e.g. 64).
    const std::uint32_t num_groups  = (K + group_size - 1U) / group_size;
    const std::uint32_t padded_k    = num_groups * group_size;
    const std::uint32_t packed_cols = padded_k >> 1;
    const std::uint32_t active_p    = (K + 1U) >> 1;

    const std::uint8_t* w_row = w_packed + static_cast<std::size_t>(n) * packed_cols;
    const std::size_t   s_off = static_cast<std::size_t>(n) * num_groups;

    float acc[TileM];
#pragma unroll
    for (std::uint32_t r = 0; r < TileM; ++r) {
        acc[r] = 0.0f;
    }

    for (std::uint32_t p = lane; p < active_p; p += 32U) {
        const std::uint8_t  byte = w_row[p];
        const std::uint32_t k0   = p << 1;
        const std::uint32_t g0   = k0 / group_size;
        const float         w0   = dequant_nibble<Fp16Scales>(byte & 0x0FU, s_off + g0, scales, zeros);

        const std::uint32_t k1   = k0 + 1U;
        const bool          has1 = (k1 < K);
        const float         w1   = has1
            ? dequant_nibble<Fp16Scales>(byte >> 4, s_off + (k1 / group_size), scales, zeros)
            : 0.0f;

#pragma unroll
        for (std::uint32_t r = 0; r < TileM; ++r) {
            const std::uint32_t m = m0 + r;
            if (m < M) {
                const float* x_row = x + static_cast<std::size_t>(m) * K;
                acc[r] = fmaf(x_row[k0], w0, acc[r]);
                if (has1) {
                    acc[r] = fmaf(x_row[k1], w1, acc[r]);
                }
            }
        }
    }

    const float b_val = bias ? bias[n] : 0.0f;
#pragma unroll
    for (std::uint32_t r = 0; r < TileM; ++r) {
        const std::uint32_t m = m0 + r;
        if (m < M) {
            const float sum = strix::core::warp_sum32(acc[r]);
            if (lane == 0U) {
                const float val = sum + b_val;
                const std::size_t out_idx = static_cast<std::size_t>(m) * N + n;
                if constexpr (Fp16Out) {
                    static_cast<__half*>(y_out)[out_idx] = __float2half(val);
                } else {
                    static_cast<float*>(y_out)[out_idx] = val;
                }
            }
        }
    }
}

// =============================================================================
// Kernel 2: Tiled warp-cooperative FP32 linear (TileM=8 rows per warp)
//   Grid:  (ceil(N / 4), ceil(M / TileM))
//   Block: (128, 1, 1)
// =============================================================================
template <std::uint32_t TileM = 8U>
__global__ __launch_bounds__(128, 4)
void linear_fp32_tiled_kernel(const float* __restrict__ x,
                              const float* __restrict__ w,
                              const float* __restrict__ bias,
                              float* __restrict__       y,
                              std::uint32_t             M,
                              std::uint32_t             N,
                              std::uint32_t             K) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t n       = blockIdx.x * 4U + warp_id;
    const std::uint32_t m0      = blockIdx.y * TileM;
    if (m0 >= M || n >= N) return;

    const float* w_row = w + static_cast<std::size_t>(n) * K;
    float acc[TileM];
#pragma unroll
    for (std::uint32_t r = 0; r < TileM; ++r) {
        acc[r] = 0.0f;
    }

    for (std::uint32_t k = lane; k < K; k += 32U) {
        const float wv = w_row[k];
#pragma unroll
        for (std::uint32_t r = 0; r < TileM; ++r) {
            const std::uint32_t m = m0 + r;
            if (m < M) {
                acc[r] = fmaf(x[static_cast<std::size_t>(m) * K + k], wv, acc[r]);
            }
        }
    }

    const float b_val = bias ? bias[n] : 0.0f;
#pragma unroll
    for (std::uint32_t r = 0; r < TileM; ++r) {
        const std::uint32_t m = m0 + r;
        if (m < M) {
            const float sum = strix::core::warp_sum32(acc[r]);
            if (lane == 0U) {
                y[static_cast<std::size_t>(m) * N + n] = sum + b_val;
            }
        }
    }
}

// =============================================================================
// Kernel 3: Zipformer2 BiasNorm (one block per frame t)
//   y[t, c] = x[t, c] * exp(log_scale) / sqrt(mean_c((x[t, c] - bias[c])^2) + eps)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void bias_norm_kernel(const float* __restrict__ x,
                      const float* __restrict__ bias,
                      float* __restrict__       y,
                      std::uint32_t             T,
                      std::uint32_t             C,
                      float                     scale_gain,
                      float                     eps) {
    __shared__ float smem[32];
    const std::uint32_t t = blockIdx.x;
    if (t >= T) return;

    const float* x_row = x + static_cast<std::size_t>(t) * C;
    float*       y_row = y + static_cast<std::size_t>(t) * C;

    float sq_sum = 0.0f;
    for (std::uint32_t c = threadIdx.x; c < C; c += blockDim.x) {
        const float d = x_row[c] - bias[c];
        sq_sum = fmaf(d, d, sq_sum);
    }
    const float mean_sq = strix::core::block_sum(sq_sum, smem) / static_cast<float>(C);
    const float factor  = scale_gain * rsqrtf(mean_sq + eps);

    for (std::uint32_t c = threadIdx.x; c < C; c += blockDim.x) {
        y_row[c] = x_row[c] * factor;
    }
}

// =============================================================================
// Kernel 4: Zipformer2 causal + chunkwise depthwise Conv1d + edge scales + SwooshR
//   x, y: [B, T, C] contiguous
//   causal_weight: [C, k_causal]
//   chunkwise_weight: optional [C, k_chunk]
//   chunkwise_scale: optional [2, C, k_chunk] (left edge idx 0, right edge idx 1)
//   valid_lens: optional [B] uint32 real lengths (padding past valid_lens[b] is zeroed)
//
//   Grid:  (ceil(C / 256), T, B)
//   Block: (256, 1, 1)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void dwconv1d_causal_chunkwise_kernel(const float* __restrict__         x,
                                      const float* __restrict__         causal_weight,
                                      const float* __restrict__         chunkwise_weight,
                                      const float* __restrict__         chunkwise_scale,
                                      const float* __restrict__         bias,
                                      const std::uint32_t* __restrict__ valid_lens,
                                      float* __restrict__               y,
                                      std::uint32_t                     B,
                                      std::uint32_t                     T,
                                      std::uint32_t                     C,
                                      std::uint32_t                     k_causal,
                                      std::uint32_t                     k_chunk,
                                      std::uint32_t                     act,
                                      const float* __restrict__         chunk_bias = nullptr) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t t = blockIdx.y;
    const std::uint32_t b = blockIdx.z;
    if (b >= B || t >= T || c >= C) return;

    const std::uint32_t L = valid_lens
        ? ((valid_lens[b] < T) ? valid_lens[b] : T)
        : T;
    const std::size_t b_off = static_cast<std::size_t>(b) * T * C;
    const std::size_t out_i = b_off + static_cast<std::size_t>(t) * C + c;

    if (t >= L) {
        y[out_i] = 0.0f;
        return;
    }

    float acc = bias ? bias[c] : 0.0f;

    // 1. Causal depthwise conv (left-padded by k_causal - 1).
    if (k_causal > 0U) {
        const std::int32_t pad_left = static_cast<std::int32_t>(k_causal - 1U);
        const float* w_ch = causal_weight + static_cast<std::size_t>(c) * k_causal;
        for (std::uint32_t k = 0; k < k_causal; ++k) {
            const std::int32_t src_t = static_cast<std::int32_t>(t) - pad_left + static_cast<std::int32_t>(k);
            if (src_t >= 0 && static_cast<std::uint32_t>(src_t) < L) {
                acc = fmaf(x[b_off + static_cast<std::size_t>(src_t) * C + c], w_ch[k], acc);
            }
        }
    }

    // 2. Chunkwise centered depthwise conv with left/right edge scales matching scaling.py:642-702:
    //    acc = (causal_conv + causal_bias) + (chunk_conv + chunk_bias) * edge
    //    edge = 1.0 + (left[t] if t < k_chunk) + (right[k_chunk - (L - t)] if L - t <= k_chunk)
    if (chunkwise_weight && k_chunk > 0U) {
        const std::int32_t pad_half = static_cast<std::int32_t>(k_chunk >> 1);
        const std::size_t  w_off    = static_cast<std::size_t>(c) * k_chunk;
        const std::size_t  r_off    = static_cast<std::size_t>(C) * k_chunk;
        float c_acc = chunk_bias ? chunk_bias[c] : 0.0f;

        for (std::uint32_t k = 0; k < k_chunk; ++k) {
            const std::int32_t src_t = static_cast<std::int32_t>(t) - pad_half + static_cast<std::int32_t>(k);
            if (src_t >= 0 && static_cast<std::uint32_t>(src_t) < L) {
                c_acc = fmaf(x[b_off + static_cast<std::size_t>(src_t) * C + c],
                             chunkwise_weight[w_off + k], c_acc);
            }
        }
        float edge = 1.0f;
        if (chunkwise_scale) {
            if (t < k_chunk) {
                edge += chunkwise_scale[w_off + t];
            }
            if ((L - t) <= k_chunk) {
                edge += chunkwise_scale[r_off + w_off + (k_chunk - (L - t))];
            }
        }
        acc = fmaf(c_acc, edge, acc);
    }

    y[out_i] = eval_activation(acc, act);
}

// =============================================================================
// Kernel 5: Elementwise activation (SiLU / SwooshR / SwooshL)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void activation_kernel(const float* __restrict__ x,
                       float* __restrict__       y,
                       std::size_t               n,
                       std::uint32_t             act) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    y[idx] = eval_activation(x[idx], act);
}

// =============================================================================
// Kernel 6a: Split Attention Step 1 — attn_weights(q, k, p) -> A[B, H, T, S]
//   Key mask: positions s >= valid_lens[b] receive -1000.0f before softmax.
//   Batched [B, H, T, S] output can be reused across NLA (head 0), SA1, and SA2.
//
//   Grid:  (ceil(T / 4), H, B)
//   Block: (128, 1, 1) -> 4 warps/waves of 32 lanes
// =============================================================================
__global__ __launch_bounds__(128, 4)
void attn_weights_kernel(const float* __restrict__         q,
                         const float* __restrict__         k,
                         const float* __restrict__         pos_bias,
                         const std::uint32_t* __restrict__ valid_lens,
                         float* __restrict__               attn_w,
                         std::uint32_t                     B,
                         std::uint32_t                     H,
                         std::uint32_t                     T,
                         std::uint32_t                     S,
                         std::uint32_t                     qk_dim,
                         float                             scale,
                         std::uint32_t                     pos_bias_batched) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t qt      = blockIdx.x * 4U + warp_id;
    const std::uint32_t h       = blockIdx.y;
    const std::uint32_t b       = blockIdx.z;
    if (b >= B || h >= H || qt >= T) return;

    const std::uint32_t L      = valid_lens ? ((valid_lens[b] < S) ? valid_lens[b] : S) : S;
    const std::uint32_t stride = H * qk_dim;
    const std::uint32_t h_off  = h * qk_dim;

    const float* q_ptr = q + (static_cast<std::size_t>(b) * T + qt) * stride + h_off;
    float*       a_row = attn_w + ((static_cast<std::size_t>(b) * H + h) * T + qt) * S;
    const float* p_row = pos_bias
        ? (pos_bias + ((((pos_bias_batched ? static_cast<std::size_t>(b) * H : 0ULL) + h) * T) + qt) * S)
        : nullptr;

    // Pass 1: compute raw scores (store into attn_w[b, h, qt, s]) and track row max.
    float max_score = -INFINITY;
    for (std::uint32_t s = 0; s < S; ++s) {
        float score = -1000.0f;
        if (s < L) {
            const float* k_ptr = k + (static_cast<std::size_t>(b) * S + s) * stride + h_off;
            float dot = 0.0f;
            for (std::uint32_t d = lane; d < qk_dim; d += 32U) {
                dot = fmaf(q_ptr[d], k_ptr[d], dot);
            }
            dot = strix::core::warp_sum32(dot) * scale;
            if (p_row) dot += p_row[s];
            score = dot;
        }
        if ((s & 31U) == lane) {
            a_row[s] = score;
        }
        if (score > max_score) max_score = score;
    }

    // Each lane reads back only the positions s it wrote (s & 31 == lane),
    // so no cross-lane fence or s_waitcnt(0) is required before Pass 2.

    // Pass 2: warp-cooperative softmax normalization over S.
    float denom = 0.0f;
    for (std::uint32_t s = lane; s < S; s += 32U) {
        const float e = expf(a_row[s] - max_score);
        a_row[s] = e;
        denom += e;
    }
    denom = strix::core::warp_sum32(denom);
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (std::uint32_t s = lane; s < S; s += 32U) {
        a_row[s] *= inv_denom;
    }
}

// =============================================================================
// Kernel 6b: Split Attention Step 2 — apply A[B, H, T, S] to V[B, S, active_heads * v_dim]
//   Supports distinct v_dim vs qk_dim (Zipformer2: qk_dim=32, v_dim=12).
//   Supports head_offset + active_heads for NLA (head 0) vs SA1/SA2 (all H heads).
//
//   Grid:  (ceil(T / 4), active_heads, B)
//   Block: (128, 1, 1) -> 4 warps/waves of 32 lanes
// =============================================================================
__global__ __launch_bounds__(128, 4)
void attn_apply_kernel(const float* __restrict__ attn_w,
                       const float* __restrict__ v,
                       float* __restrict__       out,
                       std::uint32_t             B,
                       std::uint32_t             H,
                       std::uint32_t             T,
                       std::uint32_t             S,
                       std::uint32_t             v_dim,
                       std::uint32_t             head_offset,
                       std::uint32_t             active_heads) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t qt      = blockIdx.x * 4U + warp_id;
    const std::uint32_t ah      = blockIdx.y;
    const std::uint32_t b       = blockIdx.z;
    if (b >= B || ah >= active_heads || qt >= T) return;

    const std::uint32_t h        = head_offset + ah;
    const std::uint32_t v_stride = active_heads * v_dim;
    const float*        a_row    = attn_w + ((static_cast<std::size_t>(b) * H + h) * T + qt) * S;
    float*              o_ptr    = out + (static_cast<std::size_t>(b) * T + qt) * v_stride + ah * v_dim;

    for (std::uint32_t d = lane; d < v_dim; d += 32U) {
        float acc = 0.0f;
        for (std::uint32_t s = 0; s < S; ++s) {
            const float vv = v[(static_cast<std::size_t>(b) * S + s) * v_stride + ah * v_dim + d];
            acc = fmaf(a_row[s], vv, acc);
        }
        o_ptr[d] = acc;
    }
}

// =============================================================================
// Kernel 7: Fused transducer joiner (tiled across TileM rows per warp)
//   logits[M, V] = tanh(enc[M, D] + pred[M, D]) @ w_proj[V, D]^T + b_proj[V]
//   Grid:  (ceil(V / 4), ceil(M / TileM))
//   Block: (128, 1, 1) -> 4 warps/waves of 32 lanes
// =============================================================================
template <std::uint32_t TileM = 4U>
__global__ __launch_bounds__(128, 4)
void joiner_tanh_proj_tiled_kernel(const float* __restrict__ enc,
                                   const float* __restrict__ pred,
                                   const float* __restrict__ w_proj,
                                   const float* __restrict__ b_proj,
                                   float* __restrict__       logits,
                                   std::uint32_t             M,
                                   std::uint32_t             D,
                                   std::uint32_t             V) {
    const std::uint32_t warp_id = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31U;
    const std::uint32_t v       = blockIdx.x * 4U + warp_id;
    const std::uint32_t m0      = blockIdx.y * TileM;
    if (m0 >= M || v >= V) return;

    const float* w_row = w_proj + static_cast<std::size_t>(v) * D;
    float acc[TileM];
#pragma unroll
    for (std::uint32_t r = 0; r < TileM; ++r) {
        acc[r] = 0.0f;
    }

    for (std::uint32_t d = lane; d < D; d += 32U) {
        const float wv = w_row[d];
#pragma unroll
        for (std::uint32_t r = 0; r < TileM; ++r) {
            const std::uint32_t m = m0 + r;
            if (m < M) {
                const std::size_t idx = static_cast<std::size_t>(m) * D + d;
                const float h = tanhf(enc[idx] + pred[idx]);
                acc[r] = fmaf(h, wv, acc[r]);
            }
        }
    }

    const float b_val = b_proj ? b_proj[v] : 0.0f;
#pragma unroll
    for (std::uint32_t r = 0; r < TileM; ++r) {
        const std::uint32_t m = m0 + r;
        if (m < M) {
            const float sum = strix::core::warp_sum32(acc[r]);
            if (lane == 0U) {
                logits[static_cast<std::size_t>(m) * V + v] = sum + b_val;
            }
        }
    }
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strix::tinyasr::device
