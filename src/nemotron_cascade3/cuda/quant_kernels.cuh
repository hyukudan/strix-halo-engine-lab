#pragma once
// Opt-in in-memory FP8 (E4M3) & NVFP4 (E2M1 + per-16 E4M3 scale) quantization,
// Blackwell sm_120a streaming decode GEMV / fused MoE kernels, and cuBLASLt FP8 prefill helpers.

#include "strix/nemotron_cascade3/cuda_engine.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace strix::nemotron_cascade3::detail {

enum class GemvEpilogue : std::uint8_t;

struct Fp8Matrix {
    std::uint8_t* data = nullptr;  // [rows, cols] E4M3 FP8
    float* row_scale = nullptr;    // [rows] FP32 (row_amax / 448.0f)
};

struct Nvfp4Matrix {
    std::uint8_t* data = nullptr;    // [rows, cols / 2] packed E2M1 nibbles (lo=even, hi=odd)
    std::uint8_t* scales = nullptr;  // [rows, cols / 16] E4M3 block scale per 16 elements
    float* row_scale = nullptr;      // [rows] FP32 (row_amax / (6.0f * 448.0f))
};

struct LinearWeight {
    WeightQuant quant = WeightQuant::bf16;
    __nv_bfloat16* bf16 = nullptr;
    Fp8Matrix fp8{};
    Nvfp4Matrix nvfp4{};
};

// Device-side lock-free amax reduction state for dynamic per-tensor FP8 activation quantization.
struct Fp8AmaxState {
    unsigned amax_bits;
    unsigned done_blocks;
    float scale;      // amax / 448.0f (passed to cuBLASLt B_SCALE_POINTER)
    float inv_scale;  // 448.0f / amax
};

// ---- Load-time GPU quantization (BF16 staging buffer -> FP8 / NVFP4) ----
cudaError_t launch_quantize_bf16_to_fp8(const __nv_bfloat16* src_bf16,
                                        std::uint8_t* dst_fp8, float* dst_row_scale,
                                        std::uint32_t rows, std::uint32_t cols,
                                        cudaStream_t stream);

cudaError_t launch_quantize_bf16_to_nvfp4(const __nv_bfloat16* src_bf16,
                                          std::uint8_t* dst_fp4, std::uint8_t* dst_block_scales,
                                          float* dst_row_scale,
                                          std::uint32_t rows, std::uint32_t cols,
                                          cudaStream_t stream);

// ---- On-the-fly NVFP4 -> FP8 dequantization for prefill cuBLASLt FP8 Tensor Cores ----
// Outputs E4M3 values scaled by 1 / (6 * row_scale[r]), so true value = 6 * row_scale[r] * fp8_val.
cudaError_t launch_dequant_nvfp4_to_fp8(const std::uint8_t* src_fp4,
                                        const std::uint8_t* src_block_scales,
                                        std::uint8_t* dst_fp8,
                                        std::uint32_t rows, std::uint32_t cols,
                                        cudaStream_t stream);

// ---- Blackwell sm_120a C=1 Decode GEMV & Fused MoE Kernels ----
cudaError_t launch_fp8_gemv(const Fp8Matrix& w, const float* x, float* y,
                            std::uint32_t out_dim, std::uint32_t in_dim,
                            GemvEpilogue epilogue, cudaStream_t stream);

cudaError_t launch_nvfp4_gemv(const Nvfp4Matrix& w, const float* x, float* y,
                              std::uint32_t out_dim, std::uint32_t in_dim,
                              GemvEpilogue epilogue, cudaStream_t stream);

// Ultra-fast FP16-activation 2-row-per-warp streaming GEMVs (2x less L1 traffic + HFMA2 for NVFP4!).
cudaError_t launch_fp8_gemv_h2(const Fp8Matrix& w, const __half* x_f16, float* y,
                               std::uint32_t out_dim, std::uint32_t in_dim,
                               GemvEpilogue epilogue, cudaStream_t stream);

cudaError_t launch_nvfp4_gemv_h2(const Nvfp4Matrix& w, const __half* x_f16, float* y,
                                 std::uint32_t out_dim, std::uint32_t in_dim,
                                 GemvEpilogue epilogue, cudaStream_t stream);

// Single-launch fused FP32 router GEMV (128 blocks) + lock-free last-block parallel top-K.
cudaError_t launch_moe_router_gemv_topk_c1_fused(const float* router_weight, const float* router_bias,
                                                 const float* x, float* router_logits,
                                                 std::uint32_t n_experts, std::uint32_t hidden,
                                                 std::uint32_t top_k, std::uint32_t n_group,
                                                 std::uint32_t topk_group, bool norm_topk_prob,
                                                 float routed_scaling_factor,
                                                 unsigned* done_counter,
                                                 std::uint32_t* out_ids, float* out_weights,
                                                 cudaStream_t stream);

// Fused shared_up + routed top-K up_proj + ReLU^2 -> FP16 (pre-scaled by 1/8) for C=1 decode.
cudaError_t launch_moe_fused_up_relu2_decode_fp8_h2(
    const Fp8Matrix& experts_up, const Fp8Matrix& shared_up, bool has_shared,
    const __half* x_f16, const std::uint32_t* topk_ids,
    __half* routed_act_f16_out, __half* shared_act_f16_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream);

cudaError_t launch_moe_fused_up_relu2_decode_nvfp4_h2(
    const Nvfp4Matrix& experts_up, const Nvfp4Matrix& shared_up, bool has_shared,
    const __half* x_f16, const std::uint32_t* topk_ids,
    __half* routed_act_f16_out, __half* shared_act_f16_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream);

// Fused shared_down + routed top-K down_proj + weighted sum + residual add (reads FP16 acts * 8).
cudaError_t launch_moe_fused_down_add_decode_fp8_h2(
    const Fp8Matrix& experts_down, const Fp8Matrix& shared_down, bool has_shared,
    const __half* routed_act_f16_in, const __half* shared_act_f16_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream);

cudaError_t launch_moe_fused_down_add_decode_nvfp4_h2(
    const Nvfp4Matrix& experts_down, const Nvfp4Matrix& shared_down, bool has_shared,
    const __half* routed_act_f16_in, const __half* shared_act_f16_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream);

// Fast 2-launch C=1 Mamba-2 decode (fuses SSM + SiLU gate + lock-free group RMSNorm -> FP16 output).
cudaError_t launch_mamba2_c1_fast_decode(
    const float* in_proj, const float* conv_weight, const float* conv_bias, bool use_conv_bias,
    const float* dt_bias, const float* ssm_a, const float* ssm_d, const float* norm_weight,
    float* conv_state, float* ssm_state, void* scratch,
    float* group_sq, unsigned* group_done, __half* out_f16,
    std::uint32_t num_heads, std::uint32_t head_dim, std::uint32_t state_size,
    std::uint32_t n_groups, std::uint32_t conv_kernel, float rms_eps,
    cudaStream_t stream);

// High-occupancy FP32 router GEMV (1 block per expert) + warp-parallel top-K (for C=1 decode).
cudaError_t launch_fp32_router_gemv_fast(const float* weight, const float* x, float* y,
                                         std::uint32_t n_experts, std::uint32_t hidden,
                                         cudaStream_t stream);

cudaError_t launch_moe_router_topk_c1_fast(const float* router_logits, const float* router_bias,
                                           std::uint32_t n_experts, std::uint32_t top_k,
                                           std::uint32_t n_group, std::uint32_t topk_group,
                                           bool norm_topk_prob, float routed_scaling_factor,
                                           std::uint32_t* out_ids, float* out_weights,
                                           cudaStream_t stream);

// Fused shared_up + routed top-K up_proj + ReLU^2 for C=1 decode (1 launch instead of 2).
cudaError_t launch_moe_fused_up_relu2_decode_fp8(
    const Fp8Matrix& experts_up, const Fp8Matrix& shared_up, bool has_shared,
    const float* x, const std::uint32_t* topk_ids,
    float* routed_act_out, float* shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream);

cudaError_t launch_moe_fused_up_relu2_decode_nvfp4(
    const Nvfp4Matrix& experts_up, const Nvfp4Matrix& shared_up, bool has_shared,
    const float* x, const std::uint32_t* topk_ids,
    float* routed_act_out, float* shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream);

// Fused shared_down + routed top-K down_proj + weighted sum + residual add into h for C=1 decode.
cudaError_t launch_moe_fused_down_add_decode_fp8(
    const Fp8Matrix& experts_down, const Fp8Matrix& shared_down, bool has_shared,
    const float* routed_act_in, const float* shared_act_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream);

cudaError_t launch_moe_fused_down_add_decode_nvfp4(
    const Nvfp4Matrix& experts_down, const Nvfp4Matrix& shared_down, bool has_shared,
    const float* routed_act_in, const float* shared_act_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream);

// ---- Prefill FP8 / NVFP4 Activation Quantization, Epilogues & cuBLASLt Context ----
cudaError_t launch_quantize_f32_to_fp8_tensor(const float* src, std::uint8_t* dst_fp8,
                                              Fp8AmaxState* amax_state, std::size_t count,
                                              cudaStream_t stream);

cudaError_t launch_gather_fp8_rows(const std::uint8_t* src, const std::uint32_t* tok_indices,
                                   std::uint8_t* dst, std::uint32_t total_rows, std::uint32_t hidden,
                                   cudaStream_t stream);

// y[m, n] *= row_scale[n] (in-place)
cudaError_t launch_scale_cols_inplace_f32(float* y, const float* row_scale,
                                          std::uint32_t rows, std::uint32_t cols,
                                          cudaStream_t stream);

// dst[m, n] += src[m, n] * row_scale[n]
cudaError_t launch_scale_cols_add_residual_f32(const float* src, const float* row_scale,
                                               float* dst, std::uint32_t rows, std::uint32_t cols,
                                               cudaStream_t stream);

// Fused row-scale + ReLU^2 -> FP32 (and optionally immediate amax accumulation for next FP8 quant).
cudaError_t launch_scale_cols_relu2_f32(const float* src, const float* row_scale,
                                        float* dst, std::uint32_t rows, std::uint32_t cols,
                                        cudaStream_t stream);

// Fused per-expert row-scale + ReLU^2 across all expert buckets in one launch.
cudaError_t launch_moe_scale_relu2_f32(const float* src, const float* experts_row_scale,
                                       const std::uint32_t* sorted_expert_idx,
                                       float* dst, std::uint32_t total_slots, std::uint32_t moe_inter,
                                       cudaStream_t stream);

// Fused atomic-free MoE weighted gather + per-expert row-scale + residual add into h.
cudaError_t launch_moe_gather_weighted_add_scaled(const float* sorted_down_f32,
                                                  const float* experts_down_row_scale,
                                                  const std::uint32_t* tok_to_sorted,
                                                  const std::uint32_t* topk_ids,
                                                  const float* topk_weights,
                                                  float* h_inout,
                                                  std::uint32_t rows, std::uint32_t top_k,
                                                  std::uint32_t hidden,
                                                  cudaStream_t stream);

// Direct small-M FP8 GEMM fallback (handles arbitrary M >= 1, N, K when cuBLASLt FP8 cannot run).
cudaError_t launch_fp8_gemm_fallback(const std::uint8_t* w_fp8, const std::uint8_t* x_fp8,
                                     const float* x_scale_dev, float alpha,
                                     float* y_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                     cudaStream_t stream);

// Cached cuBLASLt FP8 TN GEMM runner (thread-safe per engine instance; supports multi-stream calls).
class Fp8LtRunner {
public:
    Fp8LtRunner();
    ~Fp8LtRunner();
    Fp8LtRunner(const Fp8LtRunner&) = delete;
    Fp8LtRunner& operator=(const Fp8LtRunner&) = delete;

    void init(std::size_t workspace_bytes_per_stream, cudaStream_t init_stream);

    // Runs Y[M, N] (FP32) = alpha * (X_fp8[M, K] * x_scale) @ W_fp8[N, K]^T on `stream`
    // using `workspace` (size `workspace_bytes`). Falls back cleanly if shape unsupported.
    void gemm_f32(const std::uint8_t* w_fp8, const std::uint8_t* x_fp8,
                  const float* x_scale_dev, float alpha,
                  float* y_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                  void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::nemotron_cascade3::detail
