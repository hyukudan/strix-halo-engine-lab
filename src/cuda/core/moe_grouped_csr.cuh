#pragma once
// Shared CUDA (sm_80+ BF16, sm_89+/sm_120a FP8 & NVFP4) model-agnostic device-side CSR builder
// and grouped MoE Tensor Core GEMM kernels.
//
// Eliminates per-MoE-layer host synchronization (cudaMemcpyDeviceToHost + cudaStreamSynchronize)
// during multi-token prefill by building the deterministic expert CSR schedule entirely on device
// and launching a single grouped grid over CSR tiles (supporting arbitrary N multiple of 2,
// including non-128-multiple intermediate sizes such as 1856).
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::moe_grouped_csr {

inline constexpr std::uint32_t kMaxFastExperts = 1024U;
inline constexpr std::uint32_t kMinTileM = 32U;
inline constexpr std::uint32_t kWideTileM = 64U;

// Device-resident CSR + tile schedule for grouped MoE prefill.
// `sorted_tok_idx` and `tok_to_sorted` may point to caller-owned workspace buffers.
struct CsrPlan {
    std::uint32_t* counts = nullptr;         // [experts]
    std::uint32_t* offsets = nullptr;        // [experts + 1]
    std::uint32_t* sorted_tok_idx = nullptr; // [rows * top_k]: sorted slot -> token row r
    std::uint32_t* tok_to_sorted = nullptr;  // [rows * top_k]: flat (r * top_k + k) -> sorted slot
    std::uint32_t* tile_experts = nullptr;   // [max_tiles]
    std::uint32_t* tile_begins = nullptr;    // [max_tiles + 1]
    std::uint32_t* tile_count = nullptr;     // [1]
    std::uint32_t* block_counts = nullptr;   // [max_blocks * experts] scratch for multi-CTA scatter
    std::uint32_t max_tiles = 0U;
    std::uint32_t max_blocks = 0U;
    std::uint32_t tile_m = kWideTileM;
};

// Exact tight upper bound on CSR tiles for (rows, top_k, experts, tile_m):
//   sum_{c_e > 0} ceil(c_e / tile_m) <= min(rows * top_k, experts + floor((rows * top_k) / tile_m)).
[[nodiscard]] constexpr std::uint32_t max_tiles_for(std::uint32_t rows, std::uint32_t top_k,
                                                    std::uint32_t experts, std::uint32_t tile_m) noexcept {
    const std::uint64_t assign = static_cast<std::uint64_t>(rows) * top_k;
    if (assign == 0U || tile_m == 0U) return 0U;
    const std::uint64_t tight = static_cast<std::uint64_t>(experts) + assign / tile_m;
    return static_cast<std::uint32_t>(assign < tight ? assign : tight);
}

// Host-side adaptive tile height: 32 when average tokens per expert <= 32, 64 otherwise.
[[nodiscard]] constexpr std::uint32_t select_tile_m(std::uint32_t rows, std::uint32_t top_k,
                                                    std::uint32_t experts) noexcept {
    const std::uint64_t assign = static_cast<std::uint64_t>(rows) * top_k;
    const std::uint64_t thresh = static_cast<std::uint64_t>(experts) * kMinTileM;
    return (experts > 0U && assign > thresh) ? kWideTileM : kMinTileM;
}

// Metadata workspace bytes required for CsrPlan (excluding caller-owned sorted_tok_idx & tok_to_sorted).
// Sized conservatively for tile_m = kMinTileM so any runtime rows <= max_rows and tile_m in {32, 64} fits.
[[nodiscard]] std::size_t csr_workspace_bytes(std::uint32_t max_rows, std::uint32_t top_k,
                                              std::uint32_t experts) noexcept;

// Binds CsrPlan metadata pointers inside `workspace` (at least csr_workspace_bytes(max_rows, top_k, experts)).
[[nodiscard]] CsrPlan bind_csr_plan(void* workspace, std::uint32_t max_rows, std::uint32_t top_k,
                                    std::uint32_t experts, std::uint32_t tile_m,
                                    std::uint32_t* sorted_tok_idx, std::uint32_t* tok_to_sorted) noexcept;

// Deterministic device-side CSR builder (zero host sync):
//   - Preserves exact ascending (row, slot) order within every expert bucket.
//   - Emits sorted_tok_idx[pos] = flat / top_k and tok_to_sorted[flat] = pos.
//   - Emits tile_experts[tid], tile_begins[tid] (with tile_begins[*tile_count] = total_valid).
cudaError_t enqueue_build_csr(const std::uint32_t* routes, std::uint32_t rows, std::uint32_t top_k,
                              std::uint32_t experts, const CsrPlan& csr, cudaStream_t stream = nullptr);

// ---- Grouped BF16 Tensor Core GEMMs (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) ----
// Admission: K >= 16, K % 16 == 0, N >= 2, N % 2 == 0, experts <= kMaxFastExperts, sm >= 80.
[[nodiscard]] constexpr bool admits_bf16(std::uint32_t N, std::uint32_t K,
                                         std::uint32_t experts, int sm_version) noexcept {
    return sm_version >= 80 && experts > 0U && experts <= kMaxFastExperts &&
           K >= 16U && (K & 15U) == 0U && N >= 2U && (N & 1U) == 0U;
}

// Grouped BF16 up-projection with indirect token gather + fused unary ReLU^2 + BF16 store:
//   out_bf16[pos, n] = bf16_rn(relu2(dot(x_bf16[csr.sorted_tok_idx[pos], :], w_bf16[e, n, :])))
cudaError_t enqueue_grouped_bf16_up_relu2(const __nv_bfloat16* x_bf16, const __nv_bfloat16* w_bf16,
                                          __nv_bfloat16* out_bf16, const CsrPlan& csr,
                                          std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                          cudaStream_t stream = nullptr);

// Grouped BF16 down-projection reading contiguous sorted activations -> FP32 output:
//   out_f32[pos, n] = dot(act_bf16[pos, :], w_bf16[e, n, :])
cudaError_t enqueue_grouped_bf16_down_f32(const __nv_bfloat16* act_bf16, const __nv_bfloat16* w_bf16,
                                          float* out_f32, const CsrPlan& csr,
                                          std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                          cudaStream_t stream = nullptr);

// ---- Grouped FP8 E4M3 Tensor Core GEMMs (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32) ----
// Admission: K >= 16, K % 16 == 0, N >= 2, N % 2 == 0, experts <= kMaxFastExperts, sm >= 89.
[[nodiscard]] constexpr bool admits_fp8(std::uint32_t N, std::uint32_t K,
                                        std::uint32_t experts, int sm_version) noexcept {
    return sm_version >= 89 && experts > 0U && experts <= kMaxFastExperts &&
           K >= 16U && (K & 15U) == 0U && N >= 2U && (N & 1U) == 0U;
}

// Grouped FP8 up-projection with indirect token gather + fused per-tensor/row scale + unary ReLU^2 -> FP32:
//   out_f32[pos, n] = relu2(dot_e4m3(x_fp8[csr.sorted_tok_idx[pos], :], w_fp8[e, n, :]) * (*x_scale) * row_scale[e, n])
cudaError_t enqueue_grouped_fp8_up_relu2(const std::uint8_t* x_fp8, const float* x_scale_dev,
                                         const std::uint8_t* w_fp8, const float* w_row_scale,
                                         float* out_f32, const CsrPlan& csr,
                                         std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                         cudaStream_t stream = nullptr);

// Grouped FP8 down-projection reading contiguous sorted FP8 activations -> FP32 (scaled by *x_scale only):
//   out_f32[pos, n] = dot_e4m3(act_fp8[pos, :], w_fp8[e, n, :]) * (*x_scale)
cudaError_t enqueue_grouped_fp8_down_f32(const std::uint8_t* act_fp8, const float* x_scale_dev,
                                         const std::uint8_t* w_fp8, float* out_f32, const CsrPlan& csr,
                                         std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                         cudaStream_t stream = nullptr);

// ---- Grouped NVFP4 (on-the-fly E2M1 -> E4M3 SMEM unpack) Tensor Core GEMMs (sm_89+ / sm_120a) ----
// Matches dequant_nvfp4_to_fp8 (e2m1 * e4m3_block_scale / 6.0f -> E4M3, alpha = 6.0f) without global DRAM scratch.
// Admission: K >= 32, K % 32 == 0, N >= 2, N % 2 == 0, experts <= kMaxFastExperts, sm >= 89.
[[nodiscard]] constexpr bool admits_nvfp4(std::uint32_t N, std::uint32_t K,
                                          std::uint32_t experts, int sm_version) noexcept {
    return sm_version >= 89 && experts > 0U && experts <= kMaxFastExperts &&
           K >= 32U && (K & 31U) == 0U && N >= 2U && (N & 1U) == 0U;
}

cudaError_t enqueue_grouped_nvfp4_up_relu2(const std::uint8_t* x_fp8, const float* x_scale_dev,
                                           const std::uint8_t* w_fp4, const std::uint8_t* w_block_scales,
                                           const float* w_row_scale, float* out_f32, const CsrPlan& csr,
                                           std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                           cudaStream_t stream = nullptr);

cudaError_t enqueue_grouped_nvfp4_down_f32(const std::uint8_t* act_fp8, const float* x_scale_dev,
                                           const std::uint8_t* w_fp4, const std::uint8_t* w_block_scales,
                                           float* out_f32, const CsrPlan& csr,
                                           std::uint32_t max_tiles_launch, std::uint32_t N, std::uint32_t K,
                                           cudaStream_t stream = nullptr);

}  // namespace strix::cuda::core::moe_grouped_csr
