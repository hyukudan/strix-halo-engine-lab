#pragma once
// Shared CUDA Engram row preparation kernels (decode, decode_bf16, head_rms_bf16).
// Direct CUDA counterpart to src/engram/hip/row_kernel.hpp implementing the contract in
// include/strix/engram/row_prep.hpp across all RowScale formats:
//   - RowScale::bf16              (192 B/row for 96 elements — Hy4.1 HF BF16 Engram tables)
//   - RowScale::i8_bf16_per_row   (98 B/row for 96 elements — opt-in INT8 + BF16 per-row scale codec)
//   - RowScale::none              (96 B/row E4M3 — unscaled GGUF Engram tables)
//   - RowScale::e8m0_per32        (DS41 E4M3 + E8M0 per 32)
//   - RowScale::f32_per_row       (E4M3 + FP32 per-row scale)
//
// Bitwise 0 ULP match against strix::engram::row_prep_reference() when compiled with
// --fmad=false --prec-div=true --prec-sqrt=true --ftz=false.
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include "strix/engram/row_prep.hpp"

#include <cuda_runtime.h>

namespace strix::cuda::core::engram {

// Dispatches decode / decode_bf16 / head_rms_bf16 for any valid RowPrepView on CUDA.
cudaError_t enqueue_row_prep(const ::strix::engram::RowPrepView& view, cudaStream_t stream = nullptr);

// Normalized BF16 4-stream Engram gated injection (CUDA counterpart to src/engram/hip/inject_kernel.hpp
// InjectForm::normalized_bf16, 0 ULP vs HostRef::engram).
//   stream_x  : [rows, 4 * hidden] FP32 (in-place update, BF16-rounded)
//   kv        : [rows, 5 * hidden] FP32 (copies 0..3 keys then value)
//   gate_w    : [4 * hidden] F32 (folded norm_key * norm_query)
//   hc_scale  : [4 * hidden] F32
//   pre_gamma : [hidden] F32
//   gate_off  : optional [rows] uint8 (non-zero masks out injection for that row, e.g. pad token)
cudaError_t enqueue_inject_normalized_bf16(float* stream_x, const float* kv, const float* gate_w,
                                           const float* hc_scale, const float* pre_gamma,
                                           const std::uint8_t* gate_off, std::uint32_t rows,
                                           std::uint32_t hidden, float eps, cudaStream_t stream = nullptr);

}  // namespace strix::cuda::core::engram
