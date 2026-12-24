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

}  // namespace strix::cuda::core::engram
