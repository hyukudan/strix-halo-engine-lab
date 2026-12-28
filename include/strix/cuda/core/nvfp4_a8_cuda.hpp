#pragma once
// CUDA enqueue side of the nvfp4-a8-v1 converter (contract and host oracles: strix/cuda/core/nvfp4_a8.hpp).
#include <cuda_runtime_api.h>

#include "strix/cuda/core/nvfp4_a8.hpp"

namespace strix::cuda::core::nvfp4_a8 {
// max |fp16(d) * q| over a GGUF Q8_0 [n][k] tensor into *amax (device float, caller zeroes it first).
// Sets *nonfinite (device int, caller zeroes it first) when any dequantized value is NaN or infinite; this pass
// reads every value the quantize pass reads, so it is the only nonfinite check.
cudaError_t amax_q8_0_enqueue(const void* q8, std::uint32_t n, std::uint32_t k, float* amax, int* nonfinite,
                              cudaStream_t stream);
// Q8_0 [n][k] -> image codes/scales (device, preallocated: image.code_bytes() / scale_bytes()) at tensor_scale ts.
// Bit-equal to reference_convert_q8_0 for the same ts.
cudaError_t quantize_q8_0_enqueue(const void* q8, std::uint32_t n, std::uint32_t k, float ts, std::uint8_t* codes,
                                  std::uint8_t* scales, cudaStream_t stream);
// Both steps: amax (one stream sync to read it and the nonfinite flag), tensor scale rule, quantize. Throws
// std::invalid_argument("nonfinite q8_0 weight") before quantizing, so no invalid image is produced (same
// rejection as reference_convert_q8_0). image.codes/scales preallocated,
// image.n/k/tensor_scale are written. scratch: one device float.
cudaError_t convert_q8_0(const void* q8, std::uint32_t n, std::uint32_t k, Image& image, float* scratch,
                         cudaStream_t stream);

// Load-time GGUF K-quant (Q4_K / Q5_K / Q6_K / Q8_0) -> NVFP4 (nvfp4-a8-v1) & planar MXFP8 (E4M3FN + UE8M0 g32)
// GPU repack kernels. Bit-equal to reference_convert_ggml_nvfp4 / reference_convert_ggml_mxfp8.
// Controlled by STRIX_CUDA_KQUANT_REPACK_PTX (default on: uses Blackwell hardware cvt.rn.satfinite.e4m3x2/e2m1x2).
cudaError_t amax_ggml_enqueue(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k, float* amax,
                              int* nonfinite, cudaStream_t stream);
cudaError_t quantize_ggml_nvfp4_enqueue(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k,
                                        float ts, std::uint8_t* codes, std::uint8_t* scales, cudaStream_t stream);
cudaError_t convert_ggml_nvfp4(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k, Image& image,
                               float* scratch, cudaStream_t stream);
cudaError_t quantize_ggml_mxfp8_enqueue(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k,
                                        std::uint8_t* codes, std::uint8_t* scales, int* nonfinite, cudaStream_t stream);
cudaError_t convert_ggml_mxfp8(std::uint32_t ggml_type, const void* src, std::uint32_t n, std::uint32_t k,
                               Mxfp8Image& image, cudaStream_t stream);
}  // namespace strix::cuda::core::nvfp4_a8
