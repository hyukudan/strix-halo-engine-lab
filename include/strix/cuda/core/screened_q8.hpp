#pragma once
#include "strix/cuda/core/types.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>

namespace strix::cuda::core::screened_q8 {
// Zero denotes unsupported geometry. Supply bytes(w) of device storage
// per concurrent stream, prepared once for an immutable tiled image.
std::size_t bytes(Q8Tiled w);
void prepare(Q8Tiled w, void* storage, cudaStream_t stream);
// Token-only output. Eliminated logits are replaced with a finite floor before the ordinary pick.
void enqueue(Q8Tiled w, A8Rows x, void* storage, float* logits, cudaStream_t stream);
}  // namespace strix::cuda::core::screened_q8
