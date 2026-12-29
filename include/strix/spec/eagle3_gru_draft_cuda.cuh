#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strix::spec::eagle3_gru::detail {
using Stream = cudaStream_t;

__device__ inline float sum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}
} // namespace strix::spec::eagle3_gru::detail

#include "strix/spec/eagle3_gru_kernels.cuh"
