#pragma once
// Indirect FP32 row gather over a 2D grid (blockIdx.y = dst row, blockIdx.x*blockDim.x+threadIdx.x = col).
#include <cstddef>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace strix::hip::core {

static __global__ void gather_f32_rows_kernel(const float *__restrict__ src,
                                              const unsigned *__restrict__ tok_idx,
                                              float *__restrict__ dst,
                                              unsigned k, unsigned cnt) {
    const unsigned r = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < cnt && j < k) dst[std::size_t(r) * k + j] = src[std::size_t(tok_idx[r]) * k + j];
}

} // namespace strix::hip::core
#endif
