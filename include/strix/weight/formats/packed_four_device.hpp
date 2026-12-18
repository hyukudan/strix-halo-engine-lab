#pragma once

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#if __CUDACC_VER_MAJOR__ >= 13
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>
#endif
#include "strix/weight/formats/packed_four.hpp"

namespace strix::weight {

// Row-major projection for K divisible by 256. Launch one 32-lane group per
// output, grid.y = token count. Each lane reads eight adjacent weights.
// Inputs are already activation-quantized (if required) and widened to FP32.
template<bool Nv>
__global__ void packed_four_project(const unsigned* packed, const void* scales,
                                    const __half* offsets, float multiplier,
                                    const float* input, float* output, unsigned k) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const auto base = static_cast<std::size_t>(row) * k;
    const float* x = input + static_cast<std::size_t>(blockIdx.y) * k;
    float sum = 0;
    for (unsigned col = lane * 8; col < k; col += 256) {
        const auto i = base + col;
        const unsigned codes = packed[i / 8];
        float offset = 0, scale = 0;
        if constexpr (!Nv) {
            offset = __half2float(offsets[i / 256]);
            scale = __half2float(static_cast<const __half*>(scales)[i / 256]);
        }
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned q = (codes >> (4 * j)) & 15;
            float w;
            if constexpr (Nv) {
                const auto block = static_cast<const std::uint8_t*>(scales)[i / 16];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDACC_VER_MAJOR__ >= 13
                const auto pair = static_cast<__nv_fp4x2_storage_t>(codes >> (8 * (j / 2)));
                const __half2 halves = __nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1);
                const float value = j % 2 ? __high2float(halves) : __low2float(halves);
                w = value * scalar_float::e4m3(block) * multiplier;
#else
                w = nvfp4_weight(q, block, multiplier);
#endif
            } else
                w = fractional_q4(q, offset, scale);
            sum += w * x[col + j];
        }
    }
    for (int d = 16; d; d /= 2) {
#if defined(__HIPCC__)
        sum += __shfl_down(sum, d, 32);
#else
        sum += __shfl_down_sync(0xffffffffU, sum, d);
#endif
    }
    if (lane == 0) output[blockIdx.y * gridDim.x * (blockDim.x / 32) + row] = sum;
}

} // namespace strix::weight
