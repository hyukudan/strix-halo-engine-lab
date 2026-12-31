#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include "strix/weight/formats/scalar_float.hpp"
#include <cmath>
#include <cstddef>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_NV4_HD __host__ __device__ inline
#else
#define STRIX_NV4_HD inline
#endif

namespace strix::core::nvfp4 {
// One validated Nvfp4HighEvenView expert. Codes are row-major, scales are
// tiled 128 rows x 4 groups. Caller owns the buffers and validates scale
// bytes (0..0x7e) before upload. Output must not alias any input.
struct Matrix {
    const std::uint8_t *codes, *scales;
    float global;
    unsigned rows, columns;

    bool valid() const {
        return codes && scales && rows && columns && rows % 128 == 0 &&
               columns % 128 == 0 && rows <= 0x7fffffffU &&
               global > 0 && std::isfinite(global);
    }
};

inline constexpr unsigned threads = 128;

STRIX_NV4_HD float partial(Matrix a, const float* x, unsigned row, unsigned lane) {
    namespace fp = weight::scalar_float;
    const std::size_t pitch = a.columns / 2;
    const std::size_t tile = (row / 128) * (128 * (pitch / 8));
    const auto* scales = a.scales + tile + (row % 32) * 16 + (row / 32 % 4) * 4;
    const auto* codes = a.codes + row * pitch;
    float sum = 0;
    for (std::size_t p = lane; p < pitch; p += threads) {
        const auto group = p / 8;
        const float s = fp::e4m3(scales[group / 4 * 512 + group % 4]);
        const auto pair = codes[p];
        const float even = (fp::e2m1(pair >> 4) * s) * a.global;
        const float odd = (fp::e2m1(pair & 15) * s) * a.global;
        sum = fmaf(even, x[2 * p], sum);
        sum = fmaf(odd, x[2 * p + 1], sum);
    }
    return sum;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
// One block per row. Fixed tree works on both wave widths without shuffles.
static __global__ void gemv(Matrix a, const float* x, float* y) {
    __shared__ float sums[threads];
    const unsigned lane = threadIdx.x;
    sums[lane] = partial(a, x, blockIdx.x, lane);
    for (unsigned stride = threads / 2; stride; stride /= 2) {
        __syncthreads();
        if (lane < stride) sums[lane] += sums[lane + stride];
    }
    if (!lane) y[blockIdx.x] = sums[0];
}

#if defined(__HIPCC__)
inline hipError_t launch(Matrix a, const float* x, float* y, hipStream_t stream) {
    if (!a.valid() || !x || !y) return hipErrorInvalidValue;
    gemv<<<a.rows, threads, 0, stream>>>(a, x, y);
    return hipGetLastError();
}
#else
inline cudaError_t launch(Matrix a, const float* x, float* y, cudaStream_t stream) {
    if (!a.valid() || !x || !y) return cudaErrorInvalidValue;
    gemv<<<a.rows, threads, 0, stream>>>(a, x, y);
    return cudaGetLastError();
}
#endif
#endif
} // namespace strix::core::nvfp4
#undef STRIX_NV4_HD
