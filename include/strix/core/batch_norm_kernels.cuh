#pragma once

#include <cmath>
#include <cstddef>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "strix/core/warp_reduce_inline.cuh"

namespace strix::core {

inline constexpr int kGdpOutRmsNormV = 64;

inline constexpr bool gdp_out_rmsnorm_v_supported(int V) noexcept {
    return V == kGdpOutRmsNormV;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

template <int = 0>
__global__ void layernorm_batch_kernel(const float *__restrict__ src_b, float *__restrict__ dst_b,
                                       const float *__restrict__ gain, const float *__restrict__ bias,
                                       unsigned n, float eps) {
    __shared__ float smem[32];
    const unsigned t = blockIdx.x;
    const float *src = src_b + std::size_t(t) * n;
    float *dst = dst_b + std::size_t(t) * n;
    float sum = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) sum += src[j];
    const float mean = block_sum(sum, smem) / float(n);
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float a = src[j] - mean;
        ss += a * a;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(n) + eps);
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        dst[j] = (src[j] - mean) * gain[j] * inv + (bias ? bias[j] : 0.f);
}

// Per-(head, tok) RMSNorm over V (requires V == 64; 2 warps of 32 lanes, or 1 wave when SingleWave == true).
template <int V, bool SingleWave = false>
__global__ void gdp_out_rmsnorm_batch_kernel(const float *__restrict__ y_raw_b,
                                             const float *__restrict__ gain, float *__restrict__ out_b,
                                             unsigned heads, float eps) {
    static_assert(V == 64, "gdp_out_rmsnorm_batch_kernel requires V == 64 (2 warps of 32 lanes)");
    __shared__ float smem[4];
    const unsigned h = blockIdx.x, tok = blockIdx.y, j = threadIdx.x;
    const unsigned b = h * V + j;
    const float yj = y_raw_b[std::size_t(tok) * heads * V + b];
    if constexpr (SingleWave) {
        const std::size_t idx = std::size_t(tok) * heads * V + b;
        const float upper = y_raw_b[idx + 32];
        // Preserve both original XOR trees and their lane-zero addition.
        const float lo = warp_sum32(yj * yj);
        const float hi = warp_sum32(upper * upper);
        const float tot = warp_bcast32(lo + hi);
        const float denom = sqrtf(tot / float(V) + eps);
        out_b[idx] = yj * gain[b] / denom;
        out_b[idx + 32] = upper * gain[b + 32] / denom;
        return;
    }
    float ss = warp_sum32(yj * yj);
    if ((j & 31U) == 0U) smem[j >> 5] = ss;
    __syncthreads();
    const float tot = smem[0] + smem[1];
    out_b[std::size_t(tok) * heads * V + b] = yj * gain[b] / sqrtf(tot / float(V) + eps);
}

#endif

}  // namespace strix::core
