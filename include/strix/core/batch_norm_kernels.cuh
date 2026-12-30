#pragma once

#include <cmath>
#include <cstddef>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "core/act_q8_1.cuh"
#endif

namespace strix::core {

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace batch_norm_detail {

__device__ __forceinline__ float warp_bcast32(float v, int src = 0) {
#ifdef __HIPCC__
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffU, v, src);
#endif
}

__device__ __forceinline__ float block_sum(float v, float *smem) {
    const unsigned tid = threadIdx.x;
    const unsigned w = tid >> 5;
    const unsigned l = tid & 31U;
    v = strix::core::act_q8_1::warp_sum32(v);
    if (l == 0)
        smem[w] = v;
    __syncthreads();
    const unsigned n_warps = (blockDim.x + 31U) >> 5;
    if (w == 0) {
        float val = (l < n_warps) ? smem[l] : 0.f;
        val = strix::core::act_q8_1::warp_sum32(val);
        if (l == 0)
            smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

}  // namespace batch_norm_detail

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
    const float mean = batch_norm_detail::block_sum(sum, smem) / float(n);
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float a = src[j] - mean;
        ss += a * a;
    }
    const float inv = rsqrtf(batch_norm_detail::block_sum(ss, smem) / float(n) + eps);
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        dst[j] = (src[j] - mean) * gain[j] * inv + (bias ? bias[j] : 0.f);
}

// Per-(head, tok) RMSNorm over V (e.g. V=64).
template <int V, bool SingleWave = false>
__global__ void gdp_out_rmsnorm_batch_kernel(const float *__restrict__ y_raw_b,
                                             const float *__restrict__ gain, float *__restrict__ out_b,
                                             unsigned heads, float eps) {
    __shared__ float smem[4];
    const unsigned h = blockIdx.x, tok = blockIdx.y, j = threadIdx.x;
    const unsigned b = h * V + j;
    const float yj = y_raw_b[std::size_t(tok) * heads * V + b];
    if constexpr (SingleWave) {
        static_assert(V == 64);
        const std::size_t idx = std::size_t(tok) * heads * V + b;
        const float upper = y_raw_b[idx + 32];
        // Preserve both original XOR trees and their lane-zero addition.
        const float lo = strix::core::act_q8_1::warp_sum32(yj * yj);
        const float hi = strix::core::act_q8_1::warp_sum32(upper * upper);
        const float tot = batch_norm_detail::warp_bcast32(lo + hi);
        const float denom = sqrtf(tot / float(V) + eps);
        out_b[idx] = yj * gain[b] / denom;
        out_b[idx + 32] = upper * gain[b + 32] / denom;
        return;
    }
    float ss = strix::core::act_q8_1::warp_sum32(yj * yj);
    if ((j & 31U) == 0U) smem[j >> 5] = ss;
    __syncthreads();
    const float tot = smem[0] + smem[1];
    out_b[std::size_t(tok) * heads * V + b] = yj * gain[b] / sqrtf(tot / float(V) + eps);
}

#endif

}  // namespace strix::core
