#pragma once
// Generic 256-thread FP32 row RMSNorm (and mean-centered LayerNorm when bias != nullptr)
// kernels for single-row and batched execution. Safe for in-place operation (x == out).
#include <cmath>
#include <cstddef>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace strix::hip::core {

static __global__ void rms_norm_out_kernel(const float *__restrict__ x,
                                           const float *__restrict__ gain,
                                           const float *__restrict__ bias,
                                           float *__restrict__ out,
                                           unsigned n, float eps) {
    __shared__ float work[256];
    const unsigned t = threadIdx.x;
    float mean = 0.0f;
    if (bias) {
        for (unsigned j = t; j < n; j += 256U) mean += x[j];
        work[t] = mean;
        for (unsigned s = 128U; s > 0; s >>= 1U) {
            __syncthreads();
            if (t < s) work[t] += work[t + s];
        }
        __syncthreads();
        mean = work[0] / float(n);
        __syncthreads();
    }
    float ss = 0.0f;
    for (unsigned j = t; j < n; j += 256U) {
        const float a = x[j] - mean;
        ss = fmaf(a, a, ss);
    }
    work[t] = ss;
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        __syncthreads();
        if (t < s) work[t] += work[t + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = t; j < n; j += 256U) {
        const float v = (x[j] - mean) * inv * gain[j];
        out[j] = bias ? (v + bias[j]) : v;
    }
}

static __global__ void rms_norm_out_batch_kernel(const float *__restrict__ x,
                                                 const float *__restrict__ gain,
                                                 const float *__restrict__ bias,
                                                 float *__restrict__ out,
                                                 unsigned n, float eps) {
    __shared__ float work[256];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float *xr = x + std::size_t(row) * n;
    float *orow = out + std::size_t(row) * n;
    float mean = 0.0f;
    if (bias) {
        for (unsigned j = t; j < n; j += 256U) mean += xr[j];
        work[t] = mean;
        for (unsigned s = 128U; s > 0; s >>= 1U) {
            __syncthreads();
            if (t < s) work[t] += work[t + s];
        }
        __syncthreads();
        mean = work[0] / float(n);
        __syncthreads();
    }
    float ss = 0.0f;
    for (unsigned j = t; j < n; j += 256U) {
        const float a = xr[j] - mean;
        ss = fmaf(a, a, ss);
    }
    work[t] = ss;
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        __syncthreads();
        if (t < s) work[t] += work[t + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = t; j < n; j += 256U) {
        const float v = (xr[j] - mean) * inv * gain[j];
        orow[j] = bias ? (v + bias[j]) : v;
    }
}

} // namespace strix::hip::core
#endif
