#pragma once
// Two-stage final 256-thread deterministic argmax reduction kernels (single-row
// and batched). Breaks exact ties toward the lowest candidate index and adds an
// optional idx_offset (e.g., for vocab-sharded TP/EP heads).
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>

namespace strix::hip::core {

static __global__ void argmax_reduce_final_kernel(const float *__restrict__ vals,
                                                  const unsigned *__restrict__ idxs,
                                                  unsigned n,
                                                  unsigned *__restrict__ out_id,
                                                  float *__restrict__ out_val = nullptr,
                                                  unsigned idx_offset = 0U) {
    __shared__ float sv[256];
    __shared__ unsigned si[256];
    const unsigned t = threadIdx.x;
    float bv = -INFINITY;
    unsigned bi = UINT32_MAX;
    for (unsigned i = t; i < n; i += 256U) {
        const float v = vals[i];
        const unsigned idx = idxs[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        if (t < s) {
            if (sv[t + s] > sv[t] || (sv[t + s] == sv[t] && si[t + s] < si[t])) {
                sv[t] = sv[t + s];
                si[t] = si[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        *out_id = si[0] + idx_offset;
        if (out_val) *out_val = sv[0];
    }
}

static __global__ void argmax_reduce_final_batch_kernel(const float *__restrict__ vals,
                                                        const unsigned *__restrict__ idxs,
                                                        unsigned n,
                                                        unsigned *__restrict__ out_ids,
                                                        float *__restrict__ out_vals = nullptr,
                                                        unsigned idx_offset = 0U) {
    const unsigned m = blockIdx.x;
    const float *vm = vals + std::size_t(m) * n;
    const unsigned *im = idxs + std::size_t(m) * n;
    __shared__ float sv[256];
    __shared__ unsigned si[256];
    const unsigned t = threadIdx.x;
    float bv = -INFINITY;
    unsigned bi = UINT32_MAX;
    for (unsigned i = t; i < n; i += 256U) {
        const float v = vm[i];
        const unsigned idx = im[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        if (t < s) {
            if (sv[t + s] > sv[t] || (sv[t + s] == sv[t] && si[t + s] < si[t])) {
                sv[t] = sv[t + s];
                si[t] = si[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        out_ids[m] = si[0] + idx_offset;
        if (out_vals) out_vals[m] = sv[0];
    }
}

} // namespace strix::hip::core
#endif
