#pragma once

#include "strix/weight/formats/scalar_float.hpp"
#include <cuda_runtime.h>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace strix::cuda_core {

// One 256-thread CTA per four heads and row. Dynamic scratch holds four
// stride-float planes. Selected rows consume E4M3 KV in the supplied ID order.
template <unsigned Heads, unsigned Dim, bool Selected>
__device__ __forceinline__ void attend_mqa_h4(
    const std::uint8_t *__restrict__ kv, const float *__restrict__ kv_scales,
    const float *__restrict__ plain, const unsigned *__restrict__ ids_all,
    const float *__restrict__ q_all, float *__restrict__ out_all, unsigned n, unsigned stride) {
    static_assert(Dim == 256 && Heads % 4 == 0);
    assert(blockDim.x == 256U && n <= stride);
    if (n == 0U) return;
    const unsigned h_base = blockIdx.x * 4U;
    const unsigned t = blockIdx.y;
    const unsigned *ids = Selected ? ids_all + std::size_t(t) * n : nullptr;
    const unsigned tid = threadIdx.x;
    const float *q0 = q_all + (std::size_t(t) * Heads + h_base) * Dim;
    const float *q1 = q0 + Dim;
    const float *q2 = q1 + Dim;
    const float *q3 = q2 + Dim;

    extern __shared__ float scores[];
    float *s0 = scores;
    float *s1 = s0 + stride;
    float *s2 = s1 + stride;
    float *s3 = s2 + stride;

    __shared__ float rmax[4][256];
    __shared__ float peak[4];

    const float inv_sqrt_d = 1.0f / sqrtf(float(Dim));
    float lmax0 = -INFINITY, lmax1 = -INFINITY, lmax2 = -INFINITY, lmax3 = -INFINITY;
    for (unsigned j = tid; j < n; j += blockDim.x) {
        const unsigned p = Selected ? ids[j] : j;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (!Selected && plain) {
            const float *kp = plain + std::size_t(p) * 2U * Dim;
            for (unsigned i = 0; i < Dim; ++i) {
                const float kv_i = kp[i];
                a0 = fmaf(q0[i], kv_i, a0);
                a1 = fmaf(q1[i], kv_i, a1);
                a2 = fmaf(q2[i], kv_i, a2);
                a3 = fmaf(q3[i], kv_i, a3);
            }
        } else {
            const std::uint8_t *kp = kv + std::size_t(p) * 2U * Dim;
            const float sc0 = kv_scales[std::size_t(p) * 4U];
            const float sc1 = kv_scales[std::size_t(p) * 4U + 1U];
            for (unsigned i = 0; i < 128U; ++i) {
                const float kv_i = weight::scalar_float::e4m3(kp[i]) * sc0;
                a0 = fmaf(q0[i], kv_i, a0);
                a1 = fmaf(q1[i], kv_i, a1);
                a2 = fmaf(q2[i], kv_i, a2);
                a3 = fmaf(q3[i], kv_i, a3);
            }
            for (unsigned i = 128U; i < Dim; ++i) {
                const float kv_i = weight::scalar_float::e4m3(kp[i]) * sc1;
                a0 = fmaf(q0[i], kv_i, a0);
                a1 = fmaf(q1[i], kv_i, a1);
                a2 = fmaf(q2[i], kv_i, a2);
                a3 = fmaf(q3[i], kv_i, a3);
            }
        }
        const float v0 = a0 * inv_sqrt_d;
        const float v1 = a1 * inv_sqrt_d;
        const float v2 = a2 * inv_sqrt_d;
        const float v3 = a3 * inv_sqrt_d;
        s0[j] = v0;
        s1[j] = v1;
        s2[j] = v2;
        s3[j] = v3;
        lmax0 = fmaxf(lmax0, v0);
        lmax1 = fmaxf(lmax1, v1);
        lmax2 = fmaxf(lmax2, v2);
        lmax3 = fmaxf(lmax3, v3);
    }
    rmax[0][tid] = lmax0;
    rmax[1][tid] = lmax1;
    rmax[2][tid] = lmax2;
    rmax[3][tid] = lmax3;
    for (unsigned s = 128U; s; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            rmax[0][tid] = fmaxf(rmax[0][tid], rmax[0][tid + s]);
            rmax[1][tid] = fmaxf(rmax[1][tid], rmax[1][tid + s]);
            rmax[2][tid] = fmaxf(rmax[2][tid], rmax[2][tid + s]);
            rmax[3][tid] = fmaxf(rmax[3][tid], rmax[3][tid + s]);
        }
    }
    __syncthreads();
    if (tid < 4U)
        peak[tid] = rmax[tid][0];
    __syncthreads();

    {
        const float pk0 = peak[0], pk1 = peak[1], pk2 = peak[2], pk3 = peak[3];
        for (unsigned j = tid; j < n; j += blockDim.x) {
            s0[j] = expf(s0[j] - pk0);
            s1[j] = expf(s1[j] - pk1);
            s2[j] = expf(s2[j] - pk2);
            s3[j] = expf(s3[j] - pk3);
        }
    }
    __syncthreads();

    if (tid < Dim) {
        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const unsigned sc_off = 2U + (tid >> 7);
        for (unsigned j = 0; j < n; ++j) {
            const unsigned p = Selected ? ids[j] : j;
            const float w0 = s0[j];
            const float w1 = s1[j];
            const float w2 = s2[j];
            const float w3 = s3[j];
            tot0 += w0;
            tot1 += w1;
            tot2 += w2;
            tot3 += w3;
            float v;
            if (!Selected && plain)
                v = plain[(std::size_t(p) * 2U + 1U) * Dim + tid];
            else
                v = weight::scalar_float::e4m3(kv[(std::size_t(p) * 2U + 1U) * Dim + tid]) *
                    kv_scales[std::size_t(p) * 4U + sc_off];
            sum0 = fmaf(w0, v, sum0);
            sum1 = fmaf(w1, v, sum1);
            sum2 = fmaf(w2, v, sum2);
            sum3 = fmaf(w3, v, sum3);
        }
        float *out0 = out_all + (std::size_t(t) * Heads + h_base) * Dim;
        out0[tid] = sum0 / tot0;
        out0[Dim + tid] = sum1 / tot1;
        out0[2U * Dim + tid] = sum2 / tot2;
        out0[3U * Dim + tid] = sum3 / tot3;
    }
}

}  // namespace strix::cuda_core
