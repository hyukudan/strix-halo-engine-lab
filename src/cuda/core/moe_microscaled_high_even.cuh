#pragma once

#include <math_constants.h>
#include "common.cuh"
#include "strix/moe/declared_exp.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::cuda_core::high_even {
// Caller supplies validated finite, nonnegative E4M3 scales and positive
// secondary scales. Each lane consumes a high-even pair in original storage.
template<int K, class Plane>
__device__ float2 pair(Plane w, int row, int k) {
    static_assert(K % 128 == 0);
    namespace fp = weight::scalar_float;
    const int tile = (row / 128) * (K / 64) + k / 64;
    const int offset = (row % 32) * 16 + (row / 32 % 4) * 4 + k / 16 % 4;
    const float scale = fp::e4m3(w.scales[tile * 512 + offset]);
    const auto c = w.codes[(row * K + k) / 2];
    return make_float2((fp::e2m1(c >> 4) * scale) * w.secondary,
                       (fp::e2m1(c & 15) * scale) * w.secondary);
}

// Grid (rows, experts), 256 threads. Output is expert-major row-major.
template<bool Gate, class T, class Slots>
__global__ void unpack(Slots slots, T* out) {
    constexpr int k = Gate ? Slots::hidden : Slots::inter;
    const int row = blockIdx.x;
    const auto w = slots.template plane<Gate>(blockIdx.y);
    out += (size_t(blockIdx.y) * gridDim.x + row) * k;
    for (int i = 2 * threadIdx.x; i < k; i += 2 * blockDim.x) {
        const auto p = pair<k>(w, row, i);
        out[i] = T(p.x);
        out[i + 1] = T(p.y);
    }
}

template<int K, class Plane>
__device__ float dot(Plane w, int row, const float* x) {
    float sum = 0;
    for (int i = 2 * (threadIdx.x % 32); i < K; i += 64) {
        const auto p = pair<K>(w, row, i);
        sum = fmaf(p.y, x[i + 1], fmaf(p.x, x[i], sum));
    }
    return warp_sum_xor(sum);
}

// One token shared by selected slots. Fuse decode into each GEMV and
// SwiGLU into the first pass. The second launch is the inter-warp barrier.
template<bool Gate, class Slots>
__global__ void project(Slots slots, const float* x, float* out) {
    constexpr int rows = Gate ? Slots::inter : Slots::hidden;
    constexpr int k = Gate ? Slots::hidden : Slots::inter;
    static_assert(rows % 128 == 0);
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int e = blockIdx.y;
    const auto w = slots.template plane<Gate>(e);
    if constexpr (!Gate) x += e * k;
    float a = dot<k>(w, row, x);
    if constexpr (Gate) {
        const float b = dot<k>(w, row + rows, x);
        a = moe::declared_math::swiglu_clamped(a, b, CUDART_INF_F);
    }
    if (threadIdx.x % 32 == 0) out[e * rows + row] = a;
}

template<class Slots>
cudaError_t experts(Slots slots, unsigned count, const float* x, float* act, float* out,
                    cudaStream_t stream = nullptr) {
    if (!count || count > 65535 || !slots.slots || !slots.secondary || !x || !act || !out)
        return cudaErrorInvalidValue;
    project<true><<<dim3(Slots::inter / 4, count), 128, 0, stream>>>(slots, x, act);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    project<false><<<dim3(Slots::hidden / 4, count), 128, 0, stream>>>(slots, act, out);
    return cudaGetLastError();
}
} // namespace strix::cuda_core::high_even
