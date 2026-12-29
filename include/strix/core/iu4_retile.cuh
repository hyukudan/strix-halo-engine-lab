#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "core/act_q8_1.cuh"

namespace strix::core::iu4_retile {

struct Projection {
    const std::uint8_t *weights;
    float *output;
    unsigned rows;
};

// Each lane owns the same 32-code blocks as the full-K half2 schedule.
// One warp consumes two output rows at BM=1 or four inputs at BM=4.
template <int BM>
__global__ void project(Projection first, Projection second, const float *__restrict__ x,
                        unsigned k, float clamp) {
    static_assert(BM == 1 || BM == 4);
    constexpr int nr = BM == 1 ? 2 : 1;
    constexpr unsigned tile = 64, stride = tile * 17;
    __shared__ unsigned storage[BM * stride];
    auto *sx = reinterpret_cast<__half2 *>(storage);
    const unsigned lane = threadIdx.x & 31U;
    const unsigned base = (blockIdx.x * blockDim.x + threadIdx.x) / 32U * nr;
    const unsigned blocks = k / 32U;
    Projection p[nr];
    unsigned row[nr];
    float sum[nr][BM]{};
#pragma unroll
    for (int i = 0; i < nr; ++i) {
        const unsigned r = base + i;
        p[i] = r < first.rows ? first : second;
        row[i] = r < first.rows ? r : r - first.rows;
    }
    for (unsigned start = 0; start < blocks; start += tile) {
        const unsigned count = min(tile, blocks - start);
        // Keep tail warps participating in both barriers.
        for (unsigned t = threadIdx.x; t < count * 16U; t += blockDim.x) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const auto *v = reinterpret_cast<const float2 *>(x + size_t(m) * k);
                sx[m * stride + t + t / 16U] = __float22half2_rn(__ldg(v + start * 16U + t));
            }
        }
        __syncthreads();
        for (unsigned j = lane; j < count; j += 32U) {
            uint4 codes[nr]{};
            float scale[nr]{};
#pragma unroll
            for (int i = 0; i < nr; ++i) {
                if (row[i] >= p[i].rows) continue;
                const auto *w = reinterpret_cast<const uint4 *>(p[i].weights);
                const auto *s = reinterpret_cast<const unsigned short *>(w + size_t(p[i].rows) * blocks);
                const size_t idx = size_t(row[i]) * blocks + start + j;
                codes[i] = __ldg(w + idx);
                scale[i] = __half2float(__ushort_as_half(__ldg(s + idx / 2)));
            }
            __half2 acc[nr][BM];
#pragma unroll
            for (int i = 0; i < nr; ++i)
#pragma unroll
                for (int m = 0; m < BM; ++m) acc[i][m] = __float2half2_rn(0.f);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                __half2 a[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) a[m] = sx[m * stride + j * 17U + q];
#pragma unroll
                for (int i = 0; i < nr; ++i) {
                    const uint4 v = codes[i];
                    const unsigned word = q < 4 ? v.x : q < 8 ? v.y : q < 12 ? v.z : v.w;
                    const unsigned u = (word >> (8 * (q & 3))) ^ 0x88U;
                    const unsigned bits = 0x64006400U | (u & 15U) | ((u & 240U) << 12);
                    const __half2 w = __hadd2(*reinterpret_cast<const __half2 *>(&bits),
                                               __float2half2_rn(-1032.f));
#pragma unroll
                    for (int m = 0; m < BM; ++m) acc[i][m] = __hfma2(w, a[m], acc[i][m]);
                }
            }
#pragma unroll
            for (int i = 0; i < nr; ++i)
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const float2 f = __half22float2(acc[i][m]);
                    sum[i][m] = fmaf(scale[i], f.x + f.y, sum[i][m]);
                }
        }
        if (start + tile < blocks) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < nr; ++i) {
        if (row[i] >= p[i].rows) continue;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = act_q8_1::warp_sum32(sum[i][m]);
            if (lane == 0) {
                if (clamp >= 0.f) {
                    v = fmaxf(v, 0.f);
                    if (clamp > 0.f) v = clamp * tanhf(v / clamp);
                    v *= v;
                }
                p[i].output[size_t(m) * p[i].rows + row[i]] = v;
            }
        }
    }
}

template <int BM>
inline void launch(cudaStream_t stream, const float *x, unsigned k, Projection first,
                   Projection second = {}, float clamp = -1.f) {
    constexpr unsigned warps = 4;
    constexpr unsigned rows = warps * (BM == 1 ? 2 : 1);
    project<BM><<<(first.rows + second.rows + rows - 1) / rows, warps * 32, 0, stream>>>(
        first, second, x, k, clamp);
}

} // namespace strix::core::iu4_retile
