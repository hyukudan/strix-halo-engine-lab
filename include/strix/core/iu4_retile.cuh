#pragma once

#ifdef __HIPCC__
#include "strix/core/iu4_gdp6.cuh"
#include "strix/numeric/f16_bits.hpp"
#endif
#include <cstdint>
#include "core/act_q8_1.cuh"

namespace strix::core::iu4_retile {

struct Projection {
    const std::uint8_t *weights;
    float *output;
    unsigned rows;
};

#ifdef __HIPCC__
inline constexpr bool direct_bm1_shape(unsigned rows, unsigned k) {
    return rows >= 3072U && rows % 2U == 0 && (k == 3072U || k == 4096U);
}

// Each wave reuses both float4s per word across two adjacent rows.
static __global__ void direct_bm1(Projection p, const float *x, unsigned k, float clamp) {
    const unsigned lane = threadIdx.x % 32U;
    const unsigned row = 2U * ((blockIdx.x * blockDim.x + threadIdx.x) / 32U);
    if (row >= p.rows) return;
    float sum[2][1]{};
    iu4_gdp6::lane_dot_fp32<1, true>({p.weights, p.output, p.rows}, row, k, lane, x, sum);
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        float v = act_q8_1::warp_sum32(sum[i][0]);
        if (lane == 0) {
            if (clamp >= 0.f) {
                v = fmaxf(v, 0.f);
                if (clamp > 0.f) v = clamp * tanhf(v / clamp);
                v *= v;
            }
            p.output[row + i] = v;
        }
    }
}

inline void launch_direct_bm1(act_q8_1::stream_t stream, const float *x, unsigned k,
                              Projection p, float clamp) {
    direct_bm1<<<(p.rows + 7U) / 8U, 128, 0, stream>>>(p, x, k, clamp);
}

// Fast branchless signed 4-bit decode using arithmetic shift: (int(u << s)) >> 28
// 8 nibbles -> 2 float4s (hoisted outside BM loop!)
__device__ __forceinline__ void decode_i4x8(std::uint32_t packed, float4 &wa, float4 &wb) {
    const int p = static_cast<int>(packed);
    wa = make_float4(
        float((p << 28) >> 28),
        float((p << 24) >> 28),
        float((p << 20) >> 28),
        float((p << 16) >> 28));
    wb = make_float4(
        float((p << 12) >> 28),
        float((p << 8) >> 28),
        float((p << 4) >> 28),
        float(p >> 28));
}

__device__ __forceinline__ float dot_f4_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
#endif

// Each lane owns the same 32-code blocks as its backend's full-K schedule.
// One warp consumes two output rows at BM=1 or four inputs at BM=4.
template <int BM>
__global__ void project(Projection first, Projection second, const float *__restrict__ x,
                        unsigned k, float clamp) {
    static_assert(BM == 1 || BM == 4);
    constexpr int nr = BM == 1 ? 2 : 1;
#ifdef __HIPCC__
    // Keep FP32 activations and the incumbent pair of float4 dots per word.
    // Pad each 32-value block by one vector to spread LDS accesses.
    constexpr unsigned tile = 32, stride = tile * 9;
    __shared__ float4 sx[BM * stride];
#else
    constexpr unsigned tile = 64, stride = tile * 17;
    __shared__ unsigned storage[BM * stride];
    auto *sx = reinterpret_cast<__half2 *>(storage);
#endif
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
#ifdef __HIPCC__
        for (unsigned t = threadIdx.x; t < count * 8U; t += blockDim.x) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const auto *v = reinterpret_cast<const float4 *>(x + size_t(m) * k);
                sx[m * stride + t + t / 8U] = __ldg(v + start * 8U + t);
            }
        }
#else
        for (unsigned t = threadIdx.x; t < count * 16U; t += blockDim.x) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const auto *v = reinterpret_cast<const float2 *>(x + size_t(m) * k);
                sx[m * stride + t + t / 16U] = __float22half2_rn(__ldg(v + start * 16U + t));
            }
        }
#endif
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
#ifdef __HIPCC__
                scale[i] = strix::numeric::f16_bits::f16_bits_to_f32(__ldg(s + idx / 2));
#else
                scale[i] = __half2float(__ushort_as_half(__ldg(s + idx / 2)));
#endif
            }
#ifdef __HIPCC__
#pragma unroll
            for (int i = 0; i < nr; ++i) {
                const uint4 v = codes[i];
                float g[BM]{};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float4 lo, hi;
                    decode_i4x8(q == 0 ? v.x : q == 1 ? v.y : q == 2 ? v.z : v.w, lo, hi);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        const unsigned off = m * stride + j * 9U + 2U * q;
                        g[m] += dot_f4_f4(lo, sx[off]) + dot_f4_f4(hi, sx[off + 1U]);
                    }
                }
#pragma unroll
                for (int m = 0; m < BM; ++m)
                    sum[i][m] = fmaf(scale[i], g[m], sum[i][m]);
            }
#else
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
#endif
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
inline void launch(act_q8_1::stream_t stream, const float *x, unsigned k, Projection first,
                   Projection second = {}, float clamp = -1.f) {
    constexpr unsigned warps = 4;
    constexpr unsigned rows = warps * (BM == 1 ? 2 : 1);
    project<BM><<<(first.rows + second.rows + rows - 1) / rows, warps * 32, 0, stream>>>(
        first, second, x, k, clamp);
}

} // namespace strix::core::iu4_retile
