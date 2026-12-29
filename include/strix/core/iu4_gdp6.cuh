#pragma once

#include <cmath>
#include <cstdint>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#endif
#include "strix/numeric/f16_bits.hpp"
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "core/act_q8_1.cuh"
#endif

namespace strix::core::iu4_gdp6 {

struct Projection {
    const std::uint8_t *weights;
    float *out;
    unsigned rows;
};
struct Views { Projection proj[6]; };

#ifndef __HIPCC__
// Each byte supplies a signed low/high nibble pair in activation order.
__host__ __device__ inline __half2 decode(unsigned byte) {
    const unsigned u = byte ^ 0x88U;
    const unsigned bits = 0x64006400U | (u & 15U) | ((u & 240U) << 12);
    return __hadd2(__halves2half2(__ushort_as_half(static_cast<unsigned short>(bits)),
                                  __ushort_as_half(static_cast<unsigned short>(bits >> 16))),
                   __float2half2_rn(-1032.f));
}

// Host instantiation exercises the same addressing and accumulation schedule.
template<int BM, class Fma>
__host__ __device__ inline void lane_dot(Projection v, unsigned row, unsigned k, unsigned lane,
                                         const __half2 *x, float (&sum)[2][BM], Fma hfma) {
    const unsigned blocks = k / 32;
    const auto *codes = reinterpret_cast<const uint4 *>(v.weights) + size_t(row) * blocks;
    const auto *scales = reinterpret_cast<const std::uint16_t *>(v.weights + size_t(v.rows) * (k / 2))
                       + size_t(row) * (k / 64);
    for (unsigned j = lane; j < blocks; j += 32) {
        // Issue both 128-bit reads and independent scale reads before the HFMA chains.
        const uint4 a = codes[j], b = codes[blocks + j];
        const float da = __half2float(__ushort_as_half(scales[j / 2]));
        const float db = __half2float(__ushort_as_half(scales[k / 64 + j / 2]));
        const unsigned wa[] = {a.x, a.y, a.z, a.w};
        const unsigned wb[] = {b.x, b.y, b.z, b.w};
        __half2 aa[BM], ab[BM];
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int m = 0; m < BM; ++m) aa[m] = ab[m] = __float2half2_rn(0.f);
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned t = 0; t < 16; ++t) {
            const unsigned shift = 8 * (t % 4);
            const auto qa = decode(wa[t / 4] >> shift);
            const auto qb = decode(wb[t / 4] >> shift);
#ifdef __CUDACC__
#pragma unroll
#endif
            for (int m = 0; m < BM; ++m) {
                const auto pair = x[(size_t(m) * blocks + j) * 17 + t];
                aa[m] = hfma(qa, pair, aa[m]);
                ab[m] = hfma(qb, pair, ab[m]);
            }
        }
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int m = 0; m < BM; ++m) {
            const auto fa = __half22float2(aa[m]), fb = __half22float2(ab[m]);
            sum[0][m] = fmaf(da, fa.x + fa.y, sum[0][m]);
            sum[1][m] = fmaf(db, fb.x + fb.y, sum[1][m]);
        }
    }
}

#ifdef __CUDACC__
template <int BM>
__device__ __forceinline__ void cuda_load_x_to_half_smem(const float *__restrict__ X,
                                                         __half *__restrict__ s_xh,
                                                         unsigned k) {
    const unsigned n32 = k >> 5U;
    const unsigned k2p = n32 * 17U;
    const unsigned row_pairs = n32 << 4U;
    __half2 *s2 = reinterpret_cast<__half2 *>(s_xh);
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        const float *Xm = X + size_t(m) * k;
        __half2 *sm = s2 + size_t(m) * k2p;
        for (unsigned rem = threadIdx.x; rem < row_pairs; rem += blockDim.x) {
            const unsigned j = rem >> 4U;
            const unsigned t = rem & 15U;
            const float2 v = __ldg(reinterpret_cast<const float2 *>(Xm + (j << 5U) + (t << 1U)));
            sm[j * 17U + t] = __float22half2_rn(v);
        }
    }
    __syncthreads();
}

struct HalfFma {
    __device__ __forceinline__ __half2 operator()(__half2 a, __half2 b, __half2 c) const {
        return __hfma2(a, b, c);
    }
};

#endif
#endif

#ifndef __CUDACC__
// Fast branchless signed 4-bit decode using arithmetic shift: (int(u << s)) >> 28
// 8 nibbles -> 2 float4s (hoisted outside BM loop!)
__host__ __device__ inline void decode_i4x8(std::uint32_t packed, float4 &wa, float4 &wb) {
    const int p = static_cast<int>(packed);
    wa = float4{
        float((p << 28) >> 28),
        float((p << 24) >> 28),
        float((p << 20) >> 28),
        float((p << 16) >> 28)};
    wb = float4{
        float((p << 12) >> 28),
        float((p << 8) >> 28),
        float((p << 4) >> 28),
        float(p >> 28)};
}

__host__ __device__ inline float dot_f4_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

template<bool NonTemporal>
__host__ __device__ inline uint4 load_codes(const uint4 *p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NonTemporal) {
        using Words = std::uint32_t __attribute__((ext_vector_type(4)));
        const Words v = __builtin_nontemporal_load(reinterpret_cast<const Words *>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    return *p;
}

// HIP keeps the reference FP32 dot tree and shares each activation across two rows.
template<int BM, bool NonTemporal = false>
__host__ __device__ inline void lane_dot_fp32(Projection v, unsigned row, unsigned k, unsigned lane,
                                              const float *x, float (&sum)[2][BM]) {
    const unsigned blocks = k / 32;
    const auto *codes = reinterpret_cast<const uint4 *>(v.weights) + size_t(row) * blocks;
    const auto *scales = reinterpret_cast<const std::uint16_t *>(v.weights + size_t(v.rows) * (k / 2))
                       + size_t(row) * (k / 64);
    for (unsigned j = lane; j < blocks; j += 32) {
        auto load_scale = [](const std::uint16_t *p) {
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (BM == 1) return __ldg(p);
#endif
            return *p;
        };
        const uint4 a = load_codes<NonTemporal || (BM == 1)>(codes + j);
        const uint4 b = load_codes<NonTemporal || (BM == 1)>(codes + blocks + j);
        const float da = numeric::f16_bits::f16_bits_to_f32(load_scale(scales + j / 2));
        const float db = numeric::f16_bits::f16_bits_to_f32(load_scale(scales + k / 64 + j / 2));
        float g[2][BM]{};
        auto word = [&](unsigned u, unsigned w, unsigned off) {
            float4 al, ah, bl, bh;
            decode_i4x8(u, al, ah);
            decode_i4x8(w, bl, bh);
#ifdef __HIPCC__
#pragma unroll
#endif
            for (int m = 0; m < BM; ++m) {
                const auto *p = reinterpret_cast<const float4 *>(x + size_t(m) * k) + j * 8 + off;
                const float4 lo = p[0], hi = p[1];
                g[0][m] += dot_f4_f4(al, lo) + dot_f4_f4(ah, hi);
                g[1][m] += dot_f4_f4(bl, lo) + dot_f4_f4(bh, hi);
            }
        };
        word(a.x, b.x, 0);
        word(a.y, b.y, 2);
        word(a.z, b.z, 4);
        word(a.w, b.w, 6);
#ifdef __HIPCC__
#pragma unroll
#endif
        for (int m = 0; m < BM; ++m) {
            sum[0][m] = fmaf(da, g[0][m], sum[0][m]);
            sum[1][m] = fmaf(db, g[1][m], sum[1][m]);
        }
    }
}
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
template<int BM>
__global__ void paired(const Views views, const float *x, unsigned k) {
    static_assert(BM == 1 || BM == 4);
#ifndef __HIPCC__
    extern __shared__ __half s_xh[];
    cuda_load_x_to_half_smem<BM>(x, s_xh, k);
#endif
    unsigned row = blockIdx.x * 16 + (threadIdx.x / 32) * 2;
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const auto v = views.proj[i];
        if (row < v.rows) {
            float sum[2][BM]{};
#ifdef __HIPCC__
            lane_dot_fp32<BM>(v, row, k, lane, x, sum);
#else
            lane_dot<BM>(v, row, k, lane, reinterpret_cast<const __half2 *>(s_xh), sum, HalfFma{});
#endif
#pragma unroll
            for (int m = 0; m < BM; ++m) {
#pragma unroll
                for (unsigned r = 0; r < 2; ++r) {
                    const float y = act_q8_1::warp_sum32(sum[r][m]);
                    if (!lane) v.out[size_t(m) * v.rows + row + r] = y;
                }
            }
            return;
        }
        row -= v.rows;
    }
}
#endif

} // namespace strix::core::iu4_gdp6
