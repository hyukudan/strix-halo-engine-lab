#pragma once

#include <strix/moe/w2_pair_packed.cuh>
#if defined(__CUDACC__)
#include <cuda_fp16.h>

namespace strix::moe::cuda {
// Pack adjacent rows into half2. Keep the two B17 halves and even/odd
// chains independent until the original FP16 add followed by FP32 add.
struct PairDotHalf {
    float xl;
    __half2 sums[2][2][2]{};

    static __device__ __forceinline__ unsigned vote(float x) {
        return __ballot_sync(0xffffffffU, x != 0.f);
    }

    __device__ __forceinline__ void add(unsigned t, unsigned codes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        const __half2 x = __float2half2_rn(__shfl_sync(0xffffffffU, xl, t));
#pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            const unsigned rows = codes >> (16*r);
            const unsigned pair = (rows & 15U) | ((rows >> 4) & 240U);
            unsigned h;
            asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %1;"
                " cvt.rn.f16x2.e2m1x2 %0, b0; }" : "=r"(h) : "r"(pair));
            auto& v = sums[t/16][t%2][r];
            v = __hfma2(__halves2half2(__ushort_as_half(static_cast<unsigned short>(h)),
                                       __ushort_as_half(static_cast<unsigned short>(h >> 16))), x, v);
        }
#else
        (void)t;
        (void)codes;
#endif
    }

    __device__ __forceinline__ float result(unsigned i) const {
        float sum[2];
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const auto v = __hadd2(sums[h][0][i/2], sums[h][1][i/2]);
            sum[h] = i%2 ? __high2float(v) : __low2float(v);
        }
        return sum[0] + sum[1];
    }
};

template<class... Route>
__device__ __forceinline__ void packed_down(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids, Route... route) {
    w2_pair_detail::routed_four<PairDotHalf, 1>(codes, exps, x, y, mid, width, ids, route...);
}
} // namespace strix::moe::cuda
#endif
