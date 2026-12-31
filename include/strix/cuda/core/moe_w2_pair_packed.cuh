#pragma once

#include <strix/moe/w2_pair_packed.cuh>
#if defined(__CUDACC__)
#include <cuda_fp16.h>

namespace strix::moe::cuda {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Generic compute_120 PTX cannot encode the architecture-specific FP4 conversion.
// Preserve both signs of zero and the E2M1 subnormal (0.5) in the FP16 bits.
__device__ __forceinline__ unsigned e2m1_half_bits(unsigned code) {
    constexpr unsigned magnitude[] = {0, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600};
    return ((code & 8U) << 12) | magnitude[code & 7U];
}

__device__ __forceinline__ unsigned e2m1_pair_bits(unsigned byte) {
    return e2m1_half_bits(byte) | (e2m1_half_bits(byte >> 4) << 16);
}

__device__ __forceinline__ void unpack_e2m1x8(unsigned word, unsigned& h0, unsigned& h1,
                                             unsigned& h2, unsigned& h3) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(word));
#else
    h0 = e2m1_pair_bits(word);
    h1 = e2m1_pair_bits(word >> 8);
    h2 = e2m1_pair_bits(word >> 16);
    h3 = e2m1_pair_bits(word >> 24);
#endif
}

// Single-row B17 and SoA dots share the even/odd FP16 reduction order.
__device__ __forceinline__ float pair_dot_ih2(const std::uint32_t* d, float scale, const __half2* x2) {
    __half2 acc0 = __float2half2_rn(0.f);
    __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned h0, h1, h2, h3;
        unpack_e2m1x8(d[i], h0, h1, h2, h3);
        acc0 = __hfma2(*reinterpret_cast<const __half2 *>(&h0), x2[i * 4 + 0], acc0);
        acc1 = __hfma2(*reinterpret_cast<const __half2 *>(&h1), x2[i * 4 + 1], acc1);
        acc0 = __hfma2(*reinterpret_cast<const __half2 *>(&h2), x2[i * 4 + 2], acc0);
        acc1 = __hfma2(*reinterpret_cast<const __half2 *>(&h3), x2[i * 4 + 3], acc1);
    }
    const float2 af = __half22float2(__hadd2(acc0, acc1));
    return (af.x + af.y) * scale;
}
#endif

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
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            unsigned h;
            asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %1;"
                " cvt.rn.f16x2.e2m1x2 %0, b0; }" : "=r"(h) : "r"(pair));
#else
            const unsigned h = e2m1_pair_bits(pair);
#endif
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
