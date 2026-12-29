#pragma once

#include <strix/moe/w2_pair_packed.cuh>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#include <strix/weight/formats/scalar_float.hpp>

namespace strix::moe::cuda {
__device__ __forceinline__ float pair_dot_ih2(const std::uint32_t* d, float scale, const __half2* x2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2 acc0 = __float2half2_rn(0.f);
    __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned h0, h1, h2, h3;
        asm("{ .reg .b8 b0, b1, b2, b3;\n"
            "  mov.b32 {b0, b1, b2, b3}, %4;\n"
            "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
            "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
            "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
            "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
            : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(d[i]));
        acc0 = __hfma2(*reinterpret_cast<const __half2 *>(&h0), x2[i * 4 + 0], acc0);
        acc1 = __hfma2(*reinterpret_cast<const __half2 *>(&h1), x2[i * 4 + 1], acc1);
        acc0 = __hfma2(*reinterpret_cast<const __half2 *>(&h2), x2[i * 4 + 2], acc0);
        acc1 = __hfma2(*reinterpret_cast<const __half2 *>(&h3), x2[i * 4 + 3], acc1);
    }
    const float2 af = __half22float2(__hadd2(acc0, acc1));
    return (af.x + af.y) * scale;
#else
    (void)d; (void)scale; (void)x2;
    return 0.f;
#endif
}

__device__ __forceinline__ void packed_down(const std::uint8_t* codes, const std::uint8_t* exps,
                                            const float* x, float* y, unsigned mid,
                                            unsigned width, const unsigned* ids) {
    // Device-selected expert per slot. Keep the compact path's reduction tree.
    constexpr unsigned lanes = 16;
    const unsigned slot = blockIdx.y;
    x += std::size_t(slot) * mid;
    __shared__ unsigned live_pairs[128];
    const unsigned blocks = unsigned(mid / 32);
    for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) {
        live_pairs[b] = w2_pair_mask<1>(x + b*32, mid);
    }
    __shared__ __half2 staged[128 * 17];
    for (unsigned k = threadIdx.x; k < blocks*16; k += blockDim.x) {
        const unsigned pos = k/16*32 + k%16;
        staged[k/16*17 + k%16] = __float22half2_rn(make_float2(x[pos], x[pos+16]));
    }
    __syncthreads();
    const unsigned lane_id = threadIdx.x / 32;
    const unsigned row = blockIdx.x * 32 + threadIdx.x % 32;
    const auto base = std::size_t(ids[slot]) * blocks;
    float acc = 0.f;
    for (unsigned b = lane_id; b < blocks; b += lanes) {
        const unsigned mask = live_pairs[b];
        if (!mask) continue;
        const auto* pair = codes + (base + b) * 16 * width + row;
        const auto scale = exps[(base + b) * width + row];
        std::uint32_t words[4];
        w2_pair_detail::load_pairs(reinterpret_cast<std::uint8_t*>(words), pair, width, mask);
        acc += pair_dot_ih2(words, weight::scalar_float::e8m0(scale), staged + b*17);
    }
    w2_pair_detail::store_partial<lanes>(acc, y + std::size_t(slot)*width + blockIdx.x*32);
}
} // namespace strix::moe::cuda
#endif
