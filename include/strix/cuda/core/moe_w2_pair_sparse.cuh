#pragma once

#include <strix/moe/w2_pair_block.cuh>
#include <bit>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <strix/weight/formats/scalar_float.hpp>
#endif

namespace strix::moe::cuda {

#if defined(__CUDACC__)
#define STRIX_PAIR_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_PAIR_INLINE inline
#endif

// Lane i votes for activation i. Fold the two halves onto B17 byte indices.
template<unsigned M>
STRIX_PAIR_INLINE unsigned pair_mask(unsigned votes, unsigned cutoff = 12) {
    static_assert(M > 0);
    const unsigned mask = (votes | (votes >> 16)) & 0xffffU;
#if defined(__CUDA_ARCH__)
    const unsigned count = unsigned(__popc(mask));
#else
    const unsigned count = unsigned(std::popcount(mask));
#endif
    return w2_pair_dense<M>(count, cutoff) ? 0xffffU : mask;
}
#undef STRIX_PAIR_INLINE

#if defined(__CUDACC__)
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

// One expert, packed with pack_w2_pairs. Each warp owns 32 adjacent outputs.
// Even tail lanes must participate in every ballot. No dynamic shared memory.
template<unsigned M, bool Routed = false>
__global__ void w2_pair_sparse_kernel(const std::uint8_t* codes, const std::uint8_t* exps,
                                     const float* x, float* y, std::size_t mid,
                                     std::size_t width, unsigned cutoff = 12,
                                     const unsigned* ids = nullptr) {
    if constexpr (Routed) {
        // Device-selected expert per slot. Keep the compact path's reduction tree.
        constexpr unsigned lanes = 16;
        const unsigned slot = blockIdx.y;
        x += std::size_t(slot) * mid;
        __shared__ unsigned live_pairs[128];
        const unsigned blocks = unsigned(mid / 32);
        for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) {
            const unsigned mask = w2_pair_mask<1>(x + b*32, mid);
            live_pairs[b] = __popc(mask) > int(cutoff) ? 0xffffU : mask;
        }
        __shared__ __half2 staged[128 * 17];
        for (unsigned k = threadIdx.x; k < blocks*16; k += blockDim.x) {
            const unsigned pos = k/16*32 + k%16;
            staged[k/16*17 + k%16] = __float22half2_rn(make_float2(x[pos], x[pos+16]));
        }
        __syncthreads();
        const unsigned lane_id = threadIdx.x % lanes;
        const auto row = (std::size_t(blockIdx.x)*blockDim.x + threadIdx.x) / lanes;
        if (row >= width) return;
        const auto base = (std::size_t(ids[slot])*width + row)*blocks;
        float acc = 0.f;
        for (unsigned b = lane_id; b < blocks; b += lanes) {
            const unsigned mask = live_pairs[b];
            if (!mask) continue;
            std::uint32_t words[4];
            const auto scale = w2_pair_detail::load_pairs(
                reinterpret_cast<std::uint8_t*>(words), codes, exps, base+b, mask);
            acc += pair_dot_ih2(words, weight::scalar_float::e8m0(scale), staged + b*17);
        }
        for (unsigned offset = lanes/2; offset; offset >>= 1)
            acc += __shfl_xor_sync(0xffffffffU, acc, offset, 16);
        if (!lane_id) y[std::size_t(slot)*width + row] = acc;
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const auto r = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float sum[M] = {};
    for (std::size_t b = 0; b < mid / 32; ++b) {
        const float* a = x + b * 32;
        bool live = false;
#pragma unroll
        for (unsigned m = 0; m < M; ++m)
            live |= a[m * mid + lane] != 0.f;
        const unsigned mask = pair_mask<M>(__ballot_sync(0xffffffffU, live), cutoff);
        if (!mask || r >= width) continue;
        const auto* p = codes + b * 16 * width + r;
        const auto e = exps[b * width + r];
        if (mask == 0xffffU)
            w2_pair_detail::block<M, true>(p, width, e, a, mid, mask, sum);
        else
            w2_pair_detail::block<M, false>(p, width, e, a, mid, mask, sum);
    }
    if (r < width)
        for (unsigned m = 0; m < M; ++m) y[m * width + r] = sum[m];
}

// False retains the incumbent. Once submitted, check status and never replay.
template<unsigned M, bool Routed = false>
inline bool try_launch_w2_pair_sparse(const std::uint8_t* codes, const std::uint8_t* exps,
                                      const float* x, float* y, unsigned mid, unsigned width,
                                      cudaStream_t stream, cudaError_t& status, unsigned cutoff = 12,
                                      const unsigned* ids = nullptr, unsigned slots = 1) {
    constexpr unsigned threads = 128;
    if (!use_w2_pair_sparse() || !codes || (!Routed && !exps) || !x || !y || !mid || mid % 32U ||
        !width || cutoff > 16) return false;
    if (Routed && (M != 1 || !ids || mid > 4096 || width % 32 || !slots || slots > 65535)) return false;
    constexpr unsigned rows = Routed ? threads / 16 : threads;
    const unsigned tiles = 1U + (width - 1U) / rows;
    w2_pair_sparse_kernel<M, Routed><<<dim3(tiles, Routed ? slots : 1), threads, 0, stream>>>(codes, exps, x, y, mid, width, cutoff, ids);
    status = cudaGetLastError();
    return true;
}
#endif
} // namespace strix::moe::cuda
