#pragma once

#include <strix/cuda/core/moe_w2_pair_packed.cuh>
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
// Non-routed only. One expert, packed with pack_w2_pairs. Each warp owns 32 adjacent outputs.
// Even tail lanes must participate in every ballot. No dynamic shared memory.
template<unsigned M, bool Routed = false>
__global__ void w2_pair_sparse_kernel(const std::uint8_t* codes, const std::uint8_t* exps,
                                     const float* x, float* y, std::size_t mid,
                                     std::size_t width, unsigned cutoff = 12,
                                     const unsigned* ids = nullptr) {
    if constexpr (Routed) {
        packed_down(codes, exps, x, y, unsigned(mid), unsigned(width), ids);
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
    constexpr unsigned threads = Routed ? 32 * w2_pair_detail::waves : 128;
    if (!use_w2_pair_sparse() || !codes || !exps || !x || !y || !mid || mid % 32U ||
        !width || cutoff > 16) return false;
    if (Routed && (M != 1 || !ids || mid > 4096 ||
                   !w2_pair_detail::aligned_tile(codes, exps, width) || !slots || slots > 65535)) return false;
    constexpr unsigned rows = Routed ? w2_pair_detail::tile_rows : threads;
    const unsigned tiles = 1U + (width - 1U) / rows;
    w2_pair_sparse_kernel<M, Routed><<<dim3(tiles, Routed ? slots : 1), threads, 0, stream>>>(codes, exps, x, y, mid, width, cutoff, ids);
    status = cudaGetLastError();
    return true;
}
#endif
} // namespace strix::moe::cuda
