#pragma once

#include <strix/moe/w2_pair_block.cuh>

namespace strix::moe {
#if defined(__HIPCC__) || defined(__CUDACC__)
// One expert per launch, 1D grid. Supply mid/32 unsigned masks in dynamic LDS.
// Each output tile builds its own union once, shared by all output lanes.
template<unsigned M>
__global__ void w2_pair_sparse_kernel(const std::uint8_t* codes, const std::uint8_t* exps,
                                     const float* x, float* y, std::size_t mid,
                                     std::size_t width, unsigned cutoff = 12) {
    extern __shared__ unsigned masks[];
    for (std::size_t b = threadIdx.x; b < mid/32; b += blockDim.x)
        masks[b] = w2_pair_mask<M>(x + b*32, mid, cutoff);
    __syncthreads();
    const auto r = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (r >= width) return;
    float sum[M] = {};
    for (std::size_t b = 0; b < mid/32; ++b) {
        const unsigned mask = masks[b];
        if (!mask) continue;
        const auto* p = codes + b*16*width + r;
        const auto e = exps[b*width+r];
        if (mask == 0xffffU)
            w2_pair_detail::block<M,true>(p,width,e,x+b*32,mid,mask,sum);
        else
            w2_pair_detail::block<M,false>(p,width,e,x+b*32,mid,mask,sum);
    }
    for (unsigned m = 0; m < M; ++m) y[m*width+r] = sum[m];
}
#endif
#if defined(__HIPCC__)
// False means the caller should retain the incumbent route. A submitted
// launch reports its HIP status separately and must never be replayed on error.
template<unsigned M>
inline bool try_launch_w2_pair_sparse(const std::uint8_t* codes, const std::uint8_t* exps,
                                      const float* x, float* y, unsigned mid, unsigned width,
                                      std::size_t available_lds, hipStream_t stream,
                                      hipError_t& status, unsigned cutoff = 12) {
    constexpr unsigned threads = 128;
    const auto scratch = (mid / 32U) * sizeof(unsigned);
    if (!use_w2_pair_sparse() || !codes || !exps || !x || !y || !mid || mid % 32U ||
        !width || cutoff > 16 || scratch > available_lds)
        return false;
    const unsigned tiles = 1U + (width - 1U) / threads;
    w2_pair_sparse_kernel<M><<<tiles, threads, scratch, stream>>>(
        codes, exps, x, y, mid, width, cutoff);
    status = hipGetLastError();
    return true;
}
#endif
} // namespace strix::moe
