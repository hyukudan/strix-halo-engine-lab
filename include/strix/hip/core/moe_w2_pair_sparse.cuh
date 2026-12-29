#pragma once

#if defined(__HIPCC__)
#include <strix/moe/sparse_w2_hip.cuh>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <strix/moe/w2_pair_sparse.hpp>
#include <strix/env_flags.hpp>

namespace strix::moe {

// Bind only after packing. Rows are compacted by expert, x[M][mid], y[M][width].
inline bool use_w2_pair_sparse() { return envcfg::nano_w2_pair_sparse(); }

namespace w2_pair_detail {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_W2_INLINE __device__ __forceinline__
#else
#define STRIX_W2_INLINE inline
#endif

STRIX_W2_INLINE float value(std::uint8_t code) {
#if defined(__HIPCC__)
    return sparse_w2_hip_detail::decode_e2m1(code);
#elif defined(__CUDACC__)
    const float v = float((0xc8643210U >> ((code & 7U) * 4)) & 15U) * .5f;
    return code & 8U ? -v : v;
#else
    return e2m1_nibble_to_fp32(code);
#endif
}

// Preserve the dense dot32 order: four lows, four highs, scale once.
// Accumulators start at positive zero. Packed scales are finite.
template<unsigned M, bool Dense>
STRIX_W2_INLINE void block(const std::uint8_t* codes, std::size_t width,
                           std::uint8_t exponent, const float* x, std::size_t mid,
                           unsigned mask, float (&sum)[M]) {
    float dot[M] = {};
    for (unsigned q = 0; q < 16; q += 4) {
        std::uint8_t bytes[4] = {};
        for (unsigned j = 0; j < 4; ++j)
            if (Dense || (mask & (1U << (q+j))))
                bytes[j] = codes[(q+j)*width];
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned j = 0; j < 4; ++j) {
                if (!Dense && !(mask & (1U << (q+j)))) continue;
                const float w = value(static_cast<std::uint8_t>(bytes[j] >> (4*half)));
                for (unsigned m = 0; m < M; ++m)
                    dot[m] = fmaf(w, x[m*mid + half*16 + q+j], dot[m]);
            }
        }
    }
#if defined(__HIPCC__)
    const float scale = sparse_w2_hip_detail::decode_e8m0(exponent);
#elif defined(__CUDACC__)
    const float scale = __uint_as_float(exponent ? unsigned(exponent) << 23 : 0x00400000U);
#else
    const float scale = e8m0_to_fp32(exponent);
#endif
    for (unsigned m = 0; m < M; ++m) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        sum[m] += __fmul_rn(dot[m], scale);
#else
        const volatile float scaled = dot[m] * scale;
        sum[m] += scaled;
#endif
    }
}
#undef STRIX_W2_INLINE
} // namespace w2_pair_detail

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
