#pragma once

#include "strix/moe/bitplane_w1.hpp"

#if defined(__CUDACC__)
#include <climits>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace strix::moe {

// One independent 32-element dot per thread. Word bit i corresponds to
// element i (bits 2i and 2i+1 for fine), matching the host bytes on CUDA.
struct BitplaneW1Planes {
    std::uint32_t* sign_b3;
    std::uint32_t* coarse_b2;
    std::uint64_t* fine_b1b0;
};

namespace bitplane_w1_detail {

// Keep sequential FP32 endpoint dots, including the rounding between
// product and addition. A warp reduction or FMA changes boundary decisions.
__device__ inline BitplaneW1Bound block_bound(unsigned sign, unsigned coarse,
                                             std::uint8_t exponent, const float* x) {
    if (exponent == 255) return {0.f, CUDART_INF_F};
    const float scale = __uint_as_float(exponent ? unsigned(exponent) << 23 : 0x00400000U);
    float y = 0.f, lo = 0.f, hi = 0.f;
    for (unsigned i = 0; i < kMxfp4BlockElements; ++i) {
        const bool large = (coarse >> i) & 1U;
        const float mag = large ? kE2m1MidB2One : kE2m1MidB2Zero;
        const float mid = ((sign >> i) & 1U) ? -mag : mag;
        const float delta = copysignf(large ? kE2m1RadB2One : kE2m1RadB2Zero, x[i]);
        y = __fadd_rn(y, __fmul_rn(__fmul_rn(mid, scale), x[i]));
        lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(mid - delta, scale), x[i]));
        hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(mid + delta, scale), x[i]));
    }
    if (!isfinite(y) || !isfinite(lo) || !isfinite(hi)) return {0.f, CUDART_INF_F};
    float err = fmaxf(hi - y, y - lo);
    if (y + err < hi || y - err > lo) err = nextafterf(err, CUDART_INF_F);
    return {y, err};
}

static __global__ void split_and_bound(const std::uint8_t* codes, const std::uint8_t* scales,
                                       const float* x, const float* tau, BitplaneW1Planes planes,
                                       BitplaneW1Bound* bounds, std::uint8_t* skip,
                                       std::size_t count, float conf) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    unsigned sign = 0, coarse = 0;
    std::uint64_t fine = 0;
    #pragma unroll
    for (unsigned i = 0; i < kMxfp4BlockElements; ++i) {
        const unsigned nib = codes[b * kMxfp4CodeBytesPerBlock + i / 2] >> (4 * (i % 2));
        sign |= ((nib >> 3) & 1U) << i;
        coarse |= ((nib >> 2) & 1U) << i;
        fine |= std::uint64_t(nib & 3U) << (2 * i);
    }
    planes.sign_b3[b] = sign;
    planes.coarse_b2[b] = coarse;
    planes.fine_b1b0[b] = fine;
    const auto bound = block_bound(sign, coarse, scales[b], x + b * kMxfp4BlockElements);
    bounds[b] = bound;
    skip[b] = isfinite(bound.err_bound) &&
              __fadd_rn(bound.y_coarse, __fmul_rn(conf, bound.err_bound)) <= tau[b];
}

} // namespace bitplane_w1_detail

// Device arrays contain count entries each, except codes (16 bytes/block)
// and x (32 floats/block). Use gradual underflow for host parity.
[[nodiscard]] inline cudaError_t launch_bitplane_w1(
    const std::uint8_t* codes, const std::uint8_t* scales, const float* x, const float* tau,
    BitplaneW1Planes planes, BitplaneW1Bound* bounds, std::uint8_t* skip, std::size_t count,
    float conf = kBitplaneConfExact, cudaStream_t stream = nullptr) {
    constexpr unsigned threads = 128;
    if (!count) return cudaSuccess;
    if (!codes || !scales || !x || !tau || !planes.sign_b3 || !planes.coarse_b2 ||
        !planes.fine_b1b0 || !bounds || !skip || count > std::size_t(INT_MAX) * threads ||
        (conf != kBitplaneConfExact && conf != kBitplaneConfFast))
        return cudaErrorInvalidValue;
    const auto grid = static_cast<unsigned>((count - 1) / threads + 1);
    bitplane_w1_detail::split_and_bound<<<grid, threads, 0, stream>>>(
        codes, scales, x, tau, planes, bounds, skip, count, conf);
    return cudaGetLastError();
}

} // namespace strix::moe
#endif
