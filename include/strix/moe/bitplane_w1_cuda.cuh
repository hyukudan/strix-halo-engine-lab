#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "strix/moe/bitplane_w1.hpp"

namespace strix::moe {

// Word bit i corresponds to element i (bits 2i and 2i+1 for fine),
// matching the little-endian host byte layout in Mxfp4BitplaneBlock.
struct BitplaneW1Planes {
    std::uint32_t* sign_b3 = nullptr;
    std::uint32_t* coarse_b2 = nullptr;
    std::uint64_t* fine_b1b0 = nullptr;
};

struct BitplaneW1ConstPlanes {
    const std::uint32_t* sign_b3 = nullptr;
    const std::uint32_t* coarse_b2 = nullptr;
    const std::uint64_t* fine_b1b0 = nullptr;

    constexpr BitplaneW1ConstPlanes() = default;
    constexpr BitplaneW1ConstPlanes(const std::uint32_t* s,
                                    const std::uint32_t* c,
                                    const std::uint64_t* f) noexcept
        : sign_b3(s), coarse_b2(c), fine_b1b0(f) {}
    constexpr BitplaneW1ConstPlanes(const BitplaneW1Planes& p) noexcept
        : sign_b3(p.sign_b3), coarse_b2(p.coarse_b2), fine_b1b0(p.fine_b1b0) {}
};

// ---------------------------------------------------------------------------
// Load-time MXFP4_SOA -> 3-plane bitplane split (zero extra VRAM overhead)
// ---------------------------------------------------------------------------
// Given an MXFP4_SOA W1 expert tensor of shape [num_experts, rows, cols]
// (cols % 32 == 0, blocks_per_row = cols / 32, total_blocks = E * rows * blocks_per_row):
//   - Input codes plane:  total_blocks * 16 B packed E2M1 nibbles
//   - Input scales plane: total_blocks *  1 B E8M0 exponents (reused verbatim)
//   - Output bit-planes:  sign_b3   [total_blocks] x 4 B  (uint32_t)
//                         coarse_b2 [total_blocks] x 4 B  (uint32_t)
//                         fine_b1b0 [total_blocks] x 8 B  (uint64_t)
//   Total plane bytes = (4 + 4 + 8) * total_blocks == codes_bytes (0 B VRAM overhead).
//
// Two load-time paths:
//   1. Host split before H2D copy:
//        split_mxfp4_soa_to_bitplanes_host(soa_codes, total_blocks, host_planes);
//        // cudaMemcpyAsync each plane + soa_scales to device.
//   2. Device split after uploading raw MXFP4_SOA codes:
//        launch_bitplane_w1_split(d_soa_codes, d_planes, total_blocks, stream);
//        // Free temporary d_soa_codes once stream completes.
// ---------------------------------------------------------------------------
inline void split_mxfp4_soa_to_bitplanes_host(const std::uint8_t* codes,
                                              std::size_t total_blocks,
                                              BitplaneW1Planes planes) noexcept {
    if (total_blocks == 0U || !codes || !planes.sign_b3 || !planes.coarse_b2 || !planes.fine_b1b0) {
        return;
    }
    for (std::size_t b = 0U; b < total_blocks; ++b) {
        const std::uint8_t* blk = codes + b * kMxfp4CodeBytesPerBlock;
        std::uint32_t sign = 0U;
        std::uint32_t coarse = 0U;
        std::uint64_t fine = 0ULL;
        for (unsigned i = 0U; i < kMxfp4BlockElements; ++i) {
            const unsigned nib = (blk[i >> 1U] >> (4U * (i & 1U))) & 0x0FU;
            sign |= ((nib >> 3U) & 1U) << i;
            coarse |= ((nib >> 2U) & 1U) << i;
            fine |= std::uint64_t(nib & 3U) << (2U * i);
        }
        planes.sign_b3[b] = sign;
        planes.coarse_b2[b] = coarse;
        planes.fine_b1b0[b] = fine;
    }
}

#if defined(__CUDACC__)
#include <climits>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace bitplane_w1_detail {

__device__ __forceinline__ float decode_e8m0(std::uint8_t exponent) {
    if (exponent == 0xFFU) return CUDART_NAN_F;
    return __uint_as_float(exponent ? (static_cast<unsigned>(exponent) << 23U) : 0x00400000U);
}

// Branchless exact E2M1 decode from split bit-planes:
//   b2 == 0 -> {0.0, 0.5, 1.0, 1.5}
//   b2 == 1 -> {2.0, 3.0, 4.0, 6.0}
__device__ __forceinline__ float decode_e2m1_planes(bool neg, bool large, unsigned f2) {
    const float f = static_cast<float>(f2);
    const float mag = large ? ((f2 == 3U) ? 6.0F : (2.0F + f)) : (0.5F * f);
    return neg ? -mag : mag;
}

// Device counterpart of host bitplane_w1_should_skip(y_coarse, err_bound, tau, c_conf).
__device__ __forceinline__ bool should_skip_device(float y_coarse, float err_bound,
                                                   float tau, float c_conf) {
    return err_bound >= 0.0F && isfinite(err_bound) &&
           __fadd_rn(y_coarse, __fmul_rn(c_conf, err_bound)) <= tau;
}

__device__ __forceinline__ float warp_sum_rn(float v) {
    #pragma unroll
    for (unsigned offset = 16U; offset > 0U; offset >>= 1U) {
        v = __fadd_rn(v, __shfl_down_sync(0xffffffffU, v, offset));
    }
    return v;
}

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

// Device load-time splitter: packed 16B MXFP4_SOA blocks -> 3 bit-planes.
static __global__ void split_planes_kernel(const std::uint8_t* __restrict__ codes,
                                           BitplaneW1Planes planes,
                                           std::size_t total_blocks) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const std::uint8_t* blk = codes + b * kMxfp4CodeBytesPerBlock;
    unsigned sign = 0U;
    unsigned coarse = 0U;
    std::uint64_t fine = 0ULL;
    #pragma unroll
    for (unsigned i = 0U; i < kMxfp4BlockElements; ++i) {
        const unsigned nib = (blk[i >> 1U] >> (4U * (i & 1U))) & 0x0FU;
        sign |= ((nib >> 3U) & 1U) << i;
        coarse |= ((nib >> 2U) & 1U) << i;
        fine |= std::uint64_t(nib & 3U) << (2U * i);
    }
    planes.sign_b3[b] = sign;
    planes.coarse_b2[b] = coarse;
    planes.fine_b1b0[b] = fine;
}

// Batched W1 expert early-exit GEMV kernel (1 warp per (slot, row)).
// Stage 1 streams ONLY sign_b3, coarse_b2, scales, and x to compute the exact
// coarse dot product and monotone interval endpoints [lo, hi] in the exact same
// lane/warp reduction order as Stage 2. Whenever should_skip_device holds, the
// warp returns immediately without ever fetching fine_b1b0 (50% code BW saved).
template <unsigned WarpsPerBlock = 4U, bool ApplyRelu2 = false>
__global__ void bitplane_w1_batch_kernel(
    const std::uint32_t* __restrict__ sign_b3,
    const std::uint32_t* __restrict__ coarse_b2,
    const std::uint64_t* __restrict__ fine_b1b0,
    const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned* __restrict__ expert_ids,
    std::uint8_t* __restrict__ skip_out,
    const float* __restrict__ tau_arr,
    unsigned rows,
    unsigned cols,
    unsigned blocks_per_row,
    unsigned num_experts,
    float tau_scalar,
    float conf) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned row = blockIdx.x * WarpsPerBlock + warp;
    if (row >= rows) return;

    const unsigned slot = blockIdx.y;
    const unsigned expert = expert_ids ? __ldg(expert_ids + slot) : slot;
    const std::size_t out_idx = std::size_t(slot) * rows + row;
    if (expert_ids && expert >= num_experts) {
        if (lane == 0U) {
            out[out_idx] = 0.0F;
            if (skip_out) skip_out[out_idx] = 1U;
        }
        return;
    }

    const std::size_t row_blk_base = (std::size_t(expert) * rows + row) * blocks_per_row;
    const std::uint32_t* __restrict__ row_sign = sign_b3 + row_blk_base;
    const std::uint32_t* __restrict__ row_coarse = coarse_b2 + row_blk_base;
    const std::uint8_t* __restrict__ row_scales = scales + row_blk_base;
    const float* __restrict__ slot_x = x + std::size_t(slot) * cols;

    // Stage 1: coarse pass (sign_b3 + coarse_b2 + scales only; fine_b1b0 untouched).
    float y_lane = 0.0F;
    float lo_lane = 0.0F;
    float hi_lane = 0.0F;

    for (unsigned b_base = 0U; b_base < blocks_per_row; b_base += 32U) {
        const unsigned chunk_len =
            (blocks_per_row - b_base < 32U) ? (blocks_per_row - b_base) : 32U;
        const bool valid_blk = lane < chunk_len;
        const std::uint32_t sign_chunk = valid_blk ? __ldg(row_sign + b_base + lane) : 0U;
        const std::uint32_t coarse_chunk = valid_blk ? __ldg(row_coarse + b_base + lane) : 0U;
        const unsigned scale_chunk =
            valid_blk ? static_cast<unsigned>(__ldg(row_scales + b_base + lane)) : 127U;

        const float* x_chunk = slot_x + std::size_t(b_base) * kMxfp4BlockElements + lane;

        for (unsigned k = 0U; k < chunk_len; ++k) {
            const std::uint32_t sign_w = __shfl_sync(0xffffffffU, sign_chunk, k);
            const std::uint32_t coarse_w = __shfl_sync(0xffffffffU, coarse_chunk, k);
            const unsigned exp_u = __shfl_sync(0xffffffffU, scale_chunk, k);

            const float scale = decode_e8m0(static_cast<std::uint8_t>(exp_u));
            const float sx = __fmul_rn(scale, __ldg(x_chunk + std::size_t(k) * kMxfp4BlockElements));

            const bool large = ((coarse_w >> lane) & 1U) != 0U;
            const bool neg = ((sign_w >> lane) & 1U) != 0U;
            const float mag = large ? kE2m1MidB2One : kE2m1MidB2Zero;
            const float mid = neg ? -mag : mag;
            const float rad = large ? kE2m1RadB2One : kE2m1RadB2Zero;
            const float delta = copysignf(rad, sx);

            y_lane = fmaf(mid, sx, y_lane);
            lo_lane = fmaf(mid - delta, sx, lo_lane);
            hi_lane = fmaf(mid + delta, sx, hi_lane);
        }
    }

    const float y_coarse = warp_sum_rn(y_lane);
    const float lo = warp_sum_rn(lo_lane);
    const float hi = warp_sum_rn(hi_lane);

    int skip_flag = 0;
    if (lane == 0U) {
        float err_bound = CUDART_INF_F;
        if (isfinite(y_coarse) && isfinite(lo) && isfinite(hi)) {
            err_bound = fmaxf(hi - y_coarse, y_coarse - lo);
            if (y_coarse + err_bound < hi || y_coarse - err_bound > lo) {
                err_bound = nextafterf(err_bound, CUDART_INF_F);
            }
        }
        const float row_tau = tau_arr ? __ldg(tau_arr + out_idx) : tau_scalar;
        skip_flag = should_skip_device(y_coarse, err_bound, row_tau, conf) ? 1 : 0;
    }

    if (__shfl_sync(0xffffffffU, skip_flag, 0) != 0) {
        if (lane == 0U) {
            out[out_idx] = 0.0F;
            if (skip_out) skip_out[out_idx] = 1U;
        }
        return;
    }

    // Stage 2: exact fine pass (fetches fine_b1b0; sign/coarse/scales/x are L1-hot).
    const std::uint64_t* __restrict__ row_fine = fine_b1b0 + row_blk_base;
    const unsigned fine_shift = (lane & 15U) * 2U;
    float exact_lane = 0.0F;

    for (unsigned b_base = 0U; b_base < blocks_per_row; b_base += 32U) {
        const unsigned chunk_len =
            (blocks_per_row - b_base < 32U) ? (blocks_per_row - b_base) : 32U;
        const bool valid_blk = lane < chunk_len;
        const std::uint32_t sign_chunk = valid_blk ? __ldg(row_sign + b_base + lane) : 0U;
        const std::uint32_t coarse_chunk = valid_blk ? __ldg(row_coarse + b_base + lane) : 0U;
        const std::uint64_t fine_chunk = valid_blk ? __ldg(row_fine + b_base + lane) : 0ULL;
        const std::uint32_t fine_lo_chunk = static_cast<std::uint32_t>(fine_chunk);
        const std::uint32_t fine_hi_chunk = static_cast<std::uint32_t>(fine_chunk >> 32U);
        const unsigned scale_chunk =
            valid_blk ? static_cast<unsigned>(__ldg(row_scales + b_base + lane)) : 127U;

        const float* x_chunk = slot_x + std::size_t(b_base) * kMxfp4BlockElements + lane;

        for (unsigned k = 0U; k < chunk_len; ++k) {
            const std::uint32_t sign_w = __shfl_sync(0xffffffffU, sign_chunk, k);
            const std::uint32_t coarse_w = __shfl_sync(0xffffffffU, coarse_chunk, k);
            const std::uint32_t f_lo = __shfl_sync(0xffffffffU, fine_lo_chunk, k);
            const std::uint32_t f_hi = __shfl_sync(0xffffffffU, fine_hi_chunk, k);
            const unsigned exp_u = __shfl_sync(0xffffffffU, scale_chunk, k);

            const float scale = decode_e8m0(static_cast<std::uint8_t>(exp_u));
            const float sx = __fmul_rn(scale, __ldg(x_chunk + std::size_t(k) * kMxfp4BlockElements));

            const bool neg = ((sign_w >> lane) & 1U) != 0U;
            const bool large = ((coarse_w >> lane) & 1U) != 0U;
            const std::uint32_t f_word = (lane < 16U) ? f_lo : f_hi;
            const unsigned f2 = (f_word >> fine_shift) & 3U;

            exact_lane = fmaf(decode_e2m1_planes(neg, large, f2), sx, exact_lane);
        }
    }

    const float y_exact = warp_sum_rn(exact_lane);
    if (lane == 0U) {
        if constexpr (ApplyRelu2) {
            const float r = (y_exact > 0.0F) ? y_exact : 0.0F;
            out[out_idx] = r * r;
        } else {
            out[out_idx] = y_exact;
        }
        if (skip_out) skip_out[out_idx] = 0U;
    }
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

// Load-time device helper: split total_blocks packed 16B MXFP4_SOA blocks
// into separate (sign_b3, coarse_b2, fine_b1b0) planes on GPU.
[[nodiscard]] inline cudaError_t launch_bitplane_w1_split(
    const std::uint8_t* d_codes, BitplaneW1Planes planes, std::size_t total_blocks,
    cudaStream_t stream = nullptr) {
    constexpr unsigned kThreads = 128U;
    if (total_blocks == 0U) return cudaSuccess;
    if (!d_codes || !planes.sign_b3 || !planes.coarse_b2 || !planes.fine_b1b0 ||
        !mxfp4_is_aligned(planes.sign_b3, alignof(std::uint32_t)) ||
        !mxfp4_is_aligned(planes.coarse_b2, alignof(std::uint32_t)) ||
        !mxfp4_is_aligned(planes.fine_b1b0, alignof(std::uint64_t)) ||
        total_blocks > std::size_t(INT_MAX) * kThreads) {
        return cudaErrorInvalidValue;
    }
    const auto grid = static_cast<unsigned>((total_blocks - 1U) / kThreads + 1U);
    bitplane_w1_detail::split_planes_kernel<<<grid, kThreads, 0, stream>>>(
        d_codes, planes, total_blocks);
    return cudaGetLastError();
}

// Batched bitplane W1 expert early-exit GEMV:
//   For each slot in [0, slots) and row in [0, rows):
//     expert = d_expert_ids ? d_expert_ids[slot] : slot
//     1) Fetches sign_b3 + coarse_b2 + d_scales to compute coarse bound.
//     2) If bitplane_w1_should_skip(y_coarse, err_bound, row_tau, conf):
//          skips fine_b1b0, writes d_out[slot, row] = 0.0f (and d_skip = 1).
//     3) Otherwise fetches fine_b1b0, computes exact dot product y (or ReLU^2(y)
//        when apply_relu2 == true), writes d_out[slot, row] (and d_skip = 0).
//
// Requirements:
//   - slots in [1, 65535], rows > 0, cols > 0, cols % 32 == 0.
//   - planes.{sign_b3, coarse_b2, fine_b1b0} and d_scales are laid out as
//     [num_experts, rows, cols / 32] (contiguous per expert, row-major).
//   - If d_expert_ids != nullptr, num_experts must be > 0; slots with
//     expert_id >= num_experts safely write 0.0f (and d_skip = 1) without OOB reads.
//   - d_tau (optional [slots, rows]) overrides scalar tau when non-null.
//   - d_skip (optional [slots, rows]) records per-(slot, row) early-exit decisions.
[[nodiscard]] inline cudaError_t launch_bitplane_w1_batch(
    BitplaneW1ConstPlanes planes,
    const std::uint8_t* d_scales,
    const float* d_x,
    float* d_out,
    unsigned slots,
    unsigned rows,
    unsigned cols,
    float tau = 0.0F,
    float conf = kBitplaneConfExact,
    cudaStream_t stream = nullptr,
    const unsigned* d_expert_ids = nullptr,
    unsigned num_experts = 0U,
    std::uint8_t* d_skip = nullptr,
    const float* d_tau = nullptr,
    bool apply_relu2 = false) {
    if (!planes.sign_b3 || !planes.coarse_b2 || !planes.fine_b1b0 ||
        !d_scales || !d_x || !d_out ||
        !mxfp4_is_aligned(planes.sign_b3, alignof(std::uint32_t)) ||
        !mxfp4_is_aligned(planes.coarse_b2, alignof(std::uint32_t)) ||
        !mxfp4_is_aligned(planes.fine_b1b0, alignof(std::uint64_t)) ||
        slots == 0U || slots > 65535U ||
        rows == 0U || cols == 0U || (cols % kMxfp4BlockElements) != 0U ||
        (!d_tau && std::isnan(tau)) ||
        !(conf >= 0.0F && std::isfinite(conf)) ||
        (d_expert_ids != nullptr && num_experts == 0U)) {
        return cudaErrorInvalidValue;
    }

    constexpr unsigned kWarpsPerBlock = 4U;
    constexpr unsigned kThreadsPerBlock = kWarpsPerBlock * 32U;
    const unsigned blocks_per_row = cols / static_cast<unsigned>(kMxfp4BlockElements);
    const dim3 grid((rows - 1U) / kWarpsPerBlock + 1U, slots);

    if (apply_relu2) {
        bitplane_w1_detail::bitplane_w1_batch_kernel<kWarpsPerBlock, true>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                planes.sign_b3, planes.coarse_b2, planes.fine_b1b0,
                d_scales, d_x, d_out, d_expert_ids, d_skip, d_tau,
                rows, cols, blocks_per_row, num_experts, tau, conf);
    } else {
        bitplane_w1_detail::bitplane_w1_batch_kernel<kWarpsPerBlock, false>
            <<<grid, kThreadsPerBlock, 0, stream>>>(
                planes.sign_b3, planes.coarse_b2, planes.fine_b1b0,
                d_scales, d_x, d_out, d_expert_ids, d_skip, d_tau,
                rows, cols, blocks_per_row, num_experts, tau, conf);
    }
    return cudaGetLastError();
}

#endif

} // namespace strix::moe
