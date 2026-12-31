#pragma once

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif

#include "strix/core/warp_reduce_inline.cuh"
#include "strix/env_flags.hpp"

namespace strix::core::act_q8_1 {

constexpr unsigned kGroupSize = 64U;

#if defined(__CUDACC__)
using stream_t = cudaStream_t;
#else
using stream_t = hipStream_t;
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
using strix::core::shfl_xor_dpp_rdna3;
#endif
using strix::core::warp_sum32;
using strix::core::warp_xor32;
#endif

template <int Offset>
__device__ __forceinline__ float packed_token_pair(float lo, float hi, unsigned lane) {
    const bool upper = (lane & Offset) != 0U;
    const float peer = warp_xor32(upper ? lo : hi, Offset);
    return upper ? peer + hi : lo + peer;
}

__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#if defined(__CUDACC__)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset, 32));
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        v = fmaxf(v, shfl_xor_dpp_rdna3(v, offset));
#else
        v = fmaxf(v, __shfl_xor(v, offset, 32));
#endif
    }
    return v;
}

__device__ __forceinline__ float f16_bits_to_f32(std::uint16_t bits) {
    __half h;
    *reinterpret_cast<std::uint16_t *>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float apply_sq_clamp(float v, float clamp) {
    if (clamp >= 0.0f) {
        v = fmaxf(v, 0.0f);
        if (clamp > 0.0f) {
            v = clamp * tanhf(v / clamp);
        }
        v *= v;
    }
    return v;
}

__device__ __forceinline__ uint4 load_nt_u4(const uint4 *ptr) {
#if defined(__CUDACC__)
    return __ldcs(ptr);
#elif defined(__clang__) && defined(__HIP__)
    using u32x4_nt = std::uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(ptr));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ std::int32_t unpack_i4x4_to_i8x4(std::uint32_t w) {
    const int n0 = (static_cast<int>(w << 28)) >> 28;
    const int n1 = (static_cast<int>(w << 24)) >> 28;
    const int n2 = (static_cast<int>(w << 20)) >> 28;
    const int n3 = (static_cast<int>(w << 16)) >> 28;
    return (n0 & 0xFF) | ((n1 & 0xFF) << 8) | ((n2 & 0xFF) << 16) | ((n3 & 0xFF) << 24);
}

// Fast branchless unpack of 8 signed int4 nibbles in a uint32_t into two
// contiguous signed int8x4 words (lo=[n3,n2,n1,n0], hi=[n7,n6,n5,n4]).
// Uses carry-free bytewise sign-extension + __byte_perm (prmt.b32) on CUDA
// and v_perm_b32 on RDNA3/3.5.
__device__ __forceinline__ void unpack_i4x8_to_i8x4_pair(
    std::uint32_t w, std::int32_t &lo, std::int32_t &hi) {
#if defined(__CUDACC__)
    std::uint32_t ev = w & 0x0F0F0F0Fu;
    std::uint32_t od = (w >> 4) & 0x0F0F0F0Fu;
    ev |= (ev & 0x08080808u) * 0x1Eu;
    od |= (od & 0x08080808u) * 0x1Eu;
    lo = static_cast<std::int32_t>(__byte_perm(ev, od, 0x5140u));
    hi = static_cast<std::int32_t>(__byte_perm(ev, od, 0x7362u));
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    std::uint32_t ev = w & 0x0F0F0F0Fu;
    std::uint32_t od = (w >> 4) & 0x0F0F0F0Fu;
    ev |= (ev & 0x08080808u) * 0x1Eu;
    od |= (od & 0x08080808u) * 0x1Eu;
    lo = static_cast<std::int32_t>(__builtin_amdgcn_perm(od, ev, 0x05010400u));
    hi = static_cast<std::int32_t>(__builtin_amdgcn_perm(od, ev, 0x07030602u));
#else
    lo = unpack_i4x4_to_i8x4(w);
    hi = unpack_i4x4_to_i8x4(w >> 16);
#endif
}

__device__ __forceinline__ std::int32_t dot4_i8(std::int32_t a, std::int32_t b, std::int32_t acc) {
#if defined(__CUDACC__)
    return __dp4a(a, b, acc);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const auto *pa = reinterpret_cast<const std::int8_t *>(&a);
    const auto *pb = reinterpret_cast<const std::int8_t *>(&b);
    return acc +
           static_cast<std::int32_t>(pa[0]) * static_cast<std::int32_t>(pb[0]) +
           static_cast<std::int32_t>(pa[1]) * static_cast<std::int32_t>(pb[1]) +
           static_cast<std::int32_t>(pa[2]) * static_cast<std::int32_t>(pb[2]) +
           static_cast<std::int32_t>(pa[3]) * static_cast<std::int32_t>(pb[3]);
#endif
}

__device__ __forceinline__ void quantize_f32_to_q8_1_g64_group(
    const float *__restrict__ X, std::int8_t *__restrict__ Q, float *__restrict__ S,
    unsigned warp_id, unsigned lane) {
    const unsigned base = warp_id << 6;
    const float2 xv = *reinterpret_cast<const float2 *>(X + base + (lane << 1U));
    const float amax = warp_max32(fmaxf(fabsf(xv.x), fabsf(xv.y)));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q0 = __float2int_rn(xv.x * inv_d);
    int q1 = __float2int_rn(xv.y * inv_d);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));

    const std::uint16_t packed = static_cast<std::uint16_t>(
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q0))) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q1))) << 8U));
    *reinterpret_cast<std::uint16_t *>(Q + base + (lane << 1U)) = packed;
    if (lane == 0U) {
        S[warp_id] = d;
    }
}

// Quantize [T, K] FP32 activations into per-group-64 int8_t + float scale.
// Grid: ceil(T * (K / 64) / 4), Block: 128 (4 warps, 1 warp per group of 64).
__global__ __launch_bounds__(128) void quantize_f32_to_q8_1_g64_kernel(
    const float *__restrict__ X,
    std::int8_t *__restrict__ Q,
    float *__restrict__ S,
    unsigned T, unsigned K) {
    const unsigned n_groups = K >> 6;
    const unsigned total_groups = T * n_groups;
    const unsigned warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned lane = threadIdx.x & 31U;
    if (warp_id >= total_groups) return;

    quantize_f32_to_q8_1_g64_group(X, Q, S, warp_id, lane);
}

// Four warps per block, covering 8 or 16 physical token rows. Never read
// beyond compact X, even when the previous batch left nonfinite values.
__global__ __launch_bounds__(128) void quantize_f32_to_q8_1_g64_masked_kernel(
    const float *__restrict__ X, std::int8_t *__restrict__ Q, float *__restrict__ S,
    unsigned valid_rows, unsigned K) {
    const unsigned groups = K >> 6;
    const unsigned warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned lane = threadIdx.x & 31U;
    if (warp_id >= 16U * groups) return;
    if (warp_id >= valid_rows * groups) {
        reinterpret_cast<std::uint16_t *>(Q)[size_t(warp_id) * 32U + lane] = 0;
        if (lane == 0U) S[warp_id] = 0.0f;
        return;
    }
    quantize_f32_to_q8_1_g64_group(X, Q, S, warp_id, lane);
}

// k is a multiple of 64, so even a partial final iteration has complete
// pairs. Only name the two participating lanes in the CUDA sync mask.
template <bool Share, typename Scale>
__device__ __forceinline__ float load_g64_scale(const Scale *ptr, unsigned lane) {
    float value = 0.0f;
    if (!Share || (lane & 1U) == 0U) {
        if constexpr (sizeof(Scale) == 2) value = f16_bits_to_f32(__ldg(ptr));
        else value = __ldg(ptr);
    }
    if constexpr (!Share) return value;
#if defined(__CUDACC__)
    return __shfl_sync(3U << (lane & 30U), value, 0, 2);
#else
    return __shfl(value, 0, 2);
#endif
}

// Load and unpack each weight vector once for all T activation rows.
template <int T, bool Share = false>
__device__ __forceinline__ void matmat_iu4_g64_soa_q8_1_tile_row_impl(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned r, unsigned lane, unsigned valid_rows) {
    const unsigned n_groups = k >> 6;
    const unsigned n32 = k >> 5;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;

    float sum[T]{};
    for (unsigned jj = lane; jj < n32; jj += 32U) {
        const uint4 wv = load_nt_u4(w4 + jj);
        const unsigned grp = jj >> 1U;
        const float d_w = load_g64_scale<Share>(sc + grp, lane);

        std::int32_t wq0, wq1, wq2, wq3, wq4, wq5, wq6, wq7;
        unpack_i4x8_to_i8x4_pair(wv.x, wq0, wq1);
        unpack_i4x8_to_i8x4_pair(wv.y, wq2, wq3);
        unpack_i4x8_to_i8x4_pair(wv.z, wq4, wq5);
        unpack_i4x8_to_i8x4_pair(wv.w, wq6, wq7);

        const unsigned x4_off = jj << 1U;
#pragma unroll
        for (int m = 0; m < T; ++m) {
            const uint4 *x4 = reinterpret_cast<const uint4 *>(QX + size_t(m) * k);
            const uint4 x0 = __ldg(x4 + x4_off);
            const uint4 x1 = __ldg(x4 + x4_off + 1U);
            std::int32_t a0 = dot4_i8(wq0, static_cast<std::int32_t>(x0.x), 0);
            std::int32_t a1 = dot4_i8(wq1, static_cast<std::int32_t>(x0.y), 0);
            a0 = dot4_i8(wq2, static_cast<std::int32_t>(x0.z), a0);
            a1 = dot4_i8(wq3, static_cast<std::int32_t>(x0.w), a1);
            a0 = dot4_i8(wq4, static_cast<std::int32_t>(x1.x), a0);
            a1 = dot4_i8(wq5, static_cast<std::int32_t>(x1.y), a1);
            a0 = dot4_i8(wq6, static_cast<std::int32_t>(x1.z), a0);
            a1 = dot4_i8(wq7, static_cast<std::int32_t>(x1.w), a1);
            const float d_x = load_g64_scale<Share>(SX + size_t(m) * n_groups + grp, lane);
            sum[m] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sum[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < T; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0U && unsigned(m) < valid_rows) {
            Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
        }
    }
}

template <bool Share = false>
__device__ __forceinline__ void matmat_iu4_g64_soa_q8_1_t8_row_impl(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned r, unsigned lane, unsigned valid_rows) {
    matmat_iu4_g64_soa_q8_1_tile_row_impl<8, Share>(W, QX, SX, Y, k, rows, clamp, r, lane, valid_rows);
}

// Compact verify tiles use [T,k] codes and [T,k/64] scales, with no padding.
template <int RPB = 8>
__global__ __launch_bounds__(RPB * 32) void matmat_iu4_g64_soa_q8_1_t3_kernel(
    const std::uint8_t *__restrict__ W, const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX, float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    const unsigned r = blockIdx.x * RPB + (threadIdx.x >> 5);
    if (r >= rows) return;
    matmat_iu4_g64_soa_q8_1_tile_row_impl<3>(
        W, QX, SX, Y, k, rows, clamp, r, threadIdx.x & 31U, 3U);
}

inline void dispatch_matmat_iu4_g64_soa_q8_1_t3(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, stream_t stream,
    bool skip_quant = false) {
    if (!rows || !k || k % kGroupSize) return;
    if (!skip_quant) {
        const unsigned total_groups = 3U * (k >> 6);
        quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, 3U, k);
    }
    matmat_iu4_g64_soa_q8_1_t3_kernel<8><<<1U + (rows - 1U) / 8U, 256, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp);
}

template <int RPB = 8>
__global__ __launch_bounds__(RPB * 32) void matmat_iu4_g64_soa_q8_1_t4_kernel(
    const std::uint8_t *__restrict__ W, const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX, float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    const unsigned r = blockIdx.x * RPB + (threadIdx.x >> 5);
    if (r >= rows) return;
    matmat_iu4_g64_soa_q8_1_tile_row_impl<4>(
        W, QX, SX, Y, k, rows, clamp, r, threadIdx.x & 31U, 4U);
}

inline void dispatch_matmat_iu4_g64_soa_q8_1_t4(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, stream_t stream,
    bool skip_quant = false) {
    if (!rows || !k || k % kGroupSize) return;
    if (!skip_quant) {
        const unsigned total_groups = 4U * (k >> 6);
        quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, 4U, k);
    }
    matmat_iu4_g64_soa_q8_1_t4_kernel<8><<<1U + (rows - 1U) / 8U, 256, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp);
}

template <bool Share = false>
__device__ __forceinline__ void matmat_iu4_g64_soa_q8_1_t8_row(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned r, unsigned lane) {
    matmat_iu4_g64_soa_q8_1_t8_row_impl<Share>(W, QX, SX, Y, k, rows, clamp, r, lane, 8U);
}

// On sm_120, target four 256-thread blocks to keep the unrolled tile in registers.
template <int RPB = 8, bool Share = false>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
__launch_bounds__(RPB * 32, RPB == 8 ? 4 : 1)
#else
__launch_bounds__(RPB * 32)
#endif
void matmat_iu4_g64_soa_q8_1_t8_kernel(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    matmat_iu4_g64_soa_q8_1_t8_row<Share>(W, QX, SX, Y, k, rows, clamp, r, lane);
}

inline void dispatch_matmat_iu4_g64_soa_q8_1_t8(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, stream_t stream,
    bool skip_quant = false) {
    if (!skip_quant) {
        const unsigned n_groups = k >> 6;
        const unsigned total_groups = 8U * n_groups;
        quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, 8U, k);
    }
    if (envcfg::act_q8_1_t8_pair_scales()) {
        matmat_iu4_g64_soa_q8_1_t8_kernel<8, true><<<(rows + 7U) / 8U, 256, 0, stream>>>(
            W, q_buf, s_buf, Y, k, rows, clamp);
        return;
    }
    matmat_iu4_g64_soa_q8_1_t8_kernel<8><<<(rows + 7U) / 8U, 256, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp);
}

// Wave32 T=16 matmat reading IU4_G64_SOA weights and Q8_1 (g64) activations using integer dot4.
// Each weight uint4 is loaded and unpacked ONCE and reused across all 16 tokens in two clean
// 8-token accumulator loops (sum0[8], sum1[8]) to keep VGPR pressure lean on RDNA3.5 (gfx1151).
__device__ __forceinline__ void matmat_iu4_g64_soa_q8_1_t16_row_impl(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned r, unsigned lane, unsigned valid_rows) {
    const unsigned n_groups = k >> 6;
    const unsigned n32 = k >> 5;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;

    float sum0[8]{};
    float sum1[8]{};
    for (unsigned jj = lane; jj < n32; jj += 32U) {
        const uint4 wv = load_nt_u4(w4 + jj);
        const unsigned grp = jj >> 1U;
        const float d_w = f16_bits_to_f32(__ldg(sc + grp));

        std::int32_t wq0, wq1, wq2, wq3, wq4, wq5, wq6, wq7;
        unpack_i4x8_to_i8x4_pair(wv.x, wq0, wq1);
        unpack_i4x8_to_i8x4_pair(wv.y, wq2, wq3);
        unpack_i4x8_to_i8x4_pair(wv.z, wq4, wq5);
        unpack_i4x8_to_i8x4_pair(wv.w, wq6, wq7);

        const unsigned x4_off = jj << 1U;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint4 *x4 = reinterpret_cast<const uint4 *>(QX + size_t(m) * k);
            const uint4 x0 = __ldg(x4 + x4_off);
            const uint4 x1 = __ldg(x4 + x4_off + 1U);
            std::int32_t a0 = dot4_i8(wq0, static_cast<std::int32_t>(x0.x), 0);
            std::int32_t a1 = dot4_i8(wq1, static_cast<std::int32_t>(x0.y), 0);
            a0 = dot4_i8(wq2, static_cast<std::int32_t>(x0.z), a0);
            a1 = dot4_i8(wq3, static_cast<std::int32_t>(x0.w), a1);
            a0 = dot4_i8(wq4, static_cast<std::int32_t>(x1.x), a0);
            a1 = dot4_i8(wq5, static_cast<std::int32_t>(x1.y), a1);
            a0 = dot4_i8(wq6, static_cast<std::int32_t>(x1.z), a0);
            a1 = dot4_i8(wq7, static_cast<std::int32_t>(x1.w), a1);
            const float d_x = __ldg(SX + size_t(m) * n_groups + grp);
            sum0[m] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sum0[m]);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const unsigned tok = unsigned(m) + 8U;
            const uint4 *x4 = reinterpret_cast<const uint4 *>(QX + size_t(tok) * k);
            const uint4 x0 = __ldg(x4 + x4_off);
            const uint4 x1 = __ldg(x4 + x4_off + 1U);
            std::int32_t a0 = dot4_i8(wq0, static_cast<std::int32_t>(x0.x), 0);
            std::int32_t a1 = dot4_i8(wq1, static_cast<std::int32_t>(x0.y), 0);
            a0 = dot4_i8(wq2, static_cast<std::int32_t>(x0.z), a0);
            a1 = dot4_i8(wq3, static_cast<std::int32_t>(x0.w), a1);
            a0 = dot4_i8(wq4, static_cast<std::int32_t>(x1.x), a0);
            a1 = dot4_i8(wq5, static_cast<std::int32_t>(x1.y), a1);
            a0 = dot4_i8(wq6, static_cast<std::int32_t>(x1.z), a0);
            a1 = dot4_i8(wq7, static_cast<std::int32_t>(x1.w), a1);
            const float d_x = __ldg(SX + size_t(tok) * n_groups + grp);
            sum1[m] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sum1[m]);
        }
    }

    // Each XOR step assigns one token bit to the corresponding lane bit.
    // Send the other token and add lower lane first, as in lane 0 of warp_sum32.
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        sum0[m] = packed_token_pair<16>(sum0[m], sum1[m], lane);
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        sum0[m] = packed_token_pair<8>(sum0[m], sum0[m + 4], lane);
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        sum0[m] = packed_token_pair<4>(sum0[m], sum0[m + 2], lane);
    }
    const float pair = packed_token_pair<2>(sum0[0], sum0[1], lane);
    const float v = pair + warp_xor32(pair, 1);
    const unsigned tok = lane >> 1;
    if ((lane & 1U) == 0U && tok < valid_rows) {
        Y[size_t(tok) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

__device__ __forceinline__ void matmat_iu4_g64_soa_q8_1_t16_row(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned r, unsigned lane) {
    matmat_iu4_g64_soa_q8_1_t16_row_impl(W, QX, SX, Y, k, rows, clamp, r, lane, 16U);
}

template <int RPB = 4>
__global__ __launch_bounds__(RPB * 32) void matmat_iu4_g64_soa_q8_1_t16_kernel(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    matmat_iu4_g64_soa_q8_1_t16_row(W, QX, SX, Y, k, rows, clamp, r, lane);
}

inline void dispatch_matmat_iu4_g64_soa_q8_1_t16(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, stream_t stream,
    bool skip_quant = false) {
    if (!skip_quant) {
        const unsigned n_groups = k >> 6;
        const unsigned total_groups = 16U * n_groups;
        quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, 16U, k);
    }
    matmat_iu4_g64_soa_q8_1_t16_kernel<4><<<(rows + 3U) / 4U, 128, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp);
}

// Host-side descriptors passed by value. Each active W has its own trailing
// scale plane and Y is contiguous [BM, rows]. A negative clamp is linear.
template <int N_MATS>
struct MultiOutput {
    static_assert(N_MATS == 2 || N_MATS == 4 || N_MATS == 6);
    struct Matrix {
        const std::uint8_t *W;
        float *Y;
        unsigned rows;
        float clamp = -1.0f;

        __host__ __device__ unsigned active_rows() const {
            return W && Y ? rows : 0U;
        }
    };
    Matrix mats[N_MATS];

    // Keep descriptor indices constant so the array stays in kernel parameters.
    template <int I = 0>
    __device__ __forceinline__ Matrix select(unsigned &r) const {
        const unsigned rows = mats[I].active_rows();
        if (r < rows) return mats[I];
        r -= rows;
        if constexpr (I + 1 < N_MATS) return select<I + 1>(r);
        return {};
    }
};

// Flatten active rows so uneven projections need no padding. Every lane
// in a warp selects the same matrix, even across a block boundary.
template <int RPB, int BM, int N_MATS, bool Share = false>
__global__ __launch_bounds__(RPB * 32) void matmat_iu4_g64_soa_q8_1_multi_kernel(
    const MultiOutput<N_MATS> outputs, const std::int8_t *QX, const float *SX, unsigned k) {
    static_assert(BM == 8 || BM == 16);
    unsigned r = blockIdx.x * RPB + (threadIdx.x >> 5);
    const auto selected = outputs.select(r);
    if (!selected.rows) return;
    if constexpr (BM == 8) {
        matmat_iu4_g64_soa_q8_1_t8_row<Share>(
            selected.W, QX, SX, selected.Y, k, selected.rows, selected.clamp, r, threadIdx.x & 31U);
    } else {
        matmat_iu4_g64_soa_q8_1_t16_row(
            selected.W, QX, SX, selected.Y, k, selected.rows, selected.clamp, r, threadIdx.x & 31U);
    }
}

// As for the single-output launchers, k is a positive multiple of 64.
// skip_quant reuses the caller's [BM,k] codes and [BM,k/64] scales.
template <int BM, int N_MATS>
inline void dispatch_matmat_iu4_g64_soa_q8_1_multi(
    const MultiOutput<N_MATS> &outputs, const float *X,
    std::int8_t *q_buf, float *s_buf, unsigned k, stream_t stream,
    bool skip_quant = false) {
    constexpr unsigned RPB = 4;
    unsigned rows = 0;
    for (const auto &mat : outputs.mats) rows += mat.active_rows();
    if (!rows) return;
    if (!skip_quant) {
        const unsigned total_groups = BM * (k >> 6);
        quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, BM, k);
    }
    if constexpr (BM == 8) {
        if (envcfg::act_q8_1_t8_pair_scales()) {
            matmat_iu4_g64_soa_q8_1_multi_kernel<RPB, BM, N_MATS, true>
                <<<1U + (rows - 1U) / RPB, RPB * 32, 0, stream>>>(outputs, q_buf, s_buf, k);
            return;
        }
    }
    matmat_iu4_g64_soa_q8_1_multi_kernel<RPB, BM, N_MATS>
        <<<1U + (rows - 1U) / RPB, RPB * 32, 0, stream>>>(outputs, q_buf, s_buf, k);
}

template <int RPB = 8>
__global__ __launch_bounds__(RPB * 32) void matmat_iu4_g64_soa_q8_1_t8_masked_kernel(
    const std::uint8_t *__restrict__ W, const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX, float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned valid_rows) {
    const unsigned r = blockIdx.x * RPB + (threadIdx.x >> 5);
    if (r >= rows) return;
    matmat_iu4_g64_soa_q8_1_t8_row_impl(
        W, QX, SX, Y, k, rows, clamp, r, threadIdx.x & 31U, valid_rows);
}

// Accepts compact X and Y. Scratch must hold
// [8,k] codes and [8,k/64] scales. Reuse only a zero-padded tile
// quantized for the same input, k and valid_rows.
inline void dispatch_matmat_iu4_g64_soa_q8_1_t8_masked(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, unsigned valid_rows, stream_t stream,
    bool skip_quant = false) {
    if (!rows || !valid_rows || valid_rows > 8U || !k || k % kGroupSize) return;
    if (!skip_quant) {
        quantize_f32_to_q8_1_g64_masked_kernel<<<2U * (k >> 6), 128, 0, stream>>>(
            X, q_buf, s_buf, valid_rows, k);
    }
    matmat_iu4_g64_soa_q8_1_t8_masked_kernel<8><<<1U + (rows - 1U) / 8U, 256, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp, valid_rows);
}

template <int RPB = 4>
__global__ __launch_bounds__(RPB * 32) void matmat_iu4_g64_soa_q8_1_t16_masked_kernel(
    const std::uint8_t *__restrict__ W, const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX, float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp, unsigned valid_rows) {
    const unsigned r = blockIdx.x * RPB + (threadIdx.x >> 5);
    if (r >= rows) return;
    matmat_iu4_g64_soa_q8_1_t16_row_impl(
        W, QX, SX, Y, k, rows, clamp, r, threadIdx.x & 31U, valid_rows);
}

// Both masked dispatchers accept compact X and Y. Scratch must hold
// [16,k] codes and [16,k/64] scales. Reuse only a zero-padded tile
// quantized for the same input, k and valid_rows.
inline void dispatch_matmat_iu4_g64_soa_q8_1_t16_masked(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, unsigned valid_rows, stream_t stream,
    bool skip_quant = false) {
    if (!rows || !valid_rows || valid_rows > 16U || !k || k % kGroupSize) return;
    if (!skip_quant) {
        quantize_f32_to_q8_1_g64_masked_kernel<<<4U * (k >> 6), 128, 0, stream>>>(
            X, q_buf, s_buf, valid_rows, k);
    }
    matmat_iu4_g64_soa_q8_1_t16_masked_kernel<4><<<1U + (rows - 1U) / 4U, 128, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp, valid_rows);
}

template <int N_MATS>
inline void dispatch_matmat_iu4_g64_soa_q8_1_multi_masked(
    const MultiOutput<N_MATS> &outputs, const float *X,
    std::int8_t *q_buf, float *s_buf, unsigned k, unsigned valid_rows, stream_t stream,
    bool skip_quant = false) {
    for (const auto &mat : outputs.mats) {
        if (!mat.active_rows()) continue;
        dispatch_matmat_iu4_g64_soa_q8_1_t16_masked(
            mat.W, X, mat.Y, q_buf, s_buf, k, mat.rows, mat.clamp, valid_rows, stream, skip_quant);
        skip_quant = true;
    }
}

// Q8_0_SOA has rows*k signed bytes followed by [rows,k/32] FP16 scales.
// One logical warp per row. Each lane streams 16 contiguous codes and
// reuses them across T tokens. Four lanes share one g64 activation scale.
template <int T, int RPB>
__device__ __forceinline__ void matmat_q8_0_soa_q8_1_row(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    const unsigned r = blockIdx.x * RPB + (threadIdx.x >> 5);
    if (r >= rows) return;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned n16 = k >> 4;
    const unsigned n_groups = k >> 6;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
    const auto *sc = reinterpret_cast<const std::uint16_t *>(W + size_t(rows) * k)
                   + size_t(r) * (k >> 5);

    float sum[T]{};
    for (unsigned j = lane; j < n16; j += 32U) {
        const uint4 w = load_nt_u4(w4 + j);
        const float dw = f16_bits_to_f32(__ldg(sc + (j >> 1)));
#pragma unroll
        for (int m = 0; m < T; ++m) {
            const uint4 x = __ldg(reinterpret_cast<const uint4 *>(QX) + size_t(m) * n16 + j);
            const float dx = __ldg(SX + size_t(m) * n_groups + (j >> 2));
            int a = dot4_i8(static_cast<int>(w.x), static_cast<int>(x.x), 0);
            int b = dot4_i8(static_cast<int>(w.y), static_cast<int>(x.y), 0);
            a = dot4_i8(static_cast<int>(w.z), static_cast<int>(x.z), a);
            b = dot4_i8(static_cast<int>(w.w), static_cast<int>(x.w), b);
            sum[m] = fmaf(dw * dx, static_cast<float>(a + b), sum[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < T; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0U) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

// As for IU4, k must be a positive multiple of 64. skip_quant reuses
// q_buf[T,k] and s_buf[T,k/64] from the same input.
template <int RPB = 8>
__global__ __launch_bounds__(RPB * 32) void matmat_q8_0_soa_q8_1_t8_kernel(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    matmat_q8_0_soa_q8_1_row<8, RPB>(W, QX, SX, Y, k, rows, clamp);
}

inline void dispatch_matmat_q8_0_soa_q8_1_t8(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, stream_t stream,
    bool skip_quant = false) {
    if (!rows) return;
    if (!skip_quant) {
        const unsigned total_groups = 8U * (k >> 6);
        quantize_f32_to_q8_1_g64_kernel<<<total_groups / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, 8U, k);
    }
    matmat_q8_0_soa_q8_1_t8_kernel<8><<<1U + (rows - 1U) / 8U, 256, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp);
}

template <int RPB = 4>
__global__ __launch_bounds__(RPB * 32) void matmat_q8_0_soa_q8_1_t16_kernel(
    const std::uint8_t *__restrict__ W,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    float *__restrict__ Y,
    unsigned k, unsigned rows, float clamp) {
    matmat_q8_0_soa_q8_1_row<16, RPB>(W, QX, SX, Y, k, rows, clamp);
}

inline void dispatch_matmat_q8_0_soa_q8_1_t16(
    const std::uint8_t *W, const float *X, float *Y,
    std::int8_t *q_buf, float *s_buf,
    unsigned k, unsigned rows, float clamp, stream_t stream,
    bool skip_quant = false) {
    if (!rows) return;
    if (!skip_quant) {
        const unsigned total_groups = 16U * (k >> 6);
        quantize_f32_to_q8_1_g64_kernel<<<total_groups / 4U, 128, 0, stream>>>(
            X, q_buf, s_buf, 16U, k);
    }
    matmat_q8_0_soa_q8_1_t16_kernel<4><<<1U + (rows - 1U) / 4U, 128, 0, stream>>>(
        W, q_buf, s_buf, Y, k, rows, clamp);
}

} // namespace strix::core::act_q8_1
