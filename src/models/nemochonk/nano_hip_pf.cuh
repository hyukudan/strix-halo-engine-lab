#pragma once
// HIP gfx1151 prefill kernels for NemoChonk-Nano-95B:
//   1. Fused in-LDS b17 (GGUF split-nibble MXFP4 + ue8m0) -> FP16 WMMA MoE prefill (W1 + W2)
//      Zero global BF16 dequant buffer, zero hipStreamSynchronize in MoE layer loop,
//      zero hipBLAS moe_fork/join tiny-GEMM launch storm!
//   2. d_pos0-aware BQ=16 WMMA MQA FlashAttention over E4M3 KV cache (HEADS=16, D=256).
//   3. Reuses strix::nemochonk::flash_wy_fa::{gdp_wy_prep_kernel, gdp_wy_scan_kernel} directly.

#if defined(__HIPCC__)

#include "models/nemochonk/flash_w4a16.cuh"
#include "models/nemochonk/flash_wy_fa.cuh"
#include "strix/hip/legacy_intrinsics.hpp"
#include <hip/hip_runtime.h>
#include "strix/env_flags.hpp"
#include "moe_core/b17_var16.cuh"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strix::nemochonk::nano_hip_pf {

namespace sf = weight::scalar_float;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = flash_wy_fa::Half16;
using F32x8 = flash_wy_fa::F32x8;

__device__ __forceinline__ F32x8 wmma_f16(Half16 a, Half16 b, F32x8 c) {
    return STRIX_HIP_WMMA_F16(a, b, c);
}

__device__ __forceinline__ Half16 load_h16(const _Float16 *p) {
    struct H16U4 { uint4 lo, hi; };
    const auto *q = reinterpret_cast<const uint4 *>(p);
    return __builtin_bit_cast(Half16, H16U4{q[0], q[1]});
}

__device__ __forceinline__ std::uint16_t e2m1_f16_bits(std::uint32_t nib) {
    static constexpr std::uint16_t kE2m1F16[8] = {
        0x0000U, 0x3800U, 0x3C00U, 0x3E00U, 0x4000U, 0x4200U, 0x4400U, 0x4600U
    };
    return std::uint16_t(kE2m1F16[nib & 7U] | ((nib & 8U) ? 0x8000U : 0U));
}

__device__ __forceinline__ float e2m1_2x(std::uint32_t nib) {
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float e8m0_half(std::uint8_t e) {
    return (e == 0U) ? 0.0f : (0.5f * __uint_as_float(std::uint32_t(e) << 23U));
}

__device__ __forceinline__ std::uint32_t load_u32_unaligned(const std::uint8_t *p) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const unsigned shift = unsigned(addr & 3U);
    if (shift == 0U) return *reinterpret_cast<const std::uint32_t *>(p);
    const auto *al = reinterpret_cast<const std::uint32_t *>(addr & ~std::uintptr_t(3U));
    const std::uint32_t lo = al[0];
    const std::uint32_t hi = al[1];
    return (lo >> (shift * 8U)) | (hi << ((4U - shift) * 8U));
}

__device__ __forceinline__ std::uint32_t e2m1_sub_pair(std::uint32_t two_bytes) {
    // Packs two E2M1 nibbles (bits [3:0] and bits [11:8]) into FP16x2 as e2m1 * 2^-14.
    // Zero LUT, zero branch, exact IEEE FP16 bits (including subnormal 0.5 -> 0x0200).
    return ((two_bytes & 0x00000008U) << 12U) | ((two_bytes & 0x00000007U) << 9U) |
           ((two_bytes & 0x00000800U) << 20U) | ((two_bytes & 0x00000700U) << 17U);
}

__device__ __forceinline__ void decode_b17_u32_sub(std::uint32_t word, Half2 s2,
                                                    _Float16 *wd, unsigned lo_col, unsigned hi_col) {
    const std::uint32_t lo01 = e2m1_sub_pair(word);
    const std::uint32_t lo23 = e2m1_sub_pair(word >> 16U);
    const std::uint32_t hi01 = e2m1_sub_pair(word >> 4U);
    const std::uint32_t hi23 = e2m1_sub_pair(word >> 20U);
    *reinterpret_cast<Half2 *>(wd + lo_col + 0U) = __builtin_bit_cast(Half2, lo01) * s2;
    *reinterpret_cast<Half2 *>(wd + lo_col + 2U) = __builtin_bit_cast(Half2, lo23) * s2;
    *reinterpret_cast<Half2 *>(wd + hi_col + 0U) = __builtin_bit_cast(Half2, hi01) * s2;
    *reinterpret_cast<Half2 *>(wd + hi_col + 2U) = __builtin_bit_cast(Half2, hi23) * s2;
}

__device__ __forceinline__ void decode_b17_u32_fast(std::uint32_t word, Half2 s2,
                                                    _Float16 *wd, unsigned lo_col, unsigned hi_col) {
    const std::uint32_t b0 = (word >> 0) & 0xFFU;
    const std::uint32_t b1 = (word >> 8) & 0xFFU;
    const std::uint32_t b2 = (word >> 16) & 0xFFU;
    const std::uint32_t b3 = (word >> 24) & 0xFFU;
    const std::uint32_t lo01 = std::uint32_t(e2m1_f16_bits(b0 & 0xFU)) |
                               (std::uint32_t(e2m1_f16_bits(b1 & 0xFU)) << 16U);
    const std::uint32_t lo23 = std::uint32_t(e2m1_f16_bits(b2 & 0xFU)) |
                               (std::uint32_t(e2m1_f16_bits(b3 & 0xFU)) << 16U);
    const std::uint32_t hi01 = std::uint32_t(e2m1_f16_bits(b0 >> 4U)) |
                               (std::uint32_t(e2m1_f16_bits(b1 >> 4U)) << 16U);
    const std::uint32_t hi23 = std::uint32_t(e2m1_f16_bits(b2 >> 4U)) |
                               (std::uint32_t(e2m1_f16_bits(b3 >> 4U)) << 16U);
    *reinterpret_cast<Half2 *>(wd + lo_col + 0U) = __builtin_bit_cast(Half2, lo01) * s2;
    *reinterpret_cast<Half2 *>(wd + lo_col + 2U) = __builtin_bit_cast(Half2, lo23) * s2;
    *reinterpret_cast<Half2 *>(wd + hi_col + 0U) = __builtin_bit_cast(Half2, hi01) * s2;
    *reinterpret_cast<Half2 *>(wd + hi_col + 2U) = __builtin_bit_cast(Half2, hi23) * s2;
}

__device__ __forceinline__ void decode_b17_u32_slow(std::uint32_t word, float sc,
                                                    _Float16 *wd, unsigned lo_col, unsigned hi_col) {
#pragma unroll
    for (unsigned i = 0; i < 4U; ++i) {
        const std::uint32_t byte = (word >> (8U * i)) & 0xFFU;
        wd[lo_col + i] = static_cast<_Float16>(e2m1_2x(byte & 0xFU) * sc);
        wd[hi_col + i] = static_cast<_Float16>(e2m1_2x(byte >> 4U) * sc);
    }
}

// ============================================================================
// 1. Gather F32 activations -> FP16 [total_slots, K] for W1 WMMA
// ============================================================================
__global__ void gather_f32_to_f16_kernel(const float *__restrict__ x,
                                         const unsigned *__restrict__ sorted_tok,
                                         _Float16 *__restrict__ dst,
                                         unsigned total_slots, unsigned k) {
    const unsigned slot = blockIdx.y;
    if (slot >= total_slots) return;
    const unsigned tok = sorted_tok[slot];
    const float *src = x + std::size_t(tok) * k;
    _Float16 *out = dst + std::size_t(slot) * k;
    for (unsigned c = threadIdx.x * 4U; c < k; c += blockDim.x * 4U) {
        const float4 v = *reinterpret_cast<const float4 *>(src + c);
        out[c + 0U] = static_cast<_Float16>(v.x);
        out[c + 1U] = static_cast<_Float16>(v.y);
        out[c + 2U] = static_cast<_Float16>(v.z);
        out[c + 3U] = static_cast<_Float16>(v.w);
    }
}

// ============================================================================
// 2. Fused in-LDS b17 (split-nibble MXFP4 + ue8m0) -> FP16 WMMA MoE prefill
//    512 threads (16 warps), TILE_M=64, TILE_N=128, BK=32 (exact 1 b17 block!).
//    - 4x4 warp grid: wm=0..3 (16 rows/warp), wn=0..3 (32 cols/warp = 2x16 tiles)
//    - Only 16 VGPRs for accumulators!
//    - 4 threads/row decode b17 weights (high MLP on diverse 2K prompts!)
//    - 2x N-reuse of every A load (fast on compute-bound rep1/rep20 prompts!)
// ============================================================================
template <unsigned TILE_M = 64U>
__device__ __forceinline__ bool b17_tile_lookup(unsigned tile_idx,
                                                const unsigned *__restrict__ offsets,
                                                unsigned experts,
                                                unsigned &out_eid,
                                                unsigned &out_start,
                                                unsigned &out_end) {
    constexpr unsigned SHIFT = (TILE_M == 64U) ? 6U : ((TILE_M == 32U) ? 5U : 4U);
    unsigned lo = 0U, hi = experts;
    while (lo + 1U < hi) {
        const unsigned mid = (lo + hi) >> 1;
        if ((offsets[mid] >> SHIFT) + mid <= tile_idx) lo = mid;
        else hi = mid;
    }
    const unsigned base = (offsets[lo] >> SHIFT) + lo;
    const unsigned start = offsets[lo] + (tile_idx - base) * TILE_M;
    const unsigned end = offsets[lo + 1U];
    out_eid = lo;
    out_start = start;
    out_end = min(end, start + TILE_M);
    return (start < end);
}

template <bool IS_UP>
__global__ __launch_bounds__(512) void moe_b17_w4a16_wmma_64x128_512_kernel(
    const std::uint8_t *__restrict__ w_exps,
    const unsigned *__restrict__ offsets,
    const _Float16 *__restrict__ x_f16,
    void *__restrict__ out_ptr,
    unsigned experts, unsigned k, unsigned n,
    float clamp_val) {
    constexpr unsigned TILE_M = 64U;
    constexpr unsigned TILE_N = 128U;
    constexpr unsigned SK = 40U;

    unsigned eid = 0U, start = 0U, end = 0U;
    if (!b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;
    const unsigned cnt = end - start;

    __shared__ _Float16 s_x[2][TILE_M * SK]; // 10 KiB
    __shared__ _Float16 s_w[2][TILE_N * SK]; // 20 KiB

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;

    const unsigned wm = wid >> 2;        // 0..3 (16 rows each)
    const unsigned wn = wid & 3U;        // 0..3 (32 cols each = 2x16)
    const unsigned m_base = wm * 16U;
    const unsigned n_base0 = wn * 32U;
    const unsigned n_tile = blockIdx.x * TILE_N;

    const unsigned nblocks_k = k >> 5;
    const std::size_t exp_stride_blk = std::size_t(n) * nblocks_k;
    const std::uint8_t *w_exp = w_exps + (std::size_t(eid) * exp_stride_blk + std::size_t(n_tile) * nblocks_k) * 17U;

    // X: 512 threads load 64 rows x 32 halfs (8 threads/row, 4 halfs/thread = 8B uint2)
    const unsigned x_row = tid >> 3;
    const unsigned x_col = (tid & 7U) << 2;
    const bool x_valid = (x_row < cnt);
    const _Float16 *x_src_base = x_f16 + std::size_t(start + (x_valid ? x_row : 0U)) * k + x_col;

    // W: 512 threads decode 128 rows x 1 b17 block (4 threads/row, 4 packed bytes = 8 elems/thread)
    const unsigned w_row = tid >> 2;
    const unsigned w_sub = tid & 3U;
    const std::uint8_t *w_row_base = w_exp + std::size_t(w_row) * nblocks_k * 17U;

    auto load_stage = [&](unsigned kb, unsigned buf) {
        _Float16 *xd = s_x[buf] + x_row * SK + x_col;
        if (x_valid) {
            *reinterpret_cast<uint2 *>(xd) = *reinterpret_cast<const uint2 *>(x_src_base + (kb << 5));
        } else {
            *reinterpret_cast<uint2 *>(xd) = make_uint2(0U, 0U);
        }

        const std::uint8_t *bp = w_row_base + std::size_t(kb) * 17U;
        const std::uint8_t e = bp[0];
        const std::uint32_t word = load_u32_unaligned(bp + 1U + (w_sub << 2));
        _Float16 *wd = s_w[buf] + w_row * SK;
        const unsigned lo_col = w_sub << 2;
        const unsigned hi_col = 16U + lo_col;
        if (e >= 99U && e <= 128U) {
            // Zero-LUT E2M1 -> FP16 subnormal (val * 2^-14) * 2^(e - 127 + 14) = val * 2^(e - 127)
            const std::uint32_t sh = std::uint32_t(e - 98U) << 10U;
            const Half2 s2 = __builtin_bit_cast(Half2, sh | (sh << 16U));
            decode_b17_u32_sub(word, s2, wd, lo_col, hi_col);
        } else if (e >= 115U && e <= 139U) {
            const std::uint32_t sh = std::uint32_t(e - 112U) << 10U;
            const Half2 s2 = __builtin_bit_cast(Half2, sh | (sh << 16U));
            decode_b17_u32_fast(word, s2, wd, lo_col, hi_col);
        } else {
            decode_b17_u32_slow(word, e8m0_half(e), wd, lo_col, hi_col);
        }
    };

    const bool live_m = (m_base < cnt);
    F32x8 acc0 = {}, acc1 = {};

    load_stage(0U, 0U);
    __syncthreads();

    for (unsigned kb = 0U; kb < nblocks_k; ++kb) {
        const unsigned buf = kb & 1U;
        if (kb + 1U < nblocks_k) load_stage(kb + 1U, buf ^ 1U);

        if (live_m) {
            const _Float16 *xm = s_x[buf] + (m_base + l16) * SK;
            const _Float16 *wb0 = s_w[buf] + (n_base0 + l16) * SK;
            const _Float16 *wb1 = s_w[buf] + (n_base0 + 16U + l16) * SK;
            const Half16 a0 = load_h16(xm + 0U);
            const Half16 a1 = load_h16(xm + 16U);
            acc0 = wmma_f16(a0, load_h16(wb0 + 0U), acc0);
            acc0 = wmma_f16(a1, load_h16(wb0 + 16U), acc0);
            acc1 = wmma_f16(a0, load_h16(wb1 + 0U), acc1);
            acc1 = wmma_f16(a1, load_h16(wb1 + 16U), acc1);
        }
        if (kb + 1U < nblocks_k) __syncthreads();
    }

    if (!live_m) return;
    auto store_tile = [&](const F32x8 &acc, unsigned n_off) {
        const unsigned col = n_tile + n_off + l16;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r_loc = m_base + 2U * e + rh;
            if (r_loc >= cnt) continue;
            float v = acc[e];
            const std::size_t idx = std::size_t(start + r_loc) * n + col;
            if constexpr (IS_UP) {
                if (clamp_val >= 0.0f) {
                    v = fmaxf(v, 0.0f);
                    if (clamp_val > 0.0f) v = clamp_val * tanhf(v / clamp_val);
                    v *= v;
                }
                reinterpret_cast<_Float16 *>(out_ptr)[idx] = static_cast<_Float16>(v);
            } else {
                reinterpret_cast<float *>(out_ptr)[idx] = v;
            }
        }
    };
    store_tile(acc0, n_base0);
    store_tile(acc1, n_base0 + 16U);
}

struct B17Ops {
    using Acc = F32x8;
    static __device__ __forceinline__ Half16 load(const _Float16 *p) { return load_h16(p); }
    static __device__ __forceinline__ Acc mma(Half16 a, Half16 b, Acc c) { return wmma_f16(a, b, c); }

    static __device__ __forceinline__ void decode(const std::uint8_t *bp, unsigned w_half, _Float16 *wd) {
        const std::uint8_t e = bp[0];
        const std::uint32_t w0 = load_u32_unaligned(bp + 1U + w_half * 8U);
        const std::uint32_t w1 = load_u32_unaligned(bp + 5U + w_half * 8U);
        const unsigned lo0 = w_half * 8U;
        if (e >= 115U && e <= 139U) {
            const std::uint32_t sh = std::uint32_t(e - 112U) << 10U;
            const Half2 s2 = __builtin_bit_cast(Half2, sh | (sh << 16U));
            decode_b17_u32_fast(w0, s2, wd, lo0, 16U + lo0);
            decode_b17_u32_fast(w1, s2, wd, lo0 + 4U, 20U + lo0);
        } else {
            const float sc = e8m0_half(e);
            decode_b17_u32_slow(w0, sc, wd, lo0, 16U + lo0);
            decode_b17_u32_slow(w1, sc, wd, lo0 + 4U, 20U + lo0);
        }
    }

    template<bool IS_UP>
    static __device__ __forceinline__ void store(void *out_ptr, std::size_t idx, float v, float clamp_val) {
        if constexpr (IS_UP) {
            if (clamp_val >= 0.0f) {
                v = fmaxf(v, 0.0f);
                if (clamp_val > 0.0f) v = clamp_val * tanhf(v / clamp_val);
                v *= v;
            }
            reinterpret_cast<_Float16 *>(out_ptr)[idx] = static_cast<_Float16>(v);
        } else {
            reinterpret_cast<float *>(out_ptr)[idx] = v;
        }
    }
};

template <bool IS_UP>
__global__ __launch_bounds__(256) void moe_b17_w4a16_wmma_32x128_256_kernel(
    const std::uint8_t *__restrict__ w_exps,
    const unsigned *__restrict__ offsets,
    const _Float16 *__restrict__ x_f16,
    void *__restrict__ out_ptr,
    unsigned experts, unsigned k, unsigned n,
    float clamp_val) {
    constexpr unsigned TILE_M = 32U;
    constexpr unsigned TILE_N = 128U;
    constexpr unsigned SK = 40U;

    unsigned eid = 0U, start = 0U, end = 0U;
    if (!b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;
    const unsigned cnt = end - start;

    __shared__ _Float16 s_x[2][TILE_M * SK]; // 5 KiB
    __shared__ _Float16 s_w[2][TILE_N * SK]; // 20 KiB

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;       // 0..7 (2x4 warp grid)
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;

    const unsigned wm = wid >> 2;        // 0..1 (16 rows each)
    const unsigned wn = wid & 3U;        // 0..3 (32 cols each = 2x16)
    const unsigned m_base = wm * 16U;
    const unsigned n_base0 = wn * 32U;
    const unsigned n_tile = blockIdx.x * TILE_N;

    const unsigned nblocks_k = k >> 5;
    const std::size_t exp_stride_blk = std::size_t(n) * nblocks_k;
    const std::uint8_t *w_exp = w_exps + (std::size_t(eid) * exp_stride_blk + std::size_t(n_tile) * nblocks_k) * 17U;

    // X: 256 threads load 32 rows x 32 halfs (8 threads/row, 4 halfs/thread = 8B uint2)
    const unsigned x_row = tid >> 3;
    const unsigned x_col = (tid & 7U) << 2;
    const bool x_valid = (x_row < cnt);
    const _Float16 *x_src_base = x_f16 + std::size_t(start + (x_valid ? x_row : 0U)) * k + x_col;

    // W: 256 threads decode 128 rows x 1 b17 block (2 threads/row, 8 packed bytes = 16 elems/thread)
    const unsigned w_row = tid >> 1;
    const unsigned w_half = tid & 1U;
    const std::uint8_t *w_row_base = w_exp + std::size_t(w_row) * nblocks_k * 17U;

    auto load_stage = [&](unsigned kb, unsigned buf) {
        _Float16 *xd = s_x[buf] + x_row * SK + x_col;
        if (x_valid) {
            *reinterpret_cast<uint2 *>(xd) = *reinterpret_cast<const uint2 *>(x_src_base + (kb << 5));
        } else {
            *reinterpret_cast<uint2 *>(xd) = make_uint2(0U, 0U);
        }

        const std::uint8_t *bp = w_row_base + std::size_t(kb) * 17U;
        B17Ops::decode(bp, w_half, s_w[buf] + w_row * SK);
    };

    const bool live_m = (m_base < cnt);
    F32x8 acc0 = {}, acc1 = {};

    load_stage(0U, 0U);
    __syncthreads();

    for (unsigned kb = 0U; kb < nblocks_k; ++kb) {
        const unsigned buf = kb & 1U;
        if (kb + 1U < nblocks_k) load_stage(kb + 1U, buf ^ 1U);

        if (live_m) {
            const _Float16 *xm = s_x[buf] + (m_base + l16) * SK;
            const _Float16 *wb0 = s_w[buf] + (n_base0 + l16) * SK;
            const _Float16 *wb1 = s_w[buf] + (n_base0 + 16U + l16) * SK;
            const Half16 a0 = load_h16(xm + 0U);
            const Half16 a1 = load_h16(xm + 16U);
            acc0 = wmma_f16(a0, load_h16(wb0 + 0U), acc0);
            acc0 = wmma_f16(a1, load_h16(wb0 + 16U), acc0);
            acc1 = wmma_f16(a0, load_h16(wb1 + 0U), acc1);
            acc1 = wmma_f16(a1, load_h16(wb1 + 16U), acc1);
        }
        if (kb + 1U < nblocks_k) __syncthreads();
    }

    if (!live_m) return;
    auto store_tile = [&](const F32x8 &acc, unsigned n_off) {
        const unsigned col = n_tile + n_off + l16;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r_loc = m_base + 2U * e + rh;
            if (r_loc >= cnt) continue;
            float v = acc[e];
            const std::size_t idx = std::size_t(start + r_loc) * n + col;
            B17Ops::store<IS_UP>(out_ptr, idx, v, clamp_val);
        }
    };
    store_tile(acc0, n_base0);
    store_tile(acc1, n_base0 + 16U);
}

template <bool IS_UP>
__global__ __launch_bounds__(512) void moe_b17_w4a16_wmma_64x128_512_bk64_kernel(
    const std::uint8_t *__restrict__ w_exps,
    const unsigned *__restrict__ offsets,
    const _Float16 *__restrict__ x_f16,
    void *__restrict__ out_ptr,
    unsigned experts, unsigned k, unsigned n,
    float clamp_val) {
    constexpr unsigned TILE_M = 64U;
    constexpr unsigned TILE_N = 128U;
    constexpr unsigned SK = 72U; // 64 + 8 padding (144 bytes = 9 * 16B aligned!)

    unsigned eid = 0U, start = 0U, end = 0U;
    if (!b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;
    const unsigned cnt = end - start;

    __shared__ _Float16 s_x[2][TILE_M * SK]; // 18 KiB
    __shared__ _Float16 s_w[2][TILE_N * SK]; // 36 KiB (total 54 KiB)

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;

    const unsigned wm = wid >> 2;        // 0..3 (16 rows each)
    const unsigned wn = wid & 3U;        // 0..3 (32 cols each = 2x16)
    const unsigned m_base = wm * 16U;
    const unsigned n_base0 = wn * 32U;
    const unsigned n_tile = blockIdx.x * TILE_N;

    const unsigned nblocks_k = k >> 5;
    const unsigned nsteps = nblocks_k >> 1; // 2 b17 blocks per step
    const std::size_t exp_stride_blk = std::size_t(n) * nblocks_k;
    const std::uint8_t *w_exp = w_exps + (std::size_t(eid) * exp_stride_blk + std::size_t(n_tile) * nblocks_k) * 17U;

    // X: 512 threads load 64 rows x 64 halfs (8 threads/row, 8 halfs/thread = 16B uint4!)
    const unsigned x_row = tid >> 3;
    const unsigned x_col = (tid & 7U) << 3;
    const bool x_valid = (x_row < cnt);
    const _Float16 *x_src_base = x_f16 + std::size_t(start + (x_valid ? x_row : 0U)) * k + x_col;

    // W: 512 threads decode 128 rows x 2 b17 blocks (4 threads/row: 2 threads/block, 8 packed bytes/thread)
    const unsigned w_row = tid >> 2;
    const unsigned w_sub = tid & 3U;
    const unsigned w_blk = w_sub >> 1;   // 0 or 1
    const unsigned w_half = w_sub & 1U;  // 0 or 1
    const std::uint8_t *w_row_base = w_exp + std::size_t(w_row) * nblocks_k * 17U;

    auto load_stage = [&](unsigned st, unsigned buf) {
        _Float16 *xd = s_x[buf] + x_row * SK + x_col;
        if (x_valid) {
            *reinterpret_cast<uint4 *>(xd) = *reinterpret_cast<const uint4 *>(x_src_base + (st << 6));
        } else {
            *reinterpret_cast<uint4 *>(xd) = make_uint4(0U, 0U, 0U, 0U);
        }

        const unsigned kb = (st << 1) + w_blk;
        const std::uint8_t *bp = w_row_base + std::size_t(kb) * 17U;
        const std::uint8_t e = bp[0];
        const std::uint32_t w0 = load_u32_unaligned(bp + 1U + w_half * 8U);
        const std::uint32_t w1 = load_u32_unaligned(bp + 5U + w_half * 8U);
        _Float16 *wd = s_w[buf] + w_row * SK + w_blk * 32U;
        const unsigned lo0 = w_half * 8U;
        if (e >= 115U && e <= 139U) {
            const std::uint32_t sh = std::uint32_t(e - 112U) << 10U;
            const Half2 s2 = __builtin_bit_cast(Half2, sh | (sh << 16U));
            decode_b17_u32_fast(w0, s2, wd, lo0, 16U + lo0);
            decode_b17_u32_fast(w1, s2, wd, lo0 + 4U, 20U + lo0);
        } else {
            const float sc = e8m0_half(e);
            decode_b17_u32_slow(w0, sc, wd, lo0, 16U + lo0);
            decode_b17_u32_slow(w1, sc, wd, lo0 + 4U, 20U + lo0);
        }
    };

    const bool live_m = (m_base < cnt);
    F32x8 acc0 = {}, acc1 = {};

    load_stage(0U, 0U);
    __syncthreads();

    for (unsigned st = 0U; st < nsteps; ++st) {
        const unsigned buf = st & 1U;
        if (st + 1U < nsteps) load_stage(st + 1U, buf ^ 1U);

        if (live_m) {
            const _Float16 *xm = s_x[buf] + (m_base + l16) * SK;
            const _Float16 *wb0 = s_w[buf] + (n_base0 + l16) * SK;
            const _Float16 *wb1 = s_w[buf] + (n_base0 + 16U + l16) * SK;
#pragma unroll
            for (unsigned kk = 0U; kk < 64U; kk += 16U) {
                const Half16 a = load_h16(xm + kk);
                acc0 = wmma_f16(a, load_h16(wb0 + kk), acc0);
                acc1 = wmma_f16(a, load_h16(wb1 + kk), acc1);
            }
        }
        if (st + 1U < nsteps) __syncthreads();
    }

    if (!live_m) return;
    auto store_tile = [&](const F32x8 &acc, unsigned n_off) {
        const unsigned col = n_tile + n_off + l16;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r_loc = m_base + 2U * e + rh;
            if (r_loc >= cnt) continue;
            float v = acc[e];
            const std::size_t idx = std::size_t(start + r_loc) * n + col;
            if constexpr (IS_UP) {
                if (clamp_val >= 0.0f) {
                    v = fmaxf(v, 0.0f);
                    if (clamp_val > 0.0f) v = clamp_val * tanhf(v / clamp_val);
                    v *= v;
                }
                reinterpret_cast<_Float16 *>(out_ptr)[idx] = static_cast<_Float16>(v);
            } else {
                reinterpret_cast<float *>(out_ptr)[idx] = v;
            }
        }
    };
    store_tile(acc0, n_base0);
    store_tile(acc1, n_base0 + 16U);
}

struct Var16Work {
    moe::var16::Queue *queue = nullptr;
    moe::var16::Tile *tiles = nullptr;
};

template<bool Up>
inline void launch_var16(Var16Work work, const std::uint8_t *weights, const _Float16 *x, void *out,
                         unsigned experts, unsigned slots, unsigned k, unsigned n, float clamp,
                         hipStream_t stream) {
    // Limit workers independently of output width. Each claims successive panels.
    const unsigned workers = moe::var16::capacity(experts, slots);
    moe::var16::b17_persistent<Up, B17Ops><<<workers, 256, 0, stream>>>(
        work.queue, work.tiles, weights, x, out, k, n, clamp);
}

inline void launch_moe_b17_w4a16_wmma_up(
    const std::uint8_t *up_exps,
    const unsigned *offsets,
    const unsigned *sorted_tok,
    const float *moe_z_f32,
    std::uint16_t *moe_z_f16_buf,
    std::uint16_t *moe_act_f16_buf,
    unsigned experts, unsigned total_slots,
    unsigned latent, unsigned inter, float clamp_val,
    hipStream_t stream, Var16Work work) {
    auto *z_f16 = reinterpret_cast<_Float16 *>(moe_z_f16_buf);
    auto *act_f16 = reinterpret_cast<_Float16 *>(moe_act_f16_buf);
    static const bool use_bm32 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BM32") != nullptr);
    static const bool use_bk64 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BK64") != nullptr);

    gather_f32_to_f16_kernel<<<dim3(1U, total_slots), 128, 0, stream>>>(
        moe_z_f32, sorted_tok, z_f16, total_slots, latent);

    if (work.queue) {
        if (!latent || !inter || latent % 128 || inter % 128)
            throw std::runtime_error("B17 VAR16 requires latent and intermediate widths divisible by 128");
        moe::var16::build_queue<<<1, 256, 0, stream>>>(work.queue, work.tiles, offsets, experts);
        launch_var16<true>(work, up_exps, z_f16, act_f16, experts, total_slots, latent, inter, clamp_val, stream);
    } else if (use_bm32) {
        const unsigned max_tiles = experts + ((total_slots + 31U) >> 5);
        moe_b17_w4a16_wmma_32x128_256_kernel<true><<<dim3(inter / 128U, max_tiles), 256, 0, stream>>>(
            up_exps, offsets, z_f16, act_f16, experts, latent, inter, clamp_val);
    } else if (use_bk64 && ((latent & 63U) == 0U) && ((inter & 63U) == 0U)) {
        const unsigned max_tiles = experts + ((total_slots + 63U) >> 6);
        moe_b17_w4a16_wmma_64x128_512_bk64_kernel<true><<<dim3(inter / 128U, max_tiles), 512, 0, stream>>>(
            up_exps, offsets, z_f16, act_f16, experts, latent, inter, clamp_val);
    } else {
        const unsigned max_tiles = experts + ((total_slots + 63U) >> 6);
        moe_b17_w4a16_wmma_64x128_512_kernel<true><<<dim3(inter / 128U, max_tiles), 512, 0, stream>>>(
            up_exps, offsets, z_f16, act_f16, experts, latent, inter, clamp_val);
    }
}

inline void launch_moe_b17_w4a16_wmma_down(
    const std::uint8_t *dn_exps,
    const unsigned *offsets,
    std::uint16_t *moe_act_f16_buf,
    float *moe_slots_f32,
    unsigned experts, unsigned total_slots,
    unsigned latent, unsigned inter,
    hipStream_t stream, Var16Work work) {
    auto *act_f16 = reinterpret_cast<_Float16 *>(moe_act_f16_buf);
    static const bool use_bm32 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BM32") != nullptr);
    static const bool use_bk64 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BK64") != nullptr);

    if (work.queue) {
        launch_var16<false>(work, dn_exps, act_f16, moe_slots_f32, experts, total_slots, inter, latent, -1.0f, stream);
    } else if (use_bm32) {
        const unsigned max_tiles = experts + ((total_slots + 31U) >> 5);
        moe_b17_w4a16_wmma_32x128_256_kernel<false><<<dim3(latent / 128U, max_tiles), 256, 0, stream>>>(
            dn_exps, offsets, act_f16, moe_slots_f32, experts, inter, latent, -1.0f);
    } else if (use_bk64 && ((latent & 63U) == 0U) && ((inter & 63U) == 0U)) {
        const unsigned max_tiles = experts + ((total_slots + 63U) >> 6);
        moe_b17_w4a16_wmma_64x128_512_bk64_kernel<false><<<dim3(latent / 128U, max_tiles), 512, 0, stream>>>(
            dn_exps, offsets, act_f16, moe_slots_f32, experts, inter, latent, -1.0f);
    } else {
        const unsigned max_tiles = experts + ((total_slots + 63U) >> 6);
        moe_b17_w4a16_wmma_64x128_512_kernel<false><<<dim3(latent / 128U, max_tiles), 512, 0, stream>>>(
            dn_exps, offsets, act_f16, moe_slots_f32, experts, inter, latent, -1.0f);
    }
}

inline void launch_moe_b17_w4a16_wmma(
    const std::uint8_t *up_exps,
    const std::uint8_t *dn_exps,
    const unsigned *offsets,
    const unsigned *sorted_tok,
    const float *moe_z_f32,
    std::uint16_t *moe_z_f16_buf,
    std::uint16_t *moe_act_f16_buf,
    float *moe_slots_f32,
    unsigned experts, unsigned total_slots,
    unsigned latent, unsigned inter, float clamp_val,
    hipStream_t stream, Var16Work work) {
    launch_moe_b17_w4a16_wmma_up(
        up_exps, offsets, sorted_tok, moe_z_f32, moe_z_f16_buf, moe_act_f16_buf,
        experts, total_slots, latent, inter, clamp_val, stream, work);
    launch_moe_b17_w4a16_wmma_down(
        dn_exps, offsets, moe_act_f16_buf, moe_slots_f32,
        experts, total_slots, latent, inter, stream, work);
}

// ============================================================================
// 2b. Planar MXFP4_SOA (16B-aligned codes plane + byte scales plane, 0 extra UMA)
//     -> FP16 WMMA MoE prefill (W1 + W2). Eliminates unaligned 17B loads and
//     funnel shifts from the b17 inner loop.
// ============================================================================
template <bool IS_UP>
__global__ __launch_bounds__(512) void moe_mxfp4_soa_w4a16_wmma_64x128_512_kernel(
    const std::uint8_t *__restrict__ w_exps,
    const unsigned *__restrict__ offsets,
    const _Float16 *__restrict__ x_f16,
    void *__restrict__ out_ptr,
    unsigned experts, unsigned k, unsigned n,
    float clamp_val) {
    constexpr unsigned TILE_M = 64U;
    constexpr unsigned TILE_N = 128U;
    constexpr unsigned SK = 40U;

    unsigned eid = 0U, start = 0U, end = 0U;
    if (!b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;
    const unsigned cnt = end - start;

    __shared__ _Float16 s_x[2][TILE_M * SK]; // 10 KiB
    __shared__ _Float16 s_w[2][TILE_N * SK]; // 20 KiB

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;

    const unsigned wm = wid >> 2;        // 0..3 (16 rows each)
    const unsigned wn = wid & 3U;        // 0..3 (32 cols each = 2x16)
    const unsigned m_base = wm * 16U;
    const unsigned n_base0 = wn * 32U;
    const unsigned n_tile = blockIdx.x * TILE_N;

    const unsigned nblocks_k = k >> 5;
    const std::size_t exp_blocks = std::size_t(n) * nblocks_k;
    const std::size_t all_blocks = std::size_t(experts) * exp_blocks;
    const std::uint32_t *codes_all = reinterpret_cast<const std::uint32_t *>(w_exps);
    const std::uint8_t *scales_all = w_exps + all_blocks * 16U;

    // X: 512 threads load 64 rows x 32 halfs (8 threads/row, 4 halfs/thread = 8B uint2)
    const unsigned x_row = tid >> 3;
    const unsigned x_col = (tid & 7U) << 2;
    const bool x_valid = (x_row < cnt);
    const _Float16 *x_src_base = x_f16 + std::size_t(start + (x_valid ? x_row : 0U)) * k + x_col;

    // W: 512 threads decode 128 rows x 1 MXFP4 block (4 threads/row, aligned uint32_t = 8 elems/thread)
    const unsigned w_row = tid >> 2;
    const unsigned w_sub = tid & 3U;
    const std::size_t w_blk_base = std::size_t(eid) * exp_blocks + std::size_t(n_tile + w_row) * nblocks_k;
    const std::uint32_t *w_codes_row = codes_all + w_blk_base * 4U + w_sub;
    const std::uint8_t *w_scales_row = scales_all + w_blk_base;

    auto load_stage = [&](unsigned kb, unsigned buf) {
        _Float16 *xd = s_x[buf] + x_row * SK + x_col;
        if (x_valid) {
            *reinterpret_cast<uint2 *>(xd) = *reinterpret_cast<const uint2 *>(x_src_base + (kb << 5));
        } else {
            *reinterpret_cast<uint2 *>(xd) = make_uint2(0U, 0U);
        }

        const std::uint8_t e = w_scales_row[kb];
        const std::uint32_t word = w_codes_row[std::size_t(kb) * 4U];
        _Float16 *wd = s_w[buf] + w_row * SK;
        const unsigned lo_col = w_sub << 2;
        const unsigned hi_col = 16U + lo_col;
        if (e >= 99U && e <= 128U) {
            // Zero-LUT E2M1 -> FP16 subnormal (val * 2^-14) * 2^(e - 127 + 14) = val * 2^(e - 127)
            const std::uint32_t sh = std::uint32_t(e - 98U) << 10U;
            const Half2 s2 = __builtin_bit_cast(Half2, sh | (sh << 16U));
            decode_b17_u32_sub(word, s2, wd, lo_col, hi_col);
        } else if (e >= 115U && e <= 139U) {
            const std::uint32_t sh = std::uint32_t(e - 112U) << 10U;
            const Half2 s2 = __builtin_bit_cast(Half2, sh | (sh << 16U));
            decode_b17_u32_fast(word, s2, wd, lo_col, hi_col);
        } else {
            decode_b17_u32_slow(word, e8m0_half(e), wd, lo_col, hi_col);
        }
    };

    const bool live_m = (m_base < cnt);
    F32x8 acc0 = {}, acc1 = {};

    load_stage(0U, 0U);
    __syncthreads();

    for (unsigned kb = 0U; kb < nblocks_k; ++kb) {
        const unsigned buf = kb & 1U;
        if (kb + 1U < nblocks_k) load_stage(kb + 1U, buf ^ 1U);

        if (live_m) {
            const _Float16 *xm = s_x[buf] + (m_base + l16) * SK;
            const _Float16 *wb0 = s_w[buf] + (n_base0 + l16) * SK;
            const _Float16 *wb1 = s_w[buf] + (n_base0 + 16U + l16) * SK;
            const Half16 a0 = load_h16(xm + 0U);
            const Half16 a1 = load_h16(xm + 16U);
            acc0 = wmma_f16(a0, load_h16(wb0 + 0U), acc0);
            acc0 = wmma_f16(a1, load_h16(wb0 + 16U), acc0);
            acc1 = wmma_f16(a0, load_h16(wb1 + 0U), acc1);
            acc1 = wmma_f16(a1, load_h16(wb1 + 16U), acc1);
        }
        if (kb + 1U < nblocks_k) __syncthreads();
    }

    if (!live_m) return;
    auto store_tile = [&](const F32x8 &acc, unsigned n_off) {
        const unsigned col = n_tile + n_off + l16;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r_loc = m_base + 2U * e + rh;
            if (r_loc >= cnt) continue;
            float v = acc[e];
            const std::size_t idx = std::size_t(start + r_loc) * n + col;
            if constexpr (IS_UP) {
                if (clamp_val >= 0.0f) {
                    v = fmaxf(v, 0.0f);
                    if (clamp_val > 0.0f) v = clamp_val * tanhf(v / clamp_val);
                    v *= v;
                }
                reinterpret_cast<_Float16 *>(out_ptr)[idx] = static_cast<_Float16>(v);
            } else {
                reinterpret_cast<float *>(out_ptr)[idx] = v;
            }
        }
    };
    store_tile(acc0, n_base0);
    store_tile(acc1, n_base0 + 16U);
}

inline void launch_moe_mxfp4_soa_w4a16_wmma(
    const std::uint8_t *up_exps,
    const std::uint8_t *dn_exps,
    const unsigned *offsets,
    const unsigned *sorted_tok,
    const float *moe_z_f32,
    std::uint16_t *moe_z_f16_buf,
    std::uint16_t *moe_act_f16_buf,
    float *moe_slots_f32,
    unsigned experts, unsigned total_slots,
    unsigned latent, unsigned inter, float clamp_val,
    hipStream_t stream) {
    auto *z_f16 = reinterpret_cast<_Float16 *>(moe_z_f16_buf);
    auto *act_f16 = reinterpret_cast<_Float16 *>(moe_act_f16_buf);
    const unsigned max_tiles = experts + ((total_slots + 63U) >> 6);

    gather_f32_to_f16_kernel<<<dim3(1U, total_slots), 128, 0, stream>>>(
        moe_z_f32, sorted_tok, z_f16, total_slots, latent);

    moe_mxfp4_soa_w4a16_wmma_64x128_512_kernel<true><<<dim3(inter / 128U, max_tiles), 512, 0, stream>>>(
        up_exps, offsets, z_f16, act_f16, experts, latent, inter, clamp_val);

    moe_mxfp4_soa_w4a16_wmma_64x128_512_kernel<false><<<dim3(latent / 128U, max_tiles), 512, 0, stream>>>(
        dn_exps, offsets, act_f16, moe_slots_f32, experts, inter, latent, -1.0f);
}

// ============================================================================
// 3. d_pos0-aware BQ=16 WMMA MQA FlashAttention (HEADS=16, D=256, TK=16)
//    Graph-capture safe (reads base_pos from device memory).
// ============================================================================
template <int HEADS = 16, int D = 256, int BQ = 16, int TK = 16>
__global__ __launch_bounds__(256) void dsa_mqa_wmma_fa_dpos_kernel(
    const std::uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const float *__restrict__ q,
    float *__restrict__ out,
    const unsigned *__restrict__ d_pos0,
    unsigned n_tok) {
    constexpr int WARPS = 8;
    constexpr int GROUPS = D / 128;
    constexpr int DT = D / 16;

    __shared__ _Float16 s_k[TK * D];          // 8 KiB
    __shared__ _Float16 s_v[TK * D];          // 8 KiB
    __shared__ _Float16 s_p[WARPS][BQ * TK];  // 4 KiB

    const unsigned base_pos = *d_pos0;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;
    const unsigned q_block = blockIdx.x * BQ;
    const unsigned h_idx = blockIdx.y * WARPS + wid;
    const unsigned q_len = min(unsigned(BQ), n_tok - q_block);
    const unsigned max_n = base_pos + q_block + q_len;
    const float inv_sqrt_d = rsqrtf(float(D));

    float m_row[8];
    float l_row[8];
    F32x8 o_acc[DT];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_row[e] = -INFINITY;
        l_row[e] = 0.0f;
    }
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) o_acc[dt] = {};

    const unsigned load_row = tid >> 4;
    const unsigned load_col = (tid & 15U) << 4;
    const unsigned load_grp = load_col >> 7;
    const unsigned q_tok_r = q_block + l16;
    const bool q_live_r = (l16 < q_len);

    for (unsigned kt = 0; kt < max_n; kt += TK) {
        const unsigned t_row = kt + load_row;
        const unsigned tile_len = min(unsigned(TK), max_n - kt);
        if (t_row < max_n) {
            const std::uint8_t *kp = kv + std::size_t(t_row * 2U) * D + load_col;
            const std::uint8_t *vp = kv + std::size_t(t_row * 2U + 1U) * D + load_col;
            const float ks = kv_scales[std::size_t(t_row * 2U) * GROUPS + load_grp];
            const float vs = kv_scales[std::size_t(t_row * 2U + 1U) * GROUPS + load_grp];
            const uint4 ku4 = *reinterpret_cast<const uint4 *>(kp);
            const uint4 vu4 = *reinterpret_cast<const uint4 *>(vp);
            auto unpack_u32 = [&](std::uint32_t word, float sc, _Float16 *dst) {
                dst[0] = static_cast<_Float16>(sf::e4m3(word & 0xFFU) * sc);
                dst[1] = static_cast<_Float16>(sf::e4m3((word >> 8) & 0xFFU) * sc);
                dst[2] = static_cast<_Float16>(sf::e4m3((word >> 16) & 0xFFU) * sc);
                dst[3] = static_cast<_Float16>(sf::e4m3((word >> 24) & 0xFFU) * sc);
            };
            unpack_u32(ku4.x, ks, &s_k[load_row * D + load_col + 0]);
            unpack_u32(ku4.y, ks, &s_k[load_row * D + load_col + 4]);
            unpack_u32(ku4.z, ks, &s_k[load_row * D + load_col + 8]);
            unpack_u32(ku4.w, ks, &s_k[load_row * D + load_col + 12]);
            unpack_u32(vu4.x, vs, &s_v[load_row * D + load_col + 0]);
            unpack_u32(vu4.y, vs, &s_v[load_row * D + load_col + 4]);
            unpack_u32(vu4.z, vs, &s_v[load_row * D + load_col + 8]);
            unpack_u32(vu4.w, vs, &s_v[load_row * D + load_col + 12]);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_k[load_row * D + load_col + i] = _Float16(0.0f);
                s_v[load_row * D + load_col + i] = _Float16(0.0f);
            }
        }
        __syncthreads();

        F32x8 s_acc = {};
        // Bound Q/K lookahead while all 128 output floats are live.
#pragma unroll 2
        for (int dt = 0; dt < DT; ++dt) {
            Half16 qf;
            if (q_live_r) {
                const float *qp = q + (std::size_t(q_tok_r) * HEADS + h_idx) * D + dt * 16;
#pragma unroll
                for (int i = 0; i < 16; ++i) qf[i] = static_cast<_Float16>(qp[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) qf[i] = _Float16(0.0f);
            }
            const Half16 kf = load_h16(s_k + l16 * D + dt * 16);
            s_acc = wmma_f16(qf, kf, s_acc);
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned row_in_tile = 2U * e + rh;
            const unsigned key_pos = kt + l16;
            const bool valid = (row_in_tile < q_len) && (l16 < tile_len) &&
                               (key_pos <= base_pos + q_block + row_in_tile);
            const float sc = valid ? (s_acc[e] * inv_sqrt_d) : -INFINITY;
            float m_tile = sc;
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

            const float m_old = m_row[e];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
            const float p = valid ? expf(sc - m_new) : 0.0f;
            s_p[wid][row_in_tile * TK + l16] = static_cast<_Float16>(p);

            float l_tile = p;
            l_tile += __shfl_xor(l_tile, 1, 32);
            l_tile += __shfl_xor(l_tile, 2, 32);
            l_tile += __shfl_xor(l_tile, 4, 32);
            l_tile += __shfl_xor(l_tile, 8, 32);
            m_row[e] = m_new;
            l_row[e] = l_row[e] * alpha + l_tile;

#pragma unroll
            for (int dt = 0; dt < DT; ++dt) o_acc[dt][e] *= alpha;
        }
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif
        const Half16 pf = load_h16(&s_p[wid][l16 * TK]);
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            // Keep the unrolled accumulator indexing static, but limit LDS
            // prefetch to two V fragments at a time.
            if ((dt & 1) == 0) flash_w4a16::f16t::detail::sched_fence();
            Half16 vf;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) vf[kk] = s_v[kk * D + dt * 16 + l16];
            o_acc[dt] = wmma_f16(pf, vf, o_acc[dt]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned row_in_tile = 2U * e + rh;
        if (row_in_tile >= q_len) continue;
        const float inv_l = (l_row[e] > 0.0f) ? (1.0f / l_row[e]) : 0.0f;
        float *op = out + (std::size_t(q_block + row_in_tile) * HEADS + h_idx) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            op[dt * 16 + l16] = o_acc[dt][e] * inv_l;
        }
    }
}

// The indexer supplies causal, absolute cache indices in the first count[t] slots.
// A block processes all 16 heads of one query, sharing the E4M3 gather.
inline void enqueue_nano_dsa_selected(const std::uint8_t *kv, const float *scales,
                                      const unsigned *ids, const unsigned *count,
                                      const float *q, float *out, unsigned rows,
                                      unsigned stride, hipStream_t stream) {
    flash_wy_fa::enqueue_dsa_selected_wmma_batch<16>(kv, scales, ids, q, out, rows, stride, stream, count);
}

// ============================================================================
// 4. Fused Nano GDP6 IU4 g64 SoA (H=24 -> 18528 rows) + direct head-major epilogue
//    Eliminates 5/6 launches AND pack_gdp_qkv_batch_kernel (~42 ms)!
// ============================================================================
__global__ void pack_gdp_taps_only_kernel(const float *__restrict__ tc,
                                          float *__restrict__ out_taps,
                                          unsigned heads) {
    constexpr unsigned KD = 128, VD = 64, R = 3, QW = 128, KW = 384, W = 704, TCONV = 4;
    const unsigned h = blockIdx.x;
    if (h >= heads) return;
    for (unsigned i = threadIdx.x; i < W; i += blockDim.x) {
        const unsigned dst = h * W + i;
        unsigned src;
        if (i < QW) {
            src = h * QW + i;
        } else if (i < QW + KW) {
            const unsigned ki = i - QW, r = ki / KD, d = ki % KD;
            src = heads * QW + (r * heads + h) * KD + d;
        } else {
            const unsigned vi = i - QW - KW, r = vi / VD, d = vi % VD;
            src = heads * (QW + KW) + (r * heads + h) * VD + d;
        }
#pragma unroll
        for (unsigned t = 0; t < TCONV; ++t) out_taps[dst * TCONV + t] = tc[src * TCONV + t];
    }
}

template <unsigned H = 24U>
struct NanoGdp6Store {
    float *qkv;
    float *beta_hr;
    float *decay;
    float *gate;
    std::uint32_t tile0;
    struct Tile {
        unsigned o;
    };
    __device__ __forceinline__ Tile open(unsigned i, const flash_w4a16::f16t::ColumnTile &, unsigned c) const {
        return {16U * (tile0 + i) + c};
    }
    __device__ __forceinline__ void put(const Tile &t, unsigned r, float v) const {
        constexpr unsigned KD = 128U, VD = 64U, R = 3U, W = 704U;
        constexpr unsigned kQ = H * 128U;
        constexpr unsigned kK = H * 384U;
        constexpr unsigned kV = H * 192U;
        constexpr unsigned kB = H * 3U;
        constexpr unsigned kA = H;
        const unsigned idx = t.o;
        if (idx < kQ) {
            const unsigned h = idx >> 7U;
            const unsigned d = idx & 127U;
            qkv[std::size_t(r) * (H * W) + h * W + d] = v;
        } else if (idx < kQ + kK) {
            // Nano K layout: [R=3, H, 128]
            const unsigned j = idx - kQ;
            const unsigned rh = j >> 7U;
            const unsigned d = j & 127U;
            const unsigned rr = rh / H;
            const unsigned h = rh - rr * H;
            qkv[std::size_t(r) * (H * W) + h * W + 128U + rr * KD + d] = v;
        } else if (idx < kQ + kK + kV) {
            // Nano V layout: [R=3, H, 64]
            const unsigned j = idx - (kQ + kK);
            const unsigned rh = j >> 6U;
            const unsigned d = j & 63U;
            const unsigned rr = rh / H;
            const unsigned h = rh - rr * H;
            qkv[std::size_t(r) * (H * W) + h * W + 512U + rr * VD + d] = v;
        } else if (idx < kQ + kK + kV + kB) {
            // Nano beta layout: [R=3, H] -> beta_hr[r, H, R]
            const unsigned j = idx - (kQ + kK + kV);
            const unsigned rr = j / H;
            const unsigned h = j - rr * H;
            beta_hr[std::size_t(r) * (H * R) + h * R + rr] = v;
        } else if (idx < kQ + kK + kV + kB + kA) {
            decay[std::size_t(r) * H + (idx - (kQ + kK + kV + kB))] = v;
        } else {
            gate[std::size_t(r) * (H * VD) + (idx - (kQ + kK + kV + kB + kA))] = v;
        }
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F &&f) { f(*this); }
};

template <unsigned Waves, unsigned H = 24U> struct NanoGdp6Iu4Cols {
    static constexpr unsigned kWaves = Waves;
    static constexpr unsigned kTot = H * 772U;
    static constexpr unsigned kO1 = H * 128U;
    static constexpr unsigned kO2 = kO1 + H * 384U;
    static constexpr unsigned kO3 = kO2 + H * 192U;
    static constexpr unsigned kO4 = kO3 + H * 3U;
    static constexpr unsigned kO5 = kO4 + H;
    flash_w4a16::Gdp6View v;
    __device__ __forceinline__ flash_w4a16::f16t::ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (v.tile0 + i);
        return {nullptr, nullptr, 0U, o < kTot};
    }
    using Raw = typename flash_w4a16::RmIu4Cols<Waves>::Raw;
    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * (v.tile0 + tile) + col;
        const unsigned o = o0 < kTot ? o0 : (kTot - 1U);
        // Constant slots let the compiler scalarize both six-pointer arrays.
        using Cols = flash_w4a16::RmIu4Cols<Waves>;
        if (o < kO1) return Cols::load(v.w[0], v.s[0], v.in, o, unit);
        if (o < kO2) return Cols::load(v.w[1], v.s[1], v.in, o - kO1, unit);
        if (o < kO3) return Cols::load(v.w[2], v.s[2], v.in, o - kO2, unit);
        if (o < kO4) return Cols::load(v.w[3], v.s[3], v.in, o - kO3, unit);
        if (o < kO5) return Cols::load(v.w[4], v.s[4], v.in, o - kO4, unit);
        return Cols::load(v.w[5], v.s[5], v.in, o - kO5, unit);
    }
    __device__ __forceinline__ void stage_decode(const Raw &raw, flash_w4a16::U4 *nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        asm volatile("" : "+v"(r.s));
        const flash_w4a16::Half2 scale2 = __builtin_bit_cast(flash_w4a16::Half2, r.s | (r.s << 16U));
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            const std::uint32_t b = r.w[q] ^ 0x88888888U;
            flash_w4a16::U4 h;
#pragma unroll
            for (unsigned p = 0; p < 4U; ++p) h[p] = flash_w4a16::iu4_detail::w16_pair(b, p, scale2);
            nb[q] = h;
        }
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, flash_w4a16::U4 *nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
};

template <unsigned TC, unsigned Waves, unsigned H = 24U>
__global__ __launch_bounds__(32 * Waves) void nano_gdp6_iu4_x16_kernel(flash_w4a16::Gdp6View v, const _Float16 *xt) {
    __shared__ flash_w4a16::f16t::Storage<TC> lds;
    flash_w4a16::f16t::core<TC>(nullptr, v.in, v.rows,
                                flash_w4a16::f16t::X16Cols<NanoGdp6Iu4Cols<Waves, H>>{{v}, xt, v.rows}, lds,
                                NanoGdp6Store<H>{v.qkv, v.beta, v.decay, v.gate, v.tile0});
}

template <unsigned H = 24U>
inline void enqueue_nano_gdp6_iu4_x16_h(flash_w4a16::Gdp6View v, const _Float16 *xt, hipStream_t stream) {
    constexpr unsigned W = 16U;
    constexpr unsigned kTiles = (H * 772U) / 16U;
    const unsigned gx = (v.rows + 16U * W - 1U) / (16U * W);
    const flash_w4a16::f16t::Plan pl = flash_w4a16::f16t::plan(kTiles, v.rows, true);
    v.tile0 = 0U;
    if (pl.full) {
        // Two TC8 blocks cover each full TC16 panel with half the accumulators.
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (nano_gdp6_iu4_x16_kernel<8U, W, H>), dim3(2U * pl.full, gx), dim3(32U * W), 0, stream, v, xt);
    }
    v.tile0 = 16U * pl.full;
    if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (nano_gdp6_iu4_x16_kernel<1U, W, H>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v, xt);
    if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (nano_gdp6_iu4_x16_kernel<2U, W, H>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v, xt);
    if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (nano_gdp6_iu4_x16_kernel<4U, W, H>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v, xt);
}

inline void enqueue_nano_gdp6_iu4_x16(flash_w4a16::Gdp6View v, const _Float16 *xt, hipStream_t stream, unsigned gdp_heads = 24U) {
    if (gdp_heads == 12U) enqueue_nano_gdp6_iu4_x16_h<12U>(v, xt, stream);
    else enqueue_nano_gdp6_iu4_x16_h<24U>(v, xt, stream);
}

} // namespace strix::nemochonk::nano_hip_pf

#endif // defined(__HIPCC__)
