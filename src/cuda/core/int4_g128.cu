// Shared CUDA (sm_120a+) native 68-byte/group symmetric INT4 g128 MoE kernels:
//   - Native FP32/TF32 MoE: decode (R=1), verify union (R=2..8), grouped prefill (R=1..4096), weighted combine.
//   - PR-B bit-exact A8 g32 MoE: A8 quantizer, __dp4a decode, IMMA m16n8k32.s8.s8 grouped prefill.
//
// Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false so strict FP32 paths stay 0 ULP exact
// while inner dot loops explicitly invoke __fmaf_rn / Tensor Core MMA where declared.

#include "int4_g128.cuh"

#include "ptx.cuh"
#include "strix/env_flags.hpp"
#include "strix/moe/declared_exp.hpp"
#include "strix/numeric/declared.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace strix::cuda::core::int4_g128 {
namespace {

using ::strix::moe::declared_math::swiglu_clamped;
namespace eu = ::strix::moe::expert_union;

constexpr unsigned kAlign256 = 256U;
constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

// 4-byte aligned cache-streaming load for one-time expert weights (avoids L1 thrash, preserves activations).
__device__ __forceinline__ std::uint32_t ld_u32_cs(const std::uint32_t* p) {
    return __ldcs(p);
}

__device__ __forceinline__ float ld_f32_ro(const float* p) {
    return __ldg(p);
}

// Fuses (a & b) | c into a single SM LOP3.LUT (0xEA = (A & B) | C) instruction.
__device__ __forceinline__ std::uint32_t lop3_and_or(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

// Unpacks 8 offset-8 4-bit nibbles (q = nibble - 8 in [-8, +7]) to exact FP32 via shifted IEEE binary32 magic bias.
// Nibbles 0..3 stay in place inside `packed` and nibbles 4..6 inside `packed >> 16`, using exponent 2^(23 - 4*lane)
// so (exp | (word & (0xF << 4*lane))) - (2^(23 - 4*lane) + 8) == float(nib - 8) bitwise-exact for all nib in [0, 15]:
//   lane 0 (bits  3:0 ): (0x4B000000 | (w & 0x000F)) - 8388616.0F  (2^23 + 8)
//   lane 1 (bits  7:4 ): (0x49000000 | (w & 0x00F0)) -  524296.0F  (2^19 + 8)
//   lane 2 (bits 11:8 ): (0x47000000 | (w & 0x0F00)) -   32776.0F  (2^15 + 8)
//   lane 3 (bits 15:12): (0x45000000 | (w & 0xF000)) -    2056.0F  (2^11 + 8)
// Nibble 7 uses (0x4B000000 | (packed >> 28)) which lowers to a single LEA.HI without waiting on `hi`.
// Cuts SM120a SASS unpack from 29 instructions/word to 17 instructions/word (1 SHF + 7 LOP3 + 1 LEA.HI + 8 FADD).
__device__ __forceinline__ void unpack8_nibble_f32(std::uint32_t packed, float (&q)[8]) {
    const std::uint32_t hi = packed >> 16U;
    q[0] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x0000000FU, 0x4B000000U)), 8388616.0F);
    q[1] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x000000F0U, 0x49000000U)), 524296.0F);
    q[2] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x00000F00U, 0x47000000U)), 32776.0F);
    q[3] = __fsub_rn(__uint_as_float(lop3_and_or(packed, 0x0000F000U, 0x45000000U)), 2056.0F);
    q[4] = __fsub_rn(__uint_as_float(lop3_and_or(hi, 0x0000000FU, 0x4B000000U)), 8388616.0F);
    q[5] = __fsub_rn(__uint_as_float(lop3_and_or(hi, 0x000000F0U, 0x49000000U)), 524296.0F);
    q[6] = __fsub_rn(__uint_as_float(lop3_and_or(hi, 0x00000F00U, 0x47000000U)), 32776.0F);
    q[7] = __fsub_rn(__uint_as_float(0x4B000000U | (packed >> 28U)), 8388616.0F);
}

__device__ __forceinline__ float dot8_preunpacked(const float (&q)[8], float4 x0, float4 x1) {
    float s = __fmul_rn(q[0], x0.x);
    s = __fmaf_rn(q[1], x0.y, s);
    s = __fmaf_rn(q[2], x0.z, s);
    s = __fmaf_rn(q[3], x0.w, s);
    s = __fmaf_rn(q[4], x1.x, s);
    s = __fmaf_rn(q[5], x1.y, s);
    s = __fmaf_rn(q[6], x1.z, s);
    s = __fmaf_rn(q[7], x1.w, s);
    return s;
}

// Unpacks 8 offset-8 4-bit nibbles (q = nibble - 8 in [-8, +7]) and dots against 8 FP32 activations.
__device__ __forceinline__ float dot8_nibble_f32(std::uint32_t packed, float4 x0, float4 x1) {
    float q[8];
    unpack8_nibble_f32(packed, q);
    return dot8_preunpacked(q, x0, x1);
}

__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, d, 16));
    }
    return v;
}

__device__ __forceinline__ float full_warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, d, 32));
    }
    return v;
}

__device__ __forceinline__ std::uint32_t f32_to_tf32(float x) {
    std::uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(float (&d)[4], const std::uint32_t (&a)[4],
                                                 const std::uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void unpack_word_u8x4(std::uint32_t packed, std::uint32_t& q_lo, std::uint32_t& q_hi) {
    constexpr std::uint32_t kMask = 0x0F0F0F0FU;
    const std::uint32_t even = packed & kMask;         // bytes: (n0, n2, n4, n6)
    const std::uint32_t odd = (packed >> 4U) & kMask;  // bytes: (n1, n3, n5, n7)
    q_lo = __byte_perm(even, odd, 0x5140U);            // bytes: (n0, n1, n2, n3)
    q_hi = __byte_perm(even, odd, 0x7362U);            // bytes: (n4, n5, n6, n7)
}

__device__ __forceinline__ std::uint32_t unpack4_nibbles_u8x4(std::uint32_t packed, unsigned hi_half) {
    constexpr std::uint32_t kMask = 0x0F0F0F0FU;
    const std::uint32_t even = packed & kMask;
    const std::uint32_t odd = (packed >> 4U) & kMask;
    const std::uint32_t sel = hi_half ? 0x7362U : 0x5140U;
    return __byte_perm(even, odd, sel);
}

__device__ __forceinline__ void st_global_cs_f2(float* p, float a, float b) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b));
}

__device__ __forceinline__ std::uint32_t pack_f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    std::uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    const std::uint32_t lo = __float_as_uint(::strix::numeric::round_to_bf16(a)) >> 16U;
    const std::uint32_t hi = __float_as_uint(::strix::numeric::round_to_bf16(b)) >> 16U;
    return lo | (hi << 16U);
#endif
}

__device__ __forceinline__ void cp_async16_addr(std::uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async16_l2_128b(std::uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void resolve_gate_up_rows(
    const std::uint8_t* gate, const std::uint8_t* up, bool fused_gate_up,
    std::uint32_t expert, std::uint32_t intermediate, std::uint32_t o, std::size_t row_stride,
    const std::uint8_t*& g_row, const std::uint8_t*& u_row) {
    if (fused_gate_up) {
        const std::size_t e_base = static_cast<std::size_t>(expert) * (2U * intermediate);
        g_row = gate + (e_base + o) * row_stride;
        u_row = gate + (e_base + intermediate + o) * row_stride;
    } else {
        const std::size_t row_idx = static_cast<std::size_t>(expert) * intermediate + o;
        g_row = gate + row_idx * row_stride;
        u_row = up + row_idx * row_stride;
    }
}

// ============================================================================================================
// 1. Decode (R=1): Full-warp contiguous-pair coalescing (lanes 0..15 = even groups, 16..31 = odd groups ->
//    136 B contiguous span per warp load, eliminating 68 B half-warp sector splits!)
// ============================================================================================================

constexpr unsigned kDecodeThreads = 256U;
constexpr unsigned kDecodeWarps = kDecodeThreads / 32U;         // 8 warps/CTA
constexpr unsigned kDecodeRowsPerBlock = kDecodeWarps * 2U;     // 16 output rows/CTA (matches R=1, 2x finer wave balance on 188 SMs!)
constexpr unsigned kDecodeR1Threads = 256U;                     // 8 warps x 2 outputs = 16 outputs/CTA (1536 CTAs on R=1)
constexpr unsigned kDecodeR1RowsPerBlock = (kDecodeR1Threads / 32U) * 2U;
constexpr unsigned kDecodeChunkGroups = 16U;                    // 2048 floats = 8 KB smem (fits L=1536 in 1 chunk)

// Shared single-row gate/up + SwiGLU inner loop (2 output rows per full warp, contiguous even/odd group pairs,
// 4-group pipelined loads). Used by BOTH R=1 decode and m==1 union/prefill entries -> 0 ULP bitwise parity!
template <unsigned Threads>
__device__ __forceinline__ void single_row_gate_up_swiglu(
    const float* __restrict__ x_row, const std::uint8_t* __restrict__ gate, const std::uint8_t* __restrict__ up,
    std::uint32_t expert, std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t out0,
    bool fused_gate_up, float swiglu_limit, float* __restrict__ act_out, float* sx) {
    constexpr unsigned kWarps = Threads / 32U;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned grp_half = lane >> 4U;  // 0 for lanes 0..15 (even groups), 1 for lanes 16..31 (odd groups)
    const unsigned sub = lane & 15U;
    const std::uint32_t o0 = out0 + warp;
    const std::uint32_t o1 = out0 + kWarps + warp;
    const bool v0 = (o0 < intermediate);
    const bool v1 = (o1 < intermediate);
    const unsigned groups = hidden / kGroupSize;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;

    const std::uint8_t *g0_row = nullptr, *u0_row = nullptr;
    const std::uint8_t *g1_row = nullptr, *u1_row = nullptr;
    if (v0) resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o0, row_stride, g0_row, u0_row);
    if (v1) resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o1, row_stride, g1_row, u1_row);

    float ga0 = 0.0F, ua0 = 0.0F, ga1 = 0.0F, ua1 = 0.0F;

    for (unsigned g0 = 0U; g0 < groups; g0 += kDecodeChunkGroups) {
        const unsigned cg = (groups - g0 < kDecodeChunkGroups) ? (groups - g0) : kDecodeChunkGroups;
        const unsigned f4_count = (cg * kGroupSize) >> 2;
        const auto* src4 = reinterpret_cast<const float4*>(x_row + static_cast<std::size_t>(g0) * kGroupSize);
        auto* dst4 = reinterpret_cast<float4*>(sx);
        for (unsigned i = t; i < f4_count; i += Threads) dst4[i] = src4[i];
        __syncthreads();

        const auto* sx4 = reinterpret_cast<const float4*>(sx);
        unsigned lg_pair = 0U;
        // Process 2 contiguous group pairs (4 groups = 272 B contiguous per row) in flight per iteration!
        for (; lg_pair + 3U < cg; lg_pair += 4U) {
            const unsigned ga = g0 + lg_pair + grp_half;
            const unsigned gb = ga + 2U;
            float gs0a = 0.0F, us0a = 0.0F, gs1a = 0.0F, us1a = 0.0F;
            float gs0b = 0.0F, us0b = 0.0F, gs1b = 0.0F, us1b = 0.0F;
            std::uint32_t gw0a = 0U, uw0a = 0U, gw1a = 0U, uw1a = 0U;
            std::uint32_t gw0b = 0U, uw0b = 0U, gw1b = 0U, uw1b = 0U;
            if (v0) {
                const std::uint8_t* pga = g0_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* pua = u0_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* pgb = g0_row + static_cast<std::size_t>(gb) * kBlockBytes;
                const std::uint8_t* pub = u0_row + static_cast<std::size_t>(gb) * kBlockBytes;
                gs0a = ld_f32_ro(reinterpret_cast<const float*>(pga));
                gw0a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pga + 4U) + sub);
                us0a = ld_f32_ro(reinterpret_cast<const float*>(pua));
                uw0a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pua + 4U) + sub);
                gs0b = ld_f32_ro(reinterpret_cast<const float*>(pgb));
                gw0b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pgb + 4U) + sub);
                us0b = ld_f32_ro(reinterpret_cast<const float*>(pub));
                uw0b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pub + 4U) + sub);
            }
            if (v1) {
                const std::uint8_t* pga = g1_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* pua = u1_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* pgb = g1_row + static_cast<std::size_t>(gb) * kBlockBytes;
                const std::uint8_t* pub = u1_row + static_cast<std::size_t>(gb) * kBlockBytes;
                gs1a = ld_f32_ro(reinterpret_cast<const float*>(pga));
                gw1a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pga + 4U) + sub);
                us1a = ld_f32_ro(reinterpret_cast<const float*>(pua));
                uw1a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pua + 4U) + sub);
                gs1b = ld_f32_ro(reinterpret_cast<const float*>(pgb));
                gw1b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pgb + 4U) + sub);
                us1b = ld_f32_ro(reinterpret_cast<const float*>(pub));
                uw1b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pub + 4U) + sub);
            }
            const unsigned xb_a = ((lg_pair + grp_half) * kGroupSize + sub * 8U) >> 2;
            const float4 xa0 = sx4[xb_a], xa1 = sx4[xb_a + 1U];
            const unsigned xb_b = ((lg_pair + grp_half + 2U) * kGroupSize + sub * 8U) >> 2;
            const float4 xb0 = sx4[xb_b], xb1 = sx4[xb_b + 1U];
            if (v0) {
                ga0 = __fmaf_rn(gs0a, dot8_nibble_f32(gw0a, xa0, xa1), ga0);
                ua0 = __fmaf_rn(us0a, dot8_nibble_f32(uw0a, xa0, xa1), ua0);
                ga0 = __fmaf_rn(gs0b, dot8_nibble_f32(gw0b, xb0, xb1), ga0);
                ua0 = __fmaf_rn(us0b, dot8_nibble_f32(uw0b, xb0, xb1), ua0);
            }
            if (v1) {
                ga1 = __fmaf_rn(gs1a, dot8_nibble_f32(gw1a, xa0, xa1), ga1);
                ua1 = __fmaf_rn(us1a, dot8_nibble_f32(uw1a, xa0, xa1), ua1);
                ga1 = __fmaf_rn(gs1b, dot8_nibble_f32(gw1b, xb0, xb1), ga1);
                ua1 = __fmaf_rn(us1b, dot8_nibble_f32(uw1b, xb0, xb1), ua1);
            }
        }
        for (; lg_pair < cg; lg_pair += 2U) {
            const unsigned lg = lg_pair + grp_half;
            if (lg < cg) {
                const unsigned g = g0 + lg;
                const unsigned xb = (lg * kGroupSize + sub * 8U) >> 2;
                const float4 x0 = sx4[xb], x1 = sx4[xb + 1U];
                if (v0) {
                    const std::uint8_t* pg = g0_row + static_cast<std::size_t>(g) * kBlockBytes;
                    const std::uint8_t* pu = u0_row + static_cast<std::size_t>(g) * kBlockBytes;
                    ga0 = __fmaf_rn(ld_f32_ro(reinterpret_cast<const float*>(pg)),
                                    dot8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pg + 4U) + sub), x0, x1),
                                    ga0);
                    ua0 = __fmaf_rn(ld_f32_ro(reinterpret_cast<const float*>(pu)),
                                    dot8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pu + 4U) + sub), x0, x1),
                                    ua0);
                }
                if (v1) {
                    const std::uint8_t* pg = g1_row + static_cast<std::size_t>(g) * kBlockBytes;
                    const std::uint8_t* pu = u1_row + static_cast<std::size_t>(g) * kBlockBytes;
                    ga1 = __fmaf_rn(ld_f32_ro(reinterpret_cast<const float*>(pg)),
                                    dot8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pg + 4U) + sub), x0, x1),
                                    ga1);
                    ua1 = __fmaf_rn(ld_f32_ro(reinterpret_cast<const float*>(pu)),
                                    dot8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pu + 4U) + sub), x0, x1),
                                    ua1);
                }
            }
        }
        if (g0 + kDecodeChunkGroups < groups) __syncthreads();
    }

    if (v0) {
        ga0 = full_warp_sum(ga0);
        ua0 = full_warp_sum(ua0);
        if (lane == 0U) act_out[o0] = swiglu_clamped(ga0, ua0, swiglu_limit);
    }
    if (v1) {
        ga1 = full_warp_sum(ga1);
        ua1 = full_warp_sum(ua1);
        if (lane == 0U) act_out[o1] = swiglu_clamped(ga1, ua1, swiglu_limit);
    }
}

// Shared single-row down inner loop (2 output rows per full warp, contiguous even/odd group pairs, 4-group pipelined).
template <unsigned Threads>
__device__ __forceinline__ void single_row_down(
    const float* __restrict__ act_row, const std::uint8_t* __restrict__ down,
    std::uint32_t expert, std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t out0,
    float* __restrict__ raw_out, float* sx) {
    constexpr unsigned kWarps = Threads / 32U;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned grp_half = lane >> 4U;
    const unsigned sub = lane & 15U;
    const std::uint32_t o0 = out0 + warp;
    const std::uint32_t o1 = out0 + kWarps + warp;
    const bool v0 = (o0 < hidden);
    const bool v1 = (o1 < hidden);
    const unsigned groups = intermediate / kGroupSize;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;

    const std::uint8_t* d0_row = v0 ? (down + (static_cast<std::size_t>(expert) * hidden + o0) * row_stride) : nullptr;
    const std::uint8_t* d1_row = v1 ? (down + (static_cast<std::size_t>(expert) * hidden + o1) * row_stride) : nullptr;

    float a0 = 0.0F, a1 = 0.0F;
    for (unsigned g0 = 0U; g0 < groups; g0 += kDecodeChunkGroups) {
        const unsigned cg = (groups - g0 < kDecodeChunkGroups) ? (groups - g0) : kDecodeChunkGroups;
        const unsigned f4_count = (cg * kGroupSize) >> 2;
        const auto* src4 = reinterpret_cast<const float4*>(act_row + static_cast<std::size_t>(g0) * kGroupSize);
        auto* dst4 = reinterpret_cast<float4*>(sx);
        for (unsigned i = t; i < f4_count; i += Threads) dst4[i] = src4[i];
        __syncthreads();

        const auto* sx4 = reinterpret_cast<const float4*>(sx);
        unsigned lg_pair = 0U;
        for (; lg_pair + 3U < cg; lg_pair += 4U) {
            const unsigned ga = g0 + lg_pair + grp_half;
            const unsigned gb = ga + 2U;
            float s0a = 0.0F, s0b = 0.0F, s1a = 0.0F, s1b = 0.0F;
            std::uint32_t w0a = 0U, w0b = 0U, w1a = 0U, w1b = 0U;
            if (v0) {
                const std::uint8_t* pa = d0_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* pb = d0_row + static_cast<std::size_t>(gb) * kBlockBytes;
                s0a = ld_f32_ro(reinterpret_cast<const float*>(pa));
                w0a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pa + 4U) + sub);
                s0b = ld_f32_ro(reinterpret_cast<const float*>(pb));
                w0b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pb + 4U) + sub);
            }
            if (v1) {
                const std::uint8_t* pa = d1_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* pb = d1_row + static_cast<std::size_t>(gb) * kBlockBytes;
                s1a = ld_f32_ro(reinterpret_cast<const float*>(pa));
                w1a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pa + 4U) + sub);
                s1b = ld_f32_ro(reinterpret_cast<const float*>(pb));
                w1b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pb + 4U) + sub);
            }
            const unsigned xb_a = ((lg_pair + grp_half) * kGroupSize + sub * 8U) >> 2;
            const float4 xa0 = sx4[xb_a], xa1 = sx4[xb_a + 1U];
            const unsigned xb_b = ((lg_pair + grp_half + 2U) * kGroupSize + sub * 8U) >> 2;
            const float4 xb0 = sx4[xb_b], xb1 = sx4[xb_b + 1U];
            if (v0) {
                a0 = __fmaf_rn(s0a, dot8_nibble_f32(w0a, xa0, xa1), a0);
                a0 = __fmaf_rn(s0b, dot8_nibble_f32(w0b, xb0, xb1), a0);
            }
            if (v1) {
                a1 = __fmaf_rn(s1a, dot8_nibble_f32(w1a, xa0, xa1), a1);
                a1 = __fmaf_rn(s1b, dot8_nibble_f32(w1b, xb0, xb1), a1);
            }
        }
        for (; lg_pair < cg; lg_pair += 2U) {
            const unsigned lg = lg_pair + grp_half;
            if (lg < cg) {
                const unsigned g = g0 + lg;
                const unsigned xb = (lg * kGroupSize + sub * 8U) >> 2;
                const float4 x0 = sx4[xb], x1 = sx4[xb + 1U];
                if (v0) {
                    const std::uint8_t* p = d0_row + static_cast<std::size_t>(g) * kBlockBytes;
                    a0 = __fmaf_rn(ld_f32_ro(reinterpret_cast<const float*>(p)),
                                   dot8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(p + 4U) + sub), x0, x1),
                                   a0);
                }
                if (v1) {
                    const std::uint8_t* p = d1_row + static_cast<std::size_t>(g) * kBlockBytes;
                    a1 = __fmaf_rn(ld_f32_ro(reinterpret_cast<const float*>(p)),
                                   dot8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(p + 4U) + sub), x0, x1),
                                   a1);
                }
            }
        }
        if (g0 + kDecodeChunkGroups < groups) __syncthreads();
    }

    if (v0) {
        a0 = full_warp_sum(a0);
        if (lane == 0U) raw_out[o0] = a0;
    }
    if (v1) {
        a1 = full_warp_sum(a1);
        if (lane == 0U) raw_out[o1] = a1;
    }
}

__global__ __launch_bounds__(kDecodeR1Threads) void moe_decode_r1_gate_up_swiglu_kernel(
    const float* __restrict__ input, const std::uint8_t* __restrict__ gate, const std::uint8_t* __restrict__ up,
    const std::uint32_t* __restrict__ routes, std::uint32_t hidden, std::uint32_t intermediate,
    std::uint32_t experts, bool fused_gate_up, float swiglu_limit,
    float* __restrict__ act_scratch, std::uint32_t* __restrict__ status) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t expert = routes[slot];
    if (expert >= experts) {
        if (status != nullptr && blockIdx.x == 0U && threadIdx.x == 0U) atomicOr(status, 1U);
        return;
    }
    __shared__ __align__(16) float sx[kDecodeChunkGroups * kGroupSize];
    single_row_gate_up_swiglu<kDecodeR1Threads>(input, gate, up, expert, hidden, intermediate,
                                                blockIdx.x * kDecodeR1RowsPerBlock, fused_gate_up, swiglu_limit,
                                                act_scratch + static_cast<std::size_t>(slot) * intermediate, sx);
}

__global__ __launch_bounds__(kDecodeR1Threads) void moe_decode_r1_down_kernel(
    const float* __restrict__ act_scratch, const std::uint8_t* __restrict__ down,
    const std::uint32_t* __restrict__ routes, std::uint32_t hidden, std::uint32_t intermediate,
    std::uint32_t experts, float* __restrict__ rawdots) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t expert = routes[slot];
    if (expert >= experts) return;
    __shared__ __align__(16) float sx[kDecodeChunkGroups * kGroupSize];
    single_row_down<kDecodeR1Threads>(act_scratch + static_cast<std::size_t>(slot) * intermediate, down, expert,
                                      hidden, intermediate, blockIdx.x * kDecodeR1RowsPerBlock,
                                      rawdots + static_cast<std::size_t>(slot) * hidden, sx);
}

// ============================================================================================================
// 2. Verify Union (R=2..8): Parallel smem union builder (<2 us) + fast weight-reusing kernels (0 ULP vs R x R=1)
// ============================================================================================================

// Parallel 128-thread builder in shared memory: exact first-occurrence order of expert_union::build().
__global__ __launch_bounds__(128) void build_expert_union_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t rows, std::uint32_t top_k,
    std::uint32_t experts, eu::Plan* __restrict__ plan, std::uint32_t* __restrict__ status) {
    __shared__ std::uint32_t s_routes[eu::max_assignments];
    __shared__ std::uint32_t s_first[eu::max_assignments];
    __shared__ std::uint32_t s_err;

    const unsigned t = threadIdx.x;
    const std::uint32_t total = rows * top_k;
    if (t == 0U) s_err = 0U;
    __syncthreads();

    if (t < total) {
        const std::uint32_t e = routes[t];
        s_routes[t] = e;
        if (e >= experts) atomicOr(&s_err, 1U);
    }
    __syncthreads();

    // Check first occurrence and duplicate-within-row in parallel across all <= 128 assignments.
    std::uint32_t is_first = 0U;
    if (t < total && s_err == 0U) {
        const std::uint32_t e = s_routes[t];
        const std::uint32_t my_row = t / top_k;
        is_first = 1U;
        for (unsigned p = 0U; p < t; ++p) {
            if (s_routes[p] == e) {
                is_first = 0U;
                if (p / top_k == my_row) atomicOr(&s_err, 1U);
            }
        }
    }
    s_first[t] = is_first;
    __syncthreads();

    // Exclusive scan over s_first[0..127] (7-step Hillis-Steele in smem).
    for (unsigned offset = 1U; offset < 128U; offset <<= 1U) {
        const std::uint32_t val = (t >= offset) ? s_first[t - offset] : 0U;
        __syncthreads();
        s_first[t] += val;
        __syncthreads();
    }

    const std::uint32_t count = s_first[127];
    if (t == 0U) {
        plan->header.count = s_err ? 0U : count;
        plan->header.rows = rows;
        plan->header.top_k = top_k;
        plan->header.reserved = 0U;
        if (s_err && status != nullptr) atomicOr(status, s_err);
    }
    if (s_err != 0U || is_first == 0U) return;

    const std::uint32_t u = s_first[t] - 1U;
    const std::uint32_t e = s_routes[t];
    eu::Entry entry{};
    entry.expert = e;
#pragma unroll
    for (unsigned r = 0U; r < eu::max_rows; ++r) entry.slot[r] = eu::no_slot;
    for (std::uint32_t r = 0U; r < rows; ++r) {
        const std::uint32_t base = r * top_k;
        for (std::uint32_t s = 0U; s < top_k; ++s) {
            if (s_routes[base + s] == e) {
                entry.slot[r] = static_cast<std::uint8_t>(s);
                break;
            }
        }
    }
    plan->entries[u] = entry;
}

constexpr unsigned kUnionChunkGroups = 4U;       // For prefill count<=8 (512 floats x 8 rows = 16 KB)
constexpr unsigned kUnionMaxSmemBytes = 24576U;  // 24 KiB: 0 reloads for R<=4, 4 CTAs/SM occupancy for R=5..8!
constexpr unsigned kUnionDownMaxSmemBytes = 16384U;  // Down is 1-pass (zero reload), so 16 KB gives 6 CTAs/SM occupancy!

// Computes how many 128-element groups fit in `max_smem` bytes for `rows` union rows.
constexpr unsigned union_chunk_groups(std::uint32_t rows, std::uint32_t groups,
                                      unsigned max_smem = kUnionMaxSmemBytes) noexcept {
    unsigned max_g = (max_smem / static_cast<unsigned>(sizeof(float))) / (rows * kGroupSize);
    if (max_g == 0U) return 1U;
    if (max_g < groups) {
        // Keep multi-chunk steps even so lanes 0..15 / 16..31 preserve even/odd group parity (0-ULP vs R=1).
        if (max_g >= 2U) max_g &= ~1U;
        return max_g;
    }
    return groups;
}

// Single-launch Verify Union gate/up + SwiGLU (32 outputs/CTA, dynamic SMEM sized to R -> 12/24/48 KB for R=2/4/8):
//   - Early-exits uid >= count in registers (zero __syncthreads()).
//   - m == 1: loads x ONCE into SMEM (6 KB for L=1536) and computes 32 outputs (2x16 full-warp contiguous pairs).
//   - m >= 2: stages ALL 12 groups (L=1536) ONCE into dynamic SMEM across all 4 passes (ZERO pass-1 global input reload,
//     only ONE __syncthreads() per CTA for the entire matrix!) + 4-group pipelined full-warp loads.
//   - 0-ULP bitwise identical to R independent moe_decode_r1 calls!
__global__ __launch_bounds__(kDecodeThreads) void moe_union_gate_up_swiglu_kernel(
    const float* __restrict__ input, const std::uint8_t* __restrict__ gate, const std::uint8_t* __restrict__ up,
    const eu::Plan* __restrict__ plan, std::uint32_t hidden, std::uint32_t intermediate,
    std::uint32_t top_k, bool fused_gate_up, float swiglu_limit, unsigned chunk_groups,
    float* __restrict__ act_scratch) {
    const std::uint32_t uid = blockIdx.y;
    if (uid >= plan->header.count) return;

    const eu::Entry entry = plan->entries[uid];
    const std::uint32_t num_rows = plan->header.rows;
    std::uint32_t r_arr[kMaxUnionRows];
    std::uint32_t s_arr[kMaxUnionRows];
    std::uint32_t m = 0U;
#pragma unroll
    for (std::uint32_t r = 0U; r < eu::max_rows; ++r) {
        if (r < num_rows && entry.slot[r] != eu::no_slot) {
            r_arr[m] = r;
            s_arr[m] = entry.slot[r];
            ++m;
        }
    }
    if (m == 0U) return;

    extern __shared__ __align__(16) float sx[];
    const std::uint32_t expert = entry.expert;
    const std::uint32_t out0 = blockIdx.x * kDecodeRowsPerBlock;
    const unsigned groups = hidden / kGroupSize;

    // Fast path for m == 1 (majority of entries for E=512, R<=8): 16 outputs/CTA, exact R=1 full-warp path!
    if (m == 1U) {
        const std::size_t out_slot = static_cast<std::size_t>(r_arr[0]) * top_k + s_arr[0];
        single_row_gate_up_swiglu<kDecodeThreads>(
            input + static_cast<std::size_t>(r_arr[0]) * hidden, gate, up, expert, hidden, intermediate, out0,
            fused_gate_up, swiglu_limit, act_scratch + out_slot * intermediate, sx);
        return;
    }

    // Multi-row path (m in 2..8): 8 warps x 2 passes = 16 outputs/CTA.
    // When chunk_groups >= groups (ALWAYS true for L=1536, R<=8!), ALL input rows are loaded ONCE into dynamic SMEM
    // before the pass loop -> ZERO pass-1 global input reload and only ONE __syncthreads()!
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned grp_half = lane >> 4U;
    const unsigned sub = lane & 15U;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;
    const unsigned sx_row_stride = chunk_groups * kGroupSize;
    const bool single_load = (chunk_groups >= groups);

    if (single_load) {
        const unsigned f4_per_row = (groups * kGroupSize) >> 2;
        const unsigned total_f4 = m * f4_per_row;
        for (unsigned i = t; i < total_f4; i += kDecodeThreads) {
            const unsigned a = i / f4_per_row;
            const unsigned col4 = i - a * f4_per_row;
            const auto* src4 = reinterpret_cast<const float4*>(input + static_cast<std::size_t>(r_arr[a]) * hidden);
            reinterpret_cast<float4*>(sx + a * sx_row_stride)[col4] = src4[col4];
        }
        __syncthreads();
    }

    for (unsigned pass = 0U; pass < 2U; ++pass) {
        const std::uint32_t o = out0 + pass * 8U + warp;
        const bool valid_o = (o < intermediate);
        const std::uint8_t* g_row = nullptr;
        const std::uint8_t* u_row = nullptr;
        if (valid_o) {
            resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o, row_stride, g_row, u_row);
        }

        float g_acc[kMaxUnionRows], u_acc[kMaxUnionRows];
#pragma unroll
        for (unsigned a = 0U; a < kMaxUnionRows; ++a) {
            g_acc[a] = 0.0F;
            u_acc[a] = 0.0F;
        }

        for (unsigned g0 = 0U; g0 < groups; g0 += chunk_groups) {
            const unsigned cg = (groups - g0 < chunk_groups) ? (groups - g0) : chunk_groups;
            if (!single_load) {
                const unsigned f4_per_row = (cg * kGroupSize) >> 2;
                const unsigned total_f4 = m * f4_per_row;
                for (unsigned i = t; i < total_f4; i += kDecodeThreads) {
                    const unsigned a = i / f4_per_row;
                    const unsigned col4 = i - a * f4_per_row;
                    const auto* src4 = reinterpret_cast<const float4*>(
                        input + static_cast<std::size_t>(r_arr[a]) * hidden + static_cast<std::size_t>(g0) * kGroupSize);
                    reinterpret_cast<float4*>(sx + a * sx_row_stride)[col4] = src4[col4];
                }
                __syncthreads();
            }

            if (valid_o) {
                unsigned lg_pair = 0U;
                for (; lg_pair + 3U < cg; lg_pair += 4U) {
                    const unsigned ga = g0 + lg_pair + grp_half;
                    const unsigned gb = ga + 2U;
                    const std::uint8_t* gblk_a = g_row + static_cast<std::size_t>(ga) * kBlockBytes;
                    const std::uint8_t* ublk_a = u_row + static_cast<std::size_t>(ga) * kBlockBytes;
                    const std::uint8_t* gblk_b = g_row + static_cast<std::size_t>(gb) * kBlockBytes;
                    const std::uint8_t* ublk_b = u_row + static_cast<std::size_t>(gb) * kBlockBytes;
                    const float gsa = ld_f32_ro(reinterpret_cast<const float*>(gblk_a));
                    const std::uint32_t gwa = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(gblk_a + 4U) + sub);
                    const float usa = ld_f32_ro(reinterpret_cast<const float*>(ublk_a));
                    const std::uint32_t uwa = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(ublk_a + 4U) + sub);
                    const float gsb = ld_f32_ro(reinterpret_cast<const float*>(gblk_b));
                    const std::uint32_t gwb = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(gblk_b + 4U) + sub);
                    const float usb = ld_f32_ro(reinterpret_cast<const float*>(ublk_b));
                    const std::uint32_t uwb = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(ublk_b + 4U) + sub);

                    float qg[8], qu[8];
                    unpack8_nibble_f32(gwa, qg);
                    unpack8_nibble_f32(uwa, qu);
                    const unsigned xb_a = ((lg_pair + grp_half) * kGroupSize + sub * 8U) >> 2;
                    for (unsigned a = 0U; a < m; ++a) {
                        const auto* sx4 = reinterpret_cast<const float4*>(sx + a * sx_row_stride);
                        const float4 x0 = sx4[xb_a], x1 = sx4[xb_a + 1U];
                        g_acc[a] = __fmaf_rn(gsa, dot8_preunpacked(qg, x0, x1), g_acc[a]);
                        u_acc[a] = __fmaf_rn(usa, dot8_preunpacked(qu, x0, x1), u_acc[a]);
                    }

                    unpack8_nibble_f32(gwb, qg);
                    unpack8_nibble_f32(uwb, qu);
                    const unsigned xb_b = ((lg_pair + grp_half + 2U) * kGroupSize + sub * 8U) >> 2;
                    for (unsigned a = 0U; a < m; ++a) {
                        const auto* sx4 = reinterpret_cast<const float4*>(sx + a * sx_row_stride);
                        const float4 x0 = sx4[xb_b], x1 = sx4[xb_b + 1U];
                        g_acc[a] = __fmaf_rn(gsb, dot8_preunpacked(qg, x0, x1), g_acc[a]);
                        u_acc[a] = __fmaf_rn(usb, dot8_preunpacked(qu, x0, x1), u_acc[a]);
                    }
                }
                for (; lg_pair < cg; lg_pair += 2U) {
                    const unsigned lg = lg_pair + grp_half;
                    if (lg < cg) {
                        const unsigned g = g0 + lg;
                        const std::uint8_t* gblk = g_row + static_cast<std::size_t>(g) * kBlockBytes;
                        const std::uint8_t* ublk = u_row + static_cast<std::size_t>(g) * kBlockBytes;
                        const float gs = ld_f32_ro(reinterpret_cast<const float*>(gblk));
                        const std::uint32_t gw = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(gblk + 4U) + sub);
                        const float us = ld_f32_ro(reinterpret_cast<const float*>(ublk));
                        const std::uint32_t uw = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(ublk + 4U) + sub);
                        float qg[8], qu[8];
                        unpack8_nibble_f32(gw, qg);
                        unpack8_nibble_f32(uw, qu);
                        const unsigned xbase4 = (lg * kGroupSize + sub * 8U) >> 2;
                        for (unsigned a = 0U; a < m; ++a) {
                            const auto* sx4 = reinterpret_cast<const float4*>(sx + a * sx_row_stride);
                            const float4 x0 = sx4[xbase4], x1 = sx4[xbase4 + 1U];
                            g_acc[a] = __fmaf_rn(gs, dot8_preunpacked(qg, x0, x1), g_acc[a]);
                            u_acc[a] = __fmaf_rn(us, dot8_preunpacked(qu, x0, x1), u_acc[a]);
                        }
                    }
                }
            }
            if (!single_load && (g0 + chunk_groups < groups || pass == 0U)) __syncthreads();
        }

        if (valid_o) {
            for (unsigned a = 0U; a < m; ++a) {
                const float gv = full_warp_sum(g_acc[a]);
                const float uv = full_warp_sum(u_acc[a]);
                if (lane == 0U) {
                    const std::size_t out_slot = static_cast<std::size_t>(r_arr[a]) * top_k + s_arr[a];
                    act_scratch[out_slot * intermediate + o] = swiglu_clamped(gv, uv, swiglu_limit);
                }
            }
        }
    }
}

// Single-launch Verify Union down projection (32 outputs/CTA, dynamic SMEM sized to R, ZERO reload across passes!).
__global__ __launch_bounds__(kDecodeThreads) void moe_union_down_kernel(
    const float* __restrict__ act_scratch, const std::uint8_t* __restrict__ down,
    const eu::Plan* __restrict__ plan, std::uint32_t hidden, std::uint32_t intermediate,
    std::uint32_t top_k, unsigned chunk_groups, float* __restrict__ rawdots) {
    const std::uint32_t uid = blockIdx.y;
    if (uid >= plan->header.count) return;

    const eu::Entry entry = plan->entries[uid];
    const std::uint32_t num_rows = plan->header.rows;
    std::uint32_t assign_arr[kMaxUnionRows];
    std::uint32_t m = 0U;
#pragma unroll
    for (std::uint32_t r = 0U; r < eu::max_rows; ++r) {
        if (r < num_rows && entry.slot[r] != eu::no_slot) {
            assign_arr[m] = r * top_k + entry.slot[r];
            ++m;
        }
    }
    if (m == 0U) return;

    extern __shared__ __align__(16) float sx[];
    const std::uint32_t expert = entry.expert;
    const std::uint32_t out0 = blockIdx.x * kDecodeRowsPerBlock;
    const unsigned groups = intermediate / kGroupSize;

    if (m == 1U) {
        const std::size_t assign = assign_arr[0];
        single_row_down<kDecodeThreads>(
            act_scratch + assign * intermediate, down, expert, hidden, intermediate, out0,
            rawdots + assign * hidden, sx);
        return;
    }

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned grp_half = lane >> 4U;
    const unsigned sub = lane & 15U;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;
    const unsigned sx_row_stride = chunk_groups * kGroupSize;
    const bool single_load = (chunk_groups >= groups);

    if (single_load) {
        const unsigned f4_per_row = (groups * kGroupSize) >> 2;
        const unsigned total_f4 = m * f4_per_row;
        for (unsigned i = t; i < total_f4; i += kDecodeThreads) {
            const unsigned a = i / f4_per_row;
            const unsigned col4 = i - a * f4_per_row;
            const auto* src4 = reinterpret_cast<const float4*>(
                act_scratch + static_cast<std::size_t>(assign_arr[a]) * intermediate);
            reinterpret_cast<float4*>(sx + a * sx_row_stride)[col4] = src4[col4];
        }
        __syncthreads();
    }

    // 1 single pass: 8 warps x 2 outputs/warp = 16 outputs/CTA (zero pass-1 reload!).
    {
        const std::uint32_t o0 = out0 + warp;
        const std::uint32_t o1 = out0 + 8U + warp;
        const bool v0 = (o0 < hidden);
        const bool v1 = (o1 < hidden);
        const std::uint8_t* d0_row = v0 ? (down + (static_cast<std::size_t>(expert) * hidden + o0) * row_stride) : nullptr;
        const std::uint8_t* d1_row = v1 ? (down + (static_cast<std::size_t>(expert) * hidden + o1) * row_stride) : nullptr;

        float acc0[kMaxUnionRows], acc1[kMaxUnionRows];
#pragma unroll
        for (unsigned a = 0U; a < kMaxUnionRows; ++a) {
            acc0[a] = 0.0F;
            acc1[a] = 0.0F;
        }

        for (unsigned g0 = 0U; g0 < groups; g0 += chunk_groups) {
            const unsigned cg = (groups - g0 < chunk_groups) ? (groups - g0) : chunk_groups;
            if (!single_load) {
                const unsigned f4_per_row = (cg * kGroupSize) >> 2;
                const unsigned total_f4 = m * f4_per_row;
                for (unsigned i = t; i < total_f4; i += kDecodeThreads) {
                    const unsigned a = i / f4_per_row;
                    const unsigned col4 = i - a * f4_per_row;
                    const auto* src4 = reinterpret_cast<const float4*>(
                        act_scratch + static_cast<std::size_t>(assign_arr[a]) * intermediate +
                        static_cast<std::size_t>(g0) * kGroupSize);
                    reinterpret_cast<float4*>(sx + a * sx_row_stride)[col4] = src4[col4];
                }
                __syncthreads();
            }

            unsigned lg_pair = 0U;
            for (; lg_pair + 3U < cg; lg_pair += 4U) {
                const unsigned ga = g0 + lg_pair + grp_half;
                const unsigned gb = ga + 2U;
                float s0a = 0.0F, s0b = 0.0F, s1a = 0.0F, s1b = 0.0F;
                std::uint32_t w0a = 0U, w0b = 0U, w1a = 0U, w1b = 0U;
                if (v0) {
                    const std::uint8_t* pa = d0_row + static_cast<std::size_t>(ga) * kBlockBytes;
                    const std::uint8_t* pb = d0_row + static_cast<std::size_t>(gb) * kBlockBytes;
                    s0a = ld_f32_ro(reinterpret_cast<const float*>(pa));
                    w0a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pa + 4U) + sub);
                    s0b = ld_f32_ro(reinterpret_cast<const float*>(pb));
                    w0b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pb + 4U) + sub);
                }
                if (v1) {
                    const std::uint8_t* pa = d1_row + static_cast<std::size_t>(ga) * kBlockBytes;
                    const std::uint8_t* pb = d1_row + static_cast<std::size_t>(gb) * kBlockBytes;
                    s1a = ld_f32_ro(reinterpret_cast<const float*>(pa));
                    w1a = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pa + 4U) + sub);
                    s1b = ld_f32_ro(reinterpret_cast<const float*>(pb));
                    w1b = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(pb + 4U) + sub);
                }
                float q0[8], q1[8];
                if (v0) unpack8_nibble_f32(w0a, q0);
                if (v1) unpack8_nibble_f32(w1a, q1);
                const unsigned xb_a = ((lg_pair + grp_half) * kGroupSize + sub * 8U) >> 2;
                for (unsigned a = 0U; a < m; ++a) {
                    const auto* sx4 = reinterpret_cast<const float4*>(sx + a * sx_row_stride);
                    const float4 x0 = sx4[xb_a], x1 = sx4[xb_a + 1U];
                    if (v0) acc0[a] = __fmaf_rn(s0a, dot8_preunpacked(q0, x0, x1), acc0[a]);
                    if (v1) acc1[a] = __fmaf_rn(s1a, dot8_preunpacked(q1, x0, x1), acc1[a]);
                }
                if (v0) unpack8_nibble_f32(w0b, q0);
                if (v1) unpack8_nibble_f32(w1b, q1);
                const unsigned xb_b = ((lg_pair + grp_half + 2U) * kGroupSize + sub * 8U) >> 2;
                for (unsigned a = 0U; a < m; ++a) {
                    const auto* sx4 = reinterpret_cast<const float4*>(sx + a * sx_row_stride);
                    const float4 x0 = sx4[xb_b], x1 = sx4[xb_b + 1U];
                    if (v0) acc0[a] = __fmaf_rn(s0b, dot8_preunpacked(q0, x0, x1), acc0[a]);
                    if (v1) acc1[a] = __fmaf_rn(s1b, dot8_preunpacked(q1, x0, x1), acc1[a]);
                }
            }
            for (; lg_pair < cg; lg_pair += 2U) {
                const unsigned lg = lg_pair + grp_half;
                if (lg < cg) {
                    const unsigned g = g0 + lg;
                    float q0[8], q1[8];
                    float s0 = 0.0F, s1 = 0.0F;
                    if (v0) {
                        const std::uint8_t* blk = d0_row + static_cast<std::size_t>(g) * kBlockBytes;
                        s0 = ld_f32_ro(reinterpret_cast<const float*>(blk));
                        unpack8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + sub), q0);
                    }
                    if (v1) {
                        const std::uint8_t* blk = d1_row + static_cast<std::size_t>(g) * kBlockBytes;
                        s1 = ld_f32_ro(reinterpret_cast<const float*>(blk));
                        unpack8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + sub), q1);
                    }
                    const unsigned xbase4 = (lg * kGroupSize + sub * 8U) >> 2;
                    for (unsigned a = 0U; a < m; ++a) {
                        const auto* sx4 = reinterpret_cast<const float4*>(sx + a * sx_row_stride);
                        const float4 x0 = sx4[xbase4], x1 = sx4[xbase4 + 1U];
                        if (v0) acc0[a] = __fmaf_rn(s0, dot8_preunpacked(q0, x0, x1), acc0[a]);
                        if (v1) acc1[a] = __fmaf_rn(s1, dot8_preunpacked(q1, x0, x1), acc1[a]);
                    }
                }
            }
            if (!single_load && (g0 + chunk_groups < groups)) __syncthreads();
        }

        for (unsigned a = 0U; a < m; ++a) {
            if (v0) {
                const float y0 = full_warp_sum(acc0[a]);
                if (lane == 0U) rawdots[static_cast<std::size_t>(assign_arr[a]) * hidden + o0] = y0;
            }
            if (v1) {
                const float y1 = full_warp_sum(acc1[a]);
                if (lane == 0U) rawdots[static_cast<std::size_t>(assign_arr[a]) * hidden + o1] = y1;
            }
        }
    }
}

// ============================================================================================================
// 3. Deterministic Weighted Combine Epilogue
// ============================================================================================================

template <CombineMode Mode>
__global__ __launch_bounds__(256) void moe_combine_vec4_kernel(
    const float* __restrict__ rawdots, const float* __restrict__ route_weights,
    const float* __restrict__ base, std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
    float* __restrict__ combined) {
    const std::uint32_t hidden4 = hidden >> 2U;
    const std::size_t idx4 = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total4 = static_cast<std::size_t>(rows) * hidden4;
    if (idx4 >= total4) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx4 / hidden4);
    const std::uint32_t d4 = static_cast<std::uint32_t>(idx4 - static_cast<std::size_t>(r) * hidden4);
    const float* rw = route_weights ? (route_weights + static_cast<std::size_t>(r) * top_k) : nullptr;
    const auto* eo_base =
        reinterpret_cast<const float4*>(rawdots + static_cast<std::size_t>(r) * top_k * hidden) + d4;

    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const float4 e = __ldcs(eo_base + static_cast<std::size_t>(k) * hidden4);
        const float w = rw ? __ldg(rw + k) : 1.0F;
        if constexpr (Mode == CombineMode::fma_f32) {
            a0 = __fmaf_rn(w, e.x, a0);
            a1 = __fmaf_rn(w, e.y, a1);
            a2 = __fmaf_rn(w, e.z, a2);
            a3 = __fmaf_rn(w, e.w, a3);
        } else if constexpr (Mode == CombineMode::bf16_steps) {
            const float t0 = rw ? ::strix::numeric::round_to_bf16(e.x * w) : e.x;
            const float t1 = rw ? ::strix::numeric::round_to_bf16(e.y * w) : e.y;
            const float t2 = rw ? ::strix::numeric::round_to_bf16(e.z * w) : e.z;
            const float t3 = rw ? ::strix::numeric::round_to_bf16(e.w * w) : e.w;
            a0 = ::strix::numeric::round_to_bf16(a0 + t0);
            a1 = ::strix::numeric::round_to_bf16(a1 + t1);
            a2 = ::strix::numeric::round_to_bf16(a2 + t2);
            a3 = ::strix::numeric::round_to_bf16(a3 + t3);
        } else {
            a0 = a0 + (w * e.x);
            a1 = a1 + (w * e.y);
            a2 = a2 + (w * e.z);
            a3 = a3 + (w * e.w);
        }
    }
    const float4 b = base ? reinterpret_cast<const float4*>(base)[idx4] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 out{};
    if constexpr (Mode == CombineMode::f32_steps_bf16) {
        out.x = ::strix::numeric::round_to_bf16(base ? (a0 + b.x) : a0);
        out.y = ::strix::numeric::round_to_bf16(base ? (a1 + b.y) : a1);
        out.z = ::strix::numeric::round_to_bf16(base ? (a2 + b.z) : a2);
        out.w = ::strix::numeric::round_to_bf16(base ? (a3 + b.w) : a3);
    } else if constexpr (Mode == CombineMode::bf16_steps) {
        out.x = base ? ::strix::numeric::round_to_bf16(a0 + b.x) : a0;
        out.y = base ? ::strix::numeric::round_to_bf16(a1 + b.y) : a1;
        out.z = base ? ::strix::numeric::round_to_bf16(a2 + b.z) : a2;
        out.w = base ? ::strix::numeric::round_to_bf16(a3 + b.w) : a3;
    } else {
        out.x = base ? (a0 + b.x) : a0;
        out.y = base ? (a1 + b.y) : a1;
        out.z = base ? (a2 + b.z) : a2;
        out.w = base ? (a3 + b.w) : a3;
    }
    reinterpret_cast<float4*>(combined)[idx4] = out;
}

template <CombineMode Mode>
__global__ __launch_bounds__(256) void moe_combine_bf16_vec4_kernel(
    const std::uint16_t* __restrict__ rawdots_bf16, const float* __restrict__ route_weights,
    const float* __restrict__ base, std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
    float* __restrict__ combined) {
    const std::uint32_t hidden4 = hidden >> 2U;
    const std::size_t idx4 = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total4 = static_cast<std::size_t>(rows) * hidden4;
    if (idx4 >= total4) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx4 / hidden4);
    const std::uint32_t d4 = static_cast<std::uint32_t>(idx4 - static_cast<std::size_t>(r) * hidden4);
    const float* rw = route_weights ? (route_weights + static_cast<std::size_t>(r) * top_k) : nullptr;
    const auto* eo_base =
        reinterpret_cast<const uint2*>(rawdots_bf16 + static_cast<std::size_t>(r) * top_k * hidden) + d4;

    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const uint2 p = eo_base[static_cast<std::size_t>(k) * hidden4];
        const float e0 = __uint_as_float(p.x << 16U);
        const float e1 = __uint_as_float(p.x & 0xFFFF0000U);
        const float e2 = __uint_as_float(p.y << 16U);
        const float e3 = __uint_as_float(p.y & 0xFFFF0000U);
        const float w = rw ? __ldg(rw + k) : 1.0F;
        if constexpr (Mode == CombineMode::fma_f32) {
            a0 = __fmaf_rn(w, e0, a0);
            a1 = __fmaf_rn(w, e1, a1);
            a2 = __fmaf_rn(w, e2, a2);
            a3 = __fmaf_rn(w, e3, a3);
        } else if constexpr (Mode == CombineMode::bf16_steps) {
            const float t0 = rw ? ::strix::numeric::round_to_bf16(e0 * w) : e0;
            const float t1 = rw ? ::strix::numeric::round_to_bf16(e1 * w) : e1;
            const float t2 = rw ? ::strix::numeric::round_to_bf16(e2 * w) : e2;
            const float t3 = rw ? ::strix::numeric::round_to_bf16(e3 * w) : e3;
            a0 = ::strix::numeric::round_to_bf16(a0 + t0);
            a1 = ::strix::numeric::round_to_bf16(a1 + t1);
            a2 = ::strix::numeric::round_to_bf16(a2 + t2);
            a3 = ::strix::numeric::round_to_bf16(a3 + t3);
        } else {
            a0 = a0 + (w * e0);
            a1 = a1 + (w * e1);
            a2 = a2 + (w * e2);
            a3 = a3 + (w * e3);
        }
    }
    const float4 b = base ? reinterpret_cast<const float4*>(base)[idx4] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 out{};
    if constexpr (Mode == CombineMode::f32_steps_bf16) {
        out.x = ::strix::numeric::round_to_bf16(base ? (a0 + b.x) : a0);
        out.y = ::strix::numeric::round_to_bf16(base ? (a1 + b.y) : a1);
        out.z = ::strix::numeric::round_to_bf16(base ? (a2 + b.z) : a2);
        out.w = ::strix::numeric::round_to_bf16(base ? (a3 + b.w) : a3);
    } else if constexpr (Mode == CombineMode::bf16_steps) {
        out.x = base ? ::strix::numeric::round_to_bf16(a0 + b.x) : a0;
        out.y = base ? ::strix::numeric::round_to_bf16(a1 + b.y) : a1;
        out.z = base ? ::strix::numeric::round_to_bf16(a2 + b.z) : a2;
        out.w = base ? ::strix::numeric::round_to_bf16(a3 + b.w) : a3;
    } else {
        out.x = base ? (a0 + b.x) : a0;
        out.y = base ? (a1 + b.y) : a1;
        out.z = base ? (a2 + b.z) : a2;
        out.w = base ? (a3 + b.w) : a3;
    }
    reinterpret_cast<float4*>(combined)[idx4] = out;
}

template <CombineMode Mode>
__global__ __launch_bounds__(256) void moe_combine_kernel(
    const float* __restrict__ rawdots, const float* __restrict__ route_weights,
    const float* __restrict__ base, std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
    float* __restrict__ combined) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * hidden;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / hidden);
    const std::uint32_t d = static_cast<std::uint32_t>(idx % hidden);
    const float* rw = route_weights ? (route_weights + static_cast<std::size_t>(r) * top_k) : nullptr;
    const float* eo_base = rawdots + static_cast<std::size_t>(r) * top_k * hidden + d;

    float acc = 0.0F;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const float e = eo_base[static_cast<std::size_t>(k) * hidden];
        const float w = rw ? rw[k] : 1.0F;
        if constexpr (Mode == CombineMode::fma_f32) {
            acc = __fmaf_rn(w, e, acc);
        } else if constexpr (Mode == CombineMode::bf16_steps) {
            const float term = rw ? ::strix::numeric::round_to_bf16(e * w) : e;
            acc = ::strix::numeric::round_to_bf16(acc + term);
        } else {
            acc = acc + (w * e);
        }
    }
    if constexpr (Mode == CombineMode::f32_steps_bf16) {
        combined[idx] = ::strix::numeric::round_to_bf16(base ? (acc + base[idx]) : acc);
    } else if constexpr (Mode == CombineMode::bf16_steps) {
        combined[idx] = base ? ::strix::numeric::round_to_bf16(acc + base[idx]) : acc;
    } else {
        combined[idx] = base ? (acc + base[idx]) : acc;
    }
}

// ============================================================================================================
// 4. Grouped/Batched Prefill (R=1..4096): Warp-Parallel Deterministic CSR + Adaptive Half-Warp / TF32 MMA
// ============================================================================================================

constexpr unsigned kMaxFastCsrExperts = 1024U;
constexpr unsigned kCsrWarps = 8U;  // 256 threads / 32 lanes
constexpr std::uint32_t kMaxCsrMultiBlocks = 64U;
constexpr std::uint32_t kCsrMultiMinAssign = 4096U;
constexpr std::uint32_t kCsrAssignPerBlock = 1024U;

constexpr std::uint32_t csr_multi_blocks_for(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts) noexcept {
    const std::uint64_t assign = static_cast<std::uint64_t>(rows) * top_k;
    if (experts == 0U || experts > kMaxFastCsrExperts || assign < kCsrMultiMinAssign) return 0U;
    const std::uint64_t blocks = assign / kCsrAssignPerBlock;
    if (blocks < 2U) return 0U;
    return static_cast<std::uint32_t>((blocks < kMaxCsrMultiBlocks) ? blocks : kMaxCsrMultiBlocks);
}

// Multi-CTA deterministic CSR Stage 1: B CTAs histogram strictly contiguous slices [b_begin, b_end).
__global__ __launch_bounds__(256) void build_prefill_csr_hist_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t total, std::uint32_t experts,
    std::uint32_t num_blocks, std::uint32_t* __restrict__ block_counts, std::uint32_t* __restrict__ status) {
    __shared__ std::uint32_t s_counts[kMaxFastCsrExperts];
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t b = blockIdx.x;

    for (std::uint32_t e = t; e < experts; e += 256U) s_counts[e] = 0U;
    __syncthreads();

    const std::uint32_t per_block = (total + num_blocks - 1U) / num_blocks;
    const std::uint64_t bb64 = static_cast<std::uint64_t>(b) * per_block;
    const std::uint64_t be64 = static_cast<std::uint64_t>(b + 1U) * per_block;
    const std::uint32_t b_begin = (bb64 < total) ? static_cast<std::uint32_t>(bb64) : total;
    const std::uint32_t b_end = (be64 < total) ? static_cast<std::uint32_t>(be64) : total;

    for (std::uint32_t base = b_begin + w * 32U; base < b_end; base += 256U) {
        const std::uint32_t i = base + lane;
        const bool in_range = (i < b_end);
        const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
        const bool valid = in_range && (e < experts);
        if (in_range && !valid && status != nullptr) atomicOr(status, 1U);
        const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned match = __match_any_sync(active, e);
            const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
            if (lane == leader) {
                atomicAdd(&s_counts[e], static_cast<std::uint32_t>(__popc(match)));
            }
        }
    }
    __syncthreads();

    std::uint32_t* dst = block_counts + static_cast<std::size_t>(b) * experts;
    for (std::uint32_t e = t; e < experts; e += 256U) dst[e] = s_counts[e];
}

// Multi-CTA deterministic CSR Stage 2: 1 CTA reduces per-block counts, runs parallel expert/tile prefix scan,
// writes CSR metadata, and converts block_counts[b][e] in-place into deterministic per-block starting cursors.
__global__ __launch_bounds__(256) void build_prefill_csr_scan_kernel(
    std::uint32_t experts, std::uint32_t num_blocks, PrefillCsrPlan csr) {
    __shared__ std::uint32_t s_offsets[kMaxFastCsrExperts + 1U];
    __shared__ std::uint32_t s_tile_base[kMaxFastCsrExperts + 1U];
    __shared__ std::uint32_t s_wsum_off[kCsrWarps];
    __shared__ std::uint32_t s_wsum_tile[kCsrWarps];
    __shared__ std::uint32_t s_chunk_off;
    __shared__ std::uint32_t s_chunk_tile;

    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;

    for (std::uint32_t e = t; e < experts; e += 256U) {
        std::uint32_t sum = 0U;
        for (std::uint32_t b = 0U; b < num_blocks; ++b) {
            const std::size_t idx = static_cast<std::size_t>(b) * experts + e;
            const std::uint32_t c = csr.block_counts[idx];
            csr.block_counts[idx] = sum;
            sum += c;
        }
        s_offsets[e] = sum;
        s_tile_base[e] = (sum + kPrefillTileM - 1U) / kPrefillTileM;
    }
    __syncthreads();

    std::uint32_t carry_off = 0U;
    std::uint32_t carry_tile = 0U;
    for (std::uint32_t chunk_base = 0U; chunk_base < experts; chunk_base += 256U) {
        const std::uint32_t e = chunk_base + t;
        const std::uint32_t v_off = (e < experts) ? s_offsets[e] : 0U;
        const std::uint32_t v_tile = (e < experts) ? s_tile_base[e] : 0U;

        std::uint32_t inc_off = v_off;
        std::uint32_t inc_tile = v_tile;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t up_off = __shfl_up_sync(0xFFFFFFFFU, inc_off, d);
            const std::uint32_t up_tile = __shfl_up_sync(0xFFFFFFFFU, inc_tile, d);
            if (lane >= static_cast<unsigned>(d)) {
                inc_off += up_off;
                inc_tile += up_tile;
            }
        }
        if (lane == 31U) {
            s_wsum_off[w] = inc_off;
            s_wsum_tile[w] = inc_tile;
        }
        __syncthreads();

        if (w == 0U) {
            const std::uint32_t wo = (lane < kCsrWarps) ? s_wsum_off[lane] : 0U;
            const std::uint32_t wt = (lane < kCsrWarps) ? s_wsum_tile[lane] : 0U;
            std::uint32_t io = wo;
            std::uint32_t it = wt;
#pragma unroll
            for (int d = 1; d < static_cast<int>(kCsrWarps); d <<= 1) {
                const std::uint32_t uo = __shfl_up_sync(0xFFFFFFFFU, io, d);
                const std::uint32_t ut = __shfl_up_sync(0xFFFFFFFFU, it, d);
                if (lane >= static_cast<unsigned>(d)) {
                    io += uo;
                    it += ut;
                }
            }
            if (lane < kCsrWarps) {
                s_wsum_off[lane] = io - wo;
                s_wsum_tile[lane] = it - wt;
            }
            if (lane == kCsrWarps - 1U) {
                s_chunk_off = io;
                s_chunk_tile = it;
            }
        }
        __syncthreads();

        if (e < experts) {
            const std::uint32_t ex_off = carry_off + s_wsum_off[w] + (inc_off - v_off);
            const std::uint32_t ex_tile = carry_tile + s_wsum_tile[w] + (inc_tile - v_tile);
            csr.counts[e] = v_off;
            csr.offsets[e] = ex_off;
            for (std::uint32_t k = 0U; k < v_tile; ++k) {
                if (ex_tile + k < csr.max_tiles) {
                    csr.tile_experts[ex_tile + k] = e;
                    csr.tile_begins[ex_tile + k] = ex_off + k * kPrefillTileM;
                }
            }
            for (std::uint32_t b = 0U; b < num_blocks; ++b) {
                csr.block_counts[static_cast<std::size_t>(b) * experts + e] += ex_off;
            }
        }
        carry_off += s_chunk_off;
        carry_tile += s_chunk_tile;
        __syncthreads();
    }

    if (t == 0U) {
        const std::uint32_t clamped_tiles = (carry_tile <= csr.max_tiles) ? carry_tile : csr.max_tiles;
        csr.offsets[experts] = carry_off;
        csr.tile_begins[clamped_tiles] = carry_off;
        *csr.tile_count = clamped_tiles;
    }
}

// Multi-CTA deterministic CSR Stage 3: B CTAs run lock-free 8-warp local-rank scatter over their contiguous slices.
__global__ __launch_bounds__(256) void build_prefill_csr_scatter_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t total, std::uint32_t top_k,
    std::uint32_t experts, std::uint32_t num_blocks, PrefillCsrPlan csr) {
    __shared__ std::uint32_t s_warp_counts[kCsrWarps][kMaxFastCsrExperts];
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t b = blockIdx.x;

    for (unsigned u = 0U; u < kCsrWarps; ++u) {
        for (std::uint32_t e = t; e < experts; e += 256U) s_warp_counts[u][e] = 0U;
    }
    __syncthreads();

    const std::uint32_t per_block = (total + num_blocks - 1U) / num_blocks;
    const std::uint64_t bb64 = static_cast<std::uint64_t>(b) * per_block;
    const std::uint64_t be64 = static_cast<std::uint64_t>(b + 1U) * per_block;
    const std::uint32_t b_begin = (bb64 < total) ? static_cast<std::uint32_t>(bb64) : total;
    const std::uint32_t b_end = (be64 < total) ? static_cast<std::uint32_t>(be64) : total;
    const std::uint32_t b_len = b_end - b_begin;

    const std::uint32_t per_warp = (b_len + kCsrWarps - 1U) / kCsrWarps;
    const std::uint64_t wb64 = static_cast<std::uint64_t>(b_begin) + static_cast<std::uint64_t>(w) * per_warp;
    const std::uint64_t we64 = static_cast<std::uint64_t>(b_begin) + static_cast<std::uint64_t>(w + 1U) * per_warp;
    const std::uint32_t w_begin = (wb64 < b_end) ? static_cast<std::uint32_t>(wb64) : b_end;
    const std::uint32_t w_end = (we64 < b_end) ? static_cast<std::uint32_t>(we64) : b_end;

    for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
        const std::uint32_t i = base + lane;
        const bool in_range = (i < w_end);
        const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
        const bool valid = in_range && (e < experts);
        const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned match = __match_any_sync(active, e);
            const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
            if (lane == leader) {
                s_warp_counts[w][e] += static_cast<std::uint32_t>(__popc(match));
            }
        }
        __syncwarp(0xFFFFFFFFU);
    }
    __syncthreads();

    const std::uint32_t* block_base = csr.block_counts + static_cast<std::size_t>(b) * experts;
    for (std::uint32_t e = t; e < experts; e += 256U) {
        std::uint32_t cur = block_base[e];
#pragma unroll
        for (unsigned u = 0U; u < kCsrWarps; ++u) {
            const std::uint32_t c = s_warp_counts[u][e];
            s_warp_counts[u][e] = cur;
            cur += c;
        }
    }
    __syncthreads();

    const bool pow2_topk = (top_k & (top_k - 1U)) == 0U;
    const unsigned topk_shift = pow2_topk ? static_cast<unsigned>(__ffs(static_cast<int>(top_k)) - 1) : 0U;
    const std::uint32_t topk_mask = top_k - 1U;

    for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
        const std::uint32_t i = base + lane;
        const bool in_range = (i < w_end);
        const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
        const bool valid = in_range && (e < experts);
        const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned match = __match_any_sync(active, e);
            const unsigned rank = static_cast<unsigned>(__popc(match & ((1U << lane) - 1U)));
            const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
            const std::uint32_t base_pos = s_warp_counts[w][e];
            __syncwarp(active);
            if (lane == leader) {
                s_warp_counts[w][e] = base_pos + static_cast<std::uint32_t>(__popc(match));
            }
            const std::uint32_t pos = base_pos + rank;
            csr.sorted_rows[pos] = pow2_topk ? (i >> topk_shift) : (i / top_k);
            csr.sorted_slots[pos] = pow2_topk ? (i & topk_mask) : (i % top_k);
        }
        __syncwarp(0xFFFFFFFFU);
    }
}

__global__ __launch_bounds__(256) void build_prefill_csr_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t rows, std::uint32_t top_k,
    std::uint32_t experts, PrefillCsrPlan csr, std::uint32_t* __restrict__ status) {
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    const std::uint32_t total = rows * top_k;
    const bool pow2_topk = (top_k & (top_k - 1U)) == 0U;
    const unsigned topk_shift = pow2_topk ? static_cast<unsigned>(__ffs(static_cast<int>(top_k)) - 1) : 0U;
    const std::uint32_t topk_mask = top_k - 1U;

    if (experts <= kMaxFastCsrExperts) {
        // Static SMEM layout (~40.1 KiB <= 48 KiB limit):
        //   s_warp_counts[w][e]: Pass 1 holds warp w's count of expert e;
        //                        Pass 2 converts it to warp w's exact deterministic write cursor;
        //                        Pass 3 advances it lock-free per 32-lane step via __match_any_sync!
        __shared__ std::uint32_t s_warp_counts[kCsrWarps][kMaxFastCsrExperts];
        __shared__ std::uint32_t s_offsets[kMaxFastCsrExperts + 1U];
        __shared__ std::uint32_t s_tile_base[kMaxFastCsrExperts + 1U];
        __shared__ std::uint32_t s_wsum_off[kCsrWarps];
        __shared__ std::uint32_t s_wsum_tile[kCsrWarps];
        __shared__ std::uint32_t s_chunk_off;
        __shared__ std::uint32_t s_chunk_tile;

        // Zero per-warp expert histograms in parallel across all 256 threads.
        for (unsigned u = 0U; u < kCsrWarps; ++u) {
            for (std::uint32_t e = t; e < experts; e += 256U) {
                s_warp_counts[u][e] = 0U;
            }
        }
        __syncthreads();

        // Partition [0, total) into 8 strictly contiguous, ascending slices [w_begin, w_end).
        // Because w1 < w2 implies every index in slice w1 is strictly less than every index in slice w2,
        // per-warp exclusive prefixes + intra-warp local rank preserve exact ascending (row, slot) order!
        const std::uint32_t per_warp = (total + kCsrWarps - 1U) / kCsrWarps;
        const std::uint64_t wb64 = static_cast<std::uint64_t>(w) * per_warp;
        const std::uint64_t we64 = static_cast<std::uint64_t>(w + 1U) * per_warp;
        const std::uint32_t w_begin = (wb64 < total) ? static_cast<std::uint32_t>(wb64) : total;
        const std::uint32_t w_end = (we64 < total) ? static_cast<std::uint32_t>(we64) : total;

        // Pass 1: Lock-free per-warp histogram via __match_any_sync (zero cross-warp atomics!).
        for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
            const std::uint32_t i = base + lane;
            const bool in_range = (i < w_end);
            const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
            const bool valid = in_range && (e < experts);
            if (in_range && !valid && status != nullptr) {
                atomicOr(status, 1U);
            }
            const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
            if (valid) {
                const unsigned match = __match_any_sync(active, e);
                const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
                if (lane == leader) {
                    s_warp_counts[w][e] += static_cast<std::uint32_t>(__popc(match));
                }
            }
            __syncwarp(0xFFFFFFFFU);
        }
        __syncthreads();

        // Pass 2a: Reduce the 8 warp counts per expert and convert s_warp_counts[u][e] to intra-expert warp prefix.
        for (std::uint32_t e = t; e < experts; e += 256U) {
            std::uint32_t sum = 0U;
#pragma unroll
            for (unsigned u = 0U; u < kCsrWarps; ++u) {
                const std::uint32_t c = s_warp_counts[u][e];
                s_warp_counts[u][e] = sum;
                sum += c;
            }
            s_offsets[e] = sum;
            s_tile_base[e] = (sum + kPrefillTileM - 1U) / kPrefillTileM;
        }
        __syncthreads();

        // Pass 2b: Parallel block-wide exclusive prefix scan over experts (<= 4 chunks of 256 threads).
        std::uint32_t carry_off = 0U;
        std::uint32_t carry_tile = 0U;
        for (std::uint32_t chunk_base = 0U; chunk_base < experts; chunk_base += 256U) {
            const std::uint32_t e = chunk_base + t;
            const std::uint32_t v_off = (e < experts) ? s_offsets[e] : 0U;
            const std::uint32_t v_tile = (e < experts) ? s_tile_base[e] : 0U;

            std::uint32_t inc_off = v_off;
            std::uint32_t inc_tile = v_tile;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const std::uint32_t up_off = __shfl_up_sync(0xFFFFFFFFU, inc_off, d);
                const std::uint32_t up_tile = __shfl_up_sync(0xFFFFFFFFU, inc_tile, d);
                if (lane >= static_cast<unsigned>(d)) {
                    inc_off += up_off;
                    inc_tile += up_tile;
                }
            }
            if (lane == 31U) {
                s_wsum_off[w] = inc_off;
                s_wsum_tile[w] = inc_tile;
            }
            __syncthreads();

            if (w == 0U) {
                const std::uint32_t wo = (lane < kCsrWarps) ? s_wsum_off[lane] : 0U;
                const std::uint32_t wt = (lane < kCsrWarps) ? s_wsum_tile[lane] : 0U;
                std::uint32_t io = wo;
                std::uint32_t it = wt;
#pragma unroll
                for (int d = 1; d < static_cast<int>(kCsrWarps); d <<= 1) {
                    const std::uint32_t uo = __shfl_up_sync(0xFFFFFFFFU, io, d);
                    const std::uint32_t ut = __shfl_up_sync(0xFFFFFFFFU, it, d);
                    if (lane >= static_cast<unsigned>(d)) {
                        io += uo;
                        it += ut;
                    }
                }
                if (lane < kCsrWarps) {
                    s_wsum_off[lane] = io - wo;
                    s_wsum_tile[lane] = it - wt;
                }
                if (lane == kCsrWarps - 1U) {
                    s_chunk_off = io;
                    s_chunk_tile = it;
                }
            }
            __syncthreads();

            if (e < experts) {
                const std::uint32_t ex_off = carry_off + s_wsum_off[w] + (inc_off - v_off);
                const std::uint32_t ex_tile = carry_tile + s_wsum_tile[w] + (inc_tile - v_tile);
                csr.counts[e] = v_off;
                csr.offsets[e] = ex_off;
                for (std::uint32_t k = 0U; k < v_tile; ++k) {
                    if (ex_tile + k < csr.max_tiles) {
                        csr.tile_experts[ex_tile + k] = e;
                        csr.tile_begins[ex_tile + k] = ex_off + k * kPrefillTileM;
                    }
                }
#pragma unroll
                for (unsigned u = 0U; u < kCsrWarps; ++u) {
                    s_warp_counts[u][e] += ex_off;
                }
            }
            carry_off += s_chunk_off;
            carry_tile += s_chunk_tile;
            __syncthreads();
        }

        if (t == 0U) {
            const std::uint32_t clamped_tiles = (carry_tile <= csr.max_tiles) ? carry_tile : csr.max_tiles;
            csr.offsets[experts] = carry_off;
            csr.tile_begins[clamped_tiles] = carry_off;
            *csr.tile_count = clamped_tiles;
        }

        // Pass 3: Deterministic warp-parallel local-rank scatter (0-diff exact ascending (row, slot) order!).
        for (std::uint32_t base = w_begin; base < w_end; base += 32U) {
            const std::uint32_t i = base + lane;
            const bool in_range = (i < w_end);
            const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
            const bool valid = in_range && (e < experts);
            const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
            if (valid) {
                const unsigned match = __match_any_sync(active, e);
                const unsigned rank = static_cast<unsigned>(__popc(match & ((1U << lane) - 1U)));
                const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
                const std::uint32_t base_pos = s_warp_counts[w][e];
                __syncwarp(active);
                if (lane == leader) {
                    s_warp_counts[w][e] = base_pos + static_cast<std::uint32_t>(__popc(match));
                }
                const std::uint32_t pos = base_pos + rank;
                csr.sorted_rows[pos] = pow2_topk ? (i >> topk_shift) : (i / top_k);
                csr.sorted_slots[pos] = pow2_topk ? (i & topk_mask) : (i % top_k);
            }
            __syncwarp(0xFFFFFFFFU);
        }
        return;
    }

    // Fallback for E > 1024: parallel count + prefix scan + warp-parallel 32-wide deterministic scatter.
    for (std::uint32_t e = t; e < experts; e += 256U) csr.counts[e] = 0U;
    __syncthreads();
    for (std::uint32_t i = t; i < total; i += 256U) {
        const std::uint32_t e = routes[i];
        if (e < experts) atomicAdd(&csr.counts[e], 1U);
        else if (status != nullptr) atomicOr(status, 1U);
    }
    __syncthreads();
    if (t == 0U) {
        std::uint32_t off = 0U, n_tiles = 0U;
        for (std::uint32_t e = 0U; e < experts; ++e) {
            const std::uint32_t c = csr.counts[e];
            csr.offsets[e] = off;
            csr.cursors[e] = off;
            for (std::uint32_t b = 0U; b < c; b += kPrefillTileM) {
                if (n_tiles < csr.max_tiles) {
                    csr.tile_experts[n_tiles] = e;
                    csr.tile_begins[n_tiles] = off + b;
                    ++n_tiles;
                }
            }
            off += c;
        }
        csr.offsets[experts] = off;
        csr.tile_begins[n_tiles] = off;
        *csr.tile_count = n_tiles;
    }
    __syncthreads();

    if (w == 0U) {
        for (std::uint32_t base = 0U; base < total; base += 32U) {
            const std::uint32_t i = base + lane;
            const bool in_range = (i < total);
            const std::uint32_t e = in_range ? routes[i] : 0xFFFFFFFFU;
            const bool valid = in_range && (e < experts);
            const unsigned active = __ballot_sync(0xFFFFFFFFU, valid);
            if (valid) {
                const unsigned match = __match_any_sync(active, e);
                const unsigned rank = static_cast<unsigned>(__popc(match & ((1U << lane) - 1U)));
                const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(match)) - 1);
                const std::uint32_t base_pos = csr.cursors[e];
                __syncwarp(active);
                if (lane == leader) {
                    csr.cursors[e] = base_pos + static_cast<std::uint32_t>(__popc(match));
                }
                const std::uint32_t pos = base_pos + rank;
                csr.sorted_rows[pos] = pow2_topk ? (i >> topk_shift) : (i / top_k);
                csr.sorted_slots[pos] = pow2_topk ? (i & topk_mask) : (i % top_k);
            }
            __syncwarp(0xFFFFFFFFU);
        }
    }
}

// Grouped gate/up + SwiGLU prefill kernel:
//   - Grid: dim3((intermediate + 31) / 32, launch_tiles), Block: 256 threads (8 warps).
//   - count == 1: exact 32-output 2-group pipelined single_row_gate_up_swiglu!
//   - count in [2..8]: register-tiled half-warp path (32 outputs/CTA, 0 ULP vs decode/union!).
//   - count in [9..32]: TF32 Tensor Core m16n8k8 (32 rows x 32 outputs/CTA; each warp computes 16 rows x 16 cols
//     [2 N-tiles of 8], sharing A across both N-tiles for 2x arithmetic intensity!).
// __launch_bounds__(256, 4) caps regs at 64/thread -> 4 active CTAs/SM (32 warps/SM, 20.99 KB smem * 4 = 84 KB)
// on sm_120a, preventing the count<=8 half-warp path from dragging the TF32 path down to 3 CTAs/SM (71..80 regs).
__global__ __launch_bounds__(256, 4) void moe_prefill_gate_up_swiglu_kernel(
    const float* __restrict__ input, const std::uint8_t* __restrict__ gate, const std::uint8_t* __restrict__ up,
    PrefillCsrPlan csr, std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t top_k,
    bool fused_gate_up, float swiglu_limit, float* __restrict__ act_scratch) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;

    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;
    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 32U;
    const unsigned groups = hidden / kGroupSize;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;

    __shared__ __align__(16) std::uint32_t smem_a[kPrefillTileM * kGroupSize];  // 16 KB (reused as float[8*512])
    __shared__ __align__(16) std::uint32_t smem_w[2][32][kWordsPerGroup];       // 4 KB: [gate/up][32 outs][16 words]
    __shared__ float smem_s[2][32];                                              // 256 B
    __shared__ std::uint32_t s_rows[kPrefillTileM];
    __shared__ std::uint32_t s_slots[kPrefillTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_rows[t] = csr.sorted_rows[begin + t];
        s_slots[t] = csr.sorted_slots[begin + t];
    } else if (t < kPrefillTileM) {
        s_rows[t] = csr.sorted_rows[begin];
        s_slots[t] = csr.sorted_slots[begin];
    }
    __syncthreads();

    // ---- Fast Path A0: count == 1 (32 outputs/CTA in 2x16 full-warp contiguous calls) ----
    if (count == 1U) {
        const std::size_t out_slot = static_cast<std::size_t>(s_rows[0]) * top_k + s_slots[0];
        const float* x_r = input + static_cast<std::size_t>(s_rows[0]) * hidden;
        float* act_r = act_scratch + out_slot * intermediate;
        auto* sx = reinterpret_cast<float*>(smem_a);
        single_row_gate_up_swiglu<kDecodeThreads>(x_r, gate, up, expert, hidden, intermediate, out0,
                                                  fused_gate_up, swiglu_limit, act_r, sx);
        __syncthreads();
        if (out0 + 16U < intermediate) {
            single_row_gate_up_swiglu<kDecodeThreads>(x_r, gate, up, expert, hidden, intermediate, out0 + 16U,
                                                      fused_gate_up, swiglu_limit, act_r, sx);
        }
        return;
    }

    // ---- Fast Path A1: count in [2..8] (register-tiled half-warp, 32 outputs/CTA) ----
    if (count <= kMaxUnionRows) {
        auto* sx = reinterpret_cast<float*>(smem_a);
        const unsigned hw = t >> 4;
        const unsigned sub = t & 15U;
        for (unsigned pass = 0U; pass < 2U; ++pass) {
            const std::uint32_t o = out0 + pass * 16U + hw;
            const bool valid_o = (o < intermediate);
            const std::uint8_t* g_row = nullptr;
            const std::uint8_t* u_row = nullptr;
            if (valid_o) {
                resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o, row_stride, g_row, u_row);
            }
            float g_acc[kMaxUnionRows], u_acc[kMaxUnionRows];
#pragma unroll
            for (unsigned a = 0U; a < kMaxUnionRows; ++a) {
                g_acc[a] = 0.0F;
                u_acc[a] = 0.0F;
            }
            for (unsigned g0 = 0U; g0 < groups; g0 += kUnionChunkGroups) {
                const unsigned cg = (groups - g0 < kUnionChunkGroups) ? (groups - g0) : kUnionChunkGroups;
                const unsigned f4_per_row = (cg * kGroupSize) >> 2;
                const unsigned total_f4 = count * f4_per_row;
                if (pass == 0U || groups > kUnionChunkGroups) {
                    for (unsigned i = t; i < total_f4; i += 256U) {
                        const unsigned a = i / f4_per_row;
                        const unsigned col4 = i % f4_per_row;
                        const auto* src4 = reinterpret_cast<const float4*>(
                            input + static_cast<std::size_t>(s_rows[a]) * hidden +
                            static_cast<std::size_t>(g0) * kGroupSize);
                        reinterpret_cast<float4*>(sx + a * (kUnionChunkGroups * kGroupSize))[col4] = src4[col4];
                    }
                    __syncthreads();
                }
                if (valid_o) {
                    for (unsigned lg = 0U; lg < cg; ++lg) {
                        const unsigned g = g0 + lg;
                        const std::uint8_t* gblk = g_row + static_cast<std::size_t>(g) * kBlockBytes;
                        const std::uint8_t* ublk = u_row + static_cast<std::size_t>(g) * kBlockBytes;
                        const float gs = ld_f32_ro(reinterpret_cast<const float*>(gblk));
                        const std::uint32_t gw = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(gblk + 4U) + sub);
                        const float us = ld_f32_ro(reinterpret_cast<const float*>(ublk));
                        const std::uint32_t uw = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(ublk + 4U) + sub);
                        float qg[8], qu[8];
                        unpack8_nibble_f32(gw, qg);
                        unpack8_nibble_f32(uw, qu);
                        const unsigned xbase4 = (lg * kGroupSize + sub * 8U) >> 2;
                        for (unsigned a = 0U; a < count; ++a) {
                            const auto* sx4 = reinterpret_cast<const float4*>(sx + a * (kUnionChunkGroups * kGroupSize));
                            const float4 x0 = sx4[xbase4], x1 = sx4[xbase4 + 1U];
                            g_acc[a] = __fmaf_rn(gs, dot8_preunpacked(qg, x0, x1), g_acc[a]);
                            u_acc[a] = __fmaf_rn(us, dot8_preunpacked(qu, x0, x1), u_acc[a]);
                        }
                    }
                }
                if (g0 + kUnionChunkGroups < groups || pass == 0U) __syncthreads();
            }
            if (valid_o) {
                for (unsigned a = 0U; a < count; ++a) {
                    const float gv = half_warp_sum(g_acc[a]);
                    const float uv = half_warp_sum(u_acc[a]);
                    if (sub == 0U) {
                        const std::size_t out_slot = static_cast<std::size_t>(s_rows[a]) * top_k + s_slots[a];
                        act_scratch[out_slot * intermediate + o] = swiglu_clamped(gv, uv, swiglu_limit);
                    }
                }
            }
        }
        return;
    }

    // ---- Fast Path B: count in [9..32] (TF32 Tensor Core m16n8k8, 32 rows x 32 outputs/CTA) ----
    // 8 warps = 2 m_idx (gate/up) x 2 wm (rows 0..15, 16..31) x 2 wn_pair (cols 0..15, 16..31).
    // Each warp computes 2 N-tiles (nt = 0, 1) reusing A registers across both N-tiles!
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31U;
    const unsigned m_idx = warp >> 2;
    const unsigned wm = (warp >> 1) & 1U;
    const unsigned wn_pair = warp & 1U;
    const unsigned g_lane = lane >> 2;
    const unsigned q_lane = lane & 3U;
    const bool active_warp = (wm * 16U < count) && (out0 + wn_pair * 16U < intermediate);

    float acc[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
    constexpr float kBias = 8388616.0F;

    for (unsigned grp = 0U; grp < groups; ++grp) {
        // Vectorized float4 load of A[32][128] -> TF32 in smem_a (1024 float4 -> 4 float4/thread).
#pragma unroll
        for (unsigned i = t; i < (kPrefillTileM * kGroupSize) >> 2; i += 256U) {
            const unsigned r = i >> 5;
            const unsigned c4 = i & 31U;
            const float4 v = reinterpret_cast<const float4*>(
                input + static_cast<std::size_t>(s_rows[r]) * hidden +
                static_cast<std::size_t>(grp) * kGroupSize)[c4];
            const unsigned dst = (r << 7) + (c4 << 2);
            smem_a[dst + 0U] = f32_to_tf32(v.x);
            smem_a[dst + 1U] = f32_to_tf32(v.y);
            smem_a[dst + 2U] = f32_to_tf32(v.z);
            smem_a[dst + 3U] = f32_to_tf32(v.w);
        }
        // Stage W[2][32][16] (1024 uint32 -> 4 words/thread) + scales[2][32].
#pragma unroll
        for (unsigned i = t; i < 2U * 32U * kWordsPerGroup; i += 256U) {
            const unsigned mi = i >> 9;
            const unsigned oi = (i >> 4) & 31U;
            const unsigned wi = i & 15U;
            const std::uint32_t o = out0 + oi;
            if (o < intermediate) {
                const std::uint8_t* g_row = nullptr;
                const std::uint8_t* u_row = nullptr;
                resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o, row_stride, g_row, u_row);
                const std::uint8_t* blk = (mi ? u_row : g_row) + static_cast<std::size_t>(grp) * kBlockBytes;
                smem_w[mi][oi][wi] = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + wi);
                if (wi == 0U) smem_s[mi][oi] = ld_f32_ro(reinterpret_cast<const float*>(blk));
            } else {
                smem_w[mi][oi][wi] = 0x88888888U;
                if (wi == 0U) smem_s[mi][oi] = 0.0F;
            }
        }
        __syncthreads();

        if (active_warp) {
            float gd[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
            const unsigned r0 = wm * 16U;
            const unsigned n_base = wn_pair * 16U;
#pragma unroll
            for (unsigned kw = 0U; kw < kWordsPerGroup; ++kw) {
                const unsigned k0 = kw * 8U;
                std::uint32_t a[4];
                a[0] = smem_a[(r0 + g_lane) * kGroupSize + k0 + q_lane];
                a[1] = smem_a[(r0 + g_lane + 8U) * kGroupSize + k0 + q_lane];
                a[2] = smem_a[(r0 + g_lane) * kGroupSize + k0 + q_lane + 4U];
                a[3] = smem_a[(r0 + g_lane + 8U) * kGroupSize + k0 + q_lane + 4U];
#pragma unroll
                for (unsigned nt = 0U; nt < 2U; ++nt) {
                    const std::uint32_t packed = smem_w[m_idx][n_base + nt * 8U + g_lane][kw];
                    // Keep plain bit-ops + f32_to_tf32 here: on sm_120a inline lop3.b32 + raw __float_as_uint
                    // causes ptxas to reuse the same B register pair across nt=0/1 (8-cycle HMMA WAR stalls).
                    const float w0 =
                        __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> (4U * q_lane)) & 0xFU)), kBias);
                    const float w1 =
                        __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> (4U * (q_lane + 4U))) & 0xFU)), kBias);
                    std::uint32_t b[2] = {f32_to_tf32(w0), f32_to_tf32(w1)};
                    mma_tf32_m16n8k8(gd[nt], a, b);
                }
            }
#pragma unroll
            for (unsigned nt = 0U; nt < 2U; ++nt) {
                const float s0 = smem_s[m_idx][n_base + nt * 8U + 2U * q_lane];
                const float s1 = smem_s[m_idx][n_base + nt * 8U + 2U * q_lane + 1U];
                acc[nt][0] = __fmaf_rn(s0, gd[nt][0], acc[nt][0]);
                acc[nt][1] = __fmaf_rn(s1, gd[nt][1], acc[nt][1]);
                acc[nt][2] = __fmaf_rn(s0, gd[nt][2], acc[nt][2]);
                acc[nt][3] = __fmaf_rn(s1, gd[nt][3], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // Reuse smem_a as float GU[2][32][32] (8 KB) to fuse SwiGLU cleanly.
    auto* gu_s = reinterpret_cast<float*>(smem_a);
    if (active_warp) {
        const unsigned r0 = wm * 16U + g_lane;
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt) {
            const unsigned c0 = wn_pair * 16U + nt * 8U + 2U * q_lane;
            gu_s[(m_idx * kPrefillTileM + r0) * 32U + c0] = acc[nt][0];
            gu_s[(m_idx * kPrefillTileM + r0) * 32U + c0 + 1U] = acc[nt][1];
            gu_s[(m_idx * kPrefillTileM + r0 + 8U) * 32U + c0] = acc[nt][2];
            gu_s[(m_idx * kPrefillTileM + r0 + 8U) * 32U + c0 + 1U] = acc[nt][3];
        }
    }
    __syncthreads();

    for (unsigned i = t; i < count * 32U; i += 256U) {
        const unsigned a = i >> 5;
        const unsigned oi = i & 31U;
        const std::uint32_t o = out0 + oi;
        if (o < intermediate) {
            const float gv = gu_s[a * 32U + oi];
            const float uv = gu_s[(kPrefillTileM + a) * 32U + oi];
            const std::size_t out_slot = static_cast<std::size_t>(s_rows[a]) * top_k + s_slots[a];
            act_scratch[out_slot * intermediate + o] = swiglu_clamped(gv, uv, swiglu_limit);
        }
    }
}

// Grouped down prefill kernel:
//   - Grid: dim3((hidden + 63) / 64, launch_tiles), Block: 256 threads (8 warps).
//   - count == 1: 2 calls to single_row_down (64 outputs/CTA, 2-group pipelined).
//   - count in [2..8]: register-tiled half-warp path (64 outputs/CTA).
//   - count in [9..32]: TF32 Tensor Core m16n8k8 (32 rows x 64 outputs/CTA; 2 wm x 4 wn_pair, 2 N-tiles/warp!).
// __launch_bounds__(256, 4) caps regs at 64/thread -> 4 active CTAs/SM (32 warps/SM, 20.86 KB smem * 4 = 83.5 KB).
__global__ __launch_bounds__(256, 4) void moe_prefill_down_kernel(
    const float* __restrict__ act_scratch, const std::uint8_t* __restrict__ down,
    PrefillCsrPlan csr, std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t top_k,
    float* __restrict__ rawdots) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;

    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;
    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 64U;
    const unsigned groups = intermediate / kGroupSize;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;

    __shared__ __align__(16) std::uint32_t smem_a[kPrefillTileM * kGroupSize];  // 16 KB
    __shared__ __align__(16) std::uint32_t smem_w[64][kWordsPerGroup];          // 4 KB
    __shared__ float smem_s[64];                                                 // 256 B
    __shared__ std::uint32_t s_assign[kPrefillTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_assign[t] = csr.sorted_rows[begin + t] * top_k + csr.sorted_slots[begin + t];
    } else if (t < kPrefillTileM) {
        s_assign[t] = csr.sorted_rows[begin] * top_k + csr.sorted_slots[begin];
    }
    __syncthreads();

    // ---- Fast Path A0: count == 1 (64 outputs/CTA in 4x16 full-warp contiguous calls) ----
    if (count == 1U) {
        const std::size_t assign = s_assign[0];
        const float* act_r = act_scratch + assign * intermediate;
        float* raw_r = rawdots + assign * hidden;
        auto* sx = reinterpret_cast<float*>(smem_a);
        for (std::uint32_t off = 0U; off < 64U; off += 16U) {
            if (out0 + off < hidden) {
                single_row_down<kDecodeThreads>(act_r, down, expert, hidden, intermediate, out0 + off, raw_r, sx);
                if (off + 16U < 64U) __syncthreads();
            }
        }
        return;
    }

    // ---- Fast Path A1: count in [2..8] (64 outputs/CTA in 2 passes of 32 outputs) ----
    if (count <= kMaxUnionRows) {
        auto* sx = reinterpret_cast<float*>(smem_a);
        const unsigned hw = t >> 4;
        const unsigned sub = t & 15U;
        for (unsigned pass = 0U; pass < 2U; ++pass) {
            const std::uint32_t o0 = out0 + pass * 32U + hw;
            const std::uint32_t o1 = out0 + pass * 32U + 16U + hw;
            const bool v0 = (o0 < hidden);
            const bool v1 = (o1 < hidden);
            const std::uint8_t* d0 = v0 ? (down + (static_cast<std::size_t>(expert) * hidden + o0) * row_stride) : nullptr;
            const std::uint8_t* d1 = v1 ? (down + (static_cast<std::size_t>(expert) * hidden + o1) * row_stride) : nullptr;
            float acc0[kMaxUnionRows], acc1[kMaxUnionRows];
#pragma unroll
            for (unsigned a = 0U; a < kMaxUnionRows; ++a) {
                acc0[a] = 0.0F;
                acc1[a] = 0.0F;
            }
            for (unsigned g0 = 0U; g0 < groups; g0 += kUnionChunkGroups) {
                const unsigned cg = (groups - g0 < kUnionChunkGroups) ? (groups - g0) : kUnionChunkGroups;
                const unsigned f4_per_row = (cg * kGroupSize) >> 2;
                const unsigned total_f4 = count * f4_per_row;
                if (pass == 0U || groups > kUnionChunkGroups) {
                    for (unsigned i = t; i < total_f4; i += 256U) {
                        const unsigned a = i / f4_per_row;
                        const unsigned col4 = i % f4_per_row;
                        const auto* src4 = reinterpret_cast<const float4*>(
                            act_scratch + static_cast<std::size_t>(s_assign[a]) * intermediate +
                            static_cast<std::size_t>(g0) * kGroupSize);
                        reinterpret_cast<float4*>(sx + a * (kUnionChunkGroups * kGroupSize))[col4] = src4[col4];
                    }
                    __syncthreads();
                }
                for (unsigned lg = 0U; lg < cg; ++lg) {
                    const unsigned g = g0 + lg;
                    float q0[8], q1[8];
                    float s0 = 0.0F, s1 = 0.0F;
                    if (v0) {
                        const std::uint8_t* blk = d0 + static_cast<std::size_t>(g) * kBlockBytes;
                        s0 = ld_f32_ro(reinterpret_cast<const float*>(blk));
                        unpack8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + sub), q0);
                    }
                    if (v1) {
                        const std::uint8_t* blk = d1 + static_cast<std::size_t>(g) * kBlockBytes;
                        s1 = ld_f32_ro(reinterpret_cast<const float*>(blk));
                        unpack8_nibble_f32(ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + sub), q1);
                    }
                    const unsigned xbase4 = (lg * kGroupSize + sub * 8U) >> 2;
                    for (unsigned a = 0U; a < count; ++a) {
                        const auto* sx4 = reinterpret_cast<const float4*>(sx + a * (kUnionChunkGroups * kGroupSize));
                        const float4 x0 = sx4[xbase4], x1 = sx4[xbase4 + 1U];
                        if (v0) acc0[a] = __fmaf_rn(s0, dot8_preunpacked(q0, x0, x1), acc0[a]);
                        if (v1) acc1[a] = __fmaf_rn(s1, dot8_preunpacked(q1, x0, x1), acc1[a]);
                    }
                }
                if (g0 + kUnionChunkGroups < groups || pass == 0U) __syncthreads();
            }
            for (unsigned a = 0U; a < count; ++a) {
                if (v0) {
                    const float y0 = half_warp_sum(acc0[a]);
                    if (sub == 0U) rawdots[static_cast<std::size_t>(s_assign[a]) * hidden + o0] = y0;
                }
                if (v1) {
                    const float y1 = half_warp_sum(acc1[a]);
                    if (sub == 0U) rawdots[static_cast<std::size_t>(s_assign[a]) * hidden + o1] = y1;
                }
            }
        }
        return;
    }

    // ---- Fast Path B: count in [9..32] (TF32 Tensor Core m16n8k8, 32 rows x 64 outputs/CTA) ----
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2;       // 0..1 (rows 0..15, 16..31)
    const unsigned wn_pair = warp & 3U;  // 0..3 (cols 0..15, 16..31, 32..47, 48..63)
    const unsigned g_lane = lane >> 2;
    const unsigned q_lane = lane & 3U;
    const bool active_warp = (wm * 16U < count) && (out0 + wn_pair * 16U < hidden);

    float acc[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
    constexpr float kBias = 8388616.0F;

    for (unsigned grp = 0U; grp < groups; ++grp) {
#pragma unroll
        for (unsigned i = t; i < (kPrefillTileM * kGroupSize) >> 2; i += 256U) {
            const unsigned r = i >> 5;
            const unsigned c4 = i & 31U;
            const float4 v = reinterpret_cast<const float4*>(
                act_scratch + static_cast<std::size_t>(s_assign[r]) * intermediate +
                static_cast<std::size_t>(grp) * kGroupSize)[c4];
            const unsigned dst = (r << 7) + (c4 << 2);
            smem_a[dst + 0U] = f32_to_tf32(v.x);
            smem_a[dst + 1U] = f32_to_tf32(v.y);
            smem_a[dst + 2U] = f32_to_tf32(v.z);
            smem_a[dst + 3U] = f32_to_tf32(v.w);
        }
#pragma unroll
        for (unsigned i = t; i < 64U * kWordsPerGroup; i += 256U) {
            const unsigned oi = i >> 4;
            const unsigned wi = i & 15U;
            const std::uint32_t o = out0 + oi;
            if (o < hidden) {
                const std::uint8_t* blk =
                    down + (static_cast<std::size_t>(expert) * hidden + o) * row_stride +
                    static_cast<std::size_t>(grp) * kBlockBytes;
                smem_w[oi][wi] = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + wi);
                if (wi == 0U) smem_s[oi] = ld_f32_ro(reinterpret_cast<const float*>(blk));
            } else {
                smem_w[oi][wi] = 0x88888888U;
                if (wi == 0U) smem_s[oi] = 0.0F;
            }
        }
        __syncthreads();

        if (active_warp) {
            float gd[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
            const unsigned r0 = wm * 16U;
            const unsigned n_base = wn_pair * 16U;
#pragma unroll
            for (unsigned kw = 0U; kw < kWordsPerGroup; ++kw) {
                const unsigned k0 = kw * 8U;
                std::uint32_t a[4];
                a[0] = smem_a[(r0 + g_lane) * kGroupSize + k0 + q_lane];
                a[1] = smem_a[(r0 + g_lane + 8U) * kGroupSize + k0 + q_lane];
                a[2] = smem_a[(r0 + g_lane) * kGroupSize + k0 + q_lane + 4U];
                a[3] = smem_a[(r0 + g_lane + 8U) * kGroupSize + k0 + q_lane + 4U];
#pragma unroll
                for (unsigned nt = 0U; nt < 2U; ++nt) {
                    const std::uint32_t packed = smem_w[n_base + nt * 8U + g_lane][kw];
                    // Keep plain bit-ops + f32_to_tf32 here: on sm_120a inline lop3.b32 + raw __float_as_uint
                    // causes ptxas to reuse the same B register pair across nt=0/1 (8-cycle HMMA WAR stalls).
                    const float w0 =
                        __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> (4U * q_lane)) & 0xFU)), kBias);
                    const float w1 =
                        __fsub_rn(__uint_as_float(0x4B000000U | ((packed >> (4U * (q_lane + 4U))) & 0xFU)), kBias);
                    std::uint32_t b[2] = {f32_to_tf32(w0), f32_to_tf32(w1)};
                    mma_tf32_m16n8k8(gd[nt], a, b);
                }
            }
#pragma unroll
            for (unsigned nt = 0U; nt < 2U; ++nt) {
                const float s0 = smem_s[n_base + nt * 8U + 2U * q_lane];
                const float s1 = smem_s[n_base + nt * 8U + 2U * q_lane + 1U];
                acc[nt][0] = __fmaf_rn(s0, gd[nt][0], acc[nt][0]);
                acc[nt][1] = __fmaf_rn(s1, gd[nt][1], acc[nt][1]);
                acc[nt][2] = __fmaf_rn(s0, gd[nt][2], acc[nt][2]);
                acc[nt][3] = __fmaf_rn(s1, gd[nt][3], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    if (active_warp) {
        const unsigned r0 = wm * 16U + g_lane;
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt) {
            const std::uint32_t o0 = out0 + wn_pair * 16U + nt * 8U + 2U * q_lane;
            if (r0 < count) {
                if (o0 < hidden) rawdots[static_cast<std::size_t>(s_assign[r0]) * hidden + o0] = acc[nt][0];
                if (o0 + 1U < hidden) rawdots[static_cast<std::size_t>(s_assign[r0]) * hidden + o0 + 1U] = acc[nt][1];
            }
            if (r0 + 8U < count) {
                if (o0 < hidden) rawdots[static_cast<std::size_t>(s_assign[r0 + 8U]) * hidden + o0] = acc[nt][2];
                if (o0 + 1U < hidden)
                    rawdots[static_cast<std::size_t>(s_assign[r0 + 8U]) * hidden + o0 + 1U] = acc[nt][3];
            }
        }
    }
}

// ============================================================================================================
// 5. PR-B Bit-Exact A8 g32 Kernels (0 ULP vs strix::moe_q4k_a8::evaluate_int4_g128_row)
// ============================================================================================================

template <bool InputBf16>
__global__ __launch_bounds__(256) void quantize_a8_g32_kernel(
    const void* __restrict__ input, std::uint32_t rows, std::uint32_t width,
    std::int8_t* __restrict__ codes, float* __restrict__ deltas, std::int32_t* __restrict__ sums,
    std::uint32_t* __restrict__ status) {
    const unsigned groups_per_row = width >> 5;
    const unsigned total_groups = rows * groups_per_row;
    const unsigned g_global = blockIdx.x * 8U + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31U;
    if (g_global >= total_groups) return;

    const std::size_t elem = static_cast<std::size_t>(g_global) * 32U + lane;
    float v;
    if constexpr (InputBf16) {
        const auto bits = static_cast<const std::uint16_t*>(input)[elem];
        v = __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
    } else {
        v = static_cast<const float*>(input)[elem];
    }

    const bool bad = !isfinite(v);
    if (__any_sync(0xFFFFFFFFU, bad)) {
        if (lane == 0U && status != nullptr) atomicOr(status, 2U);
    }
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, d, 32);
        amax = other > amax ? other : amax;
    }
    const float delta = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, 127.0F);
    const float divided = __fdiv_rn(v, delta);
    const float rounded = rintf(divided);
    const float clamped = fminf(127.0F, fmaxf(-127.0F, rounded));
    const std::int8_t q = static_cast<std::int8_t>(static_cast<int>(clamped));
    codes[elem] = q;

    int sum = static_cast<int>(q);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, d, 32);
    }
    if (lane == 0U) {
        deltas[g_global] = delta;
        sums[g_global] = sum;
    }
}

__global__ __launch_bounds__(256) void a8_int4_g128_dp4a_kernel(
    const std::uint8_t* __restrict__ w_experts, const std::int8_t* __restrict__ codes,
    const float* __restrict__ deltas, const std::int32_t* __restrict__ sums,
    const std::uint32_t* __restrict__ routes, std::uint32_t top_k, std::uint32_t experts,
    std::uint32_t in_cols, std::uint32_t out_rows, float* __restrict__ output,
    std::uint32_t* __restrict__ status) {
    const std::uint32_t assign = blockIdx.y;
    const std::uint32_t r = assign / top_k;
    const std::uint32_t expert = routes[assign];
    if (expert >= experts) {
        if (status != nullptr && blockIdx.x == 0U && threadIdx.x == 0U) atomicOr(status, 1U);
        return;
    }

    const unsigned out_local = threadIdx.x >> 3;
    const unsigned c = threadIdx.x & 7U;
    const unsigned half = c >> 2;
    const unsigned sub = c & 3U;
    const std::uint32_t o = blockIdx.x * 32U + out_local;
    if (o >= out_rows) return;

    const unsigned groups128 = in_cols / kGroupSize;
    const unsigned groups32 = in_cols >> 5;
    const std::size_t row_stride = static_cast<std::size_t>(groups128) * kBlockBytes;
    const std::uint8_t* w_row = w_experts + (static_cast<std::size_t>(expert) * out_rows + o) * row_stride;

    const auto* a_words_row = reinterpret_cast<const int*>(codes + static_cast<std::size_t>(r) * in_cols);
    const float* d_row = deltas + static_cast<std::size_t>(r) * groups32;
    const std::int32_t* s_row = sums + static_cast<std::size_t>(r) * groups32;

    float acc = 0.0F;
    for (unsigned g = half; g < groups128; g += 2U) {
        const std::uint8_t* blk = w_row + static_cast<std::size_t>(g) * kBlockBytes;
        const float scale = ld_f32_ro(reinterpret_cast<const float*>(blk));
        const auto* wptr = reinterpret_cast<const std::uint32_t*>(blk + 4U + sub * 16U);
        const std::uint32_t w0 = ld_u32_cs(wptr + 0U);
        const std::uint32_t w1 = ld_u32_cs(wptr + 1U);
        const std::uint32_t w2 = ld_u32_cs(wptr + 2U);
        const std::uint32_t w3 = ld_u32_cs(wptr + 3U);

        const unsigned g32 = g * 4U + sub;
        const int* a8 = a_words_row + g32 * 8U;
        std::uint32_t q0, q1;
        int dot = 0;
        unpack_word_u8x4(w0, q0, q1);
        dot = __dp4a(a8[0], static_cast<int>(q0), dot);
        dot = __dp4a(a8[1], static_cast<int>(q1), dot);
        unpack_word_u8x4(w1, q0, q1);
        dot = __dp4a(a8[2], static_cast<int>(q0), dot);
        dot = __dp4a(a8[3], static_cast<int>(q1), dot);
        unpack_word_u8x4(w2, q0, q1);
        dot = __dp4a(a8[4], static_cast<int>(q0), dot);
        dot = __dp4a(a8[5], static_cast<int>(q1), dot);
        unpack_word_u8x4(w3, q0, q1);
        dot = __dp4a(a8[6], static_cast<int>(q0), dot);
        dot = __dp4a(a8[7], static_cast<int>(q1), dot);

        const int diff = dot - 8 * s_row[g32];
        float t = __fmul_rn(d_row[g32], static_cast<float>(diff));
        t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFU, t, 1, 8));
        t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFU, t, 2, 8));
        const float term = __fmul_rn(scale, t);
        acc = __fadd_rn(acc, term);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFU, acc, 4, 8));
    if (c == 0U) {
        output[static_cast<std::size_t>(assign) * out_rows + o] = acc;
    }
}

__global__ __launch_bounds__(256) void a8_int4_g128_imma_prefill_kernel(
    const std::uint8_t* __restrict__ w_experts, const std::int8_t* __restrict__ codes,
    const float* __restrict__ deltas, const std::int32_t* __restrict__ sums,
    PrefillCsrPlan csr, std::uint32_t in_cols, std::uint32_t out_rows, std::uint32_t top_k,
    float* __restrict__ output) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 32U;
    const unsigned groups128 = in_cols / kGroupSize;
    const unsigned groups32 = in_cols >> 5;
    const std::size_t row_stride = static_cast<std::size_t>(groups128) * kBlockBytes;

    __shared__ __align__(16) std::uint32_t smem_a[kPrefillTileM][32];
    __shared__ float smem_delta[kPrefillTileM][4];
    __shared__ std::int32_t smem_sum[kPrefillTileM][4];
    __shared__ __align__(16) std::uint32_t smem_w[32][kWordsPerGroup];
    __shared__ float smem_s[32];
    __shared__ std::uint32_t s_rows[kPrefillTileM];
    __shared__ std::uint32_t s_slots[kPrefillTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_rows[t] = csr.sorted_rows[begin + t];
        s_slots[t] = csr.sorted_slots[begin + t];
    } else if (t < kPrefillTileM) {
        s_rows[t] = csr.sorted_rows[begin];
        s_slots[t] = csr.sorted_slots[begin];
    }
    __syncthreads();

    const unsigned warp = t >> 5;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2;
    const unsigned wn = warp & 3U;
    const unsigned g_lane = lane >> 2;
    const unsigned q_lane = lane & 3U;
    const bool active_warp = (wm * 16U < count) && (out0 + wn * 8U < out_rows);

    float acc[2][4];
#pragma unroll
    for (unsigned h = 0U; h < 2U; ++h)
#pragma unroll
        for (unsigned e = 0U; e < 4U; ++e) acc[h][e] = 0.0F;

    for (unsigned grp = 0U; grp < groups128; ++grp) {
        for (unsigned i = t; i < kPrefillTileM * 32U; i += 256U) {
            const unsigned r = i >> 5;
            const unsigned w = i & 31U;
            const auto* src = reinterpret_cast<const std::uint32_t*>(
                codes + static_cast<std::size_t>(s_rows[r]) * in_cols + static_cast<std::size_t>(grp) * kGroupSize);
            smem_a[r][w] = src[w];
        }
        if (t < kPrefillTileM * 4U) {
            const unsigned r = t >> 2;
            const unsigned sub = t & 3U;
            const std::size_t idx = static_cast<std::size_t>(s_rows[r]) * groups32 + grp * 4U + sub;
            smem_delta[r][sub] = deltas[idx];
            smem_sum[r][sub] = sums[idx];
        }
        for (unsigned i = t; i < 32U * kWordsPerGroup; i += 256U) {
            const unsigned oi = i >> 4;
            const unsigned wi = i & 15U;
            const std::uint32_t o = out0 + oi;
            if (o < out_rows) {
                const std::uint8_t* blk =
                    w_experts + (static_cast<std::size_t>(expert) * out_rows + o) * row_stride +
                    static_cast<std::size_t>(grp) * kBlockBytes;
                smem_w[oi][wi] = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + wi);
                if (wi == 0U) smem_s[oi] = ld_f32_ro(reinterpret_cast<const float*>(blk));
            } else {
                smem_w[oi][wi] = 0x88888888U;
                if (wi == 0U) smem_s[oi] = 0.0F;
            }
        }
        __syncthreads();

        if (active_warp) {
            const unsigned r0 = wm * 16U;
            const unsigned n0 = wn * 8U;
            float sub_t[4][4];
#pragma unroll
            for (unsigned sub = 0U; sub < 4U; ++sub) {
                const unsigned aw = sub * 8U;
                const uint4 a = make_uint4(
                    smem_a[r0 + g_lane][aw + q_lane],
                    smem_a[r0 + g_lane + 8U][aw + q_lane],
                    smem_a[r0 + g_lane][aw + 4U + q_lane],
                    smem_a[r0 + g_lane + 8U][aw + 4U + q_lane]);
                const unsigned w_lo_idx = sub * 4U + (q_lane >> 1);
                const unsigned w_hi_idx = sub * 4U + 2U + (q_lane >> 1);
                const std::uint32_t b0 = unpack4_nibbles_u8x4(smem_w[n0 + g_lane][w_lo_idx], q_lane & 1U);
                const std::uint32_t b1 = unpack4_nibbles_u8x4(smem_w[n0 + g_lane][w_hi_idx], q_lane & 1U);
                int raw[4];
                ptx::mma_s8(a, static_cast<int>(b0), static_cast<int>(b1), raw);

                const float d0 = smem_delta[r0 + g_lane][sub];
                const float d1 = smem_delta[r0 + g_lane + 8U][sub];
                const int s0 = smem_sum[r0 + g_lane][sub];
                const int s1 = smem_sum[r0 + g_lane + 8U][sub];
                sub_t[sub][0] = __fmul_rn(d0, static_cast<float>(raw[0] - 8 * s0));
                sub_t[sub][1] = __fmul_rn(d0, static_cast<float>(raw[1] - 8 * s0));
                sub_t[sub][2] = __fmul_rn(d1, static_cast<float>(raw[2] - 8 * s1));
                sub_t[sub][3] = __fmul_rn(d1, static_cast<float>(raw[3] - 8 * s1));
            }
            const float sc0 = smem_s[n0 + 2U * q_lane];
            const float sc1 = smem_s[n0 + 2U * q_lane + 1U];
            const unsigned h = grp & 1U;
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) {
                const float s01 = __fadd_rn(sub_t[0][el], sub_t[1][el]);
                const float s23 = __fadd_rn(sub_t[2][el], sub_t[3][el]);
                const float sum4 = __fadd_rn(s01, s23);
                const float term = __fmul_rn((el & 1U) ? sc1 : sc0, sum4);
                acc[h][el] = __fadd_rn(acc[h][el], term);
            }
        }
        __syncthreads();
    }

    if (active_warp) {
        const unsigned r0 = wm * 16U + g_lane;
        const std::uint32_t o0 = out0 + wn * 8U + 2U * q_lane;
        if (r0 < count) {
            const std::size_t assign = static_cast<std::size_t>(s_rows[r0]) * top_k + s_slots[r0];
            if (o0 < out_rows) output[assign * out_rows + o0] = __fadd_rn(acc[0][0], acc[1][0]);
            if (o0 + 1U < out_rows) output[assign * out_rows + o0 + 1U] = __fadd_rn(acc[0][1], acc[1][1]);
        }
        if (r0 + 8U < count) {
            const std::size_t assign = static_cast<std::size_t>(s_rows[r0 + 8U]) * top_k + s_slots[r0 + 8U];
            if (o0 < out_rows) output[assign * out_rows + o0] = __fadd_rn(acc[0][2], acc[1][2]);
            if (o0 + 1U < out_rows) output[assign * out_rows + o0 + 1U] = __fadd_rn(acc[0][3], acc[1][3]);
        }
    }
}

// Re-tiles an already-built CSR (`csr.offsets[0..experts]`) into balanced tiles of max size `kImmaTileM = 64`
// for A8 IMMA MoE prefill (cutting weight re-reads by ~1.6x at p2048 vs 32-token tiles with zero straggler tail!).
constexpr std::uint32_t kImmaTileM = 64U;

__global__ __launch_bounds__(256) void build_imma_tiles64_kernel(PrefillCsrPlan csr, std::uint32_t experts) {
    const unsigned t = threadIdx.x;
    const unsigned w = t >> 5U;
    const unsigned lane = t & 31U;
    __shared__ std::uint32_t s_wsum[8];
    __shared__ std::uint32_t s_chunk;

    std::uint32_t carry = 0U;
    for (std::uint32_t e0 = 0U; e0 < experts; e0 += 256U) {
        const std::uint32_t e = e0 + t;
        const std::uint32_t off = (e < experts) ? csr.offsets[e] : 0U;
        const std::uint32_t cnt = (e < experts) ? (csr.offsets[e + 1U] - off) : 0U;
        const std::uint32_t nt = (cnt + kImmaTileM - 1U) / kImmaTileM;

        std::uint32_t inc = nt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t u = __shfl_up_sync(0xFFFFFFFFU, inc, d);
            if (lane >= static_cast<unsigned>(d)) inc += u;
        }
        if (lane == 31U) s_wsum[w] = inc;
        __syncthreads();
        if (w == 0U) {
            const std::uint32_t v = (lane < 8U) ? s_wsum[lane] : 0U;
            std::uint32_t iv = v;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const std::uint32_t u = __shfl_up_sync(0xFFFFFFFFU, iv, d);
                if (lane >= static_cast<unsigned>(d)) iv += u;
            }
            if (lane < 8U) s_wsum[lane] = iv - v;
            if (lane == 7U) s_chunk = iv;
        }
        __syncthreads();

        if (e < experts && nt > 0U) {
            const std::uint32_t ex_t = carry + s_wsum[w] + (inc - nt);
            for (std::uint32_t k = 0U; k < nt; ++k) {
                if (ex_t + k < csr.max_tiles) {
                    csr.tile_experts[ex_t + k] = e;
                    csr.tile_begins[ex_t + k] = off + k * kImmaTileM;
                }
            }
        }
        carry += s_chunk;
        __syncthreads();
    }
    if (t == 0U) {
        const std::uint32_t clamped = (carry <= csr.max_tiles) ? carry : csr.max_tiles;
        csr.tile_begins[clamped] = csr.offsets[experts];
        *csr.tile_count = clamped;
    }
}

// Fused A8 g32 IMMA (m16n8k32.s8.s8) gate/up + SwiGLU + inline A8 g32 quantization kernel (BM=64 x BN=64):
//   - Grid: dim3((intermediate + 63) / 64, launch_tiles64), Block: 256 threads (8 warps = 2 wm x 4 wn).
//   - 2-stage cp.async pipelined with L2::evict_first weight streaming and bank-conflict-free SMEM (a[2][64][36],
//     w[2][2][64][17] = 41 KB static SMEM -> 2 CTAs/SM).
//   - Each warp computes BOTH gate & up for its 32x16 tile (reusing A across both -> 2x fewer A loads & 2x fewer CTAs),
//     evaluates SwiGLU directly in registers, then stages swiglu output to sm.act[64][65] for warp-32 A8 quantization!
__global__ __launch_bounds__(256) void a8_int4_g128_imma_gate_up_swiglu_quant_kernel(
    const std::int8_t* __restrict__ x_codes, const float* __restrict__ x_deltas,
    const std::int32_t* __restrict__ x_sums, const std::uint8_t* __restrict__ gate,
    const std::uint8_t* __restrict__ up, PrefillCsrPlan csr, std::uint32_t hidden,
    std::uint32_t intermediate, std::uint32_t top_k, bool fused_gate_up, float swiglu_limit,
    std::int8_t* __restrict__ act_codes, float* __restrict__ act_deltas,
    std::int32_t* __restrict__ act_sums, std::uint32_t* __restrict__ status) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 64U;
    const unsigned groups128 = hidden / kGroupSize;
    const unsigned groups32 = hidden >> 5U;
    const unsigned out_groups32 = intermediate >> 5U;
    const std::size_t row_stride = static_cast<std::size_t>(groups128) * kBlockBytes;

    union Smem {
        struct {
            __align__(16) std::uint32_t a[2][kImmaTileM][36];          // 18,432 B (16B-aligned, bank-conflict-free)
            __align__(16) std::uint32_t w[2][2][64][kWordsPerGroup + 1U];  // 17,408 B (stride 17, bank-conflict-free)
            __align__(16) float delta[2][kImmaTileM][4];               // 2,048 B
            __align__(16) std::int32_t sum[2][kImmaTileM][4];          // 2,048 B
            float s[2][2][64];                                         // 1,024 B
        } main;
        float act[kImmaTileM][65];                                     // 16,640 B (stride 65, bank-conflict-free)
    };
    __shared__ Smem sm;
    __shared__ std::uint32_t s_rows[kImmaTileM];
    __shared__ std::uint32_t s_slots[kImmaTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_rows[t] = csr.sorted_rows[begin + t];
        s_slots[t] = csr.sorted_slots[begin + t];
    } else if (t < kImmaTileM) {
        s_rows[t] = csr.sorted_rows[begin];
        s_slots[t] = csr.sorted_slots[begin];
    }
    __syncthreads();

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;        // 0: rows 0..31, 1: rows 32..63
    const unsigned wn_pair = warp & 3U;    // 0..3: cols 0..15, 16..31, 32..47, 48..63
    const unsigned g_lane = lane >> 2U;
    const unsigned q_lane = lane & 3U;
    const bool active_m0 = (wm * 32U < count) && (out0 + wn_pair * 16U < intermediate);
    const bool active_m1 = (wm * 32U + 16U < count) && (out0 + wn_pair * 16U < intermediate);

    const std::uint64_t evict_pol = ptx::cp_async_streaming_policy();

    auto issue_stage = [&](unsigned grp, unsigned buf) {
        // 1. 2-pass cp.async.cg 16B load of A8 codes [64][128 B] (L2-cached for 24x reuse across grid.x).
#pragma unroll
        for (unsigned k = 0U; k < 2U; ++k) {
            const unsigned idx = t + k * 256U;
            const unsigned r = idx >> 3U;
            const unsigned w4 = idx & 7U;
            const auto* src = x_codes + static_cast<std::size_t>(s_rows[r]) * hidden +
                              static_cast<std::size_t>(grp) * kGroupSize + w4 * 16U;
            ptx::cp_async16(&sm.main.a[buf][r][w4 * 4U], src);
        }
        // 2. cp.async.cg 16B load of 4 g32 deltas & sums per row.
        if (t < kImmaTileM) {
            const std::size_t idx4 = static_cast<std::size_t>(s_rows[t]) * (groups32 >> 2U) + grp;
            ptx::cp_async16(sm.main.delta[buf][t], reinterpret_cast<const float4*>(x_deltas) + idx4);
            ptx::cp_async16(sm.main.sum[buf][t], reinterpret_cast<const int4*>(x_sums) + idx4);
        }
        // 3. Stream W[2][64][16] + scales[2][64] with L2::evict_first (8 words/thread, half-warp coalesced).
        const std::size_t g_off = static_cast<std::size_t>(grp) * kBlockBytes;
#pragma unroll
        for (unsigned p = 0U; p < 8U; ++p) {
            const unsigned i = t + p * 256U;
            const unsigned mi = i >> 10U;
            const unsigned oi = (i >> 4U) & 63U;
            const unsigned wi = i & 15U;
            const std::uint32_t o = out0 + oi;
            if (o < intermediate) {
                const std::uint8_t* g_row = nullptr;
                const std::uint8_t* u_row = nullptr;
                resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o, row_stride, g_row, u_row);
                const std::uint8_t* blk = (mi ? u_row : g_row) + g_off;
                ptx::cp_async_small_streaming<4>(
                    ptx::smem_addr(&sm.main.w[buf][mi][oi][wi]),
                    reinterpret_cast<const std::uint32_t*>(blk + 4U) + wi, evict_pol);
                if (wi == 0U) {
                    ptx::cp_async_small_streaming<4>(
                        ptx::smem_addr(&sm.main.s[buf][mi][oi]),
                        reinterpret_cast<const float*>(blk), evict_pol);
                }
            } else {
                ptx::cp_async4_zfill(ptx::smem_addr(&sm.main.w[buf][mi][oi][wi]), nullptr, false);
                if (wi == 0U) ptx::cp_async4_zfill(ptx::smem_addr(&sm.main.s[buf][mi][oi]), nullptr, false);
            }
        }
        ptx::cp_async_commit();
    };

    float acc_g[2][2][4];
    float acc_u[2][2][4];
#pragma unroll
    for (unsigned mt = 0U; mt < 2U; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) {
                acc_g[mt][nt][el] = 0.0F;
                acc_u[mt][nt][el] = 0.0F;
            }

    issue_stage(0U, 0U);

    for (unsigned grp = 0U; grp < groups128; ++grp) {
        const unsigned cur = grp & 1U;
        if (grp + 1U < groups128) {
            issue_stage(grp + 1U, cur ^ 1U);
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (active_m0) {
            const unsigned n_base = wn_pair * 16U;
            float sc_g0[2], sc_g1[2], sc_u0[2], sc_u1[2];
#pragma unroll
            for (unsigned nt = 0U; nt < 2U; ++nt) {
                const unsigned c = n_base + nt * 8U + 2U * q_lane;
                sc_g0[nt] = sm.main.s[cur][0][c];
                sc_g1[nt] = sm.main.s[cur][0][c + 1U];
                sc_u0[nt] = sm.main.s[cur][1][c];
                sc_u1[nt] = sm.main.s[cur][1][c + 1U];
            }
#pragma unroll
            for (unsigned sub = 0U; sub < 4U; ++sub) {
                const unsigned aw = sub * 8U;
                const unsigned r0 = wm * 32U + g_lane;
                const unsigned r1 = r0 + 16U;
                const uint4 a0 = make_uint4(
                    sm.main.a[cur][r0][aw + q_lane], sm.main.a[cur][r0 + 8U][aw + q_lane],
                    sm.main.a[cur][r0][aw + 4U + q_lane], sm.main.a[cur][r0 + 8U][aw + 4U + q_lane]);
                const float d0_0 = sm.main.delta[cur][r0][sub], d0_1 = sm.main.delta[cur][r0 + 8U][sub];
                const int sum0_0 = 8 * sm.main.sum[cur][r0][sub], sum0_1 = 8 * sm.main.sum[cur][r0 + 8U][sub];
                uint4 a1{};
                float d1_0 = 0.0F, d1_1 = 0.0F;
                int sum1_0 = 0, sum1_1 = 0;
                if (active_m1) {
                    a1 = make_uint4(
                        sm.main.a[cur][r1][aw + q_lane], sm.main.a[cur][r1 + 8U][aw + q_lane],
                        sm.main.a[cur][r1][aw + 4U + q_lane], sm.main.a[cur][r1 + 8U][aw + 4U + q_lane]);
                    d1_0 = sm.main.delta[cur][r1][sub];
                    d1_1 = sm.main.delta[cur][r1 + 8U][sub];
                    sum1_0 = 8 * sm.main.sum[cur][r1][sub];
                    sum1_1 = 8 * sm.main.sum[cur][r1 + 8U][sub];
                }
                const unsigned w_lo_idx = sub * 4U + (q_lane >> 1U);
                const unsigned w_hi_idx = sub * 4U + 2U + (q_lane >> 1U);
                const unsigned ql1 = q_lane & 1U;
#pragma unroll
                for (unsigned nt = 0U; nt < 2U; ++nt) {
                    const unsigned wrow = n_base + nt * 8U + g_lane;
                    // Gate
                    {
                        const std::uint32_t b0 = unpack4_nibbles_u8x4(sm.main.w[cur][0][wrow][w_lo_idx], ql1);
                        const std::uint32_t b1 = unpack4_nibbles_u8x4(sm.main.w[cur][0][wrow][w_hi_idx], ql1);
                        const float s0 = sc_g0[nt], s1 = sc_g1[nt];
                        int raw[4];
                        ptx::mma_s8(a0, static_cast<int>(b0), static_cast<int>(b1), raw);
                        acc_g[0][nt][0] = __fmaf_rn(s0 * d0_0, static_cast<float>(raw[0] - sum0_0), acc_g[0][nt][0]);
                        acc_g[0][nt][1] = __fmaf_rn(s1 * d0_0, static_cast<float>(raw[1] - sum0_0), acc_g[0][nt][1]);
                        acc_g[0][nt][2] = __fmaf_rn(s0 * d0_1, static_cast<float>(raw[2] - sum0_1), acc_g[0][nt][2]);
                        acc_g[0][nt][3] = __fmaf_rn(s1 * d0_1, static_cast<float>(raw[3] - sum0_1), acc_g[0][nt][3]);
                        if (active_m1) {
                            ptx::mma_s8(a1, static_cast<int>(b0), static_cast<int>(b1), raw);
                            acc_g[1][nt][0] = __fmaf_rn(s0 * d1_0, static_cast<float>(raw[0] - sum1_0), acc_g[1][nt][0]);
                            acc_g[1][nt][1] = __fmaf_rn(s1 * d1_0, static_cast<float>(raw[1] - sum1_0), acc_g[1][nt][1]);
                            acc_g[1][nt][2] = __fmaf_rn(s0 * d1_1, static_cast<float>(raw[2] - sum1_1), acc_g[1][nt][2]);
                            acc_g[1][nt][3] = __fmaf_rn(s1 * d1_1, static_cast<float>(raw[3] - sum1_1), acc_g[1][nt][3]);
                        }
                    }
                    // Up (reusing a0, a1 in registers!)
                    {
                        const std::uint32_t b0 = unpack4_nibbles_u8x4(sm.main.w[cur][1][wrow][w_lo_idx], ql1);
                        const std::uint32_t b1 = unpack4_nibbles_u8x4(sm.main.w[cur][1][wrow][w_hi_idx], ql1);
                        const float s0 = sc_u0[nt], s1 = sc_u1[nt];
                        int raw[4];
                        ptx::mma_s8(a0, static_cast<int>(b0), static_cast<int>(b1), raw);
                        acc_u[0][nt][0] = __fmaf_rn(s0 * d0_0, static_cast<float>(raw[0] - sum0_0), acc_u[0][nt][0]);
                        acc_u[0][nt][1] = __fmaf_rn(s1 * d0_0, static_cast<float>(raw[1] - sum0_0), acc_u[0][nt][1]);
                        acc_u[0][nt][2] = __fmaf_rn(s0 * d0_1, static_cast<float>(raw[2] - sum0_1), acc_u[0][nt][2]);
                        acc_u[0][nt][3] = __fmaf_rn(s1 * d0_1, static_cast<float>(raw[3] - sum0_1), acc_u[0][nt][3]);
                        if (active_m1) {
                            ptx::mma_s8(a1, static_cast<int>(b0), static_cast<int>(b1), raw);
                            acc_u[1][nt][0] = __fmaf_rn(s0 * d1_0, static_cast<float>(raw[0] - sum1_0), acc_u[1][nt][0]);
                            acc_u[1][nt][1] = __fmaf_rn(s1 * d1_0, static_cast<float>(raw[1] - sum1_0), acc_u[1][nt][1]);
                            acc_u[1][nt][2] = __fmaf_rn(s0 * d1_1, static_cast<float>(raw[2] - sum1_1), acc_u[1][nt][2]);
                            acc_u[1][nt][3] = __fmaf_rn(s1 * d1_1, static_cast<float>(raw[3] - sum1_1), acc_u[1][nt][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Evaluate SwiGLU directly in registers, stage into sm.act[64][65], then warp-32 A8 quantize both 32-col groups!
    if (active_m0) {
        const unsigned r0 = wm * 32U + g_lane;
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt) {
            const unsigned c0 = wn_pair * 16U + nt * 8U + 2U * q_lane;
            sm.act[r0][c0] = swiglu_clamped(acc_g[0][nt][0], acc_u[0][nt][0], swiglu_limit);
            sm.act[r0][c0 + 1U] = swiglu_clamped(acc_g[0][nt][1], acc_u[0][nt][1], swiglu_limit);
            sm.act[r0 + 8U][c0] = swiglu_clamped(acc_g[0][nt][2], acc_u[0][nt][2], swiglu_limit);
            sm.act[r0 + 8U][c0 + 1U] = swiglu_clamped(acc_g[0][nt][3], acc_u[0][nt][3], swiglu_limit);
            if (active_m1) {
                sm.act[r0 + 16U][c0] = swiglu_clamped(acc_g[1][nt][0], acc_u[1][nt][0], swiglu_limit);
                sm.act[r0 + 16U][c0 + 1U] = swiglu_clamped(acc_g[1][nt][1], acc_u[1][nt][1], swiglu_limit);
                sm.act[r0 + 24U][c0] = swiglu_clamped(acc_g[1][nt][2], acc_u[1][nt][2], swiglu_limit);
                sm.act[r0 + 24U][c0 + 1U] = swiglu_clamped(acc_g[1][nt][3], acc_u[1][nt][3], swiglu_limit);
            }
        }
    }
    __syncthreads();

    const unsigned n_out_groups = (out0 + 32U < intermediate) ? 2U : 1U;
    const unsigned total_work = count * n_out_groups;
    for (unsigned idx = warp; idx < total_work; idx += 8U) {
        const unsigned a = (n_out_groups == 2U) ? (idx >> 1U) : idx;
        const unsigned og = (n_out_groups == 2U) ? (idx & 1U) : 0U;
        const float v = sm.act[a][og * 32U + lane];
        const bool bad = !isfinite(v);
        if (__any_sync(0xFFFFFFFFU, bad)) {
            if (lane == 0U && status != nullptr) atomicOr(status, 2U);
        }
        float amax = fabsf(v);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, d, 32);
            amax = other > amax ? other : amax;
        }
        const float delta = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, 127.0F);
        const float divided = __fdiv_rn(v, delta);
        const float rounded = rintf(divided);
        const float clamped = fminf(127.0F, fmaxf(-127.0F, rounded));
        const std::int8_t q = static_cast<std::int8_t>(static_cast<int>(clamped));

        const std::size_t assign = static_cast<std::size_t>(s_rows[a]) * top_k + s_slots[a];
        act_codes[assign * intermediate + out0 + og * 32U + lane] = q;

        int sum = static_cast<int>(q);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, d, 32);
        }
        if (lane == 0U) {
            const std::size_t g_idx = assign * out_groups32 + (out0 >> 5U) + og;
            act_deltas[g_idx] = delta;
            act_sums[g_idx] = sum;
        }
    }
}

// Fused A8 g32 IMMA (m16n8k32.s8.s8) down projection kernel (BM=64 x BN=64, 2-stage cp.async):
//   - Grid: dim3((hidden + 63) / 64, launch_tiles64), Block: 256 threads (8 warps = 2 wm x 4 wn).
//   - Lean acc[2][2][4] (16 regs -> 3 CTAs/SM), 31.7 KB bank-conflict-free 2-stage SMEM, L2::evict_first W streaming.
//   - Writes exact deterministic rawdots so enqueue_moe_combine preserves exact bf16_steps combine order (cold == warm).
__global__ __launch_bounds__(256) void a8_int4_g128_imma_down_kernel(
    const std::int8_t* __restrict__ act_codes, const float* __restrict__ act_deltas,
    const std::int32_t* __restrict__ act_sums, const std::uint8_t* __restrict__ down,
    PrefillCsrPlan csr, std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t top_k,
    float* __restrict__ rawdots) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 64U;
    const unsigned groups128 = intermediate / kGroupSize;
    const unsigned groups32 = intermediate >> 5U;
    const std::size_t row_stride = static_cast<std::size_t>(groups128) * kBlockBytes;

    __shared__ __align__(16) std::uint32_t smem_a[2][kImmaTileM][36];        // 18,432 B (16B-aligned, conflict-free)
    __shared__ __align__(16) std::uint32_t smem_w[2][64][kWordsPerGroup + 1U];  // 8,704 B (stride 17, conflict-free)
    __shared__ __align__(16) float smem_delta[2][kImmaTileM][4];             // 2,048 B
    __shared__ __align__(16) std::int32_t smem_sum[2][kImmaTileM][4];        // 2,048 B
    __shared__ float smem_s[2][64];                                          // 512 B
    __shared__ std::uint32_t s_assign[kImmaTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_assign[t] = csr.sorted_rows[begin + t] * top_k + csr.sorted_slots[begin + t];
    } else if (t < kImmaTileM) {
        s_assign[t] = csr.sorted_rows[begin] * top_k + csr.sorted_slots[begin];
    }
    __syncthreads();

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;       // 0: rows 0..31, 1: rows 32..63
    const unsigned wn_pair = warp & 3U;   // 0..3 (cols 0..15, 16..31, 32..47, 48..63)
    const unsigned g_lane = lane >> 2U;
    const unsigned q_lane = lane & 3U;
    const bool active_m0 = (wm * 32U < count) && (out0 + wn_pair * 16U < hidden);
    const bool active_m1 = (wm * 32U + 16U < count) && (out0 + wn_pair * 16U < hidden);

    const std::uint64_t evict_pol = ptx::cp_async_streaming_policy();

    auto issue_stage = [&](unsigned grp, unsigned buf) {
#pragma unroll
        for (unsigned k = 0U; k < 2U; ++k) {
            const unsigned idx = t + k * 256U;
            const unsigned r = idx >> 3U;
            const unsigned w4 = idx & 7U;
            const auto* src = act_codes + static_cast<std::size_t>(s_assign[r]) * intermediate +
                              static_cast<std::size_t>(grp) * kGroupSize + w4 * 16U;
            ptx::cp_async16(&smem_a[buf][r][w4 * 4U], src);
        }
        if (t < kImmaTileM) {
            const std::size_t idx4 = static_cast<std::size_t>(s_assign[t]) * (groups32 >> 2U) + grp;
            ptx::cp_async16(smem_delta[buf][t], reinterpret_cast<const float4*>(act_deltas) + idx4);
            ptx::cp_async16(smem_sum[buf][t], reinterpret_cast<const int4*>(act_sums) + idx4);
        }
        const std::size_t g_off = static_cast<std::size_t>(grp) * kBlockBytes;
#pragma unroll
        for (unsigned p = 0U; p < 4U; ++p) {
            const unsigned i = t + p * 256U;
            const unsigned oi = i >> 4U;
            const unsigned wi = i & 15U;
            const std::uint32_t o = out0 + oi;
            if (o < hidden) {
                const std::uint8_t* blk =
                    down + (static_cast<std::size_t>(expert) * hidden + o) * row_stride + g_off;
                ptx::cp_async_small_streaming<4>(
                    ptx::smem_addr(&smem_w[buf][oi][wi]),
                    reinterpret_cast<const std::uint32_t*>(blk + 4U) + wi, evict_pol);
                if (wi == 0U) {
                    ptx::cp_async_small_streaming<4>(
                        ptx::smem_addr(&smem_s[buf][oi]),
                        reinterpret_cast<const float*>(blk), evict_pol);
                }
            } else {
                ptx::cp_async4_zfill(ptx::smem_addr(&smem_w[buf][oi][wi]), nullptr, false);
                if (wi == 0U) ptx::cp_async4_zfill(ptx::smem_addr(&smem_s[buf][oi]), nullptr, false);
            }
        }
        ptx::cp_async_commit();
    };

    float acc[2][2][4];
#pragma unroll
    for (unsigned mt = 0U; mt < 2U; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) acc[mt][nt][el] = 0.0F;

    issue_stage(0U, 0U);

    for (unsigned grp = 0U; grp < groups128; ++grp) {
        const unsigned cur = grp & 1U;
        if (grp + 1U < groups128) {
            issue_stage(grp + 1U, cur ^ 1U);
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (active_m0) {
            const unsigned n_base = wn_pair * 16U;
            float sc0[2], sc1[2];
#pragma unroll
            for (unsigned nt = 0U; nt < 2U; ++nt) {
                const unsigned c = n_base + nt * 8U + 2U * q_lane;
                sc0[nt] = smem_s[cur][c];
                sc1[nt] = smem_s[cur][c + 1U];
            }
#pragma unroll
            for (unsigned sub = 0U; sub < 4U; ++sub) {
                const unsigned aw = sub * 8U;
                const unsigned r0 = wm * 32U + g_lane;
                const unsigned r1 = r0 + 16U;
                const uint4 a0 = make_uint4(
                    smem_a[cur][r0][aw + q_lane], smem_a[cur][r0 + 8U][aw + q_lane],
                    smem_a[cur][r0][aw + 4U + q_lane], smem_a[cur][r0 + 8U][aw + 4U + q_lane]);
                const float d0_0 = smem_delta[cur][r0][sub], d0_1 = smem_delta[cur][r0 + 8U][sub];
                const int sum0_0 = 8 * smem_sum[cur][r0][sub], sum0_1 = 8 * smem_sum[cur][r0 + 8U][sub];
                uint4 a1{};
                float d1_0 = 0.0F, d1_1 = 0.0F;
                int sum1_0 = 0, sum1_1 = 0;
                if (active_m1) {
                    a1 = make_uint4(
                        smem_a[cur][r1][aw + q_lane], smem_a[cur][r1 + 8U][aw + q_lane],
                        smem_a[cur][r1][aw + 4U + q_lane], smem_a[cur][r1 + 8U][aw + 4U + q_lane]);
                    d1_0 = smem_delta[cur][r1][sub];
                    d1_1 = smem_delta[cur][r1 + 8U][sub];
                    sum1_0 = 8 * smem_sum[cur][r1][sub];
                    sum1_1 = 8 * smem_sum[cur][r1 + 8U][sub];
                }
                const unsigned w_lo_idx = sub * 4U + (q_lane >> 1U);
                const unsigned w_hi_idx = sub * 4U + 2U + (q_lane >> 1U);
                const unsigned ql1 = q_lane & 1U;
#pragma unroll
                for (unsigned nt = 0U; nt < 2U; ++nt) {
                    const unsigned wrow = n_base + nt * 8U + g_lane;
                    const std::uint32_t b0 = unpack4_nibbles_u8x4(smem_w[cur][wrow][w_lo_idx], ql1);
                    const std::uint32_t b1 = unpack4_nibbles_u8x4(smem_w[cur][wrow][w_hi_idx], ql1);
                    const float s0 = sc0[nt], s1 = sc1[nt];
                    int raw[4];
                    ptx::mma_s8(a0, static_cast<int>(b0), static_cast<int>(b1), raw);
                    acc[0][nt][0] = __fmaf_rn(s0 * d0_0, static_cast<float>(raw[0] - sum0_0), acc[0][nt][0]);
                    acc[0][nt][1] = __fmaf_rn(s1 * d0_0, static_cast<float>(raw[1] - sum0_0), acc[0][nt][1]);
                    acc[0][nt][2] = __fmaf_rn(s0 * d0_1, static_cast<float>(raw[2] - sum0_1), acc[0][nt][2]);
                    acc[0][nt][3] = __fmaf_rn(s1 * d0_1, static_cast<float>(raw[3] - sum0_1), acc[0][nt][3]);
                    if (active_m1) {
                        ptx::mma_s8(a1, static_cast<int>(b0), static_cast<int>(b1), raw);
                        acc[1][nt][0] = __fmaf_rn(s0 * d1_0, static_cast<float>(raw[0] - sum1_0), acc[1][nt][0]);
                        acc[1][nt][1] = __fmaf_rn(s1 * d1_0, static_cast<float>(raw[1] - sum1_0), acc[1][nt][1]);
                        acc[1][nt][2] = __fmaf_rn(s0 * d1_1, static_cast<float>(raw[2] - sum1_1), acc[1][nt][2]);
                        acc[1][nt][3] = __fmaf_rn(s1 * d1_1, static_cast<float>(raw[3] - sum1_1), acc[1][nt][3]);
                    }
                }
            }
        }
        if (grp + 1U < groups128) __syncthreads();
    }

    if (active_m0) {
        const unsigned r0 = wm * 32U + g_lane;
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt) {
            const std::uint32_t o0 = out0 + wn_pair * 16U + nt * 8U + 2U * q_lane;
            auto emit_row = [&](unsigned r, float v0, float v1) {
                if (r < count) {
                    const std::size_t assign = s_assign[r];
                    if (o0 < hidden) rawdots[assign * hidden + o0] = v0;
                    if (o0 + 1U < hidden) rawdots[assign * hidden + o0 + 1U] = v1;
                }
            };
            emit_row(r0, acc[0][nt][0], acc[0][nt][1]);
            emit_row(r0 + 8U, acc[0][nt][2], acc[0][nt][3]);
            if (active_m1) {
                emit_row(r0 + 16U, acc[1][nt][0], acc[1][nt][1]);
                emit_row(r0 + 24U, acc[1][nt][2], acc[1][nt][3]);
            }
        }
    }
}

// C2 v2: 5x16B cp.async.cg.L2::128B (no L2::evict_first) + hoisted row pointers + XOR-swizzled ldmatrix.x4
// + pipelined mma_s8 gate/up + SwiGLU + A8 quant.
// Requires 16B-aligned gate/up/x_codes and hidden % 512 == 0 (row_stride % 16 == 0 => 0 OOB bytes on 5x16B = 80B loads).
// Static SMEM = 40.5 KiB (< 48 KiB -> 2 CTAs/SM), 0-ULP bit-exact vs v1!
__global__ __launch_bounds__(256, 2) void a8_int4_g128_imma_gate_up_swiglu_quant_v2_kernel(
    const std::int8_t* __restrict__ x_codes, const float* __restrict__ x_deltas,
    const std::int32_t* __restrict__ x_sums, const std::uint8_t* __restrict__ gate,
    const std::uint8_t* __restrict__ up, PrefillCsrPlan csr, std::uint32_t hidden,
    std::uint32_t intermediate, std::uint32_t top_k, bool fused_gate_up, float swiglu_limit,
    std::int8_t* __restrict__ act_codes, float* __restrict__ act_deltas,
    std::int32_t* __restrict__ act_sums, std::uint32_t* __restrict__ status) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 64U;
    const unsigned groups128 = hidden / kGroupSize;
    const unsigned groups32 = hidden >> 5U;
    const unsigned out_groups32 = intermediate >> 5U;
    const std::size_t row_stride = static_cast<std::size_t>(groups128) * kBlockBytes;

    union Smem {
        struct {
            __align__(16) uint4 a[2][kImmaTileM][8];          // 16,384 B (XOR-swizzled: w4 ^ (r & 7))
            __align__(16) std::uint32_t w[2][2][64][20];      // 20,480 B (5x16B cp.async.cg, scales inline!)
            __align__(16) float delta[2][kImmaTileM][4];      //  2,048 B
            __align__(16) std::int32_t sum[2][kImmaTileM][4]; //  2,048 B
        } main;
        float act[kImmaTileM][65];                            // 16,640 B
    };
    __shared__ Smem sm;
    __shared__ std::uint32_t s_rows[kImmaTileM];
    __shared__ std::uint32_t s_slots[kImmaTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_rows[t] = csr.sorted_rows[begin + t];
        s_slots[t] = csr.sorted_slots[begin + t];
    } else if (t < kImmaTileM) {
        s_rows[t] = csr.sorted_rows[begin];
        s_slots[t] = csr.sorted_slots[begin];
    }
    __syncthreads();

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;
    const unsigned wn_pair = warp & 3U;
    const unsigned g_lane = lane >> 2U;
    const unsigned q_lane = lane & 3U;
    const unsigned a_lane_row = lane & 15U;
    const unsigned a_lane_c16 = lane >> 4U;
    const bool active_m0 = (wm * 32U < count) && (out0 + wn_pair * 16U < intermediate);
    const bool active_m1 = (wm * 32U + 16U < count) && (out0 + wn_pair * 16U < intermediate);

    const std::int8_t* a_base[2];
    std::uint32_t a_dst0[2];
#pragma unroll
    for (unsigned k = 0U; k < 2U; ++k) {
        const unsigned idx = t + k * 256U;
        const unsigned r = idx >> 3U;
        const unsigned w4 = idx & 7U;
        a_base[k] = x_codes + static_cast<std::size_t>(s_rows[r]) * hidden + w4 * 16U;
        a_dst0[k] = ptx::smem_addr(&sm.main.a[0][r][w4 ^ (r & 7U)]);
    }
    const float4* delta_base = nullptr;
    const int4* sum_base = nullptr;
    if (t < kImmaTileM) {
        const std::size_t row_g4 = static_cast<std::size_t>(s_rows[t]) * (groups32 >> 2U);
        delta_base = reinterpret_cast<const float4*>(x_deltas) + row_g4;
        sum_base = reinterpret_cast<const int4*>(x_sums) + row_g4;
    }
    const std::uint8_t* w_base[3] = {nullptr, nullptr, nullptr};
    std::uint32_t w_dst0[3] = {0U, 0U, 0U};
#pragma unroll
    for (unsigned p = 0U; p < 3U; ++p) {
        const unsigned i = t + p * 256U;
        if (i < 640U) {
            const unsigned row_id = i / 5U;
            const unsigned c5 = i - row_id * 5U;
            const unsigned mi = row_id >> 6U;
            const unsigned oi = row_id & 63U;
            const std::uint32_t o = out0 + oi;
            w_dst0[p] = ptx::smem_addr(&sm.main.w[0][mi][oi][c5 * 4U]);
            if (o < intermediate) {
                const std::uint8_t* g_row = nullptr;
                const std::uint8_t* u_row = nullptr;
                resolve_gate_up_rows(gate, up, fused_gate_up, expert, intermediate, o, row_stride, g_row, u_row);
                w_base[p] = (mi ? u_row : g_row) + static_cast<std::size_t>(c5) * 16ULL;
            }
        }
    }
    constexpr std::uint32_t kAStrideBytes = static_cast<std::uint32_t>(sizeof(sm.main.a[0]));
    constexpr std::uint32_t kWStrideBytes = static_cast<std::uint32_t>(sizeof(sm.main.w[0]));

    auto issue_stage = [&](unsigned grp, unsigned buf) {
        const std::size_t a_off = static_cast<std::size_t>(grp) * kGroupSize;
        const std::uint32_t a_buf_off = buf ? kAStrideBytes : 0U;
#pragma unroll
        for (unsigned k = 0U; k < 2U; ++k) {
            cp_async16_addr(a_dst0[k] + a_buf_off, a_base[k] + a_off);
        }
        if (t < kImmaTileM) {
            ptx::cp_async16(sm.main.delta[buf][t], delta_base + grp);
            ptx::cp_async16(sm.main.sum[buf][t], sum_base + grp);
        }
        const std::size_t aligned_g_off =
            static_cast<std::size_t>(grp) * kBlockBytes - static_cast<std::size_t>(grp & 3U) * 4ULL;
        const std::uint32_t w_buf_off = buf ? kWStrideBytes : 0U;
#pragma unroll
        for (unsigned p = 0U; p < 3U; ++p) {
            const unsigned i = t + p * 256U;
            if (i < 640U) {
                const std::uint32_t dst = w_dst0[p] + w_buf_off;
                if (w_base[p] != nullptr) {
                    cp_async16_l2_128b(dst, w_base[p] + aligned_g_off);
                } else {
                    ptx::cp_async16_zfill(dst, nullptr, false);
                }
            }
        }
        ptx::cp_async_commit();
    };

    float acc_g[2][2][4];
    float acc_u[2][2][4];
#pragma unroll
    for (unsigned mt = 0U; mt < 2U; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) {
                acc_g[mt][nt][el] = 0.0F;
                acc_u[mt][nt][el] = 0.0F;
            }

    issue_stage(0U, 0U);

    for (unsigned grp = 0U; grp < groups128; ++grp) {
        const unsigned cur = grp & 1U;
        if (grp + 1U < groups128) {
            issue_stage(grp + 1U, cur ^ 1U);
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (active_m0) {
            const unsigned n_base = wn_pair * 16U;
            const unsigned w_shift = grp & 3U;
            float sc_g0[2], sc_g1[2], sc_u0[2], sc_u1[2];
#pragma unroll
            for (unsigned nt = 0U; nt < 2U; ++nt) {
                const unsigned c = n_base + nt * 8U + 2U * q_lane;
                sc_g0[nt] = __uint_as_float(sm.main.w[cur][0][c][w_shift]);
                sc_g1[nt] = __uint_as_float(sm.main.w[cur][0][c + 1U][w_shift]);
                sc_u0[nt] = __uint_as_float(sm.main.w[cur][1][c][w_shift]);
                sc_u1[nt] = __uint_as_float(sm.main.w[cur][1][c + 1U][w_shift]);
            }
            const unsigned r0 = wm * 32U + g_lane;
            const unsigned r1 = r0 + 16U;
            const unsigned r_ld0 = wm * 32U + a_lane_row;
            const unsigned r_ld1 = r_ld0 + 16U;
#pragma unroll
            for (unsigned sub = 0U; sub < 4U; ++sub) {
                const unsigned c16 = sub * 2U + a_lane_c16;
                unsigned af0[4];
                ptx::ldsm_x4(af0, &sm.main.a[cur][r_ld0][c16 ^ (r_ld0 & 7U)]);
                const uint4 a0 = make_uint4(af0[0], af0[1], af0[2], af0[3]);
                const float d0_0 = sm.main.delta[cur][r0][sub], d0_1 = sm.main.delta[cur][r0 + 8U][sub];
                const int sum0_0 = 8 * sm.main.sum[cur][r0][sub], sum0_1 = 8 * sm.main.sum[cur][r0 + 8U][sub];
                uint4 a1{};
                float d1_0 = 0.0F, d1_1 = 0.0F;
                int sum1_0 = 0, sum1_1 = 0;
                if (active_m1) {
                    unsigned af1[4];
                    ptx::ldsm_x4(af1, &sm.main.a[cur][r_ld1][c16 ^ (r_ld1 & 7U)]);
                    a1 = make_uint4(af1[0], af1[1], af1[2], af1[3]);
                    d1_0 = sm.main.delta[cur][r1][sub];
                    d1_1 = sm.main.delta[cur][r1 + 8U][sub];
                    sum1_0 = 8 * sm.main.sum[cur][r1][sub];
                    sum1_1 = 8 * sm.main.sum[cur][r1 + 8U][sub];
                }
                const unsigned w_lo_idx = w_shift + 1U + sub * 4U + (q_lane >> 1U);
                const unsigned w_hi_idx = w_lo_idx + 2U;
                const unsigned ql1 = q_lane & 1U;
#pragma unroll
                for (unsigned nt = 0U; nt < 2U; ++nt) {
                    const unsigned wrow = n_base + nt * 8U + g_lane;
                    const std::uint32_t bg0 = unpack4_nibbles_u8x4(sm.main.w[cur][0][wrow][w_lo_idx], ql1);
                    const std::uint32_t bg1 = unpack4_nibbles_u8x4(sm.main.w[cur][0][wrow][w_hi_idx], ql1);
                    const std::uint32_t bu0 = unpack4_nibbles_u8x4(sm.main.w[cur][1][wrow][w_lo_idx], ql1);
                    const std::uint32_t bu1 = unpack4_nibbles_u8x4(sm.main.w[cur][1][wrow][w_hi_idx], ql1);
                    int rg0[4], rg1[4], ru0[4], ru1[4];
                    ptx::mma_s8(a0, static_cast<int>(bg0), static_cast<int>(bg1), rg0);
                    ptx::mma_s8(a0, static_cast<int>(bu0), static_cast<int>(bu1), ru0);
                    if (active_m1) {
                        ptx::mma_s8(a1, static_cast<int>(bg0), static_cast<int>(bg1), rg1);
                        ptx::mma_s8(a1, static_cast<int>(bu0), static_cast<int>(bu1), ru1);
                    }
                    const float sg0 = sc_g0[nt], sg1 = sc_g1[nt];
                    const float su0 = sc_u0[nt], su1 = sc_u1[nt];
                    acc_g[0][nt][0] = __fmaf_rn(sg0 * d0_0, static_cast<float>(rg0[0] - sum0_0), acc_g[0][nt][0]);
                    acc_g[0][nt][1] = __fmaf_rn(sg1 * d0_0, static_cast<float>(rg0[1] - sum0_0), acc_g[0][nt][1]);
                    acc_g[0][nt][2] = __fmaf_rn(sg0 * d0_1, static_cast<float>(rg0[2] - sum0_1), acc_g[0][nt][2]);
                    acc_g[0][nt][3] = __fmaf_rn(sg1 * d0_1, static_cast<float>(rg0[3] - sum0_1), acc_g[0][nt][3]);
                    acc_u[0][nt][0] = __fmaf_rn(su0 * d0_0, static_cast<float>(ru0[0] - sum0_0), acc_u[0][nt][0]);
                    acc_u[0][nt][1] = __fmaf_rn(su1 * d0_0, static_cast<float>(ru0[1] - sum0_0), acc_u[0][nt][1]);
                    acc_u[0][nt][2] = __fmaf_rn(su0 * d0_1, static_cast<float>(ru0[2] - sum0_1), acc_u[0][nt][2]);
                    acc_u[0][nt][3] = __fmaf_rn(su1 * d0_1, static_cast<float>(ru0[3] - sum0_1), acc_u[0][nt][3]);
                    if (active_m1) {
                        acc_g[1][nt][0] = __fmaf_rn(sg0 * d1_0, static_cast<float>(rg1[0] - sum1_0), acc_g[1][nt][0]);
                        acc_g[1][nt][1] = __fmaf_rn(sg1 * d1_0, static_cast<float>(rg1[1] - sum1_0), acc_g[1][nt][1]);
                        acc_g[1][nt][2] = __fmaf_rn(sg0 * d1_1, static_cast<float>(rg1[2] - sum1_1), acc_g[1][nt][2]);
                        acc_g[1][nt][3] = __fmaf_rn(sg1 * d1_1, static_cast<float>(rg1[3] - sum1_1), acc_g[1][nt][3]);
                        acc_u[1][nt][0] = __fmaf_rn(su0 * d1_0, static_cast<float>(ru1[0] - sum1_0), acc_u[1][nt][0]);
                        acc_u[1][nt][1] = __fmaf_rn(su1 * d1_0, static_cast<float>(ru1[1] - sum1_0), acc_u[1][nt][1]);
                        acc_u[1][nt][2] = __fmaf_rn(su0 * d1_1, static_cast<float>(ru1[2] - sum1_1), acc_u[1][nt][2]);
                        acc_u[1][nt][3] = __fmaf_rn(su1 * d1_1, static_cast<float>(ru1[3] - sum1_1), acc_u[1][nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_m0) {
        const unsigned r0 = wm * 32U + g_lane;
#pragma unroll
        for (unsigned nt = 0U; nt < 2U; ++nt) {
            const unsigned c0 = wn_pair * 16U + nt * 8U + 2U * q_lane;
            sm.act[r0][c0] = swiglu_clamped(acc_g[0][nt][0], acc_u[0][nt][0], swiglu_limit);
            sm.act[r0][c0 + 1U] = swiglu_clamped(acc_g[0][nt][1], acc_u[0][nt][1], swiglu_limit);
            sm.act[r0 + 8U][c0] = swiglu_clamped(acc_g[0][nt][2], acc_u[0][nt][2], swiglu_limit);
            sm.act[r0 + 8U][c0 + 1U] = swiglu_clamped(acc_g[0][nt][3], acc_u[0][nt][3], swiglu_limit);
            if (active_m1) {
                sm.act[r0 + 16U][c0] = swiglu_clamped(acc_g[1][nt][0], acc_u[1][nt][0], swiglu_limit);
                sm.act[r0 + 16U][c0 + 1U] = swiglu_clamped(acc_g[1][nt][1], acc_u[1][nt][1], swiglu_limit);
                sm.act[r0 + 24U][c0] = swiglu_clamped(acc_g[1][nt][2], acc_u[1][nt][2], swiglu_limit);
                sm.act[r0 + 24U][c0 + 1U] = swiglu_clamped(acc_g[1][nt][3], acc_u[1][nt][3], swiglu_limit);
            }
        }
    }
    __syncthreads();

    const unsigned n_out_groups = (out0 + 32U < intermediate) ? 2U : 1U;
    const unsigned total_work = count * n_out_groups;
    for (unsigned idx = warp; idx < total_work; idx += 8U) {
        const unsigned a = (n_out_groups == 2U) ? (idx >> 1U) : idx;
        const unsigned og = (n_out_groups == 2U) ? (idx & 1U) : 0U;
        const float v = sm.act[a][og * 32U + lane];
        const bool bad = !isfinite(v);
        if (__any_sync(0xFFFFFFFFU, bad)) {
            if (lane == 0U && status != nullptr) atomicOr(status, 2U);
        }
        float amax = fabsf(v);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, d, 32);
            amax = other > amax ? other : amax;
        }
        const float delta = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, 127.0F);
        const float divided = __fdiv_rn(v, delta);
        const float rounded = rintf(divided);
        const float clamped = fminf(127.0F, fmaxf(-127.0F, rounded));
        const std::int8_t q = static_cast<std::int8_t>(static_cast<int>(clamped));

        const std::size_t assign = static_cast<std::size_t>(s_rows[a]) * top_k + s_slots[a];
        act_codes[assign * intermediate + out0 + og * 32U + lane] = q;

        int sum = static_cast<int>(q);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, d, 32);
        }
        if (lane == 0U) {
            const std::size_t g_idx = assign * out_groups32 + (out0 >> 5U) + og;
            act_deltas[g_idx] = delta;
            act_sums[g_idx] = sum;
        }
    }
}

// C2 v2: BM=64 x BN=128 A8 g32 IMMA down projection (2x fewer CTAs & 2x fewer act_codes reloads vs BN=64!),
// 5x16B cp.async.cg.L2::128B (no L2::evict_first), hoisted row pointers, XOR-swizzled ldmatrix.x4, pipelined mma_s8,
// and optional BF16 rawdots (STRIX_CUDA_INT4_RAW_BF16=1).
// Static SMEM = 40.25 KiB (< 48 KiB -> 2 CTAs/SM), 0-ULP bit-exact vs v1 (RawBf16=false)!
template <bool RawBf16>
__global__ __launch_bounds__(256, 2) void a8_int4_g128_imma_down_bn128_kernel(
    const std::int8_t* __restrict__ act_codes, const float* __restrict__ act_deltas,
    const std::int32_t* __restrict__ act_sums, const std::uint8_t* __restrict__ down,
    PrefillCsrPlan csr, std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t top_k,
    void* __restrict__ rawdots_void) {
    const std::uint32_t tid = blockIdx.y;
    if (tid >= *csr.tile_count) return;
    const std::uint32_t begin = csr.tile_begins[tid];
    const std::uint32_t end = csr.tile_begins[tid + 1U];
    const std::uint32_t count = end - begin;
    if (count == 0U) return;

    const std::uint32_t expert = csr.tile_experts[tid];
    const std::uint32_t out0 = blockIdx.x * 128U;
    const unsigned groups128 = intermediate / kGroupSize;
    const unsigned groups32 = intermediate >> 5U;
    const std::size_t row_stride = static_cast<std::size_t>(groups128) * kBlockBytes;

    __shared__ __align__(16) uint4 smem_a[2][kImmaTileM][8];        // 16,384 B (XOR-swizzled: w4 ^ (r & 7))
    __shared__ __align__(16) std::uint32_t smem_w[2][128][20];      // 20,480 B (5x16B cp.async.cg, scales inline!)
    __shared__ __align__(16) float smem_delta[2][kImmaTileM][4];    //  2,048 B
    __shared__ __align__(16) std::int32_t smem_sum[2][kImmaTileM][4]; // 2,048 B
    __shared__ std::uint32_t s_assign[kImmaTileM];

    const unsigned t = threadIdx.x;
    if (t < count) {
        s_assign[t] = csr.sorted_rows[begin + t] * top_k + csr.sorted_slots[begin + t];
    } else if (t < kImmaTileM) {
        s_assign[t] = csr.sorted_rows[begin] * top_k + csr.sorted_slots[begin];
    }
    __syncthreads();

    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned wm = warp >> 2U;      // 0: rows 0..31, 1: rows 32..63
    const unsigned wn = warp & 3U;       // 0..3: cols 0..31, 32..63, 64..95, 96..127 (4 N-tiles/warp!)
    const unsigned g_lane = lane >> 2U;
    const unsigned q_lane = lane & 3U;
    const unsigned a_lane_row = lane & 15U;
    const unsigned a_lane_c16 = lane >> 4U;
    const bool active_m0 = (wm * 32U < count) && (out0 + wn * 32U < hidden);
    const bool active_m1 = (wm * 32U + 16U < count) && (out0 + wn * 32U < hidden);

    const std::int8_t* a_base[2];
    std::uint32_t a_dst0[2];
#pragma unroll
    for (unsigned k = 0U; k < 2U; ++k) {
        const unsigned idx = t + k * 256U;
        const unsigned r = idx >> 3U;
        const unsigned w4 = idx & 7U;
        a_base[k] = act_codes + static_cast<std::size_t>(s_assign[r]) * intermediate + w4 * 16U;
        a_dst0[k] = ptx::smem_addr(&smem_a[0][r][w4 ^ (r & 7U)]);
    }
    const float4* delta_base = nullptr;
    const int4* sum_base = nullptr;
    if (t < kImmaTileM) {
        const std::size_t row_g4 = static_cast<std::size_t>(s_assign[t]) * (groups32 >> 2U);
        delta_base = reinterpret_cast<const float4*>(act_deltas) + row_g4;
        sum_base = reinterpret_cast<const int4*>(act_sums) + row_g4;
    }
    const std::uint8_t* w_base[3] = {nullptr, nullptr, nullptr};
    std::uint32_t w_dst0[3] = {0U, 0U, 0U};
#pragma unroll
    for (unsigned p = 0U; p < 3U; ++p) {
        const unsigned i = t + p * 256U;
        if (i < 640U) {
            const unsigned oi = i / 5U;
            const unsigned c5 = i - oi * 5U;
            const std::uint32_t o = out0 + oi;
            w_dst0[p] = ptx::smem_addr(&smem_w[0][oi][c5 * 4U]);
            if (o < hidden) {
                w_base[p] = down + (static_cast<std::size_t>(expert) * hidden + o) * row_stride +
                            static_cast<std::size_t>(c5) * 16ULL;
            }
        }
    }
    constexpr std::uint32_t kAStrideBytes = static_cast<std::uint32_t>(sizeof(smem_a[0]));
    constexpr std::uint32_t kWStrideBytes = static_cast<std::uint32_t>(sizeof(smem_w[0]));

    auto issue_stage = [&](unsigned grp, unsigned buf) {
        const std::size_t a_off = static_cast<std::size_t>(grp) * kGroupSize;
        const std::uint32_t a_buf_off = buf ? kAStrideBytes : 0U;
#pragma unroll
        for (unsigned k = 0U; k < 2U; ++k) {
            cp_async16_addr(a_dst0[k] + a_buf_off, a_base[k] + a_off);
        }
        if (t < kImmaTileM) {
            ptx::cp_async16(smem_delta[buf][t], delta_base + grp);
            ptx::cp_async16(smem_sum[buf][t], sum_base + grp);
        }
        const std::size_t aligned_g_off =
            static_cast<std::size_t>(grp) * kBlockBytes - static_cast<std::size_t>(grp & 3U) * 4ULL;
        const std::uint32_t w_buf_off = buf ? kWStrideBytes : 0U;
#pragma unroll
        for (unsigned p = 0U; p < 3U; ++p) {
            const unsigned i = t + p * 256U;
            if (i < 640U) {
                const std::uint32_t dst = w_dst0[p] + w_buf_off;
                if (w_base[p] != nullptr) {
                    cp_async16_l2_128b(dst, w_base[p] + aligned_g_off);
                } else {
                    ptx::cp_async16_zfill(dst, nullptr, false);
                }
            }
        }
        ptx::cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (unsigned mt = 0U; mt < 2U; ++mt)
#pragma unroll
        for (unsigned nt = 0U; nt < 4U; ++nt)
#pragma unroll
            for (unsigned el = 0U; el < 4U; ++el) acc[mt][nt][el] = 0.0F;

    issue_stage(0U, 0U);

    for (unsigned grp = 0U; grp < groups128; ++grp) {
        const unsigned cur = grp & 1U;
        if (grp + 1U < groups128) {
            issue_stage(grp + 1U, cur ^ 1U);
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();

        if (active_m0) {
            const unsigned n_base = wn * 32U;
            const unsigned w_shift = grp & 3U;
            float sc0[4], sc1[4];
#pragma unroll
            for (unsigned nt = 0U; nt < 4U; ++nt) {
                const unsigned c = n_base + nt * 8U + 2U * q_lane;
                sc0[nt] = __uint_as_float(smem_w[cur][c][w_shift]);
                sc1[nt] = __uint_as_float(smem_w[cur][c + 1U][w_shift]);
            }
            const unsigned r0 = wm * 32U + g_lane;
            const unsigned r1 = r0 + 16U;
            const unsigned r_ld0 = wm * 32U + a_lane_row;
            const unsigned r_ld1 = r_ld0 + 16U;
#pragma unroll
            for (unsigned sub = 0U; sub < 4U; ++sub) {
                const unsigned c16 = sub * 2U + a_lane_c16;
                unsigned af0[4];
                ptx::ldsm_x4(af0, &smem_a[cur][r_ld0][c16 ^ (r_ld0 & 7U)]);
                const uint4 a0 = make_uint4(af0[0], af0[1], af0[2], af0[3]);
                const float d0_0 = smem_delta[cur][r0][sub], d0_1 = smem_delta[cur][r0 + 8U][sub];
                const int sum0_0 = 8 * smem_sum[cur][r0][sub], sum0_1 = 8 * smem_sum[cur][r0 + 8U][sub];
                uint4 a1{};
                float d1_0 = 0.0F, d1_1 = 0.0F;
                int sum1_0 = 0, sum1_1 = 0;
                if (active_m1) {
                    unsigned af1[4];
                    ptx::ldsm_x4(af1, &smem_a[cur][r_ld1][c16 ^ (r_ld1 & 7U)]);
                    a1 = make_uint4(af1[0], af1[1], af1[2], af1[3]);
                    d1_0 = smem_delta[cur][r1][sub];
                    d1_1 = smem_delta[cur][r1 + 8U][sub];
                    sum1_0 = 8 * smem_sum[cur][r1][sub];
                    sum1_1 = 8 * smem_sum[cur][r1 + 8U][sub];
                }
                const unsigned w_lo_idx = w_shift + 1U + sub * 4U + (q_lane >> 1U);
                const unsigned w_hi_idx = w_lo_idx + 2U;
                const unsigned ql1 = q_lane & 1U;
#pragma unroll
                for (unsigned nt = 0U; nt < 4U; ++nt) {
                    const unsigned wrow = n_base + nt * 8U + g_lane;
                    const std::uint32_t b0 = unpack4_nibbles_u8x4(smem_w[cur][wrow][w_lo_idx], ql1);
                    const std::uint32_t b1 = unpack4_nibbles_u8x4(smem_w[cur][wrow][w_hi_idx], ql1);
                    int raw0[4], raw1[4];
                    ptx::mma_s8(a0, static_cast<int>(b0), static_cast<int>(b1), raw0);
                    if (active_m1) {
                        ptx::mma_s8(a1, static_cast<int>(b0), static_cast<int>(b1), raw1);
                    }
                    const float s0 = sc0[nt], s1 = sc1[nt];
                    acc[0][nt][0] = __fmaf_rn(s0 * d0_0, static_cast<float>(raw0[0] - sum0_0), acc[0][nt][0]);
                    acc[0][nt][1] = __fmaf_rn(s1 * d0_0, static_cast<float>(raw0[1] - sum0_0), acc[0][nt][1]);
                    acc[0][nt][2] = __fmaf_rn(s0 * d0_1, static_cast<float>(raw0[2] - sum0_1), acc[0][nt][2]);
                    acc[0][nt][3] = __fmaf_rn(s1 * d0_1, static_cast<float>(raw0[3] - sum0_1), acc[0][nt][3]);
                    if (active_m1) {
                        acc[1][nt][0] = __fmaf_rn(s0 * d1_0, static_cast<float>(raw1[0] - sum1_0), acc[1][nt][0]);
                        acc[1][nt][1] = __fmaf_rn(s1 * d1_0, static_cast<float>(raw1[1] - sum1_0), acc[1][nt][1]);
                        acc[1][nt][2] = __fmaf_rn(s0 * d1_1, static_cast<float>(raw1[2] - sum1_1), acc[1][nt][2]);
                        acc[1][nt][3] = __fmaf_rn(s1 * d1_1, static_cast<float>(raw1[3] - sum1_1), acc[1][nt][3]);
                    }
                }
            }
        }
        if (grp + 1U < groups128) __syncthreads();
    }

    if (active_m0) {
        const unsigned r0 = wm * 32U + g_lane;
        if constexpr (RawBf16) {
            auto* rawdots_bf16 = static_cast<std::uint16_t*>(rawdots_void);
#pragma unroll
            for (unsigned nt = 0U; nt < 4U; ++nt) {
                const std::uint32_t o0 = out0 + wn * 32U + nt * 8U + 2U * q_lane;
                auto emit_row = [&](unsigned r, float v0, float v1) {
                    if (r < count && o0 + 1U < hidden) {
                        const std::size_t assign = s_assign[r];
                        *reinterpret_cast<std::uint32_t*>(rawdots_bf16 + assign * hidden + o0) =
                            pack_f32x2_to_bf16x2(v0, v1);
                    }
                };
                emit_row(r0, acc[0][nt][0], acc[0][nt][1]);
                emit_row(r0 + 8U, acc[0][nt][2], acc[0][nt][3]);
                if (active_m1) {
                    emit_row(r0 + 16U, acc[1][nt][0], acc[1][nt][1]);
                    emit_row(r0 + 24U, acc[1][nt][2], acc[1][nt][3]);
                }
            }
        } else {
            auto* rawdots = static_cast<float*>(rawdots_void);
            const bool aligned8 = ((reinterpret_cast<std::uintptr_t>(rawdots) & 7U) == 0U) && ((hidden & 1U) == 0U);
#pragma unroll
            for (unsigned nt = 0U; nt < 4U; ++nt) {
                const std::uint32_t o0 = out0 + wn * 32U + nt * 8U + 2U * q_lane;
                auto emit_row = [&](unsigned r, float v0, float v1) {
                    if (r < count) {
                        const std::size_t assign = s_assign[r];
                        if (aligned8 && o0 + 1U < hidden) {
                            st_global_cs_f2(rawdots + assign * hidden + o0, v0, v1);
                        } else {
                            if (o0 < hidden) rawdots[assign * hidden + o0] = v0;
                            if (o0 + 1U < hidden) rawdots[assign * hidden + o0 + 1U] = v1;
                        }
                    }
                };
                emit_row(r0, acc[0][nt][0], acc[0][nt][1]);
                emit_row(r0 + 8U, acc[0][nt][2], acc[0][nt][3]);
                if (active_m1) {
                    emit_row(r0 + 16U, acc[1][nt][0], acc[1][nt][1]);
                    emit_row(r0 + 24U, acc[1][nt][2], acc[1][nt][3]);
                }
            }
        }
    }
}

bool int4_moe_prefill_v2_enabled() {
    static const bool on = ::strix::envcfg::strict_flag("STRIX_CUDA_INT4_MOE_PREFILL_V2", true);
    return on;
}

std::optional<bool> int4_moe_raw_bf16_env_override() {
    static const std::optional<bool> ov = []() -> std::optional<bool> {
        const char* raw = ::strix::envcfg::lookup_unrecorded("STRIX_CUDA_INT4_RAW_BF16");
        if (raw == nullptr || raw[0] == '\0') return std::nullopt;
        const bool on = ::strix::envcfg::parse_strict_flag("STRIX_CUDA_INT4_RAW_BF16", raw, false);
        ::strix::envcfg::record("STRIX_CUDA_INT4_RAW_BF16", raw, on ? "1" : "0");
        return on;
    }();
    return ov;
}

bool resolve_int4_moe_raw_bf16(bool default_on) {
    if (const auto ov = int4_moe_raw_bf16_env_override(); ov.has_value()) {
        return *ov;
    }
    return default_on;
}

cudaError_t enqueue_moe_combine_bf16(std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
                                     CombineMode mode, const std::uint16_t* rawdots_bf16, const float* route_weights,
                                     const float* base, float* combined, cudaStream_t stream) {
    const std::size_t total4 = static_cast<std::size_t>(rows) * (hidden >> 2U);
    const unsigned blocks4 = static_cast<unsigned>((total4 + 255U) / 256U);
    switch (mode) {
    case CombineMode::plain_f32:
        moe_combine_bf16_vec4_kernel<CombineMode::plain_f32><<<blocks4, 256, 0, stream>>>(
            rawdots_bf16, route_weights, base, rows, top_k, hidden, combined);
        break;
    case CombineMode::bf16_steps:
        moe_combine_bf16_vec4_kernel<CombineMode::bf16_steps><<<blocks4, 256, 0, stream>>>(
            rawdots_bf16, route_weights, base, rows, top_k, hidden, combined);
        break;
    case CombineMode::f32_steps_bf16:
        moe_combine_bf16_vec4_kernel<CombineMode::f32_steps_bf16><<<blocks4, 256, 0, stream>>>(
            rawdots_bf16, route_weights, base, rows, top_k, hidden, combined);
        break;
    case CombineMode::fma_f32:
        moe_combine_bf16_vec4_kernel<CombineMode::fma_f32><<<blocks4, 256, 0, stream>>>(
            rawdots_bf16, route_weights, base, rows, top_k, hidden, combined);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

bool valid_moe_shape_bindings(const MoeShape& s, const MoeBindings& b) noexcept {
    if (s.hidden == 0U || s.intermediate == 0U || (s.hidden % kGroupSize) != 0U ||
        (s.intermediate % kGroupSize) != 0U || s.experts == 0U || s.top_k == 0U || s.rows == 0U) {
        return false;
    }
    if (b.input == nullptr || b.gate == nullptr || (!b.fused_gate_up && b.up == nullptr) ||
        b.down == nullptr || b.routes == nullptr || b.act_scratch == nullptr || b.rawdots == nullptr) {
        return false;
    }
    if (b.combined != nullptr && b.route_weights == nullptr && b.combine_mode == CombineMode::fma_f32) {
        return false;
    }
    return true;
}

}  // namespace

std::size_t prefill_csr_workspace_bytes(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts) noexcept {
    const std::size_t assign = static_cast<std::size_t>(rows) * top_k;
    const std::size_t tiles = max_prefill_tiles(rows, top_k, experts);
    const std::size_t multi_blocks = csr_multi_blocks_for(rows, top_k, experts);
    std::size_t bytes = 0U;
    bytes += align_up(static_cast<std::size_t>(experts) * sizeof(std::uint32_t), kAlign256);
    bytes += align_up((static_cast<std::size_t>(experts) + 1U) * sizeof(std::uint32_t), kAlign256);
    bytes += align_up(static_cast<std::size_t>(experts) * sizeof(std::uint32_t), kAlign256);
    bytes += align_up(assign * sizeof(std::uint32_t), kAlign256);
    bytes += align_up(assign * sizeof(std::uint32_t), kAlign256);
    bytes += align_up(tiles * sizeof(std::uint32_t), kAlign256);
    bytes += align_up((tiles + 1U) * sizeof(std::uint32_t), kAlign256);
    bytes += align_up(sizeof(std::uint32_t), kAlign256);
    if (multi_blocks > 0U) {
        bytes += align_up(multi_blocks * static_cast<std::size_t>(experts) * sizeof(std::uint32_t), kAlign256);
    }
    return bytes;
}

PrefillCsrPlan bind_prefill_csr_plan(void* workspace, std::uint32_t rows, std::uint32_t top_k,
                                     std::uint32_t experts) noexcept {
    PrefillCsrPlan plan{};
    auto* base = static_cast<std::uint8_t*>(workspace);
    const std::size_t assign = static_cast<std::size_t>(rows) * top_k;
    const std::uint32_t tiles = max_prefill_tiles(rows, top_k, experts);
    const std::uint32_t multi_blocks = csr_multi_blocks_for(rows, top_k, experts);
    auto take = [&](std::size_t count) -> std::uint32_t* {
        auto* p = reinterpret_cast<std::uint32_t*>(base);
        base += align_up(count * sizeof(std::uint32_t), kAlign256);
        return p;
    };
    plan.counts = take(experts);
    plan.offsets = take(static_cast<std::size_t>(experts) + 1U);
    plan.cursors = take(experts);
    plan.sorted_rows = take(assign);
    plan.sorted_slots = take(assign);
    plan.tile_experts = take(tiles);
    plan.tile_begins = take(static_cast<std::size_t>(tiles) + 1U);
    plan.tile_count = take(1U);
    plan.max_tiles = tiles;
    if (multi_blocks > 0U) {
        plan.block_counts = take(static_cast<std::size_t>(multi_blocks) * experts);
        plan.max_blocks = multi_blocks;
    }
    return plan;
}

cudaError_t enqueue_moe_combine(std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
                                CombineMode mode, const float* rawdots, const float* route_weights,
                                const float* base, float* combined, cudaStream_t stream) {
    if (rows == 0U || top_k == 0U || hidden == 0U || rawdots == nullptr || combined == nullptr) {
        return cudaErrorInvalidValue;
    }
    const bool vec4_ok = ((hidden & 3U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(rawdots) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(combined) & 15U) == 0U) &&
                         (base == nullptr || ((reinterpret_cast<std::uintptr_t>(base) & 15U) == 0U));
    if (vec4_ok) {
        const std::size_t total4 = static_cast<std::size_t>(rows) * (hidden >> 2U);
        const unsigned blocks4 = static_cast<unsigned>((total4 + 255U) / 256U);
        switch (mode) {
        case CombineMode::plain_f32:
            moe_combine_vec4_kernel<CombineMode::plain_f32><<<blocks4, 256, 0, stream>>>(
                rawdots, route_weights, base, rows, top_k, hidden, combined);
            break;
        case CombineMode::bf16_steps:
            moe_combine_vec4_kernel<CombineMode::bf16_steps><<<blocks4, 256, 0, stream>>>(
                rawdots, route_weights, base, rows, top_k, hidden, combined);
            break;
        case CombineMode::f32_steps_bf16:
            moe_combine_vec4_kernel<CombineMode::f32_steps_bf16><<<blocks4, 256, 0, stream>>>(
                rawdots, route_weights, base, rows, top_k, hidden, combined);
            break;
        case CombineMode::fma_f32:
            moe_combine_vec4_kernel<CombineMode::fma_f32><<<blocks4, 256, 0, stream>>>(
                rawdots, route_weights, base, rows, top_k, hidden, combined);
            break;
        default:
            return cudaErrorInvalidValue;
        }
        return cudaGetLastError();
    }
    const std::size_t total = static_cast<std::size_t>(rows) * hidden;
    const unsigned blocks = static_cast<unsigned>((total + 255U) / 256U);
    switch (mode) {
    case CombineMode::plain_f32:
        moe_combine_kernel<CombineMode::plain_f32><<<blocks, 256, 0, stream>>>(
            rawdots, route_weights, base, rows, top_k, hidden, combined);
        break;
    case CombineMode::bf16_steps:
        moe_combine_kernel<CombineMode::bf16_steps><<<blocks, 256, 0, stream>>>(
            rawdots, route_weights, base, rows, top_k, hidden, combined);
        break;
    case CombineMode::f32_steps_bf16:
        moe_combine_kernel<CombineMode::f32_steps_bf16><<<blocks, 256, 0, stream>>>(
            rawdots, route_weights, base, rows, top_k, hidden, combined);
        break;
    case CombineMode::fma_f32:
        moe_combine_kernel<CombineMode::fma_f32><<<blocks, 256, 0, stream>>>(
            rawdots, route_weights, base, rows, top_k, hidden, combined);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t enqueue_moe_decode_r1(const MoeShape& s, const MoeBindings& b, cudaStream_t stream) {
    if (s.rows != 1U || !valid_moe_shape_bindings(s, b)) return cudaErrorInvalidValue;

    const dim3 gu_grid((s.intermediate + kDecodeR1RowsPerBlock - 1U) / kDecodeR1RowsPerBlock, s.top_k);
    moe_decode_r1_gate_up_swiglu_kernel<<<gu_grid, kDecodeR1Threads, 0, stream>>>(
        b.input, b.gate, b.up, b.routes, s.hidden, s.intermediate, s.experts,
        b.fused_gate_up, b.swiglu_limit, b.act_scratch, b.status);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    const dim3 dn_grid((s.hidden + kDecodeR1RowsPerBlock - 1U) / kDecodeR1RowsPerBlock, s.top_k);
    moe_decode_r1_down_kernel<<<dn_grid, kDecodeR1Threads, 0, stream>>>(
        b.act_scratch, b.down, b.routes, s.hidden, s.intermediate, s.experts, b.rawdots);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    if (b.combined != nullptr) {
        return enqueue_moe_combine(1U, s.top_k, s.hidden, b.combine_mode, b.rawdots, b.route_weights, b.base,
                                   b.combined, stream);
    }
    return cudaSuccess;
}

cudaError_t enqueue_moe_union(const MoeShape& s, const MoeBindings& b, eu::Plan* union_plan, cudaStream_t stream) {
    if (!eu::admits(s.rows, s.top_k) || union_plan == nullptr || !valid_moe_shape_bindings(s, b)) {
        return cudaErrorInvalidValue;
    }

    build_expert_union_kernel<<<1, 128, 0, stream>>>(b.routes, s.rows, s.top_k, s.experts, union_plan, b.status);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    const std::uint32_t max_entries = s.rows * s.top_k;
    const unsigned gu_groups = s.hidden / kGroupSize;
    const unsigned gu_chunk = union_chunk_groups(s.rows, gu_groups);
    const std::size_t gu_min_m1 =
        static_cast<std::size_t>((gu_groups < kDecodeChunkGroups ? gu_groups : kDecodeChunkGroups) * kGroupSize) *
        sizeof(float);
    const std::size_t gu_m2_smem = static_cast<std::size_t>(s.rows) * gu_chunk * kGroupSize * sizeof(float);
    const std::size_t gu_smem = (gu_min_m1 > gu_m2_smem) ? gu_min_m1 : gu_m2_smem;
    const dim3 gu_grid((s.intermediate + kDecodeRowsPerBlock - 1U) / kDecodeRowsPerBlock, max_entries);
    moe_union_gate_up_swiglu_kernel<<<gu_grid, kDecodeThreads, gu_smem, stream>>>(
        b.input, b.gate, b.up, union_plan, s.hidden, s.intermediate, s.top_k,
        b.fused_gate_up, b.swiglu_limit, gu_chunk, b.act_scratch);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    const unsigned dn_groups = s.intermediate / kGroupSize;
    const unsigned dn_chunk = union_chunk_groups(s.rows, dn_groups, kUnionDownMaxSmemBytes);
    const std::size_t dn_min_m1 =
        static_cast<std::size_t>((dn_groups < kDecodeChunkGroups ? dn_groups : kDecodeChunkGroups) * kGroupSize) *
        sizeof(float);
    const std::size_t dn_m2_smem = static_cast<std::size_t>(s.rows) * dn_chunk * kGroupSize * sizeof(float);
    const std::size_t dn_smem = (dn_min_m1 > dn_m2_smem) ? dn_min_m1 : dn_m2_smem;
    const dim3 dn_grid((s.hidden + kDecodeRowsPerBlock - 1U) / kDecodeRowsPerBlock, max_entries);
    moe_union_down_kernel<<<dn_grid, kDecodeThreads, dn_smem, stream>>>(
        b.act_scratch, b.down, union_plan, s.hidden, s.intermediate, s.top_k, dn_chunk, b.rawdots);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    if (b.combined != nullptr) {
        return enqueue_moe_combine(s.rows, s.top_k, s.hidden, b.combine_mode, b.rawdots, b.route_weights, b.base,
                                   b.combined, stream);
    }
    return cudaSuccess;
}

cudaError_t enqueue_build_prefill_csr(const std::uint32_t* routes, std::uint32_t rows, std::uint32_t top_k,
                                      std::uint32_t experts, const PrefillCsrPlan& csr,
                                      std::uint32_t* status, cudaStream_t stream) {
    if (routes == nullptr || rows == 0U || top_k == 0U || experts == 0U ||
        static_cast<std::uint64_t>(rows) * top_k > 0xFFFFFFFFULL ||
        csr.counts == nullptr || csr.offsets == nullptr || csr.cursors == nullptr ||
        csr.sorted_rows == nullptr || csr.sorted_slots == nullptr ||
        csr.tile_experts == nullptr || csr.tile_begins == nullptr || csr.tile_count == nullptr ||
        csr.max_tiles == 0U) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t total = rows * top_k;
    const std::uint32_t want_blocks = csr_multi_blocks_for(rows, top_k, experts);
    const std::uint32_t use_blocks =
        (want_blocks >= 2U && csr.block_counts != nullptr && csr.max_blocks >= 2U)
            ? ((want_blocks < csr.max_blocks) ? want_blocks : csr.max_blocks)
            : 0U;
    if (use_blocks >= 2U) {
        build_prefill_csr_hist_kernel<<<use_blocks, 256, 0, stream>>>(
            routes, total, experts, use_blocks, csr.block_counts, status);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
        build_prefill_csr_scan_kernel<<<1, 256, 0, stream>>>(experts, use_blocks, csr);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
        build_prefill_csr_scatter_kernel<<<use_blocks, 256, 0, stream>>>(
            routes, total, top_k, experts, use_blocks, csr);
        return cudaGetLastError();
    }
    build_prefill_csr_kernel<<<1, 256, 0, stream>>>(routes, rows, top_k, experts, csr, status);
    return cudaGetLastError();
}

cudaError_t enqueue_moe_prefill(const MoeShape& s, const MoeBindings& b, const PrefillCsrPlan& csr,
                                cudaStream_t stream) {
    if (s.rows > kMaxPrefillRows || !valid_moe_shape_bindings(s, b)) return cudaErrorInvalidValue;
    const std::uint32_t tight_tiles = max_prefill_tiles(s.rows, s.top_k, s.experts);
    const std::uint32_t launch_tiles = (tight_tiles < csr.max_tiles) ? tight_tiles : csr.max_tiles;
    if (launch_tiles == 0U || launch_tiles > 65535U) return cudaErrorInvalidValue;
    if (const cudaError_t e = enqueue_build_prefill_csr(b.routes, s.rows, s.top_k, s.experts, csr, b.status, stream);
        e != cudaSuccess) {
        return e;
    }

    const dim3 gu_grid((s.intermediate + 31U) / 32U, launch_tiles);
    moe_prefill_gate_up_swiglu_kernel<<<gu_grid, 256, 0, stream>>>(
        b.input, b.gate, b.up, csr, s.hidden, s.intermediate, s.top_k,
        b.fused_gate_up, b.swiglu_limit, b.act_scratch);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    const dim3 dn_grid((s.hidden + 63U) / 64U, launch_tiles);
    moe_prefill_down_kernel<<<dn_grid, 256, 0, stream>>>(
        b.act_scratch, b.down, csr, s.hidden, s.intermediate, s.top_k, b.rawdots);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    if (b.combined != nullptr) {
        return enqueue_moe_combine(s.rows, s.top_k, s.hidden, b.combine_mode, b.rawdots, b.route_weights, b.base,
                                   b.combined, stream);
    }
    return cudaSuccess;
}

cudaError_t enqueue_quantize_a8_g32_f32(const float* input, std::uint32_t rows, std::uint32_t width,
                                        std::int8_t* codes, float* deltas, std::int32_t* sums,
                                        std::uint32_t* status, cudaStream_t stream) {
    if (input == nullptr || codes == nullptr || deltas == nullptr || sums == nullptr ||
        rows == 0U || width == 0U || (width % 32U) != 0U) {
        return cudaErrorInvalidValue;
    }
    const unsigned total_groups = rows * (width >> 5);
    const unsigned blocks = (total_groups + 7U) / 8U;
    quantize_a8_g32_kernel<false><<<blocks, 256, 0, stream>>>(input, rows, width, codes, deltas, sums, status);
    return cudaGetLastError();
}

cudaError_t enqueue_quantize_a8_g32_bf16(const std::uint16_t* input, std::uint32_t rows, std::uint32_t width,
                                         std::int8_t* codes, float* deltas, std::int32_t* sums,
                                         std::uint32_t* status, cudaStream_t stream) {
    if (input == nullptr || codes == nullptr || deltas == nullptr || sums == nullptr ||
        rows == 0U || width == 0U || (width % 32U) != 0U) {
        return cudaErrorInvalidValue;
    }
    const unsigned total_groups = rows * (width >> 5);
    const unsigned blocks = (total_groups + 7U) / 8U;
    quantize_a8_g32_kernel<true><<<blocks, 256, 0, stream>>>(input, rows, width, codes, deltas, sums, status);
    return cudaGetLastError();
}

cudaError_t enqueue_a8_int4_g128_dp4a(const std::uint8_t* w_experts, const std::int8_t* codes,
                                      const float* deltas, const std::int32_t* sums,
                                      const std::uint32_t* routes, std::uint32_t rows, std::uint32_t top_k,
                                      std::uint32_t experts, std::uint32_t in_cols, std::uint32_t out_rows,
                                      float* output, std::uint32_t* status, cudaStream_t stream) {
    if (w_experts == nullptr || codes == nullptr || deltas == nullptr || sums == nullptr ||
        routes == nullptr || output == nullptr || rows == 0U || top_k == 0U || experts == 0U ||
        in_cols == 0U || (in_cols % kGroupSize) != 0U || out_rows == 0U) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((out_rows + 31U) / 32U, rows * top_k);
    a8_int4_g128_dp4a_kernel<<<grid, 256, 0, stream>>>(
        w_experts, codes, deltas, sums, routes, top_k, experts, in_cols, out_rows, output, status);
    return cudaGetLastError();
}

cudaError_t enqueue_a8_int4_g128_imma_prefill(const std::uint8_t* w_experts, const std::int8_t* codes,
                                              const float* deltas, const std::int32_t* sums,
                                              const PrefillCsrPlan& csr, std::uint32_t experts,
                                              std::uint32_t in_cols, std::uint32_t out_rows,
                                              std::uint32_t top_k, float* output, cudaStream_t stream) {
    if (w_experts == nullptr || codes == nullptr || deltas == nullptr || sums == nullptr ||
        output == nullptr || experts == 0U || in_cols == 0U || (in_cols % kGroupSize) != 0U ||
        out_rows == 0U || top_k == 0U || csr.max_tiles == 0U || csr.max_tiles > 65535U) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((out_rows + 31U) / 32U, csr.max_tiles);
    a8_int4_g128_imma_prefill_kernel<<<grid, 256, 0, stream>>>(
        w_experts, codes, deltas, sums, csr, in_cols, out_rows, top_k, output);
    return cudaGetLastError();
}

cudaError_t enqueue_moe_prefill_a8_imma(const MoeShape& s, const MoeBindings& b, const PrefillCsrPlan& csr,
                                        const MoeA8Scratch& a8, cudaStream_t stream) {
    if (s.rows == 0U || s.rows > kMaxPrefillRows || s.hidden == 0U || s.intermediate == 0U ||
        (s.hidden % kGroupSize) != 0U || (s.intermediate % kGroupSize) != 0U ||
        s.experts == 0U || s.top_k == 0U || b.input == nullptr || b.gate == nullptr ||
        (!b.fused_gate_up && b.up == nullptr) || b.down == nullptr || b.routes == nullptr ||
        b.rawdots == nullptr || a8.x_codes == nullptr || a8.x_deltas == nullptr || a8.x_sums == nullptr ||
        a8.act_codes == nullptr || a8.act_deltas == nullptr || a8.act_sums == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (b.combined != nullptr && b.route_weights == nullptr && b.combine_mode == CombineMode::fma_f32) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t tight_tiles = max_prefill_tiles(s.rows, s.top_k, s.experts);
    const std::uint32_t launch_tiles = (tight_tiles < csr.max_tiles) ? tight_tiles : csr.max_tiles;
    if (launch_tiles == 0U || launch_tiles > 65535U) return cudaErrorInvalidValue;

    if (const cudaError_t e = enqueue_build_prefill_csr(b.routes, s.rows, s.top_k, s.experts, csr, b.status, stream);
        e != cudaSuccess) {
        return e;
    }
    build_imma_tiles64_kernel<<<1, 256, 0, stream>>>(csr, s.experts);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    if (const cudaError_t e = enqueue_quantize_a8_g32_f32(b.input, s.rows, s.hidden, a8.x_codes, a8.x_deltas,
                                                          a8.x_sums, b.status, stream);
        e != cudaSuccess) {
        return e;
    }

    const std::uint64_t assign = static_cast<std::uint64_t>(s.rows) * s.top_k;
    const std::uint64_t tight64 = static_cast<std::uint64_t>(s.experts) + assign / kImmaTileM;
    const auto bound64 = static_cast<std::uint32_t>(assign < tight64 ? assign : tight64);
    const std::uint32_t launch_tiles64 = (bound64 < csr.max_tiles) ? bound64 : csr.max_tiles;

    const bool v2_on = int4_moe_prefill_v2_enabled();
    const bool gu_v2_ok = v2_on && ((s.hidden % 512U) == 0U) &&
                          ((reinterpret_cast<std::uintptr_t>(b.gate) & 15U) == 0U) &&
                          (b.fused_gate_up || ((reinterpret_cast<std::uintptr_t>(b.up) & 15U) == 0U)) &&
                          ((reinterpret_cast<std::uintptr_t>(a8.x_codes) & 15U) == 0U);
    const dim3 gu_grid((s.intermediate + 63U) / 64U, launch_tiles64);
    if (gu_v2_ok) {
        a8_int4_g128_imma_gate_up_swiglu_quant_v2_kernel<<<gu_grid, 256, 0, stream>>>(
            a8.x_codes, a8.x_deltas, a8.x_sums, b.gate, b.up, csr, s.hidden, s.intermediate, s.top_k,
            b.fused_gate_up, b.swiglu_limit, a8.act_codes, a8.act_deltas, a8.act_sums, b.status);
    } else {
        a8_int4_g128_imma_gate_up_swiglu_quant_kernel<<<gu_grid, 256, 0, stream>>>(
            a8.x_codes, a8.x_deltas, a8.x_sums, b.gate, b.up, csr, s.hidden, s.intermediate, s.top_k,
            b.fused_gate_up, b.swiglu_limit, a8.act_codes, a8.act_deltas, a8.act_sums, b.status);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    const bool dn_v2_ok = v2_on && (s.hidden >= 128U) && ((s.intermediate % 512U) == 0U) &&
                          ((reinterpret_cast<std::uintptr_t>(b.down) & 15U) == 0U) &&
                          ((reinterpret_cast<std::uintptr_t>(a8.act_codes) & 15U) == 0U);
    const bool raw_bf16_ok = dn_v2_ok && (b.combined != nullptr) && resolve_int4_moe_raw_bf16(b.raw_bf16) &&
                             ((s.hidden & 3U) == 0U) &&
                             ((reinterpret_cast<std::uintptr_t>(b.rawdots) & 15U) == 0U) &&
                             ((reinterpret_cast<std::uintptr_t>(b.combined) & 15U) == 0U) &&
                             (b.base == nullptr || ((reinterpret_cast<std::uintptr_t>(b.base) & 15U) == 0U));
    if (dn_v2_ok) {
        const dim3 dn_grid128((s.hidden + 127U) / 128U, launch_tiles64);
        if (raw_bf16_ok) {
            a8_int4_g128_imma_down_bn128_kernel<true><<<dn_grid128, 256, 0, stream>>>(
                a8.act_codes, a8.act_deltas, a8.act_sums, b.down, csr, s.hidden, s.intermediate, s.top_k, b.rawdots);
        } else {
            a8_int4_g128_imma_down_bn128_kernel<false><<<dn_grid128, 256, 0, stream>>>(
                a8.act_codes, a8.act_deltas, a8.act_sums, b.down, csr, s.hidden, s.intermediate, s.top_k, b.rawdots);
        }
    } else {
        const dim3 dn_grid((s.hidden + 63U) / 64U, launch_tiles64);
        a8_int4_g128_imma_down_kernel<<<dn_grid, 256, 0, stream>>>(
            a8.act_codes, a8.act_deltas, a8.act_sums, b.down, csr, s.hidden, s.intermediate, s.top_k, b.rawdots);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;

    if (b.combined != nullptr) {
        if (raw_bf16_ok) {
            return enqueue_moe_combine_bf16(s.rows, s.top_k, s.hidden, b.combine_mode,
                                            reinterpret_cast<const std::uint16_t*>(b.rawdots),
                                            b.route_weights, b.base, b.combined, stream);
        }
        return enqueue_moe_combine(s.rows, s.top_k, s.hidden, b.combine_mode, b.rawdots, b.route_weights, b.base,
                                   b.combined, stream);
    }
    return cudaSuccess;
}

namespace {

constexpr unsigned kLinearMaxRows = 8U;
constexpr unsigned kLinearMaxSmemBytes = 16384U;

template <unsigned R>
__global__ __launch_bounds__(kDecodeThreads) void int4_g128_linear_rows_kernel(
    const std::uint8_t* __restrict__ weight, const float* __restrict__ x, float* __restrict__ y,
    std::uint32_t in_cols, std::uint32_t out_rows, unsigned chunk_groups) {
    static_assert(R >= 1U && R <= kLinearMaxRows);
    extern __shared__ __align__(16) float sx[];

    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5U;
    const unsigned lane = t & 31U;
    const unsigned grp_half = lane >> 4U;  // 0 for lanes 0..15 (even groups), 1 for lanes 16..31 (odd groups)
    const unsigned sub = lane & 15U;
    const std::uint32_t o = blockIdx.x * kDecodeWarps + warp;
    const bool valid_o = (o < out_rows);

    const unsigned groups = in_cols / kGroupSize;
    const std::size_t row_stride = static_cast<std::size_t>(groups) * kBlockBytes;
    const std::uint8_t* w_row = valid_o ? (weight + static_cast<std::size_t>(o) * row_stride) : nullptr;
    const unsigned sx_row_stride = chunk_groups * kGroupSize;
    const bool x_aligned16 = ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U);

    float acc[R];
#pragma unroll
    for (unsigned r = 0U; r < R; ++r) acc[r] = 0.0F;

    for (unsigned g0 = 0U; g0 < groups; g0 += chunk_groups) {
        const unsigned cg = (groups - g0 < chunk_groups) ? (groups - g0) : chunk_groups;
        if (x_aligned16) {
            const unsigned f4_per_row = (cg * kGroupSize) >> 2U;
            const unsigned total_f4 = R * f4_per_row;
            for (unsigned i = t; i < total_f4; i += kDecodeThreads) {
                const unsigned r = i / f4_per_row;
                const unsigned col4 = i - r * f4_per_row;
                const auto* src4 = reinterpret_cast<const float4*>(
                    x + static_cast<std::size_t>(r) * in_cols + static_cast<std::size_t>(g0) * kGroupSize);
                reinterpret_cast<float4*>(sx + r * sx_row_stride)[col4] = src4[col4];
            }
        } else {
            const unsigned f_per_row = cg * kGroupSize;
            const unsigned total_f = R * f_per_row;
            for (unsigned i = t; i < total_f; i += kDecodeThreads) {
                const unsigned r = i / f_per_row;
                const unsigned col = i - r * f_per_row;
                sx[r * sx_row_stride + col] =
                    x[static_cast<std::size_t>(r) * in_cols + static_cast<std::size_t>(g0) * kGroupSize + col];
            }
        }
        __syncthreads();

        if (valid_o) {
            unsigned lg_pair = 0U;
            // Process 4 contiguous groups (272 B) in flight per iteration, unpacking nibbles once across all R rows.
            for (; lg_pair + 3U < cg; lg_pair += 4U) {
                const unsigned ga = g0 + lg_pair + grp_half;
                const unsigned gb = ga + 2U;
                const std::uint8_t* blka = w_row + static_cast<std::size_t>(ga) * kBlockBytes;
                const std::uint8_t* blkb = w_row + static_cast<std::size_t>(gb) * kBlockBytes;
                const float sca = ld_f32_ro(reinterpret_cast<const float*>(blka));
                const std::uint32_t wa = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blka + 4U) + sub);
                const float scb = ld_f32_ro(reinterpret_cast<const float*>(blkb));
                const std::uint32_t wb = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blkb + 4U) + sub);

                float q[8];
                unpack8_nibble_f32(wa, q);
                const unsigned xb_a = ((lg_pair + grp_half) * kGroupSize + sub * 8U) >> 2U;
#pragma unroll
                for (unsigned r = 0U; r < R; ++r) {
                    const auto* sx4 = reinterpret_cast<const float4*>(sx + r * sx_row_stride);
                    acc[r] = __fmaf_rn(sca, dot8_preunpacked(q, sx4[xb_a], sx4[xb_a + 1U]), acc[r]);
                }

                unpack8_nibble_f32(wb, q);
                const unsigned xb_b = ((lg_pair + grp_half + 2U) * kGroupSize + sub * 8U) >> 2U;
#pragma unroll
                for (unsigned r = 0U; r < R; ++r) {
                    const auto* sx4 = reinterpret_cast<const float4*>(sx + r * sx_row_stride);
                    acc[r] = __fmaf_rn(scb, dot8_preunpacked(q, sx4[xb_b], sx4[xb_b + 1U]), acc[r]);
                }
            }
            for (; lg_pair < cg; lg_pair += 2U) {
                const unsigned lg = lg_pair + grp_half;
                if (lg < cg) {
                    const unsigned g = g0 + lg;
                    const std::uint8_t* blk = w_row + static_cast<std::size_t>(g) * kBlockBytes;
                    const float sc = ld_f32_ro(reinterpret_cast<const float*>(blk));
                    const std::uint32_t w = ld_u32_cs(reinterpret_cast<const std::uint32_t*>(blk + 4U) + sub);
                    float q[8];
                    unpack8_nibble_f32(w, q);
                    const unsigned xb = (lg * kGroupSize + sub * 8U) >> 2U;
#pragma unroll
                    for (unsigned r = 0U; r < R; ++r) {
                        const auto* sx4 = reinterpret_cast<const float4*>(sx + r * sx_row_stride);
                        acc[r] = __fmaf_rn(sc, dot8_preunpacked(q, sx4[xb], sx4[xb + 1U]), acc[r]);
                    }
                }
            }
        }
        if (g0 + chunk_groups < groups) __syncthreads();
    }

    if (valid_o) {
#pragma unroll
        for (unsigned r = 0U; r < R; ++r) {
            const float sum = full_warp_sum(acc[r]);
            if (lane == 0U) {
                y[static_cast<std::size_t>(r) * out_rows + o] = sum;
            }
        }
    }
}

template <unsigned R>
cudaError_t launch_linear_rows_batch(const std::uint8_t* weight, const float* x, float* y,
                                     std::uint32_t in_cols, std::uint32_t out_rows, cudaStream_t stream) {
    const unsigned groups = in_cols / kGroupSize;
    const unsigned chunk_groups = union_chunk_groups(R, groups, kLinearMaxSmemBytes);
    const std::size_t smem_bytes = static_cast<std::size_t>(R) * chunk_groups * kGroupSize * sizeof(float);
    const dim3 grid((out_rows + kDecodeWarps - 1U) / kDecodeWarps);
    int4_g128_linear_rows_kernel<R><<<grid, kDecodeThreads, smem_bytes, stream>>>(
        weight, x, y, in_cols, out_rows, chunk_groups);
    return cudaGetLastError();
}

}  // namespace

cudaError_t enqueue_linear_rows(const std::uint8_t* weight, const float* x, float* y,
                                std::uint32_t rows, std::uint32_t in_cols, std::uint32_t out_rows,
                                cudaStream_t stream) {
    if (rows == 0U || out_rows == 0U) return cudaSuccess;
    if (weight == nullptr || x == nullptr || y == nullptr || in_cols == 0U || (in_cols % kGroupSize) != 0U ||
        ((reinterpret_cast<std::uintptr_t>(weight) & 3U) != 0U)) {
        return cudaErrorInvalidValue;
    }
    for (std::uint32_t r0 = 0U; r0 < rows; r0 += kLinearMaxRows) {
        const std::uint32_t batch = (rows - r0 < kLinearMaxRows) ? (rows - r0) : kLinearMaxRows;
        const float* xb = x + static_cast<std::size_t>(r0) * in_cols;
        float* yb = y + static_cast<std::size_t>(r0) * out_rows;
        cudaError_t err = cudaErrorInvalidValue;
        switch (batch) {
        case 1U: err = launch_linear_rows_batch<1U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 2U: err = launch_linear_rows_batch<2U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 3U: err = launch_linear_rows_batch<3U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 4U: err = launch_linear_rows_batch<4U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 5U: err = launch_linear_rows_batch<5U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 6U: err = launch_linear_rows_batch<6U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 7U: err = launch_linear_rows_batch<7U>(weight, xb, yb, in_cols, out_rows, stream); break;
        case 8U: err = launch_linear_rows_batch<8U>(weight, xb, yb, in_cols, out_rows, stream); break;
        default: break;
        }
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

}  // namespace strix::cuda::core::int4_g128
