#include "quant_kernels.cuh"
#include "engine_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace strix::nemotron_cascade3::detail {
namespace {

// ============================================================================
// Blackwell sm_120a low-level PTX helpers (with safe generic fallback)
// ============================================================================

__device__ __forceinline__ uint4 ld_global_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
#else
    return __ldg(static_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ std::uint16_t ld_global_stream_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    std::uint16_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
#else
    return __ldg(static_cast<const std::uint16_t*>(p));
#endif
}

// Convert 2 E4M3 FP8 bytes (in low 16 bits of v) -> __half2 (byte 0 -> .x, byte 1 -> .y).
__device__ __forceinline__ __half2 e4m3x2_to_half2(std::uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t r;
    asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}" : "=r"(r) : "r"(v));
    return *reinterpret_cast<const __half2*>(&r);
#else
    const __nv_fp8x2_storage_t st = static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFU);
    const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(st, __NV_E4M3);
    return __half2(raw);
#endif
}

// Convert 4 E2M1 FP4 bytes (1 uint32 = 8 FP4 values) -> 4 __half2 pairs.
// For each byte b, low nibble -> .x, high nibble -> .y.
__device__ __forceinline__ void e2m1x8_to_half2x4(std::uint32_t w, __half2 (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t r0, r1, r2, r3;
    asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        " cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        " cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w));
    out[0] = *reinterpret_cast<const __half2*>(&r0);
    out[1] = *reinterpret_cast<const __half2*>(&r1);
    out[2] = *reinterpret_cast<const __half2*>(&r2);
    out[3] = *reinterpret_cast<const __half2*>(&r3);
#else
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t b = (w >> (i * 8)) & 0xFFU;
        out[i] = __floats2half2_rn(kLut[b & 0xFU], kLut[(b >> 4U) & 0xFU]);
    }
#endif
}

// Convert pair (lo, hi) FP32 -> 1 packed E2M1x2 byte (lo in low nibble, hi in high nibble).
__device__ __forceinline__ std::uint32_t f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t r;
    asm("{\n .reg .b8 h;\n cvt.rn.satfinite.e2m1x2.f32 h, %1, %2;\n cvt.u32.u8 %0, h;\n}"
        : "=r"(r)
        : "f"(hi), "f"(lo));
    return r & 0xFFU;
#else
    auto q1 = [](float v) -> std::uint32_t {
        const std::uint32_t sign = (v < 0.0f) ? 8U : 0U;
        const float a = fabsf(v);
        std::uint32_t mag = 0U;
        if (a < 0.25f) mag = 0U;
        else if (a < 0.75f) mag = 1U;
        else if (a < 1.25f) mag = 2U;
        else if (a < 1.75f) mag = 3U;
        else if (a < 2.5f) mag = 4U;
        else if (a < 3.5f) mag = 5U;
        else if (a < 5.0f) mag = 6U;
        else mag = 7U;
        return sign | mag;
    };
    return q1(lo) | (q1(hi) << 4U);
#endif
}

// Accumulate dot product of 4 FP8 bytes (1 uint32) with 1 float4 of activations into acc.
__device__ __forceinline__ float dot_fp8x4_f4(std::uint32_t w4, float4 xv, float acc) {
    const float2 f0 = __half22float2(e4m3x2_to_half2(w4));
    const float2 f1 = __half22float2(e4m3x2_to_half2(w4 >> 16U));
    acc = fmaf(f0.x, xv.x, acc);
    acc = fmaf(f0.y, xv.y, acc);
    acc = fmaf(f1.x, xv.z, acc);
    acc = fmaf(f1.y, xv.w, acc);
    return acc;
}

// Compute dot product of 16 NVFP4 weights (2 uint32 words) with 4 float4 activations, returning raw dot (unscaled).
__device__ __forceinline__ float dot_nvfp4x16_f16(std::uint32_t w0, std::uint32_t w1,
                                                  float4 x0, float4 x1, float4 x2, float4 x3) {
    __half2 h0[4], h1[4];
    e2m1x8_to_half2x4(w0, h0);
    e2m1x8_to_half2x4(w1, h1);

    float d = 0.0f;
    const float2 a0 = __half22float2(h0[0]);
    const float2 a1 = __half22float2(h0[1]);
    const float2 a2 = __half22float2(h0[2]);
    const float2 a3 = __half22float2(h0[3]);
    d = fmaf(a0.x, x0.x, d);
    d = fmaf(a0.y, x0.y, d);
    d = fmaf(a1.x, x0.z, d);
    d = fmaf(a1.y, x0.w, d);
    d = fmaf(a2.x, x1.x, d);
    d = fmaf(a2.y, x1.y, d);
    d = fmaf(a3.x, x1.z, d);
    d = fmaf(a3.y, x1.w, d);

    const float2 b0 = __half22float2(h1[0]);
    const float2 b1 = __half22float2(h1[1]);
    const float2 b2 = __half22float2(h1[2]);
    const float2 b3 = __half22float2(h1[3]);
    d = fmaf(b0.x, x2.x, d);
    d = fmaf(b0.y, x2.y, d);
    d = fmaf(b1.x, x2.z, d);
    d = fmaf(b1.y, x2.w, d);
    d = fmaf(b2.x, x3.x, d);
    d = fmaf(b2.y, x3.y, d);
    d = fmaf(b3.x, x3.z, d);
    d = fmaf(b3.y, x3.w, d);
    return d;
}

// Compute dot product of 16 NVFP4 weights (2 uint32 words) with 8 __half2 activations (2 uint4) using HFMA2!
// Converts to FP32 at the end of the 16-element block before multiplying by the E4M3 block scale.
__device__ __forceinline__ float dot_nvfp4x16_h2(std::uint32_t w0, std::uint32_t w1, uint4 xa, uint4 xb) {
    __half2 h0[4], h1[4];
    e2m1x8_to_half2x4(w0, h0);
    e2m1x8_to_half2x4(w1, h1);

    const __half2 x0 = *reinterpret_cast<const __half2*>(&xa.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&xa.y);
    const __half2 x2 = *reinterpret_cast<const __half2*>(&xa.z);
    const __half2 x3 = *reinterpret_cast<const __half2*>(&xa.w);
    const __half2 x4 = *reinterpret_cast<const __half2*>(&xb.x);
    const __half2 x5 = *reinterpret_cast<const __half2*>(&xb.y);
    const __half2 x6 = *reinterpret_cast<const __half2*>(&xb.z);
    const __half2 x7 = *reinterpret_cast<const __half2*>(&xb.w);

    __half2 a0 = __hmul2(h0[0], x0);
    __half2 a1 = __hmul2(h0[1], x1);
    a0 = __hfma2(h0[2], x2, a0);
    a1 = __hfma2(h0[3], x3, a1);
    a0 = __hfma2(h1[0], x4, a0);
    a1 = __hfma2(h1[1], x5, a1);
    a0 = __hfma2(h1[2], x6, a0);
    a1 = __hfma2(h1[3], x7, a1);

    const float2 f0 = __half22float2(a0);
    const float2 f1 = __half22float2(a1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// Accumulate dot product of 4 FP8 bytes (1 uint32) with 2 float2 activations (pre-unpacked from half2).
__device__ __forceinline__ float dot_fp8x4_f2x2(std::uint32_t w4, float2 x0, float2 x1, float acc) {
    const float2 f0 = __half22float2(e4m3x2_to_half2(w4));
    const float2 f1 = __half22float2(e4m3x2_to_half2(w4 >> 16U));
    acc = fmaf(f0.x, x0.x, acc);
    acc = fmaf(f0.y, x0.y, acc);
    acc = fmaf(f1.x, x1.x, acc);
    acc = fmaf(f1.y, x1.y, acc);
    return acc;
}

// ============================================================================
// 1. Load-time GPU Quantization Kernels (BF16 -> FP8 / NVFP4)
// ============================================================================

// 4 warps/block, 1 row/warp. Requires cols % 8 == 0.
__global__ void quantize_bf16_to_fp8_kernel(const __nv_bfloat16* __restrict__ src,
                                            std::uint8_t* __restrict__ dst_fp8,
                                            float* __restrict__ dst_row_scale,
                                            std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    if (row >= rows) return;

    const __nv_bfloat16* s_row = src + static_cast<std::size_t>(row) * cols;
    std::uint8_t* d_row = dst_fp8 + static_cast<std::size_t>(row) * cols;

    float amax = 0.0f;
    if ((cols & 7U) == 0U) {
        const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
        const std::uint32_t chunks = cols >> 3U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const uint4 wq = s_vec[c];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.w));
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
    } else {
        for (std::uint32_t k = lane; k < cols; k += 32U) {
            amax = fmaxf(amax, fabsf(__bfloat162float(s_row[k])));
        }
    }
    amax = c3_warp_max(amax);
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (lane == 0U) dst_row_scale[row] = scale;

    if ((cols & 7U) == 0U) {
        const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
        uint2* d_vec = reinterpret_cast<uint2*>(d_row);
        const std::uint32_t chunks = cols >> 3U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const uint4 wq = s_vec[c];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.w));
            const __nv_fp8x2_storage_t p0 =
                __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t p1 =
                __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t p2 =
                __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_scale, f2.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t p3 =
                __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_scale, f3.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
            d_vec[c] = make_uint2(static_cast<unsigned>(p0) | (static_cast<unsigned>(p1) << 16U),
                                  static_cast<unsigned>(p2) | (static_cast<unsigned>(p3) << 16U));
        }
    } else {
        for (std::uint32_t k = lane; k < cols; k += 32U) {
            const float v = __bfloat162float(s_row[k]) * inv_scale;
            d_row[k] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// 4 warps/block, 1 row/warp. Requires cols % 16 == 0.
__global__ void quantize_bf16_to_nvfp4_kernel(const __nv_bfloat16* __restrict__ src,
                                              std::uint8_t* __restrict__ dst_fp4,
                                              std::uint8_t* __restrict__ dst_block_scales,
                                              float* __restrict__ dst_row_scale,
                                              std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row = blockIdx.x * 4U + warp;
    if (row >= rows) return;

    const __nv_bfloat16* s_row = src + static_cast<std::size_t>(row) * cols;
    const std::uint32_t n_blocks = cols >> 4U;  // cols / 16
    const uint4* s_u4 = reinterpret_cast<const uint4*>(s_row);

    // Pass 1: row amax
    float row_amax = 0.0f;
    const std::uint32_t chunks8 = cols >> 3U;
    for (std::uint32_t c = lane; c < chunks8; c += 32U) {
        const uint4 wq = s_u4[c];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.w));
        row_amax = fmaxf(row_amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        row_amax = fmaxf(row_amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        row_amax = fmaxf(row_amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        row_amax = fmaxf(row_amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    row_amax = c3_warp_max(row_amax);
    const float g_scale = fmaxf(row_amax * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float inv_g_scale = 1.0f / g_scale;
    if (lane == 0U) dst_row_scale[row] = g_scale;

    // Pass 2: each lane quantizes complete 16-element blocks
    uint2* d_fp4_blk = reinterpret_cast<uint2*>(dst_fp4 + static_cast<std::size_t>(row) * (cols >> 1U));
    std::uint8_t* d_sc_row = dst_block_scales + static_cast<std::size_t>(row) * n_blocks;

    for (std::uint32_t b = lane; b < n_blocks; b += 32U) {
        const uint4 q0 = s_u4[b * 2U + 0U];
        const uint4 q1 = s_u4[b * 2U + 1U];
        float v[16];
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.w));
        const float2 p4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.x));
        const float2 p5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.y));
        const float2 p6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.z));
        const float2 p7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.w));
        v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
        v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
        v[8] = p4.x; v[9] = p4.y; v[10] = p5.x; v[11] = p5.y;
        v[12] = p6.x; v[13] = p6.y; v[14] = p7.x; v[15] = p7.y;

        float b_amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) b_amax = fmaxf(b_amax, fabsf(v[i]));

        const float desired = fminf(448.0f, (b_amax * (1.0f / 6.0f)) * inv_g_scale);
        const __nv_fp8_storage_t sc_bits = __nv_cvt_float_to_fp8(desired, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8_e4m3 sc_fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&sc_bits);
        const float eff_scale = static_cast<float>(sc_fp8) * g_scale;
        const float inv_eff = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

        std::uint32_t w0 = 0U, w1 = 0U;
        w0 |= f32x2_to_e2m1x2(v[0] * inv_eff, v[1] * inv_eff);
        w0 |= f32x2_to_e2m1x2(v[2] * inv_eff, v[3] * inv_eff) << 8U;
        w0 |= f32x2_to_e2m1x2(v[4] * inv_eff, v[5] * inv_eff) << 16U;
        w0 |= f32x2_to_e2m1x2(v[6] * inv_eff, v[7] * inv_eff) << 24U;
        w1 |= f32x2_to_e2m1x2(v[8] * inv_eff, v[9] * inv_eff);
        w1 |= f32x2_to_e2m1x2(v[10] * inv_eff, v[11] * inv_eff) << 8U;
        w1 |= f32x2_to_e2m1x2(v[12] * inv_eff, v[13] * inv_eff) << 16U;
        w1 |= f32x2_to_e2m1x2(v[14] * inv_eff, v[15] * inv_eff) << 24U;

        d_fp4_blk[b] = make_uint2(w0, w1);
        d_sc_row[b] = static_cast<std::uint8_t>(sc_bits);
    }
}

// ============================================================================
// 2. On-the-fly NVFP4 -> FP8 Dequantization for Prefill cuBLASLt Tensor Cores
//    Each thread processes 32 elements (2 NVFP4 blocks = 1 uint4 read, 2 uint4 FP8 writes).
//    Output FP8 value = (e2m1_val * e4m3_block_scale) / 6.0f, guaranteed in [-448, +448]!
// ============================================================================

__global__ void dequant_nvfp4_to_fp8_kernel(const uint4* __restrict__ src_fp4,
                                            const std::uint16_t* __restrict__ src_scales_pair,
                                            uint4* __restrict__ dst_fp8,
                                            std::size_t total_vec32) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec32) return;

    const uint4 raw = ld_global_stream_u4(src_fp4 + idx);
    const std::uint16_t sp = ld_global_stream_u16(src_scales_pair + idx);
    const __half2 sc_h = __hmul2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp)), __float2half2_rn(1.0f / 6.0f));
    const __half2 s0_h = __low2half2(sc_h);
    const __half2 s1_h = __high2half2(sc_h);

    auto pack8 = [](std::uint32_t w, __half2 sh) -> uint2 {
        __half2 h[4];
        e2m1x8_to_half2x4(w, h);
        const __nv_fp8x2_storage_t p0 =
            __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[0], sh)), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t p1 =
            __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[1], sh)), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t p2 =
            __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[2], sh)), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t p3 =
            __nv_cvt_halfraw2_to_fp8x2(__half2_raw(__hmul2(h[3], sh)), __NV_SATFINITE, __NV_E4M3);
        return make_uint2(static_cast<unsigned>(p0) | (static_cast<unsigned>(p1) << 16U),
                          static_cast<unsigned>(p2) | (static_cast<unsigned>(p3) << 16U));
    };

    const uint2 r0 = pack8(raw.x, s0_h);
    const uint2 r1 = pack8(raw.y, s0_h);
    const uint2 r2 = pack8(raw.z, s1_h);
    const uint2 r3 = pack8(raw.w, s1_h);

    dst_fp8[idx * 2U + 0U] = make_uint4(r0.x, r0.y, r1.x, r1.y);
    dst_fp8[idx * 2U + 1U] = make_uint4(r2.x, r2.y, r3.x, r3.y);
}

// ============================================================================
// 3. Blackwell sm_120a C=1 Decode Streaming GEMV Kernels (FP8 & NVFP4)
//    Adaptive occupancy:
//      - WarpsPerRow == 1: 4 rows/block (for wide out_dim >= 4096, e.g. in_proj, qkv, lm_head)
//      - WarpsPerRow == 2: 2 rows/block (for out_dim < 4096, e.g. out_proj, o_proj, shared_up/dn -> 2x more SMs!)
// ============================================================================

template <GemvEpilogue Epilogue, int WarpsPerRow>
__global__ void fp8_gemv_vec16_kernel(const std::uint8_t* __restrict__ weight,
                                      const float* __restrict__ row_scale,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      std::uint32_t out_dim, std::uint32_t in_dim) {
    constexpr int kRowsPerBlock = 4 / WarpsPerRow;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row_in_blk = warp / static_cast<std::uint32_t>(WarpsPerRow);
    const std::uint32_t sub_warp = warp % static_cast<std::uint32_t>(WarpsPerRow);
    const std::uint32_t row = blockIdx.x * static_cast<std::uint32_t>(kRowsPerBlock) + row_in_blk;
    if (row >= out_dim) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row) * in_dim);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    const std::uint32_t chunks = in_dim >> 4U;  // in_dim / 16
    const std::uint32_t tid_row = sub_warp * 32U + lane;
    constexpr std::uint32_t kStride = static_cast<std::uint32_t>(WarpsPerRow) * 32U;

    float acc = 0.0f;
    for (std::uint32_t c = tid_row; c < chunks; c += kStride) {
        const uint4 wq = ld_global_stream_u4(w_vec + c);
        const float4 x0 = __ldg(x_vec + c * 4U + 0U);
        const float4 x1 = __ldg(x_vec + c * 4U + 1U);
        const float4 x2 = __ldg(x_vec + c * 4U + 2U);
        const float4 x3 = __ldg(x_vec + c * 4U + 3U);
        acc = dot_fp8x4_f4(wq.x, x0, acc);
        acc = dot_fp8x4_f4(wq.y, x1, acc);
        acc = dot_fp8x4_f4(wq.z, x2, acc);
        acc = dot_fp8x4_f4(wq.w, x3, acc);
    }
    acc = c3_warp_sum(acc);

    if constexpr (WarpsPerRow == 1) {
        if (lane == 0U) {
            const float val = acc * __ldg(row_scale + row);
            if constexpr (Epilogue == GemvEpilogue::add_inplace) {
                y[row] += val;
            } else if constexpr (Epilogue == GemvEpilogue::relu2) {
                y[row] = c3_relu2(val);
            } else {
                y[row] = val;
            }
        }
    } else {
        __shared__ float s_part[kRowsPerBlock][WarpsPerRow];
        if (lane == 0U) s_part[row_in_blk][sub_warp] = acc;
        __syncthreads();
        if (sub_warp == 0U && lane == 0U) {
            float sum = s_part[row_in_blk][0];
#pragma unroll
            for (int w = 1; w < WarpsPerRow; ++w) sum += s_part[row_in_blk][w];
            const float val = sum * __ldg(row_scale + row);
            if constexpr (Epilogue == GemvEpilogue::add_inplace) {
                y[row] += val;
            } else if constexpr (Epilogue == GemvEpilogue::relu2) {
                y[row] = c3_relu2(val);
            } else {
                y[row] = val;
            }
        }
    }
}

template <GemvEpilogue Epilogue, int WarpsPerRow>
__global__ void nvfp4_gemv_vec32_kernel(const std::uint8_t* __restrict__ weight,
                                        const std::uint8_t* __restrict__ block_scales,
                                        const float* __restrict__ row_scale,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        std::uint32_t out_dim, std::uint32_t in_dim) {
    constexpr int kRowsPerBlock = 4 / WarpsPerRow;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row_in_blk = warp / static_cast<std::uint32_t>(WarpsPerRow);
    const std::uint32_t sub_warp = warp % static_cast<std::uint32_t>(WarpsPerRow);
    const std::uint32_t row = blockIdx.x * static_cast<std::uint32_t>(kRowsPerBlock) + row_in_blk;
    if (row >= out_dim) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row) * (in_dim >> 1U));
    const std::uint16_t* s_vec =
        reinterpret_cast<const std::uint16_t*>(block_scales + static_cast<std::size_t>(row) * (in_dim >> 4U));
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    const std::uint32_t chunks = in_dim >> 5U;  // in_dim / 32
    const std::uint32_t tid_row = sub_warp * 32U + lane;
    constexpr std::uint32_t kStride = static_cast<std::uint32_t>(WarpsPerRow) * 32U;

    float acc = 0.0f;
    for (std::uint32_t c = tid_row; c < chunks; c += kStride) {
        const uint4 wq = ld_global_stream_u4(w_vec + c);
        const std::uint16_t sp = ld_global_stream_u16(s_vec + c);
        const float2 sc = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp)));

        const float4 x0 = __ldg(x_vec + c * 8U + 0U);
        const float4 x1 = __ldg(x_vec + c * 8U + 1U);
        const float4 x2 = __ldg(x_vec + c * 8U + 2U);
        const float4 x3 = __ldg(x_vec + c * 8U + 3U);
        const float d0 = dot_nvfp4x16_f16(wq.x, wq.y, x0, x1, x2, x3);
        acc = fmaf(d0, sc.x, acc);

        const float4 x4 = __ldg(x_vec + c * 8U + 4U);
        const float4 x5 = __ldg(x_vec + c * 8U + 5U);
        const float4 x6 = __ldg(x_vec + c * 8U + 6U);
        const float4 x7 = __ldg(x_vec + c * 8U + 7U);
        const float d1 = dot_nvfp4x16_f16(wq.z, wq.w, x4, x5, x6, x7);
        acc = fmaf(d1, sc.y, acc);
    }
    acc = c3_warp_sum(acc);

    if constexpr (WarpsPerRow == 1) {
        if (lane == 0U) {
            const float val = acc * __ldg(row_scale + row);
            if constexpr (Epilogue == GemvEpilogue::add_inplace) {
                y[row] += val;
            } else if constexpr (Epilogue == GemvEpilogue::relu2) {
                y[row] = c3_relu2(val);
            } else {
                y[row] = val;
            }
        }
    } else {
        __shared__ float s_part[kRowsPerBlock][WarpsPerRow];
        if (lane == 0U) s_part[row_in_blk][sub_warp] = acc;
        __syncthreads();
        if (sub_warp == 0U && lane == 0U) {
            float sum = s_part[row_in_blk][0];
#pragma unroll
            for (int w = 1; w < WarpsPerRow; ++w) sum += s_part[row_in_blk][w];
            const float val = sum * __ldg(row_scale + row);
            if constexpr (Epilogue == GemvEpilogue::add_inplace) {
                y[row] += val;
            } else if constexpr (Epilogue == GemvEpilogue::relu2) {
                y[row] = c3_relu2(val);
            } else {
                y[row] = val;
            }
        }
    }
}

// ============================================================================
// 4. High-Occupancy FP32 Router GEMV + Parallel Top-K (C=1 Decode)
// ============================================================================

// 1 block (128 threads = 4 warps) per expert -> 128 blocks on 188 SMs (4x higher occupancy than 32 blocks!).
__global__ void fp32_router_gemv_128blk_kernel(const float* __restrict__ weight,
                                               const float* __restrict__ x,
                                               float* __restrict__ y,
                                               std::uint32_t n_experts, std::uint32_t hidden) {
    const std::uint32_t row = blockIdx.x;
    if (row >= n_experts) return;

    const float* w_row = weight + static_cast<std::size_t>(row) * hidden;
    float acc = 0.0f;
    if ((hidden & 3U) == 0U) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const std::uint32_t chunks = hidden >> 2U;
        for (std::uint32_t c = threadIdx.x; c < chunks; c += blockDim.x) {
            const float4 wv = __ldg(w4 + c);
            const float4 xv = __ldg(x4 + c);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (std::uint32_t k = threadIdx.x; k < hidden; k += blockDim.x) {
            acc = fmaf(w_row[k], x[k], acc);
        }
    }
    acc = c3_warp_sum(acc);
    __shared__ float s_w[4];
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) s_w[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0U) {
        y[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

// Warp-parallel C=1 top-K for n_experts <= 128 and topk_group == n_group (Cascade-3: 128 experts, top-6, 1 group).
__global__ void moe_router_topk_c1_parallel_kernel(const float* __restrict__ router_logits,
                                                   const float* __restrict__ router_bias,
                                                   std::uint32_t n_experts, std::uint32_t top_k,
                                                   bool norm_topk_prob, float routed_scaling_factor,
                                                   std::uint32_t* __restrict__ out_ids,
                                                   float* __restrict__ out_weights) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    float sc = 0.0f;
    float ch = c3_neg_inf();
    if (tid < n_experts) {
        sc = c3_sigmoid(router_logits[tid]);
        ch = sc + router_bias[tid];
    }

    __shared__ float s_wval[4];
    __shared__ std::uint32_t s_widx[4];
    __shared__ float s_scores[128];
    __shared__ std::uint32_t s_best_e;
    if (tid < n_experts) s_scores[tid] = sc;
    __syncthreads();

    float sum_w = 0.0f;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        float bv = ch;
        std::uint32_t bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffU, bv, off);
            const std::uint32_t oi = __shfl_xor_sync(0xffffffffU, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0U) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0U) {
            float g_v = s_wval[0];
            std::uint32_t g_i = s_widx[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wval[w] > g_v || (s_wval[w] == g_v && s_widx[w] < g_i)) {
                    g_v = s_wval[w];
                    g_i = s_widx[w];
                }
            }
            s_best_e = g_i;
            out_ids[k] = g_i;
            const float uw = s_scores[g_i];
            out_weights[k] = uw;
            sum_w += uw;
        }
        __syncthreads();
        if (tid == s_best_e) ch = c3_neg_inf();
    }
    if (tid == 0U) {
        const float scale = norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            out_weights[k] *= scale;
        }
    }
}

// ============================================================================
// 5. Fused Shared + Routed MoE Up (ReLU^2) & Down (Weighted Residual Add) Decode
// ============================================================================

// Grid: ((max(moe_inter, shared_chunk) + 3)/4, top_k + shared_chunks), Block: 128 (4 warps).
// Slots 0..top_k-1: routed experts up_proj [moe_inter, hidden] -> routed_act_out[slot, row].
// Slots top_k..: shared_up split into chunks of moe_inter rows -> shared_act_out[base + row].
__global__ void moe_fused_up_relu2_decode_fp8_kernel(
    const std::uint8_t* __restrict__ experts_up, const float* __restrict__ experts_scale,
    const std::uint8_t* __restrict__ shared_up, const float* __restrict__ shared_scale,
    const float* __restrict__ x, const std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ routed_act_out, float* __restrict__ shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden, std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t local_row = blockIdx.x * 4U + warp;
    const std::uint32_t slot = blockIdx.y;
    if (local_row >= moe_inter) return;

    const std::uint8_t* w_row = nullptr;
    float r_scale = 1.0f;
    float* dst = nullptr;

    if (slot < top_k) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const std::size_t exp_rows = static_cast<std::size_t>(expert) * moe_inter + local_row;
        w_row = experts_up + exp_rows * hidden;
        r_scale = __ldg(experts_scale + exp_rows);
        dst = routed_act_out + static_cast<std::size_t>(slot) * moe_inter + local_row;
    } else {
        const std::uint32_t s_row = (slot - top_k) * moe_inter + local_row;
        if (s_row >= shared_inter) return;
        w_row = shared_up + static_cast<std::size_t>(s_row) * hidden;
        r_scale = __ldg(shared_scale + s_row);
        dst = shared_act_out + s_row;
    }

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    const std::uint32_t chunks = hidden >> 4U;

    float acc = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq = ld_global_stream_u4(w_vec + c);
        const float4 x0 = __ldg(x_vec + c * 4U + 0U);
        const float4 x1 = __ldg(x_vec + c * 4U + 1U);
        const float4 x2 = __ldg(x_vec + c * 4U + 2U);
        const float4 x3 = __ldg(x_vec + c * 4U + 3U);
        acc = dot_fp8x4_f4(wq.x, x0, acc);
        acc = dot_fp8x4_f4(wq.y, x1, acc);
        acc = dot_fp8x4_f4(wq.z, x2, acc);
        acc = dot_fp8x4_f4(wq.w, x3, acc);
    }
    acc = c3_warp_sum(acc);
    if (lane == 0U) *dst = c3_relu2(acc * r_scale);
}

__global__ void moe_fused_up_relu2_decode_nvfp4_kernel(
    const std::uint8_t* __restrict__ experts_up, const std::uint8_t* __restrict__ experts_bscales,
    const float* __restrict__ experts_rscale,
    const std::uint8_t* __restrict__ shared_up, const std::uint8_t* __restrict__ shared_bscales,
    const float* __restrict__ shared_rscale,
    const float* __restrict__ x, const std::uint32_t* __restrict__ topk_ids,
    float* __restrict__ routed_act_out, float* __restrict__ shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden, std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t local_row = blockIdx.x * 4U + warp;
    const std::uint32_t slot = blockIdx.y;
    if (local_row >= moe_inter) return;

    const std::uint8_t* w_row = nullptr;
    const std::uint8_t* s_row_ptr = nullptr;
    float r_scale = 1.0f;
    float* dst = nullptr;

    if (slot < top_k) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const std::size_t exp_row = static_cast<std::size_t>(expert) * moe_inter + local_row;
        w_row = experts_up + exp_row * (hidden >> 1U);
        s_row_ptr = experts_bscales + exp_row * (hidden >> 4U);
        r_scale = __ldg(experts_rscale + exp_row);
        dst = routed_act_out + static_cast<std::size_t>(slot) * moe_inter + local_row;
    } else {
        const std::uint32_t s_row = (slot - top_k) * moe_inter + local_row;
        if (s_row >= shared_inter) return;
        w_row = shared_up + static_cast<std::size_t>(s_row) * (hidden >> 1U);
        s_row_ptr = shared_bscales + static_cast<std::size_t>(s_row) * (hidden >> 4U);
        r_scale = __ldg(shared_rscale + s_row);
        dst = shared_act_out + s_row;
    }

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const std::uint16_t* s_vec = reinterpret_cast<const std::uint16_t*>(s_row_ptr);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    const std::uint32_t chunks = hidden >> 5U;

    float acc = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq = ld_global_stream_u4(w_vec + c);
        const std::uint16_t sp = ld_global_stream_u16(s_vec + c);
        const float2 sc = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp)));

        const float4 x0 = __ldg(x_vec + c * 8U + 0U);
        const float4 x1 = __ldg(x_vec + c * 8U + 1U);
        const float4 x2 = __ldg(x_vec + c * 8U + 2U);
        const float4 x3 = __ldg(x_vec + c * 8U + 3U);
        acc = fmaf(dot_nvfp4x16_f16(wq.x, wq.y, x0, x1, x2, x3), sc.x, acc);

        const float4 x4 = __ldg(x_vec + c * 8U + 4U);
        const float4 x5 = __ldg(x_vec + c * 8U + 5U);
        const float4 x6 = __ldg(x_vec + c * 8U + 6U);
        const float4 x7 = __ldg(x_vec + c * 8U + 7U);
        acc = fmaf(dot_nvfp4x16_f16(wq.z, wq.w, x4, x5, x6, x7), sc.y, acc);
    }
    acc = c3_warp_sum(acc);
    if (lane == 0U) *dst = c3_relu2(acc * r_scale);
}

// Fused shared_down + routed top-K down_proj + weighted residual add.
// 2 warps per output row (2 rows/block = 128 threads -> 1344 blocks for H=2688 -> 28.6 warps/SM!).
__global__ void moe_fused_down_add_decode_fp8_kernel(
    const std::uint8_t* __restrict__ experts_down, const float* __restrict__ experts_scale,
    const std::uint8_t* __restrict__ shared_down, const float* __restrict__ shared_scale,
    bool has_shared,
    const float* __restrict__ routed_act, const float* __restrict__ shared_act,
    const std::uint32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    float* __restrict__ h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row_in_blk = warp >> 1U;  // 0 or 1
    const std::uint32_t sub_warp = warp & 1U;     // 0 or 1
    const std::uint32_t row = blockIdx.x * 2U + row_in_blk;
    if (row >= hidden) return;

    const std::uint32_t tid_row = sub_warp * 32U + lane;
    float total = 0.0f;

    if (has_shared) {
        const uint4* w_vec =
            reinterpret_cast<const uint4*>(shared_down + static_cast<std::size_t>(row) * shared_inter);
        const float4* a_vec = reinterpret_cast<const float4*>(shared_act);
        const std::uint32_t chunks = shared_inter >> 4U;
        float acc = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq = ld_global_stream_u4(w_vec + c);
            const float4 a0 = __ldg(a_vec + c * 4U + 0U);
            const float4 a1 = __ldg(a_vec + c * 4U + 1U);
            const float4 a2 = __ldg(a_vec + c * 4U + 2U);
            const float4 a3 = __ldg(a_vec + c * 4U + 3U);
            acc = dot_fp8x4_f4(wq.x, a0, acc);
            acc = dot_fp8x4_f4(wq.y, a1, acc);
            acc = dot_fp8x4_f4(wq.z, a2, acc);
            acc = dot_fp8x4_f4(wq.w, a3, acc);
        }
        total = fmaf(acc, __ldg(shared_scale + row), total);
    }

    const std::uint32_t chunks = moe_inter >> 4U;
    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const float wt = __ldg(topk_weights + slot);
        const std::size_t exp_row = static_cast<std::size_t>(expert) * hidden + row;
        const float r_scale = __ldg(experts_scale + exp_row) * wt;
        const uint4* w_vec = reinterpret_cast<const uint4*>(experts_down + exp_row * moe_inter);
        const float4* a_vec = reinterpret_cast<const float4*>(routed_act + static_cast<std::size_t>(slot) * moe_inter);
        float acc = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq = ld_global_stream_u4(w_vec + c);
            const float4 a0 = __ldg(a_vec + c * 4U + 0U);
            const float4 a1 = __ldg(a_vec + c * 4U + 1U);
            const float4 a2 = __ldg(a_vec + c * 4U + 2U);
            const float4 a3 = __ldg(a_vec + c * 4U + 3U);
            acc = dot_fp8x4_f4(wq.x, a0, acc);
            acc = dot_fp8x4_f4(wq.y, a1, acc);
            acc = dot_fp8x4_f4(wq.z, a2, acc);
            acc = dot_fp8x4_f4(wq.w, a3, acc);
        }
        total = fmaf(acc, r_scale, total);
    }

    total = c3_warp_sum(total);
    __shared__ float s_part[2][2];
    if (lane == 0U) s_part[row_in_blk][sub_warp] = total;
    __syncthreads();
    if (sub_warp == 0U && lane == 0U) {
        h_inout[row] += (s_part[row_in_blk][0] + s_part[row_in_blk][1]);
    }
}

__global__ void moe_fused_down_add_decode_nvfp4_kernel(
    const std::uint8_t* __restrict__ experts_down, const std::uint8_t* __restrict__ experts_bscales,
    const float* __restrict__ experts_rscale,
    const std::uint8_t* __restrict__ shared_down, const std::uint8_t* __restrict__ shared_bscales,
    const float* __restrict__ shared_rscale, bool has_shared,
    const float* __restrict__ routed_act, const float* __restrict__ shared_act,
    const std::uint32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    float* __restrict__ h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row_in_blk = warp >> 1U;
    const std::uint32_t sub_warp = warp & 1U;
    const std::uint32_t row = blockIdx.x * 2U + row_in_blk;
    if (row >= hidden) return;

    const std::uint32_t tid_row = sub_warp * 32U + lane;
    float total = 0.0f;

    if (has_shared) {
        const uint4* w_vec =
            reinterpret_cast<const uint4*>(shared_down + static_cast<std::size_t>(row) * (shared_inter >> 1U));
        const std::uint16_t* s_vec =
            reinterpret_cast<const std::uint16_t*>(shared_bscales + static_cast<std::size_t>(row) * (shared_inter >> 4U));
        const float4* a_vec = reinterpret_cast<const float4*>(shared_act);
        const std::uint32_t chunks = shared_inter >> 5U;
        float acc = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq = ld_global_stream_u4(w_vec + c);
            const std::uint16_t sp = ld_global_stream_u16(s_vec + c);
            const float2 sc = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp)));
            const float4 a0 = __ldg(a_vec + c * 8U + 0U);
            const float4 a1 = __ldg(a_vec + c * 8U + 1U);
            const float4 a2 = __ldg(a_vec + c * 8U + 2U);
            const float4 a3 = __ldg(a_vec + c * 8U + 3U);
            acc = fmaf(dot_nvfp4x16_f16(wq.x, wq.y, a0, a1, a2, a3), sc.x, acc);
            const float4 a4 = __ldg(a_vec + c * 8U + 4U);
            const float4 a5 = __ldg(a_vec + c * 8U + 5U);
            const float4 a6 = __ldg(a_vec + c * 8U + 6U);
            const float4 a7 = __ldg(a_vec + c * 8U + 7U);
            acc = fmaf(dot_nvfp4x16_f16(wq.z, wq.w, a4, a5, a6, a7), sc.y, acc);
        }
        total = fmaf(acc, __ldg(shared_rscale + row), total);
    }

    const std::uint32_t chunks = moe_inter >> 5U;
    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const float wt = __ldg(topk_weights + slot);
        const std::size_t exp_row = static_cast<std::size_t>(expert) * hidden + row;
        const float r_scale = __ldg(experts_rscale + exp_row) * wt;
        const uint4* w_vec = reinterpret_cast<const uint4*>(experts_down + exp_row * (moe_inter >> 1U));
        const std::uint16_t* s_vec =
            reinterpret_cast<const std::uint16_t*>(experts_bscales + exp_row * (moe_inter >> 4U));
        const float4* a_vec = reinterpret_cast<const float4*>(routed_act + static_cast<std::size_t>(slot) * moe_inter);
        float acc = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq = ld_global_stream_u4(w_vec + c);
            const std::uint16_t sp = ld_global_stream_u16(s_vec + c);
            const float2 sc = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp)));
            const float4 a0 = __ldg(a_vec + c * 8U + 0U);
            const float4 a1 = __ldg(a_vec + c * 8U + 1U);
            const float4 a2 = __ldg(a_vec + c * 8U + 2U);
            const float4 a3 = __ldg(a_vec + c * 8U + 3U);
            acc = fmaf(dot_nvfp4x16_f16(wq.x, wq.y, a0, a1, a2, a3), sc.x, acc);
            const float4 a4 = __ldg(a_vec + c * 8U + 4U);
            const float4 a5 = __ldg(a_vec + c * 8U + 5U);
            const float4 a6 = __ldg(a_vec + c * 8U + 6U);
            const float4 a7 = __ldg(a_vec + c * 8U + 7U);
            acc = fmaf(dot_nvfp4x16_f16(wq.z, wq.w, a4, a5, a6, a7), sc.y, acc);
        }
        total = fmaf(acc, r_scale, total);
    }

    total = c3_warp_sum(total);
    __shared__ float s_part[2][2];
    if (lane == 0U) s_part[row_in_blk][sub_warp] = total;
    __syncthreads();
    if (sub_warp == 0U && lane == 0U) {
        h_inout[row] += (s_part[row_in_blk][0] + s_part[row_in_blk][1]);
    }
}

// ============================================================================
// 6. Prefill FP8 Activation Quantization & Epilogue Kernels
// ============================================================================

__global__ void reduce_f32_amax_kernel(const float4* __restrict__ src, std::size_t vec4_count,
                                       Fp8AmaxState* __restrict__ state) {
    __shared__ float smem[8];
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    float local_max = 0.0f;
    for (std::size_t i = tid; i < vec4_count; i += stride) {
        const float4 v = src[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    local_max = c3_warp_max(local_max);
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) smem[warp] = local_max;
    __syncthreads();

    if (threadIdx.x < 8U) {
        float v = (threadIdx.x < (blockDim.x >> 5U)) ? smem[threadIdx.x] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffU, v, d));
        if (threadIdx.x == 0U) {
            atomicMax(&state->amax_bits, __float_as_uint(v));
            __threadfence();
            const unsigned finished = atomicAdd(&state->done_blocks, 1U) + 1U;
            if (finished == gridDim.x) {
                const float amax = __uint_as_float(state->amax_bits);
                const float safe_amax = fmaxf(amax, 1e-12f);
                state->scale = safe_amax * (1.0f / 448.0f);
                state->inv_scale = 448.0f / safe_amax;
                state->amax_bits = 0U;
                state->done_blocks = 0U;
            }
        }
    }
}

__global__ void quantize_f32_to_fp8_vec16_kernel(const float4* __restrict__ src,
                                                 uint4* __restrict__ dst,
                                                 const Fp8AmaxState* __restrict__ state,
                                                 std::size_t vec16_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float inv_s = state->inv_scale;

    auto conv4 = [inv_s](float4 v) -> unsigned {
        const __nv_fp8x2_storage_t lo =
            __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi =
            __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE, __NV_E4M3);
        return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16U);
    };

    for (std::size_t i = idx; i < vec16_count; i += stride) {
        const std::size_t base = i * 4U;
        uint4 out;
        out.x = conv4(src[base + 0U]);
        out.y = conv4(src[base + 1U]);
        out.z = conv4(src[base + 2U]);
        out.w = conv4(src[base + 3U]);
        dst[i] = out;
    }
}

__global__ void gather_fp8_rows_kernel(const std::uint8_t* __restrict__ src,
                                       const std::uint32_t* __restrict__ tok_indices,
                                       std::uint8_t* __restrict__ dst,
                                       std::uint32_t total_rows, std::uint32_t hidden) {
    const std::uint32_t out_row = blockIdx.y;
    if (out_row >= total_rows) return;
    const std::uint32_t src_row = tok_indices[out_row];
    if ((hidden & 15U) == 0U) {
        const std::uint32_t chunks = hidden >> 4U;
        const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(src_row) * hidden);
        uint4* d4 = reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(out_row) * hidden);
        for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += gridDim.x * blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        const std::uint8_t* s = src + static_cast<std::size_t>(src_row) * hidden;
        std::uint8_t* d = dst + static_cast<std::size_t>(out_row) * hidden;
        for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
            d[i] = s[i];
        }
    }
}

__global__ void scale_cols_inplace_f32_kernel(float* __restrict__ y, const float* __restrict__ row_scale,
                                              std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    const std::size_t idx = static_cast<std::size_t>(row) * cols + col;
    y[idx] *= __ldg(row_scale + col);
}

__global__ void scale_cols_add_residual_f32_kernel(const float* __restrict__ src,
                                                   const float* __restrict__ row_scale,
                                                   float* __restrict__ dst,
                                                   std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    const std::size_t idx = static_cast<std::size_t>(row) * cols + col;
    dst[idx] = fmaf(src[idx], __ldg(row_scale + col), dst[idx]);
}

__global__ void scale_cols_relu2_f32_kernel(const float* __restrict__ src,
                                            const float* __restrict__ row_scale,
                                            float* __restrict__ dst,
                                            std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    const std::size_t idx = static_cast<std::size_t>(row) * cols + col;
    dst[idx] = c3_relu2(src[idx] * __ldg(row_scale + col));
}

__global__ void moe_scale_relu2_f32_kernel(const float* __restrict__ src,
                                           const float* __restrict__ experts_row_scale,
                                           const std::uint32_t* __restrict__ sorted_expert_idx,
                                           float* __restrict__ dst,
                                           std::uint32_t total_slots, std::uint32_t moe_inter) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= total_slots || col >= moe_inter) return;
    const std::uint32_t expert = __ldg(sorted_expert_idx + slot);
    const std::size_t idx = static_cast<std::size_t>(slot) * moe_inter + col;
    const float sc = __ldg(experts_row_scale + static_cast<std::size_t>(expert) * moe_inter + col);
    dst[idx] = c3_relu2(src[idx] * sc);
}

__global__ void moe_gather_weighted_add_scaled_kernel(const float* __restrict__ sorted_down_f32,
                                                      const float* __restrict__ experts_down_row_scale,
                                                      const std::uint32_t* __restrict__ tok_to_sorted,
                                                      const std::uint32_t* __restrict__ topk_ids,
                                                      const float* __restrict__ topk_weights,
                                                      float* __restrict__ h_inout,
                                                      std::uint32_t rows, std::uint32_t top_k,
                                                      std::uint32_t hidden) {
    const std::uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;

    float acc = 0.0f;
    const std::size_t base_k = static_cast<std::size_t>(row) * top_k;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const std::uint32_t sorted_slot = tok_to_sorted[base_k + k];
        const std::uint32_t expert = topk_ids[base_k + k];
        const float wt = topk_weights[base_k + k];
        const float sc = __ldg(experts_down_row_scale + static_cast<std::size_t>(expert) * hidden + col);
        acc = fmaf(wt * sc, sorted_down_f32[static_cast<std::size_t>(sorted_slot) * hidden + col], acc);
    }
    h_inout[static_cast<std::size_t>(row) * hidden + col] += acc;
}

// Direct fallback FP8 GEMM for tiny M (e.g. M <= 8 or unaligned shapes): 1 warp computes (m, n).
__global__ void fp8_gemm_fallback_kernel(const std::uint8_t* __restrict__ w_fp8,
                                         const std::uint8_t* __restrict__ x_fp8,
                                         const float* __restrict__ x_scale_dev,
                                         float alpha, float* __restrict__ y_f32,
                                         std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t n = blockIdx.x * 4U + warp;
    const std::uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;

    const std::uint8_t* w_row = w_fp8 + static_cast<std::size_t>(n) * K;
    const std::uint8_t* x_row = x_fp8 + static_cast<std::size_t>(m) * K;
    float acc = 0.0f;
    if ((K & 15U) == 0U) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        const std::uint32_t chunks = K >> 4U;
        for (std::uint32_t c = lane; c < chunks; c += 32U) {
            const uint4 wq = ld_global_stream_u4(wv + c);
            const uint4 xq = __ldg(xv + c);
            auto dot4 = [](std::uint32_t a, std::uint32_t b, float s) -> float {
                const float2 a0 = __half22float2(e4m3x2_to_half2(a));
                const float2 a1 = __half22float2(e4m3x2_to_half2(a >> 16U));
                const float2 b0 = __half22float2(e4m3x2_to_half2(b));
                const float2 b1 = __half22float2(e4m3x2_to_half2(b >> 16U));
                s = fmaf(a0.x, b0.x, s);
                s = fmaf(a0.y, b0.y, s);
                s = fmaf(a1.x, b1.x, s);
                s = fmaf(a1.y, b1.y, s);
                return s;
            };
            acc = dot4(wq.x, xq.x, acc);
            acc = dot4(wq.y, xq.y, acc);
            acc = dot4(wq.z, xq.z, acc);
            acc = dot4(wq.w, xq.w, acc);
        }
    } else {
        for (std::uint32_t k = lane; k < K; k += 32U) {
            const float wv = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(w_row + k));
            const float xv = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(x_row + k));
            acc = fmaf(wv, xv, acc);
        }
    }
    acc = c3_warp_sum(acc);
    if (lane == 0U) {
        y_f32[static_cast<std::size_t>(m) * N + n] = acc * (alpha * (*x_scale_dev));
    }
}

// ============================================================================
// 8. Ultra-Fast Blackwell sm_120a FP16-Activation (half2) 2-Row-Per-Warp Decode Kernels
//    - 2x less L1 activation bandwidth + 2x weight MLP (2 output rows share register-loaded x!)
//    - NVFP4 uses native HFMA2 (dot_nvfp4x16_h2) -> >2.2x fewer instructions!
//    - Fused 1-launch router GEMV + lock-free last-block parallel top-K!
//    - Fast 2-launch Mamba-2 C=1 decode (eliminates 8-block tail + writes FP16 directly!)
// ============================================================================

template <GemvEpilogue Epilogue, int WarpsPerPair>
__global__ void fp8_gemv_h2_2row_kernel(const std::uint8_t* __restrict__ weight,
                                        const float* __restrict__ row_scale,
                                        const __half* __restrict__ x_f16,
                                        float* __restrict__ y,
                                        std::uint32_t out_dim, std::uint32_t in_dim) {
    constexpr int kPairsPerBlock = (WarpsPerPair == 1) ? 4 : 1;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t pair_in_blk = (WarpsPerPair == 1) ? warp : 0U;
    const std::uint32_t sub_warp = (WarpsPerPair == 1) ? 0U : warp;
    const std::uint32_t row0 = (blockIdx.x * static_cast<std::uint32_t>(kPairsPerBlock) + pair_in_blk) * 2U;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1U < out_dim);

    const uint4* w0_vec = reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0) * in_dim);
    const uint4* w1_vec = has_r1 ? reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0 + 1U) * in_dim) : nullptr;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_f16);  // 8 halfs = 4 half2 per uint4
    const std::uint32_t chunks = in_dim >> 4U;  // 16 elements per iteration
    const std::uint32_t tid_row = sub_warp * 32U + lane;
    constexpr std::uint32_t kStride = static_cast<std::uint32_t>(WarpsPerPair) * 32U;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::uint32_t c = tid_row; c < chunks; c += kStride) {
        const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
        const uint4 wq1 = has_r1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
        const uint4 xa = __ldg(x_vec + c * 2U + 0U);
        const uint4 xb = __ldg(x_vec + c * 2U + 1U);

        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
        const float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
        const float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
        const float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
        const float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));

        acc0 = dot_fp8x4_f2x2(wq0.x, x0, x1, acc0);
        acc0 = dot_fp8x4_f2x2(wq0.y, x2, x3, acc0);
        acc0 = dot_fp8x4_f2x2(wq0.z, x4, x5, acc0);
        acc0 = dot_fp8x4_f2x2(wq0.w, x6, x7, acc0);
        if (has_r1) {
            acc1 = dot_fp8x4_f2x2(wq1.x, x0, x1, acc1);
            acc1 = dot_fp8x4_f2x2(wq1.y, x2, x3, acc1);
            acc1 = dot_fp8x4_f2x2(wq1.z, x4, x5, acc1);
            acc1 = dot_fp8x4_f2x2(wq1.w, x6, x7, acc1);
        }
    }
    acc0 = c3_warp_sum(acc0);
    if (has_r1) acc1 = c3_warp_sum(acc1);

    auto store_row = [&](std::uint32_t r, float v) {
        const float val = v * __ldg(row_scale + r);
        if constexpr (Epilogue == GemvEpilogue::add_inplace) {
            y[r] += val;
        } else if constexpr (Epilogue == GemvEpilogue::relu2) {
            y[r] = c3_relu2(val);
        } else {
            y[r] = val;
        }
    };

    if constexpr (WarpsPerPair == 1) {
        if (lane == 0U) {
            store_row(row0, acc0);
            if (has_r1) store_row(row0 + 1U, acc1);
        }
    } else {
        __shared__ float s_p0[WarpsPerPair];
        __shared__ float s_p1[WarpsPerPair];
        if (lane == 0U) {
            s_p0[sub_warp] = acc0;
            s_p1[sub_warp] = acc1;
        }
        __syncthreads();
        if (sub_warp == 0U && lane == 0U) {
            float s0 = s_p0[0], s1 = s_p1[0];
#pragma unroll
            for (int w = 1; w < WarpsPerPair; ++w) {
                s0 += s_p0[w];
                s1 += s_p1[w];
            }
            store_row(row0, s0);
            if (has_r1) store_row(row0 + 1U, s1);
        }
    }
}

template <GemvEpilogue Epilogue, int WarpsPerPair>
__global__ void nvfp4_gemv_h2_2row_kernel(const std::uint8_t* __restrict__ weight,
                                          const std::uint8_t* __restrict__ block_scales,
                                          const float* __restrict__ row_scale,
                                          const __half* __restrict__ x_f16,
                                          float* __restrict__ y,
                                          std::uint32_t out_dim, std::uint32_t in_dim) {
    constexpr int kPairsPerBlock = (WarpsPerPair == 1) ? 4 : 1;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t pair_in_blk = (WarpsPerPair == 1) ? warp : 0U;
    const std::uint32_t sub_warp = (WarpsPerPair == 1) ? 0U : warp;
    const std::uint32_t row0 = (blockIdx.x * static_cast<std::uint32_t>(kPairsPerBlock) + pair_in_blk) * 2U;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1U < out_dim);

    const std::size_t row_bytes = in_dim >> 1U;
    const std::size_t sc_bytes = in_dim >> 4U;
    const uint4* w0_vec = reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0) * row_bytes);
    const uint4* w1_vec = has_r1 ? reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(row0 + 1U) * row_bytes) : nullptr;
    const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(block_scales + static_cast<std::size_t>(row0) * sc_bytes);
    const std::uint16_t* s1_vec = has_r1 ? reinterpret_cast<const std::uint16_t*>(block_scales + static_cast<std::size_t>(row0 + 1U) * sc_bytes) : nullptr;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_f16);
    const std::uint32_t chunks = in_dim >> 5U;  // 32 weights per iteration
    const std::uint32_t tid_row = sub_warp * 32U + lane;
    constexpr std::uint32_t kStride = static_cast<std::uint32_t>(WarpsPerPair) * 32U;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::uint32_t c = tid_row; c < chunks; c += kStride) {
        const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
        const std::uint16_t sp0 = ld_global_stream_u16(s0_vec + c);
        const uint4 wq1 = has_r1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
        const std::uint16_t sp1 = has_r1 ? ld_global_stream_u16(s1_vec + c) : 0U;

        const uint4 xa = __ldg(x_vec + c * 4U + 0U);
        const uint4 xb = __ldg(x_vec + c * 4U + 1U);
        const uint4 xc = __ldg(x_vec + c * 4U + 2U);
        const uint4 xd = __ldg(x_vec + c * 4U + 3U);

        const float2 sc0 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp0)));
        acc0 = fmaf(dot_nvfp4x16_h2(wq0.x, wq0.y, xa, xb), sc0.x, acc0);
        acc0 = fmaf(dot_nvfp4x16_h2(wq0.z, wq0.w, xc, xd), sc0.y, acc0);

        if (has_r1) {
            const float2 sc1 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp1)));
            acc1 = fmaf(dot_nvfp4x16_h2(wq1.x, wq1.y, xa, xb), sc1.x, acc1);
            acc1 = fmaf(dot_nvfp4x16_h2(wq1.z, wq1.w, xc, xd), sc1.y, acc1);
        }
    }
    acc0 = c3_warp_sum(acc0);
    if (has_r1) acc1 = c3_warp_sum(acc1);

    auto store_row = [&](std::uint32_t r, float v) {
        const float val = v * __ldg(row_scale + r);
        if constexpr (Epilogue == GemvEpilogue::add_inplace) {
            y[r] += val;
        } else if constexpr (Epilogue == GemvEpilogue::relu2) {
            y[r] = c3_relu2(val);
        } else {
            y[r] = val;
        }
    };

    if constexpr (WarpsPerPair == 1) {
        if (lane == 0U) {
            store_row(row0, acc0);
            if (has_r1) store_row(row0 + 1U, acc1);
        }
    } else {
        __shared__ float s_p0[WarpsPerPair];
        __shared__ float s_p1[WarpsPerPair];
        if (lane == 0U) {
            s_p0[sub_warp] = acc0;
            s_p1[sub_warp] = acc1;
        }
        __syncthreads();
        if (sub_warp == 0U && lane == 0U) {
            float s0 = s_p0[0], s1 = s_p1[0];
#pragma unroll
            for (int w = 1; w < WarpsPerPair; ++w) {
                s0 += s_p0[w];
                s1 += s_p1[w];
            }
            store_row(row0, s0);
            if (has_r1) store_row(row0 + 1U, s1);
        }
    }
}

// Single-launch fused FP32 router GEMV (1 block per expert) + lock-free last-block parallel top-K.
__global__ void moe_router_gemv_topk_c1_fused_kernel(
    const float* __restrict__ weight, const float* __restrict__ router_bias,
    const float* __restrict__ x, float* __restrict__ router_logits,
    std::uint32_t n_experts, std::uint32_t hidden, std::uint32_t top_k,
    bool norm_topk_prob, float routed_scaling_factor,
    unsigned* __restrict__ done_counter,
    std::uint32_t* __restrict__ out_ids, float* __restrict__ out_weights) {
    const std::uint32_t row = blockIdx.x;
    if (row >= n_experts) return;

    const float* w_row = weight + static_cast<std::size_t>(row) * hidden;
    float acc = 0.0f;
    if ((hidden & 3U) == 0U) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const std::uint32_t chunks = hidden >> 2U;
        for (std::uint32_t c = threadIdx.x; c < chunks; c += blockDim.x) {
            const float4 wv = __ldg(w4 + c);
            const float4 xv = __ldg(x4 + c);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (std::uint32_t k = threadIdx.x; k < hidden; k += blockDim.x) {
            acc = fmaf(w_row[k], x[k], acc);
        }
    }
    acc = c3_warp_sum(acc);
    __shared__ float s_w[4];
    __shared__ bool s_is_last;
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    if (lane == 0U) s_w[warp] = acc;
    __syncthreads();

    if (threadIdx.x == 0U) {
        router_logits[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        __threadfence();
        const unsigned fin = atomicAdd(done_counter, 1U) + 1U;
        s_is_last = (fin == n_experts);
        if (s_is_last) *done_counter = 0U;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last finishing block runs warp-parallel top-K across all n_experts (<= 128)!
    const std::uint32_t tid = threadIdx.x;
    float sc = 0.0f;
    float ch = c3_neg_inf();
    if (tid < n_experts) {
        sc = c3_sigmoid(router_logits[tid]);
        ch = sc + router_bias[tid];
    }

    __shared__ float s_wval[4];
    __shared__ std::uint32_t s_widx[4];
    __shared__ float s_scores[128];
    __shared__ std::uint32_t s_best_e;
    if (tid < n_experts) s_scores[tid] = sc;
    __syncthreads();

    float sum_w = 0.0f;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        float bv = ch;
        std::uint32_t bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffU, bv, off);
            const std::uint32_t oi = __shfl_xor_sync(0xffffffffU, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0U) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0U) {
            float g_v = s_wval[0];
            std::uint32_t g_i = s_widx[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wval[w] > g_v || (s_wval[w] == g_v && s_widx[w] < g_i)) {
                    g_v = s_wval[w];
                    g_i = s_widx[w];
                }
            }
            s_best_e = g_i;
            out_ids[k] = g_i;
            const float uw = s_scores[g_i];
            out_weights[k] = uw;
            sum_w += uw;
        }
        __syncthreads();
        if (tid == s_best_e) ch = c3_neg_inf();
    }
    if (tid == 0U) {
        const float scale = norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            out_weights[k] *= scale;
        }
    }
}

// Fused shared+routed MoE Up (2 rows/warp, reads half2 x, writes half act * 1/8).
__global__ void moe_fused_up_relu2_decode_fp8_h2_kernel(
    const std::uint8_t* __restrict__ experts_up, const float* __restrict__ experts_scale,
    const std::uint8_t* __restrict__ shared_up, const float* __restrict__ shared_scale,
    const __half* __restrict__ x_f16, const std::uint32_t* __restrict__ topk_ids,
    __half* __restrict__ routed_act_out, __half* __restrict__ shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden, std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row0 = (blockIdx.x * 4U + warp) * 2U;
    const std::uint32_t slot = blockIdx.y;
    if (row0 >= moe_inter) return;
    const bool has_r1 = (row0 + 1U < moe_inter);

    const std::uint8_t* w0 = nullptr;
    const std::uint8_t* w1 = nullptr;
    float rs0 = 1.0f, rs1 = 1.0f;
    __half* d0 = nullptr;
    __half* d1 = nullptr;
    bool valid1 = has_r1;

    if (slot < top_k) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const std::size_t base_r = static_cast<std::size_t>(expert) * moe_inter + row0;
        w0 = experts_up + base_r * hidden;
        rs0 = __ldg(experts_scale + base_r);
        d0 = routed_act_out + static_cast<std::size_t>(slot) * moe_inter + row0;
        if (valid1) {
            w1 = w0 + hidden;
            rs1 = __ldg(experts_scale + base_r + 1U);
            d1 = d0 + 1U;
        }
    } else {
        const std::uint32_t s_row0 = (slot - top_k) * moe_inter + row0;
        if (s_row0 >= shared_inter) return;
        w0 = shared_up + static_cast<std::size_t>(s_row0) * hidden;
        rs0 = __ldg(shared_scale + s_row0);
        d0 = shared_act_out + s_row0;
        valid1 = valid1 && (s_row0 + 1U < shared_inter);
        if (valid1) {
            w1 = w0 + hidden;
            rs1 = __ldg(shared_scale + s_row0 + 1U);
            d1 = d0 + 1U;
        }
    }

    const uint4* w0_vec = reinterpret_cast<const uint4*>(w0);
    const uint4* w1_vec = reinterpret_cast<const uint4*>(w1);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_f16);
    const std::uint32_t chunks = hidden >> 4U;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
        const uint4 wq1 = valid1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
        const uint4 xa = __ldg(x_vec + c * 2U + 0U);
        const uint4 xb = __ldg(x_vec + c * 2U + 1U);
        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
        const float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
        const float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
        const float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
        const float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
        acc0 = dot_fp8x4_f2x2(wq0.x, x0, x1, acc0);
        acc0 = dot_fp8x4_f2x2(wq0.y, x2, x3, acc0);
        acc0 = dot_fp8x4_f2x2(wq0.z, x4, x5, acc0);
        acc0 = dot_fp8x4_f2x2(wq0.w, x6, x7, acc0);
        if (valid1) {
            acc1 = dot_fp8x4_f2x2(wq1.x, x0, x1, acc1);
            acc1 = dot_fp8x4_f2x2(wq1.y, x2, x3, acc1);
            acc1 = dot_fp8x4_f2x2(wq1.z, x4, x5, acc1);
            acc1 = dot_fp8x4_f2x2(wq1.w, x6, x7, acc1);
        }
    }
    acc0 = c3_warp_sum(acc0);
    if (valid1) acc1 = c3_warp_sum(acc1);
    if (lane == 0U) {
        *d0 = __float2half_rn(c3_relu2(acc0 * rs0) * 0.125f);
        if (valid1) *d1 = __float2half_rn(c3_relu2(acc1 * rs1) * 0.125f);
    }
}

__global__ void moe_fused_up_relu2_decode_nvfp4_h2_kernel(
    const std::uint8_t* __restrict__ experts_up, const std::uint8_t* __restrict__ experts_bscales,
    const float* __restrict__ experts_rscale,
    const std::uint8_t* __restrict__ shared_up, const std::uint8_t* __restrict__ shared_bscales,
    const float* __restrict__ shared_rscale,
    const __half* __restrict__ x_f16, const std::uint32_t* __restrict__ topk_ids,
    __half* __restrict__ routed_act_out, __half* __restrict__ shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden, std::uint32_t top_k) {
    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row0 = (blockIdx.x * 4U + warp) * 2U;
    const std::uint32_t slot = blockIdx.y;
    if (row0 >= moe_inter) return;
    bool valid1 = (row0 + 1U < moe_inter);

    const std::size_t row_bytes = hidden >> 1U;
    const std::size_t sc_bytes = hidden >> 4U;
    const std::uint8_t* w0 = nullptr;
    const std::uint8_t* w1 = nullptr;
    const std::uint8_t* s0 = nullptr;
    const std::uint8_t* s1 = nullptr;
    float rs0 = 1.0f, rs1 = 1.0f;
    __half* d0 = nullptr;
    __half* d1 = nullptr;

    if (slot < top_k) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const std::size_t base_r = static_cast<std::size_t>(expert) * moe_inter + row0;
        w0 = experts_up + base_r * row_bytes;
        s0 = experts_bscales + base_r * sc_bytes;
        rs0 = __ldg(experts_rscale + base_r);
        d0 = routed_act_out + static_cast<std::size_t>(slot) * moe_inter + row0;
        if (valid1) {
            w1 = w0 + row_bytes;
            s1 = s0 + sc_bytes;
            rs1 = __ldg(experts_rscale + base_r + 1U);
            d1 = d0 + 1U;
        }
    } else {
        const std::uint32_t s_row0 = (slot - top_k) * moe_inter + row0;
        if (s_row0 >= shared_inter) return;
        w0 = shared_up + static_cast<std::size_t>(s_row0) * row_bytes;
        s0 = shared_bscales + static_cast<std::size_t>(s_row0) * sc_bytes;
        rs0 = __ldg(shared_rscale + s_row0);
        d0 = shared_act_out + s_row0;
        valid1 = valid1 && (s_row0 + 1U < shared_inter);
        if (valid1) {
            w1 = w0 + row_bytes;
            s1 = s0 + sc_bytes;
            rs1 = __ldg(shared_rscale + s_row0 + 1U);
            d1 = d0 + 1U;
        }
    }

    const uint4* w0_vec = reinterpret_cast<const uint4*>(w0);
    const uint4* w1_vec = reinterpret_cast<const uint4*>(w1);
    const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(s0);
    const std::uint16_t* s1_vec = reinterpret_cast<const std::uint16_t*>(s1);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_f16);
    const std::uint32_t chunks = hidden >> 5U;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (std::uint32_t c = lane; c < chunks; c += 32U) {
        const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
        const std::uint16_t sp0 = ld_global_stream_u16(s0_vec + c);
        const uint4 wq1 = valid1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
        const std::uint16_t sp1 = valid1 ? ld_global_stream_u16(s1_vec + c) : 0U;

        const uint4 xa = __ldg(x_vec + c * 4U + 0U);
        const uint4 xb = __ldg(x_vec + c * 4U + 1U);
        const uint4 xc = __ldg(x_vec + c * 4U + 2U);
        const uint4 xd = __ldg(x_vec + c * 4U + 3U);

        const float2 sc0 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp0)));
        acc0 = fmaf(dot_nvfp4x16_h2(wq0.x, wq0.y, xa, xb), sc0.x, acc0);
        acc0 = fmaf(dot_nvfp4x16_h2(wq0.z, wq0.w, xc, xd), sc0.y, acc0);
        if (valid1) {
            const float2 sc1 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp1)));
            acc1 = fmaf(dot_nvfp4x16_h2(wq1.x, wq1.y, xa, xb), sc1.x, acc1);
            acc1 = fmaf(dot_nvfp4x16_h2(wq1.z, wq1.w, xc, xd), sc1.y, acc1);
        }
    }
    acc0 = c3_warp_sum(acc0);
    if (valid1) acc1 = c3_warp_sum(acc1);
    if (lane == 0U) {
        *d0 = __float2half_rn(c3_relu2(acc0 * rs0) * 0.125f);
        if (valid1) *d1 = __float2half_rn(c3_relu2(acc1 * rs1) * 0.125f);
    }
}

// Fused shared+routed MoE Down: 2 warps/pair (64 threads/block -> 1344 blocks = 7.1 blocks/SM!).
// Both warps share the exact same expert's L1 activation cache lines and finish moe_inter=1856 in 1 pass (NVFP4) / 2 passes (FP8)!
__global__ void moe_fused_down_add_decode_fp8_h2_kernel(
    const std::uint8_t* __restrict__ experts_down, const float* __restrict__ experts_scale,
    const std::uint8_t* __restrict__ shared_down, const float* __restrict__ shared_scale,
    bool has_shared,
    const __half* __restrict__ routed_act_f16, const __half* __restrict__ shared_act_f16,
    const std::uint32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    float* __restrict__ h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t top_k) {
    const std::uint32_t sub_warp = threadIdx.x >> 5U;  // 0 or 1
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row0 = blockIdx.x * 2U;
    if (row0 >= hidden) return;
    const bool has_r1 = (row0 + 1U < hidden);
    const std::uint32_t tid_row = sub_warp * 32U + lane;

    float tot0 = 0.0f, tot1 = 0.0f;

    if (has_shared) {
        const uint4* w0_vec = reinterpret_cast<const uint4*>(shared_down + static_cast<std::size_t>(row0) * shared_inter);
        const uint4* w1_vec = has_r1 ? reinterpret_cast<const uint4*>(shared_down + static_cast<std::size_t>(row0 + 1U) * shared_inter) : nullptr;
        const uint4* a_vec = reinterpret_cast<const uint4*>(shared_act_f16);
        const std::uint32_t chunks = shared_inter >> 4U;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
            const uint4 wq1 = has_r1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
            const uint4 xa = __ldg(a_vec + c * 2U + 0U);
            const uint4 xb = __ldg(a_vec + c * 2U + 1U);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
            const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
            const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
            const float2 a4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
            const float2 a5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
            const float2 a6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
            const float2 a7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
            acc0 = dot_fp8x4_f2x2(wq0.x, a0, a1, acc0);
            acc0 = dot_fp8x4_f2x2(wq0.y, a2, a3, acc0);
            acc0 = dot_fp8x4_f2x2(wq0.z, a4, a5, acc0);
            acc0 = dot_fp8x4_f2x2(wq0.w, a6, a7, acc0);
            if (has_r1) {
                acc1 = dot_fp8x4_f2x2(wq1.x, a0, a1, acc1);
                acc1 = dot_fp8x4_f2x2(wq1.y, a2, a3, acc1);
                acc1 = dot_fp8x4_f2x2(wq1.z, a4, a5, acc1);
                acc1 = dot_fp8x4_f2x2(wq1.w, a6, a7, acc1);
            }
        }
        tot0 = fmaf(acc0, __ldg(shared_scale + row0) * 8.0f, tot0);
        if (has_r1) tot1 = fmaf(acc1, __ldg(shared_scale + row0 + 1U) * 8.0f, tot1);
    }

    const std::uint32_t chunks = moe_inter >> 4U;
    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const float wt8 = __ldg(topk_weights + slot) * 8.0f;
        const std::size_t exp_r0 = static_cast<std::size_t>(expert) * hidden + row0;
        const uint4* w0_vec = reinterpret_cast<const uint4*>(experts_down + exp_r0 * moe_inter);
        const uint4* w1_vec = has_r1 ? reinterpret_cast<const uint4*>(experts_down + (exp_r0 + 1U) * moe_inter) : nullptr;
        const uint4* a_vec = reinterpret_cast<const uint4*>(routed_act_f16 + static_cast<std::size_t>(slot) * moe_inter);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
            const uint4 wq1 = has_r1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
            const uint4 xa = __ldg(a_vec + c * 2U + 0U);
            const uint4 xb = __ldg(a_vec + c * 2U + 1U);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
            const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
            const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
            const float2 a4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
            const float2 a5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
            const float2 a6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
            const float2 a7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
            acc0 = dot_fp8x4_f2x2(wq0.x, a0, a1, acc0);
            acc0 = dot_fp8x4_f2x2(wq0.y, a2, a3, acc0);
            acc0 = dot_fp8x4_f2x2(wq0.z, a4, a5, acc0);
            acc0 = dot_fp8x4_f2x2(wq0.w, a6, a7, acc0);
            if (has_r1) {
                acc1 = dot_fp8x4_f2x2(wq1.x, a0, a1, acc1);
                acc1 = dot_fp8x4_f2x2(wq1.y, a2, a3, acc1);
                acc1 = dot_fp8x4_f2x2(wq1.z, a4, a5, acc1);
                acc1 = dot_fp8x4_f2x2(wq1.w, a6, a7, acc1);
            }
        }
        tot0 = fmaf(acc0, __ldg(experts_scale + exp_r0) * wt8, tot0);
        if (has_r1) tot1 = fmaf(acc1, __ldg(experts_scale + exp_r0 + 1U) * wt8, tot1);
    }

    tot0 = c3_warp_sum(tot0);
    if (has_r1) tot1 = c3_warp_sum(tot1);
    __shared__ float s_p0[2];
    __shared__ float s_p1[2];
    if (lane == 0U) {
        s_p0[sub_warp] = tot0;
        s_p1[sub_warp] = tot1;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        h_inout[row0] += (s_p0[0] + s_p0[1]);
        if (has_r1) h_inout[row0 + 1U] += (s_p1[0] + s_p1[1]);
    }
}

__global__ void moe_fused_down_add_decode_nvfp4_h2_kernel(
    const std::uint8_t* __restrict__ experts_down, const std::uint8_t* __restrict__ experts_bscales,
    const float* __restrict__ experts_rscale,
    const std::uint8_t* __restrict__ shared_down, const std::uint8_t* __restrict__ shared_bscales,
    const float* __restrict__ shared_rscale, bool has_shared,
    const __half* __restrict__ routed_act_f16, const __half* __restrict__ shared_act_f16,
    const std::uint32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    float* __restrict__ h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t top_k) {
    const std::uint32_t sub_warp = threadIdx.x >> 5U;  // 0 or 1
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t row0 = blockIdx.x * 2U;
    if (row0 >= hidden) return;
    const bool has_r1 = (row0 + 1U < hidden);
    const std::uint32_t tid_row = sub_warp * 32U + lane;

    float tot0 = 0.0f, tot1 = 0.0f;

    if (has_shared) {
        const std::size_t s_rb = shared_inter >> 1U;
        const std::size_t s_sb = shared_inter >> 4U;
        const uint4* w0_vec = reinterpret_cast<const uint4*>(shared_down + static_cast<std::size_t>(row0) * s_rb);
        const uint4* w1_vec = has_r1 ? reinterpret_cast<const uint4*>(shared_down + static_cast<std::size_t>(row0 + 1U) * s_rb) : nullptr;
        const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(shared_bscales + static_cast<std::size_t>(row0) * s_sb);
        const std::uint16_t* s1_vec = has_r1 ? reinterpret_cast<const std::uint16_t*>(shared_bscales + static_cast<std::size_t>(row0 + 1U) * s_sb) : nullptr;
        const uint4* a_vec = reinterpret_cast<const uint4*>(shared_act_f16);
        const std::uint32_t chunks = shared_inter >> 5U;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
            const std::uint16_t sp0 = ld_global_stream_u16(s0_vec + c);
            const uint4 wq1 = has_r1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
            const std::uint16_t sp1 = has_r1 ? ld_global_stream_u16(s1_vec + c) : 0U;
            const uint4 xa = __ldg(a_vec + c * 4U + 0U);
            const uint4 xb = __ldg(a_vec + c * 4U + 1U);
            const uint4 xc = __ldg(a_vec + c * 4U + 2U);
            const uint4 xd = __ldg(a_vec + c * 4U + 3U);
            const float2 sc0 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp0)));
            acc0 = fmaf(dot_nvfp4x16_h2(wq0.x, wq0.y, xa, xb), sc0.x, acc0);
            acc0 = fmaf(dot_nvfp4x16_h2(wq0.z, wq0.w, xc, xd), sc0.y, acc0);
            if (has_r1) {
                const float2 sc1 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp1)));
                acc1 = fmaf(dot_nvfp4x16_h2(wq1.x, wq1.y, xa, xb), sc1.x, acc1);
                acc1 = fmaf(dot_nvfp4x16_h2(wq1.z, wq1.w, xc, xd), sc1.y, acc1);
            }
        }
        tot0 = fmaf(acc0, __ldg(shared_rscale + row0) * 8.0f, tot0);
        if (has_r1) tot1 = fmaf(acc1, __ldg(shared_rscale + row0 + 1U) * 8.0f, tot1);
    }

    const std::size_t m_rb = moe_inter >> 1U;
    const std::size_t m_sb = moe_inter >> 4U;
    const std::uint32_t chunks = moe_inter >> 5U;
    for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
        const std::uint32_t expert = __ldg(topk_ids + slot);
        const float wt8 = __ldg(topk_weights + slot) * 8.0f;
        const std::size_t exp_r0 = static_cast<std::size_t>(expert) * hidden + row0;
        const uint4* w0_vec = reinterpret_cast<const uint4*>(experts_down + exp_r0 * m_rb);
        const uint4* w1_vec = has_r1 ? reinterpret_cast<const uint4*>(experts_down + (exp_r0 + 1U) * m_rb) : nullptr;
        const std::uint16_t* s0_vec = reinterpret_cast<const std::uint16_t*>(experts_bscales + exp_r0 * m_sb);
        const std::uint16_t* s1_vec = has_r1 ? reinterpret_cast<const std::uint16_t*>(experts_bscales + (exp_r0 + 1U) * m_sb) : nullptr;
        const uint4* a_vec = reinterpret_cast<const uint4*>(routed_act_f16 + static_cast<std::size_t>(slot) * moe_inter);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (std::uint32_t c = tid_row; c < chunks; c += 64U) {
            const uint4 wq0 = ld_global_stream_u4(w0_vec + c);
            const std::uint16_t sp0 = ld_global_stream_u16(s0_vec + c);
            const uint4 wq1 = has_r1 ? ld_global_stream_u4(w1_vec + c) : make_uint4(0U, 0U, 0U, 0U);
            const std::uint16_t sp1 = has_r1 ? ld_global_stream_u16(s1_vec + c) : 0U;
            const uint4 xa = __ldg(a_vec + c * 4U + 0U);
            const uint4 xb = __ldg(a_vec + c * 4U + 1U);
            const uint4 xc = __ldg(a_vec + c * 4U + 2U);
            const uint4 xd = __ldg(a_vec + c * 4U + 3U);
            const float2 sc0 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp0)));
            acc0 = fmaf(dot_nvfp4x16_h2(wq0.x, wq0.y, xa, xb), sc0.x, acc0);
            acc0 = fmaf(dot_nvfp4x16_h2(wq0.z, wq0.w, xc, xd), sc0.y, acc0);
            if (has_r1) {
                const float2 sc1 = __half22float2(e4m3x2_to_half2(static_cast<std::uint32_t>(sp1)));
                acc1 = fmaf(dot_nvfp4x16_h2(wq1.x, wq1.y, xa, xb), sc1.x, acc1);
                acc1 = fmaf(dot_nvfp4x16_h2(wq1.z, wq1.w, xc, xd), sc1.y, acc1);
            }
        }
        tot0 = fmaf(acc0, __ldg(experts_rscale + exp_r0) * wt8, tot0);
        if (has_r1) tot1 = fmaf(acc1, __ldg(experts_rscale + exp_r0 + 1U) * wt8, tot1);
    }

    tot0 = c3_warp_sum(tot0);
    if (has_r1) tot1 = c3_warp_sum(tot1);
    __shared__ float s_p0[2];
    __shared__ float s_p1[2];
    if (lane == 0U) {
        s_p0[sub_warp] = tot0;
        s_p1[sub_warp] = tot1;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        h_inout[row0] += (s_p0[0] + s_p0[1]);
        if (has_r1) h_inout[row0 + 1U] += (s_p1[0] + s_p1[1]);
    }
}

// Fast 2-launch Mamba-2 C=1 decode (conv_kernel == 4, norm_before_gate == false).
__device__ __forceinline__ float c3_fast_silu(float x) {
    return x * c3_sigmoid(x);
}

__device__ __forceinline__ float c3_fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__global__ void mamba2_c1_fast_conv_dt_kernel(
    const float* __restrict__ in_proj, const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias, bool use_conv_bias,
    const float* __restrict__ dt_bias, float* __restrict__ conv_state,
    float* __restrict__ ws_xbc, float* __restrict__ ws_dt,
    std::uint32_t d_inner, std::uint32_t conv_ch, std::uint32_t num_heads) {
    const float* xbc_raw = in_proj + d_inner;
    const float* dt_raw = xbc_raw + conv_ch;

    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < conv_ch) {
        const std::size_t st_base = static_cast<std::size_t>(c) * 3U;
        const float r0 = conv_state[st_base + 0U];
        const float r1 = conv_state[st_base + 1U];
        const float r2 = conv_state[st_base + 2U];
        const float r3 = xbc_raw[c];
        const float4 w = reinterpret_cast<const float4*>(conv_weight)[c];
        float acc = use_conv_bias ? conv_bias[c] : 0.0f;
        acc = fmaf(r0, w.x, acc);
        acc = fmaf(r1, w.y, acc);
        acc = fmaf(r2, w.z, acc);
        acc = fmaf(r3, w.w, acc);
        conv_state[st_base + 0U] = r1;
        conv_state[st_base + 1U] = r2;
        conv_state[st_base + 2U] = r3;
        ws_xbc[c] = c3_fast_silu(acc);
    }
    if (blockIdx.x == 0U && threadIdx.x < num_heads) {
        const std::uint32_t h = threadIdx.x;
        ws_dt[h] = c3_fast_softplus(dt_raw[h] + dt_bias[h]);
    }
}

// 512 blocks (64 heads * 8 p_blocks), 256 threads/block (8 warps = 8 p rows).
// Fuses SSM update + D*x + SiLU(z) gate + lock-free last-block group RMSNorm -> out_f16!
__global__ void mamba2_c1_fast_ssm_gate_norm_kernel(
    const float* __restrict__ in_proj, const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_d, const float* __restrict__ norm_weight,
    const float* __restrict__ ws_xbc, const float* __restrict__ ws_dt,
    float* __restrict__ ssm_state, float* __restrict__ ws_v,
    float* __restrict__ group_sq, unsigned* __restrict__ group_done,
    __half* __restrict__ out_f16,
    std::uint32_t num_heads, std::uint32_t head_dim, std::uint32_t state_size,
    std::uint32_t n_groups, std::uint32_t p_blocks, float rms_eps) {
    extern __shared__ float smem[];
    const std::uint32_t h = blockIdx.x / p_blocks;
    const std::uint32_t pb = blockIdx.x - h * p_blocks;
    if (h >= num_heads) return;

    const std::uint32_t hpg = num_heads / n_groups;
    const std::uint32_t g = h / hpg;
    const std::uint32_t d_inner = num_heads * head_dim;
    const std::uint32_t group_size = d_inner / n_groups;
    const std::uint32_t gn = n_groups * state_size;

    float* sm_B = smem;
    float* sm_C = sm_B + state_size;
    const float* b_g = ws_xbc + d_inner + static_cast<std::size_t>(g) * state_size;
    const float* c_g = ws_xbc + d_inner + gn + static_cast<std::size_t>(g) * state_size;
    for (std::uint32_t n = threadIdx.x; n < state_size; n += blockDim.x) {
        sm_B[n] = b_g[n];
        sm_C[n] = c_g[n];
    }
    __syncthreads();

    const std::uint32_t warp = threadIdx.x >> 5U;
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t p = pb * 8U + warp;

    __shared__ float s_vsq[8];
    __shared__ bool s_is_last;

    if (p < head_dim) {
        const float dt_h = __ldg(ws_dt + h);
        const float dA = expf(dt_h * __ldg(ssm_a + h));
        const float d_h = __ldg(ssm_d + h);
        const std::uint32_t hp = h * head_dim + p;
        const float x_hp = __ldg(ws_xbc + hp);
        const float dtx = dt_h * x_hp;

        float4* s4 = reinterpret_cast<float4*>(ssm_state + static_cast<std::size_t>(hp) * state_size);
        const float4* b4 = reinterpret_cast<const float4*>(sm_B);
        const float4* c4 = reinterpret_cast<const float4*>(sm_C);
        const std::uint32_t n4 = state_size >> 2U;

        float y_acc = 0.0f;
        for (std::uint32_t i = lane; i < n4; i += 32U) {
            const float4 sv = __ldcs(s4 + i);
            const float4 bv = b4[i];
            const float4 cv = c4[i];
            float4 sn;
            sn.x = fmaf(dA, sv.x, dtx * bv.x);
            sn.y = fmaf(dA, sv.y, dtx * bv.y);
            sn.z = fmaf(dA, sv.z, dtx * bv.z);
            sn.w = fmaf(dA, sv.w, dtx * bv.w);
            __stcs(s4 + i, sn);
            y_acc = fmaf(sn.x, cv.x, y_acc);
            y_acc = fmaf(sn.y, cv.y, y_acc);
            y_acc = fmaf(sn.z, cv.z, y_acc);
            y_acc = fmaf(sn.w, cv.w, y_acc);
        }
        y_acc = c3_warp_sum(y_acc);
        if (lane == 0U) {
            const float y_val = fmaf(d_h, x_hp, y_acc);
            const float v_val = y_val * c3_fast_silu(__ldg(in_proj + hp));
            ws_v[hp] = v_val;
            s_vsq[warp] = v_val * v_val;
        }
    } else if (lane == 0U) {
        s_vsq[warp] = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float blk_sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) blk_sq += s_vsq[w];
        atomicAdd(group_sq + g, blk_sq);
        __threadfence();
        const std::uint32_t blocks_per_group = hpg * p_blocks;
        const unsigned fin = atomicAdd(group_done + g, 1U) + 1U;
        s_is_last = (fin == blocks_per_group);
    }
    __syncthreads();
    if (!s_is_last) return;

    const float inv_rms = rsqrtf(group_sq[g] / static_cast<float>(group_size) + rms_eps);
    const std::uint32_t g_base = g * group_size;
    for (std::uint32_t j = threadIdx.x; j < group_size; j += blockDim.x) {
        const std::uint32_t idx = g_base + j;
        out_f16[idx] = __float2half_rn(ws_v[idx] * inv_rms * __ldg(norm_weight + idx));
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        group_sq[g] = 0.0f;
        group_done[g] = 0U;
    }
}

}  // namespace

// ============================================================================
// Launch wrappers
// ============================================================================

cudaError_t launch_quantize_bf16_to_fp8(const __nv_bfloat16* src_bf16,
                                        std::uint8_t* dst_fp8, float* dst_row_scale,
                                        std::uint32_t rows, std::uint32_t cols,
                                        cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    const std::uint32_t blocks = (rows + 3U) / 4U;
    quantize_bf16_to_fp8_kernel<<<blocks, 128U, 0, stream>>>(src_bf16, dst_fp8, dst_row_scale, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_quantize_bf16_to_nvfp4(const __nv_bfloat16* src_bf16,
                                          std::uint8_t* dst_fp4, std::uint8_t* dst_block_scales,
                                          float* dst_row_scale,
                                          std::uint32_t rows, std::uint32_t cols,
                                          cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    if ((cols & 31U) != 0U) return cudaErrorInvalidValue;
    const std::uint32_t blocks = (rows + 3U) / 4U;
    quantize_bf16_to_nvfp4_kernel<<<blocks, 128U, 0, stream>>>(
        src_bf16, dst_fp4, dst_block_scales, dst_row_scale, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_dequant_nvfp4_to_fp8(const std::uint8_t* src_fp4,
                                        const std::uint8_t* src_block_scales,
                                        std::uint8_t* dst_fp8,
                                        std::uint32_t rows, std::uint32_t cols,
                                        cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    if ((cols & 31U) != 0U) return cudaErrorInvalidValue;
    const std::size_t total_vec32 = static_cast<std::size_t>(rows) * (cols >> 5U);
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t blocks = static_cast<std::uint32_t>((total_vec32 + kThreads - 1U) / kThreads);
    dequant_nvfp4_to_fp8_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_fp4),
        reinterpret_cast<const std::uint16_t*>(src_block_scales),
        reinterpret_cast<uint4*>(dst_fp8),
        total_vec32);
    return cudaGetLastError();
}

cudaError_t launch_fp8_gemv(const Fp8Matrix& w, const float* x, float* y,
                            std::uint32_t out_dim, std::uint32_t in_dim,
                            GemvEpilogue epilogue, cudaStream_t stream) {
    if (out_dim == 0U) return cudaSuccess;
    if ((in_dim & 15U) != 0U) return cudaErrorInvalidValue;
    const bool use_2w = (out_dim < 4096U) && (in_dim >= 1024U);
    if (use_2w) {
        const std::uint32_t blocks = (out_dim + 1U) / 2U;
        switch (epilogue) {
        case GemvEpilogue::none:
            fp8_gemv_vec16_kernel<GemvEpilogue::none, 2><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            fp8_gemv_vec16_kernel<GemvEpilogue::add_inplace, 2><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            fp8_gemv_vec16_kernel<GemvEpilogue::relu2, 2><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x, y, out_dim, in_dim);
            break;
        }
    } else {
        const std::uint32_t blocks = (out_dim + 3U) / 4U;
        switch (epilogue) {
        case GemvEpilogue::none:
            fp8_gemv_vec16_kernel<GemvEpilogue::none, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            fp8_gemv_vec16_kernel<GemvEpilogue::add_inplace, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            fp8_gemv_vec16_kernel<GemvEpilogue::relu2, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x, y, out_dim, in_dim);
            break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_nvfp4_gemv(const Nvfp4Matrix& w, const float* x, float* y,
                              std::uint32_t out_dim, std::uint32_t in_dim,
                              GemvEpilogue epilogue, cudaStream_t stream) {
    if (out_dim == 0U) return cudaSuccess;
    if ((in_dim & 31U) != 0U) return cudaErrorInvalidValue;
    const bool use_2w = (out_dim < 4096U) && (in_dim >= 2048U);
    if (use_2w) {
        const std::uint32_t blocks = (out_dim + 1U) / 2U;
        switch (epilogue) {
        case GemvEpilogue::none:
            nvfp4_gemv_vec32_kernel<GemvEpilogue::none, 2><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            nvfp4_gemv_vec32_kernel<GemvEpilogue::add_inplace, 2><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            nvfp4_gemv_vec32_kernel<GemvEpilogue::relu2, 2><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x, y, out_dim, in_dim);
            break;
        }
    } else {
        const std::uint32_t blocks = (out_dim + 3U) / 4U;
        switch (epilogue) {
        case GemvEpilogue::none:
            nvfp4_gemv_vec32_kernel<GemvEpilogue::none, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            nvfp4_gemv_vec32_kernel<GemvEpilogue::add_inplace, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            nvfp4_gemv_vec32_kernel<GemvEpilogue::relu2, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x, y, out_dim, in_dim);
            break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_fp8_gemv_h2(const Fp8Matrix& w, const __half* x_f16, float* y,
                               std::uint32_t out_dim, std::uint32_t in_dim,
                               GemvEpilogue epilogue, cudaStream_t stream) {
    if (out_dim == 0U) return cudaSuccess;
    if ((in_dim & 15U) != 0U) return cudaErrorInvalidValue;
    const bool use_2w = (out_dim <= 4096U) && (in_dim >= 1024U);
    if (use_2w) {
        const std::uint32_t blocks = (out_dim + 1U) / 2U;  // 1 pair = 2 rows/block, 2 warps/pair -> 1344 blocks!
        switch (epilogue) {
        case GemvEpilogue::none:
            fp8_gemv_h2_2row_kernel<GemvEpilogue::none, 2><<<blocks, 64U, 0, stream>>>(
                w.data, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            fp8_gemv_h2_2row_kernel<GemvEpilogue::add_inplace, 2><<<blocks, 64U, 0, stream>>>(
                w.data, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            fp8_gemv_h2_2row_kernel<GemvEpilogue::relu2, 2><<<blocks, 64U, 0, stream>>>(
                w.data, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        }
    } else {
        const std::uint32_t blocks = (out_dim + 7U) / 8U;  // 4 pairs = 8 rows/block, 1 warp/pair
        switch (epilogue) {
        case GemvEpilogue::none:
            fp8_gemv_h2_2row_kernel<GemvEpilogue::none, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            fp8_gemv_h2_2row_kernel<GemvEpilogue::add_inplace, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            fp8_gemv_h2_2row_kernel<GemvEpilogue::relu2, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_nvfp4_gemv_h2(const Nvfp4Matrix& w, const __half* x_f16, float* y,
                                 std::uint32_t out_dim, std::uint32_t in_dim,
                                 GemvEpilogue epilogue, cudaStream_t stream) {
    if (out_dim == 0U) return cudaSuccess;
    if ((in_dim & 31U) != 0U) return cudaErrorInvalidValue;
    const bool use_2w = (out_dim <= 4096U) && (in_dim >= 2048U);
    if (use_2w) {
        const std::uint32_t blocks = (out_dim + 1U) / 2U;  // 1 pair = 2 rows/block, 2 warps/pair -> 1344 blocks!
        switch (epilogue) {
        case GemvEpilogue::none:
            nvfp4_gemv_h2_2row_kernel<GemvEpilogue::none, 2><<<blocks, 64U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            nvfp4_gemv_h2_2row_kernel<GemvEpilogue::add_inplace, 2><<<blocks, 64U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            nvfp4_gemv_h2_2row_kernel<GemvEpilogue::relu2, 2><<<blocks, 64U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        }
    } else {
        const std::uint32_t blocks = (out_dim + 7U) / 8U;  // 4 pairs = 8 rows/block, 1 warp/pair
        switch (epilogue) {
        case GemvEpilogue::none:
            nvfp4_gemv_h2_2row_kernel<GemvEpilogue::none, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::add_inplace:
            nvfp4_gemv_h2_2row_kernel<GemvEpilogue::add_inplace, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        case GemvEpilogue::relu2:
            nvfp4_gemv_h2_2row_kernel<GemvEpilogue::relu2, 1><<<blocks, 128U, 0, stream>>>(
                w.data, w.scales, w.row_scale, x_f16, y, out_dim, in_dim);
            break;
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_moe_router_gemv_topk_c1_fused(const float* router_weight, const float* router_bias,
                                                 const float* x, float* router_logits,
                                                 std::uint32_t n_experts, std::uint32_t hidden,
                                                 std::uint32_t top_k, std::uint32_t n_group,
                                                 std::uint32_t topk_group, bool norm_topk_prob,
                                                 float routed_scaling_factor,
                                                 unsigned* done_counter,
                                                 std::uint32_t* out_ids, float* out_weights,
                                                 cudaStream_t stream) {
    if (n_experts <= 128U && topk_group == n_group && done_counter != nullptr) {
        moe_router_gemv_topk_c1_fused_kernel<<<n_experts, 128U, 0, stream>>>(
            router_weight, router_bias, x, router_logits, n_experts, hidden, top_k,
            norm_topk_prob, routed_scaling_factor, done_counter, out_ids, out_weights);
        return cudaGetLastError();
    }
    if (const cudaError_t err = launch_fp32_router_gemv_fast(router_weight, x, router_logits, n_experts, hidden, stream);
        err != cudaSuccess) {
        return err;
    }
    return launch_moe_router_topk_c1_fast(router_logits, router_bias, n_experts, top_k, n_group, topk_group,
                                          norm_topk_prob, routed_scaling_factor, out_ids, out_weights, stream);
}

cudaError_t launch_moe_fused_up_relu2_decode_fp8_h2(
    const Fp8Matrix& experts_up, const Fp8Matrix& shared_up, bool has_shared,
    const __half* x_f16, const std::uint32_t* topk_ids,
    __half* routed_act_f16_out, __half* shared_act_f16_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t shared_chunks = has_shared ? ((shared_inter + moe_inter - 1U) / moe_inter) : 0U;
    const dim3 grid((moe_inter + 7U) / 8U, top_k + shared_chunks);
    moe_fused_up_relu2_decode_fp8_h2_kernel<<<grid, 128U, 0, stream>>>(
        experts_up.data, experts_up.row_scale, shared_up.data, shared_up.row_scale,
        x_f16, topk_ids, routed_act_f16_out, shared_act_f16_out,
        moe_inter, shared_inter, hidden, top_k);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_up_relu2_decode_nvfp4_h2(
    const Nvfp4Matrix& experts_up, const Nvfp4Matrix& shared_up, bool has_shared,
    const __half* x_f16, const std::uint32_t* topk_ids,
    __half* routed_act_f16_out, __half* shared_act_f16_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t shared_chunks = has_shared ? ((shared_inter + moe_inter - 1U) / moe_inter) : 0U;
    const dim3 grid((moe_inter + 7U) / 8U, top_k + shared_chunks);
    moe_fused_up_relu2_decode_nvfp4_h2_kernel<<<grid, 128U, 0, stream>>>(
        experts_up.data, experts_up.scales, experts_up.row_scale,
        shared_up.data, shared_up.scales, shared_up.row_scale,
        x_f16, topk_ids, routed_act_f16_out, shared_act_f16_out,
        moe_inter, shared_inter, hidden, top_k);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_down_add_decode_fp8_h2(
    const Fp8Matrix& experts_down, const Fp8Matrix& shared_down, bool has_shared,
    const __half* routed_act_f16_in, const __half* shared_act_f16_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t blocks = (hidden + 1U) / 2U;
    moe_fused_down_add_decode_fp8_h2_kernel<<<blocks, 64U, 0, stream>>>(
        experts_down.data, experts_down.row_scale,
        shared_down.data, shared_down.row_scale, has_shared,
        routed_act_f16_in, shared_act_f16_in, topk_ids, topk_weights, h_inout,
        hidden, moe_inter, shared_inter, top_k);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_down_add_decode_nvfp4_h2(
    const Nvfp4Matrix& experts_down, const Nvfp4Matrix& shared_down, bool has_shared,
    const __half* routed_act_f16_in, const __half* shared_act_f16_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t blocks = (hidden + 1U) / 2U;
    moe_fused_down_add_decode_nvfp4_h2_kernel<<<blocks, 64U, 0, stream>>>(
        experts_down.data, experts_down.scales, experts_down.row_scale,
        shared_down.data, shared_down.scales, shared_down.row_scale, has_shared,
        routed_act_f16_in, shared_act_f16_in, topk_ids, topk_weights, h_inout,
        hidden, moe_inter, shared_inter, top_k);
    return cudaGetLastError();
}

cudaError_t launch_mamba2_c1_fast_decode(
    const float* in_proj, const float* conv_weight, const float* conv_bias, bool use_conv_bias,
    const float* dt_bias, const float* ssm_a, const float* ssm_d, const float* norm_weight,
    float* conv_state, float* ssm_state, void* scratch,
    float* group_sq, unsigned* group_done, __half* out_f16,
    std::uint32_t num_heads, std::uint32_t head_dim, std::uint32_t state_size,
    std::uint32_t n_groups, std::uint32_t conv_kernel, float rms_eps,
    cudaStream_t stream) {
    if (conv_kernel != 4U || (state_size & 3U) != 0U) return cudaErrorInvalidValue;
    const std::uint32_t d_inner = num_heads * head_dim;
    const std::uint32_t conv_ch = d_inner + 2U * n_groups * state_size;
    auto align_up = [](std::size_t n) -> std::size_t { return (n + 255U) & ~std::size_t(255U); };
    auto* base = static_cast<std::uint8_t*>(scratch);
    const std::size_t xbc_bytes = align_up(static_cast<std::size_t>(conv_ch) * sizeof(float));
    const std::size_t dt_bytes = align_up(static_cast<std::size_t>(num_heads) * sizeof(float));
    auto* ws_xbc = reinterpret_cast<float*>(base);
    auto* ws_dt = reinterpret_cast<float*>(base + xbc_bytes);
    auto* ws_v = reinterpret_cast<float*>(base + xbc_bytes + dt_bytes);

    const std::uint32_t conv_blocks = (conv_ch + 255U) / 256U;
    mamba2_c1_fast_conv_dt_kernel<<<conv_blocks, 256U, 0, stream>>>(
        in_proj, conv_weight, conv_bias, use_conv_bias, dt_bias, conv_state,
        ws_xbc, ws_dt, d_inner, conv_ch, num_heads);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    const std::uint32_t p_blocks = (head_dim + 7U) / 8U;
    const std::size_t smem_bytes = static_cast<std::size_t>(2U * state_size) * sizeof(float);
    mamba2_c1_fast_ssm_gate_norm_kernel<<<num_heads * p_blocks, 256U, smem_bytes, stream>>>(
        in_proj, ssm_a, ssm_d, norm_weight, ws_xbc, ws_dt, ssm_state, ws_v,
        group_sq, group_done, out_f16, num_heads, head_dim, state_size, n_groups, p_blocks, rms_eps);
    return cudaGetLastError();
}

cudaError_t launch_fp32_router_gemv_fast(const float* weight, const float* x, float* y,
                                         std::uint32_t n_experts, std::uint32_t hidden,
                                         cudaStream_t stream) {
    if (n_experts == 0U) return cudaSuccess;
    fp32_router_gemv_128blk_kernel<<<n_experts, 128U, 0, stream>>>(weight, x, y, n_experts, hidden);
    return cudaGetLastError();
}

cudaError_t launch_moe_router_topk_c1_fast(const float* router_logits, const float* router_bias,
                                           std::uint32_t n_experts, std::uint32_t top_k,
                                           std::uint32_t n_group, std::uint32_t topk_group,
                                           bool norm_topk_prob, float routed_scaling_factor,
                                           std::uint32_t* out_ids, float* out_weights,
                                           cudaStream_t stream) {
    if (n_experts <= 128U && topk_group == n_group) {
        moe_router_topk_c1_parallel_kernel<<<1U, 128U, 0, stream>>>(
            router_logits, router_bias, n_experts, top_k, norm_topk_prob, routed_scaling_factor,
            out_ids, out_weights);
        return cudaGetLastError();
    }
    return launch_moe_router_topk_from_logits(
        router_logits, router_bias, 1U, n_experts, top_k, n_group, topk_group,
        norm_topk_prob, routed_scaling_factor, out_ids, out_weights, stream);
}

cudaError_t launch_moe_fused_up_relu2_decode_fp8(
    const Fp8Matrix& experts_up, const Fp8Matrix& shared_up, bool has_shared,
    const float* x, const std::uint32_t* topk_ids,
    float* routed_act_out, float* shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t shared_chunks = has_shared ? ((shared_inter + moe_inter - 1U) / moe_inter) : 0U;
    const dim3 grid((moe_inter + 3U) / 4U, top_k + shared_chunks);
    moe_fused_up_relu2_decode_fp8_kernel<<<grid, 128U, 0, stream>>>(
        experts_up.data, experts_up.row_scale,
        shared_up.data, shared_up.row_scale,
        x, topk_ids, routed_act_out, shared_act_out,
        moe_inter, shared_inter, hidden, top_k);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_up_relu2_decode_nvfp4(
    const Nvfp4Matrix& experts_up, const Nvfp4Matrix& shared_up, bool has_shared,
    const float* x, const std::uint32_t* topk_ids,
    float* routed_act_out, float* shared_act_out,
    std::uint32_t moe_inter, std::uint32_t shared_inter, std::uint32_t hidden,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t shared_chunks = has_shared ? ((shared_inter + moe_inter - 1U) / moe_inter) : 0U;
    const dim3 grid((moe_inter + 3U) / 4U, top_k + shared_chunks);
    moe_fused_up_relu2_decode_nvfp4_kernel<<<grid, 128U, 0, stream>>>(
        experts_up.data, experts_up.scales, experts_up.row_scale,
        shared_up.data, shared_up.scales, shared_up.row_scale,
        x, topk_ids, routed_act_out, shared_act_out,
        moe_inter, shared_inter, hidden, top_k);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_down_add_decode_fp8(
    const Fp8Matrix& experts_down, const Fp8Matrix& shared_down, bool has_shared,
    const float* routed_act_in, const float* shared_act_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t blocks = (hidden + 1U) / 2U;
    moe_fused_down_add_decode_fp8_kernel<<<blocks, 128U, 0, stream>>>(
        experts_down.data, experts_down.row_scale,
        shared_down.data, shared_down.row_scale, has_shared,
        routed_act_in, shared_act_in, topk_ids, topk_weights, h_inout,
        hidden, moe_inter, shared_inter, top_k);
    return cudaGetLastError();
}

cudaError_t launch_moe_fused_down_add_decode_nvfp4(
    const Nvfp4Matrix& experts_down, const Nvfp4Matrix& shared_down, bool has_shared,
    const float* routed_act_in, const float* shared_act_in,
    const std::uint32_t* topk_ids, const float* topk_weights,
    float* h_inout,
    std::uint32_t hidden, std::uint32_t moe_inter, std::uint32_t shared_inter,
    std::uint32_t top_k, cudaStream_t stream) {
    const std::uint32_t blocks = (hidden + 1U) / 2U;
    moe_fused_down_add_decode_nvfp4_kernel<<<blocks, 128U, 0, stream>>>(
        experts_down.data, experts_down.scales, experts_down.row_scale,
        shared_down.data, shared_down.scales, shared_down.row_scale, has_shared,
        routed_act_in, shared_act_in, topk_ids, topk_weights, h_inout,
        hidden, moe_inter, shared_inter, top_k);
    return cudaGetLastError();
}

cudaError_t launch_quantize_f32_to_fp8_tensor(const float* src, std::uint8_t* dst_fp8,
                                              Fp8AmaxState* amax_state, std::size_t count,
                                              cudaStream_t stream) {
    if (count == 0U) return cudaSuccess;
    if ((count & 15U) != 0U) return cudaErrorInvalidValue;
    const std::size_t vec4 = count >> 2U;
    const std::size_t vec16 = count >> 4U;
    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t red_blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>(256U, std::max<std::size_t>(1U, (vec4 + kThreads - 1U) / kThreads)));
    reduce_f32_amax_kernel<<<red_blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(src), vec4, amax_state);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    const std::uint32_t q_blocks =
        static_cast<std::uint32_t>(std::min<std::size_t>(65535U, (vec16 + kThreads - 1U) / kThreads));
    quantize_f32_to_fp8_vec16_kernel<<<q_blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(src), reinterpret_cast<uint4*>(dst_fp8), amax_state, vec16);
    return cudaGetLastError();
}

cudaError_t launch_gather_fp8_rows(const std::uint8_t* src, const std::uint32_t* tok_indices,
                                   std::uint8_t* dst, std::uint32_t total_rows, std::uint32_t hidden,
                                   cudaStream_t stream) {
    if (total_rows == 0U) return cudaSuccess;
    const std::uint32_t work = ((hidden & 15U) == 0U) ? (hidden >> 4U) : hidden;
    const dim3 grid((work + 255U) / 256U, total_rows);
    gather_fp8_rows_kernel<<<grid, 256U, 0, stream>>>(src, tok_indices, dst, total_rows, hidden);
    return cudaGetLastError();
}

cudaError_t launch_scale_cols_inplace_f32(float* y, const float* row_scale,
                                          std::uint32_t rows, std::uint32_t cols,
                                          cudaStream_t stream) {
    if (rows == 0U || cols == 0U) return cudaSuccess;
    const dim3 grid((cols + 255U) / 256U, rows);
    scale_cols_inplace_f32_kernel<<<grid, 256U, 0, stream>>>(y, row_scale, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_scale_cols_add_residual_f32(const float* src, const float* row_scale,
                                               float* dst, std::uint32_t rows, std::uint32_t cols,
                                               cudaStream_t stream) {
    if (rows == 0U || cols == 0U) return cudaSuccess;
    const dim3 grid((cols + 255U) / 256U, rows);
    scale_cols_add_residual_f32_kernel<<<grid, 256U, 0, stream>>>(src, row_scale, dst, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_scale_cols_relu2_f32(const float* src, const float* row_scale,
                                        float* dst, std::uint32_t rows, std::uint32_t cols,
                                        cudaStream_t stream) {
    if (rows == 0U || cols == 0U) return cudaSuccess;
    const dim3 grid((cols + 255U) / 256U, rows);
    scale_cols_relu2_f32_kernel<<<grid, 256U, 0, stream>>>(src, row_scale, dst, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_moe_scale_relu2_f32(const float* src, const float* experts_row_scale,
                                       const std::uint32_t* sorted_expert_idx,
                                       float* dst, std::uint32_t total_slots, std::uint32_t moe_inter,
                                       cudaStream_t stream) {
    if (total_slots == 0U || moe_inter == 0U) return cudaSuccess;
    const dim3 grid((moe_inter + 255U) / 256U, total_slots);
    moe_scale_relu2_f32_kernel<<<grid, 256U, 0, stream>>>(
        src, experts_row_scale, sorted_expert_idx, dst, total_slots, moe_inter);
    return cudaGetLastError();
}

cudaError_t launch_moe_gather_weighted_add_scaled(const float* sorted_down_f32,
                                                  const float* experts_down_row_scale,
                                                  const std::uint32_t* tok_to_sorted,
                                                  const std::uint32_t* topk_ids,
                                                  const float* topk_weights,
                                                  float* h_inout,
                                                  std::uint32_t rows, std::uint32_t top_k,
                                                  std::uint32_t hidden,
                                                  cudaStream_t stream) {
    if (rows == 0U) return cudaSuccess;
    const dim3 grid((hidden + 255U) / 256U, rows);
    moe_gather_weighted_add_scaled_kernel<<<grid, 256U, 0, stream>>>(
        sorted_down_f32, experts_down_row_scale, tok_to_sorted, topk_ids, topk_weights,
        h_inout, rows, top_k, hidden);
    return cudaGetLastError();
}

cudaError_t launch_fp8_gemm_fallback(const std::uint8_t* w_fp8, const std::uint8_t* x_fp8,
                                     const float* x_scale_dev, float alpha,
                                     float* y_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                     cudaStream_t stream) {
    if (M == 0U || N == 0U) return cudaSuccess;
    const dim3 grid((N + 3U) / 4U, M);
    fp8_gemm_fallback_kernel<<<grid, 128U, 0, stream>>>(w_fp8, x_fp8, x_scale_dev, alpha, y_f32, M, N, K);
    return cudaGetLastError();
}

// ============================================================================
// 7. Cached cuBLASLt FP8 TN GEMM Runner
// ============================================================================

struct Fp8LtRunner::Impl {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    float* d_one = nullptr;
    std::size_t max_ws_bytes = 0U;

    struct CachedPlan {
        cublasLtMatrixLayout_t layout_a = nullptr;
        cublasLtMatrixLayout_t layout_b = nullptr;
        cublasLtMatrixLayout_t layout_c = nullptr;
        cublasLtMatmulAlgo_t algo{};
        std::size_t ws_size = 0U;
        bool valid = false;
    };
    cublasLtMatmulDesc_t desc = nullptr;
    std::unordered_map<std::uint64_t, CachedPlan> cache;

    ~Impl() noexcept {
        for (auto& [key, p] : cache) {
            (void)key;
            if (p.layout_a) (void)cublasLtMatrixLayoutDestroy(p.layout_a);
            if (p.layout_b) (void)cublasLtMatrixLayoutDestroy(p.layout_b);
            if (p.layout_c) (void)cublasLtMatrixLayoutDestroy(p.layout_c);
        }
        cache.clear();
        if (desc) (void)cublasLtMatmulDescDestroy(desc);
        if (pref) (void)cublasLtMatmulPreferenceDestroy(pref);
        if (d_one) (void)cudaFree(d_one);
        if (handle) (void)cublasLtDestroy(handle);
    }

    static std::uint64_t make_key(std::uint32_t M, std::uint32_t N, std::uint32_t K) noexcept {
        return (static_cast<std::uint64_t>(M) << 36U) |
               (static_cast<std::uint64_t>(N) << 18U) |
               static_cast<std::uint64_t>(K);
    }
};

Fp8LtRunner::Fp8LtRunner() : impl_(std::make_unique<Impl>()) {}
Fp8LtRunner::~Fp8LtRunner() = default;

void Fp8LtRunner::init(std::size_t workspace_bytes_per_stream, cudaStream_t init_stream) {
    impl_->max_ws_bytes = workspace_bytes_per_stream;
    C3_CUBLAS(cublasLtCreate(&impl_->handle));
    C3_CK(cudaMalloc(&impl_->d_one, sizeof(float)));
    const float one = 1.0f;
    C3_CK(cudaMemcpyAsync(impl_->d_one, &one, sizeof(float), cudaMemcpyHostToDevice, init_stream));
    C3_CK(cudaStreamSynchronize(init_stream));

    C3_CUBLAS(cublasLtMatmulDescCreate(&impl_->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    const std::int8_t fast_accum = 1;
    C3_CUBLAS(cublasLtMatmulDescSetAttribute(impl_->desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    C3_CUBLAS(cublasLtMatmulDescSetAttribute(impl_->desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    C3_CUBLAS(cublasLtMatmulDescSetAttribute(impl_->desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
    C3_CUBLAS(cublasLtMatmulDescSetAttribute(
        impl_->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &impl_->d_one, sizeof(impl_->d_one)));

    C3_CUBLAS(cublasLtMatmulPreferenceCreate(&impl_->pref));
    C3_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
        impl_->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &impl_->max_ws_bytes, sizeof(impl_->max_ws_bytes)));
}

void Fp8LtRunner::gemm_f32(const std::uint8_t* w_fp8, const std::uint8_t* x_fp8,
                           const float* x_scale_dev, float alpha,
                           float* y_f32, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                           void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (M == 0U || N == 0U) return;

    // Fast direct fallback for tiny M or non-16-aligned dimensions.
    if (M < 4U || (N & 15U) != 0U || (K & 15U) != 0U) {
        C3_CK(launch_fp8_gemm_fallback(w_fp8, x_fp8, x_scale_dev, alpha, y_f32, M, N, K, stream));
        return;
    }

    // Update B_SCALE_POINTER on descriptor (safe since gemm_f32 is invoked serially on host thread).
    C3_CUBLAS(cublasLtMatmulDescSetAttribute(
        impl_->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_dev, sizeof(x_scale_dev)));

    const std::uint64_t key = Impl::make_key(M, N, K);
    auto it = impl_->cache.find(key);
    if (it == impl_->cache.end()) {
        Impl::CachedPlan p{};
        C3_CUBLAS(cublasLtMatrixLayoutCreate(&p.layout_a, CUDA_R_8F_E4M3, K, N, K));
        C3_CUBLAS(cublasLtMatrixLayoutCreate(&p.layout_b, CUDA_R_8F_E4M3, K, M, K));
        C3_CUBLAS(cublasLtMatrixLayoutCreate(&p.layout_c, CUDA_R_32F, N, M, N));
        constexpr int kMaxAlgos = 16;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos]{};
        int found = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            impl_->handle, impl_->desc, p.layout_a, p.layout_b, p.layout_c, p.layout_c,
            impl_->pref, kMaxAlgos, results, &found);
        const std::size_t avail_ws = workspace ? workspace_bytes : 0U;
        int best_idx = -1;
        int valid_count = 0;
        if (st == CUBLAS_STATUS_SUCCESS && found > 0) {
            for (int i = 0; i < found; ++i) {
                if (results[i].state == CUBLAS_STATUS_SUCCESS &&
                    results[i].workspaceSize <= avail_ws) {
                    if (best_idx < 0) best_idx = i;
                    ++valid_count;
                }
            }
        }
        if (best_idx >= 0) {
            if (valid_count > 1) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
                if (cap_err != cudaSuccess) (void)cudaGetLastError();
                if (cap_err == cudaSuccess && cap_status == cudaStreamCaptureStatusNone) {
                    cudaEvent_t ev0{}, ev1{};
                    if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                        const float tune_beta = 0.0f;
                        float best_ms = 1e30f;
                        int tuned_idx = -1;
                        for (int i = 0; i < found; ++i) {
                            if (results[i].state != CUBLAS_STATUS_SUCCESS ||
                                results[i].workspaceSize > avail_ws) {
                                continue;
                            }
                            if (cublasLtMatmul(impl_->handle, impl_->desc, &alpha,
                                               w_fp8, p.layout_a, x_fp8, p.layout_b, &tune_beta,
                                               y_f32, p.layout_c, y_f32, p.layout_c,
                                               &results[i].algo, workspace, results[i].workspaceSize,
                                               stream) != CUBLAS_STATUS_SUCCESS) {
                                (void)cudaGetLastError();
                                continue;
                            }
                            if (cudaEventRecord(ev0, stream) != cudaSuccess) {
                                (void)cudaGetLastError();
                                continue;
                            }
                            bool ok = true;
                            for (int r = 0; r < 3; ++r) {
                                if (cublasLtMatmul(impl_->handle, impl_->desc, &alpha,
                                                   w_fp8, p.layout_a, x_fp8, p.layout_b, &tune_beta,
                                                   y_f32, p.layout_c, y_f32, p.layout_c,
                                                   &results[i].algo, workspace, results[i].workspaceSize,
                                                   stream) != CUBLAS_STATUS_SUCCESS) {
                                    (void)cudaGetLastError();
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) continue;
                            if (cudaEventRecord(ev1, stream) != cudaSuccess ||
                                cudaEventSynchronize(ev1) != cudaSuccess) {
                                (void)cudaGetLastError();
                                continue;
                            }
                            float ms = 1e30f;
                            if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                                best_ms = ms;
                                tuned_idx = i;
                            }
                        }
                        if (tuned_idx >= 0) best_idx = tuned_idx;
                    } else {
                        (void)cudaGetLastError();
                    }
                    if (ev1) (void)cudaEventDestroy(ev1);
                    if (ev0) (void)cudaEventDestroy(ev0);
                }
            }
            p.algo = results[best_idx].algo;
            p.ws_size = results[best_idx].workspaceSize;
            p.valid = true;
        }
        it = impl_->cache.emplace(key, p).first;
    }

    const Impl::CachedPlan& plan = it->second;
    if (!plan.valid) {
        C3_CK(launch_fp8_gemm_fallback(w_fp8, x_fp8, x_scale_dev, alpha, y_f32, M, N, K, stream));
        return;
    }

    const float beta = 0.0f;
    C3_CUBLAS(cublasLtMatmul(
        impl_->handle, impl_->desc, &alpha,
        w_fp8, plan.layout_a,
        x_fp8, plan.layout_b,
        &beta,
        y_f32, plan.layout_c,
        y_f32, plan.layout_c,
        &plan.algo,
        workspace, plan.ws_size,
        stream));
}

}  // namespace strix::nemotron_cascade3::detail
