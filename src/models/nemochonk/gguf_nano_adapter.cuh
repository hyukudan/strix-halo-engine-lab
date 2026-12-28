#pragma once
// Unified GGUF v3 resident adapter for NemoChonk-Nano-95B-A7B-Preview inside
// strix-nemochonk-run (src/models/nemochonk/run.cu).
//
// Reads ONLY {F32, BF16, MXFP4} directly from multi-shard GGUF v3 files (zero disk repack)
// + optional MTP BF16 drafter (blk.40.*, reusing main token_embd/output).
//
// Blackwell sm_120a optimizations:
//  - MoE b17 prefill: active-expert grouped bit-exact b17 -> BF16 dequant + cublasGemmEx BF16 Tensor Cores
//  - GDP prefill: 3-stage register-resident parallel recurrence (grid = (gdp_heads, V) = 1536 CTAs!)
//  - Single-launch batched hc_read / hc_write / rmsnorm / layernorm / KV append
//  - Device-pointer d_pos0 attention so entire MTP K=1/K=2 draft+verify rounds capture into CUDA Graphs
//  - Exact greedy parity between target-only, chunk=1, chunk=2048, and MTP K=1/K=2.

#include "strix/exec/gpu_rows.cuh"
#include "strix/env_flags.hpp"
#include "strix/moe/mxfp4_soa.hpp"
#include "core/act_q8_1.cuh"
#include "core/screened_head.hpp"
#ifdef __HIPCC__
#include "strix/core/lm_head_masked_argmax.cuh"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include "core/dense_linear.hpp"
#include "core/hip_screened_head.hpp"
#include "core/iu4_onfly.hpp"
#include "hip/core/hw_queue_probe.hpp"
#include "hip/core/screen_head_4bit.cuh"
#include "hip/core/q8_soa_to_bf16.cuh"
#include "hip/core/attn_splitkv_hip.cuh"
#include "hip/core/nano_slot_kernels_hip.cuh"
#include "core/act_q8_1.cuh"
#include "moe_core/moe_q8_1.cuh"
#include "models/nemochonk/flash_w4a16.cuh"
#include "models/nemochonk/nano_hip_pf.cuh"
#include "strix/weight/formats/bf16_exponent_band.hpp"
#ifdef STRIX_NANO_USE_HIPBLAS
#include <hipblas/hipblas.h>
#define STRIX_NANO_HAS_BLAS 1
#endif
#ifdef STRIX_ROW_EP2
#include "hip/core/nano_mapped_join.cuh"
#include "strix/dist/int8_g256_wire_hip.hpp"
#include "strix/pair/link_mux.hpp"
#include "strix/pair/window_ring.hpp"
#include <span>
#endif
#define STRIX_GN_API(x) hip##x
using u32x4_nt = std::uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 load_nt_u4(const void *p) {
    const u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
#else
#include <cuda_runtime.h>
#include "cuda/models/nemochonk/attn_splitkv_cuda.cuh"
#include <cuda_fp16.h>
#include "cuda/core/dense/q8_soa_to_bf16.cuh"
#include "attn_core/split_decode_e4m3.cuh"
#include "cuda/core/hybrid_rot_lut_cuda.cuh"
#include "strix/moe/mxfp4_soa.hpp"
#ifdef STRIX_NANO_USE_CUBLAS
#include <cublas_v2.h>
#include "cuda/core/arch/sm120/four_lt_fp8.cuh"
#define STRIX_NANO_HAS_BLAS 1
#endif
#define STRIX_GN_API(x) cuda##x
#endif
#include "strix/spec/draft_shortlist.hpp"
#include "spec/adaptive_mtp_planner.hpp"
#include "attn_core/affine_folded_kv8.hpp"
#include "attn_core/alpha_skip_pv_share.hpp"
#include "moe_core/gfold2_tile_queue.hpp"
#ifdef STRIX_NEMOCHONK_VISION
#include "vision/embedding_cache.hpp"
#include "nemochonk/vision_adapter.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "strix/vision/image.hpp"
#ifdef STRIX_NEMOCHONK_VISION_CUDA
#include "strix/vision/encoder_cuda.hpp"
#endif
#endif

namespace strix::nemochonk::gguf_nano {
namespace gpu = exec::gpu_rows;
namespace sf = weight::scalar_float;
using Byte = std::uint8_t;
using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Opt-in hooks for original SDK-free optimizations (default OFF for parity)
// ---------------------------------------------------------------------------
inline bool env_folded_kv8_enabled() noexcept {
    static const bool enabled = strix::env_flag_default_off("STRIX_NANO_FOLDED_KV8");
    return enabled;
}

inline bool env_alpha_skip_enabled() noexcept {
    static const bool enabled = strix::env_flag_default_off("STRIX_NANO_ALPHA_SKIP");
    return enabled;
}

inline bool env_gfold2_enabled() noexcept {
    static const bool enabled = strix::env_flag_default_off("STRIX_NANO_GFOLD2");
    return enabled;
}

inline bool env_w2_skip_zero_enabled() noexcept {
    static const bool enabled = strix::env_flag_default_off("STRIX_NANO_W2_SKIP_ZERO");
    return enabled;
}

inline bool env_w2_sparsity_stats_enabled() noexcept {
    static const bool enabled = strix::env_flag_default_off("STRIX_NANO_W2_SPARSITY_STATS");
    return enabled;
}

// ---------------------------------------------------------------------------
// Warp / block reductions & math helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum32(float v) {
    return strix::core::act_q8_1::warp_sum32(v);
}

__device__ __forceinline__ float warp_max32(float v) {
    return strix::core::act_q8_1::warp_max32(v);
}

__device__ __forceinline__ float warp_bcast32(float v, int src = 0) {
#ifdef __HIPCC__
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffU, v, src);
#endif
}

__device__ __forceinline__ float warp_allreduce_sum32(float v) {
#ifdef __HIPCC__
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_xor(v, d, 32);
#else
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_xor_sync(0xffffffffU, v, d);
#endif
    return v;
}

__device__ __forceinline__ float block_sum(float v, float *smem) {
    const unsigned tid = threadIdx.x;
    const unsigned w = tid >> 5;
    const unsigned l = tid & 31U;
    v = warp_sum32(v);
    if (l == 0)
        smem[w] = v;
    __syncthreads();
    const unsigned n_warps = (blockDim.x + 31U) >> 5;
    if (w == 0) {
        float val = (l < n_warps) ? smem[l] : 0.f;
        val = warp_sum32(val);
        if (l == 0)
            smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float apply_sq_clamp(float v, float clamp) {
    if (clamp >= 0.f) {
        v = fmaxf(v, 0.f);
        if (clamp > 0.f)
            v = clamp * tanhf(v / clamp);
        v *= v;
    }
    return v;
}

__device__ __forceinline__ float e2m1_lut(unsigned c) {
    static constexpr float kTab[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kTab[c & 15U];
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t b) {
    return __uint_as_float(unsigned(b) << 16U);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float v) {
    unsigned bits = __float_as_uint(v);
    unsigned round_bias = 0x7fffU + ((bits >> 16U) & 1U);
    return std::uint16_t((bits + round_bias) >> 16U);
}

__device__ __forceinline__ void cuda_e2m1x8_to_f32x8(std::uint32_t w, float4 &lo, float4 &hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    unsigned h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&h3));
    lo = make_float4(f0.x, f1.x, f2.x, f3.x);
    hi = make_float4(f0.y, f1.y, f2.y, f3.y);
#else
    const Byte b0 = Byte(w), b1 = Byte(w >> 8U), b2 = Byte(w >> 16U), b3 = Byte(w >> 24U);
    lo = make_float4(e2m1_lut(b0 & 15U), e2m1_lut(b1 & 15U), e2m1_lut(b2 & 15U), e2m1_lut(b3 & 15U));
    hi = make_float4(e2m1_lut(b0 >> 4U), e2m1_lut(b1 >> 4U), e2m1_lut(b2 >> 4U), e2m1_lut(b3 >> 4U));
#endif
}

__device__ __forceinline__ void cuda_b17_load_aligned(const Byte *__restrict__ p,
                                                      float &scale, std::uint32_t d[4]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const unsigned off = unsigned(addr) & 3U;
    const std::uint32_t *wp = reinterpret_cast<const std::uint32_t *>(addr & ~uintptr_t(3U));
    const std::uint32_t w0 = __ldg(wp + 0);
    const std::uint32_t w1 = __ldg(wp + 1);
    const std::uint32_t w2 = __ldg(wp + 2);
    const std::uint32_t w3 = __ldg(wp + 3);
    const std::uint32_t w4 = __ldg(wp + 4);
    scale = sf::e8m0((w0 >> (off * 8U)) & 0xFFU);
    if (off == 3U) {
        d[0] = w1;
        d[1] = w2;
        d[2] = w3;
        d[3] = w4;
    } else {
        const unsigned sh = (off + 1U) * 8U;
        d[0] = __funnelshift_r(w0, w1, sh);
        d[1] = __funnelshift_r(w1, w2, sh);
        d[2] = __funnelshift_r(w2, w3, sh);
        d[3] = __funnelshift_r(w3, w4, sh);
    }
}

__device__ __forceinline__ float b17_dot32(const Byte *p, const float *x) {
#ifndef __HIPCC__
    float scale;
    std::uint32_t d[4];
    cuda_b17_load_aligned(p, scale, d);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 wl, wh;
        cuda_e2m1x8_to_f32x8(d[i], wl, wh);
        const float4 xl = __ldg(reinterpret_cast<const float4 *>(x + i * 4));
        const float4 xh = __ldg(reinterpret_cast<const float4 *>(x + 16 + i * 4));
        acc = fmaf(wl.x, xl.x, acc);
        acc = fmaf(wl.y, xl.y, acc);
        acc = fmaf(wl.z, xl.z, acc);
        acc = fmaf(wl.w, xl.w, acc);
        acc = fmaf(wh.x, xh.x, acc);
        acc = fmaf(wh.y, xh.y, acc);
        acc = fmaf(wh.z, xh.z, acc);
        acc = fmaf(wh.w, xh.w, acc);
    }
    return acc * scale;
#else
    const float scale = sf::e8m0(p[0]);
    std::uint8_t bytes[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        std::uint32_t w;
        memcpy(&w, p + 1 + i * 4, 4);
        memcpy(bytes + i * 4, &w, 4);
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xl = *reinterpret_cast<const float4 *>(x + i * 4);
        const float4 xh = *reinterpret_cast<const float4 *>(x + 16 + i * 4);
        const Byte b0 = bytes[i * 4 + 0];
        const Byte b1 = bytes[i * 4 + 1];
        const Byte b2 = bytes[i * 4 + 2];
        const Byte b3 = bytes[i * 4 + 3];
        acc = fmaf(e2m1_lut(b0 & 15U), xl.x, acc);
        acc = fmaf(e2m1_lut(b1 & 15U), xl.y, acc);
        acc = fmaf(e2m1_lut(b2 & 15U), xl.z, acc);
        acc = fmaf(e2m1_lut(b3 & 15U), xl.w, acc);
        acc = fmaf(e2m1_lut(b0 >> 4), xh.x, acc);
        acc = fmaf(e2m1_lut(b1 >> 4), xh.y, acc);
        acc = fmaf(e2m1_lut(b2 >> 4), xh.z, acc);
        acc = fmaf(e2m1_lut(b3 >> 4), xh.w, acc);
    }
    return acc * scale;
#endif
}

#ifdef __HIPCC__
__device__ __forceinline__ float mxfp4_soa_dot32_hip(const uint4 *__restrict__ code_ptr,
                                                     Byte e8m0, const float *__restrict__ x) {
    const float scale = sf::e8m0(e8m0);
    const uint4 q4 = *code_ptr;
    const std::uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t w = words[i];
        const float4 xl = *reinterpret_cast<const float4 *>(x + i * 4);
        const float4 xh = *reinterpret_cast<const float4 *>(x + 16 + i * 4);
        const Byte b0 = Byte(w);
        const Byte b1 = Byte(w >> 8U);
        const Byte b2 = Byte(w >> 16U);
        const Byte b3 = Byte(w >> 24U);
        acc = fmaf(e2m1_lut(b0 & 15U), xl.x, acc);
        acc = fmaf(e2m1_lut(b1 & 15U), xl.y, acc);
        acc = fmaf(e2m1_lut(b2 & 15U), xl.z, acc);
        acc = fmaf(e2m1_lut(b3 & 15U), xl.w, acc);
        acc = fmaf(e2m1_lut(b0 >> 4), xh.x, acc);
        acc = fmaf(e2m1_lut(b1 >> 4), xh.y, acc);
        acc = fmaf(e2m1_lut(b2 >> 4), xh.z, acc);
        acc = fmaf(e2m1_lut(b3 >> 4), xh.w, acc);
    }
    return acc * scale;
}
#endif

// ---------------------------------------------------------------------------
// GGUF v3 parser (multi-shard, {F32, BF16, MXFP4} zero-repack)
// ---------------------------------------------------------------------------
enum class GgmlType : std::uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30, MXFP4 = 39, Q8_0_SOA = 140, IU4_G64_SOA = 141, MXFP4_SOA = 142, BF16_BAND128 = 143 };
enum class DenseFmt : std::uint8_t { BF16 = 0, Q8_0 = 1, IU4 = 2 };

inline DenseFmt parse_dense_fmt(const std::string &s) {
    if (s == "bf16" || s == "BF16") return DenseFmt::BF16;
    if (s == "q8_0" || s == "Q8_0" || s == "q8") return DenseFmt::Q8_0;
    if (s == "iu4" || s == "IU4" || s == "q4") return DenseFmt::IU4;
    throw std::invalid_argument("invalid --dense-fmt (expected bf16|q8_0|iu4): " + s);
}

inline const char *dense_fmt_name(DenseFmt f) {
    switch (f) {
    case DenseFmt::Q8_0: return "q8_0";
    case DenseFmt::IU4: return "iu4";
    default: return "bf16";
    }
}

enum class HeadFmt : std::uint8_t { Auto = 0, BF16 = 1, Q8_0 = 2, IU4 = 3 };

inline HeadFmt parse_head_fmt(const std::string &s) {
    if (s == "auto" || s == "AUTO") return HeadFmt::Auto;
    if (s == "bf16" || s == "BF16") return HeadFmt::BF16;
    if (s == "q8_0" || s == "Q8_0" || s == "q8") return HeadFmt::Q8_0;
    if (s == "iu4" || s == "IU4" || s == "q4") return HeadFmt::IU4;
    throw std::invalid_argument("invalid --head-fmt (expected auto|bf16|q8_0|iu4): " + s);
}

inline const char *head_fmt_name(HeadFmt f) {
    switch (f) {
    case HeadFmt::BF16: return "bf16";
    case HeadFmt::Q8_0: return "q8_0";
    case HeadFmt::IU4: return "iu4";
    default: return "auto";
    }
}

inline bool is_dense_proj_tensor(const std::string &name) {
    static const char *const kSuffixes[] = {
        ".attn_q.weight",
        ".attn_k.weight",
        ".attn_v.weight",
        ".attn_gate.weight",
        ".attn_output.weight",
        ".indexer.attn_k.weight",
        ".ssm_beta.weight",
        ".ssm_alpha.weight",
        ".ffn_up.weight",
        ".ffn_down.weight",
        ".ffn_latent_down.weight",
        ".ffn_latent_up.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
        ".ffn_gate_inp.weight",
        ".nextn.eh_proj.weight",
    };
    for (const char *suf : kSuffixes) {
        const size_t sl = std::strlen(suf);
        if (name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0)
            return true;
    }
    return false;
}

#ifdef __HIPCC__
// In-memory BF16 -> standard ggml Q8_0 (for output.weight -> core::hip_screened_head)
__global__ void bf16_to_q8_0_ggml_kernel(const std::uint16_t *__restrict__ src,
                                         std::uint8_t *__restrict__ dst,
                                         size_t n_blocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    float x[32];
    const std::uint16_t *w = src + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j)
        x[j] = strix::core::onfly::bf16_bits_to_f32(w[j]);
    strix::core::onfly::quantise_q8_0_block(x, dst + b * 34U);
}

// In-memory BF16 -> 16B-aligned SoA Q8_0: int8 codes[rows*k] followed by fp16 scales[rows*(k/32)]
__global__ void bf16_to_q8_0_soa_kernel(const std::uint16_t *__restrict__ src,
                                        std::int8_t *__restrict__ codes,
                                        std::uint16_t *__restrict__ scales,
                                        size_t n_blocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    float x[32];
    std::uint8_t blk[34];
    const std::uint16_t *w = src + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j)
        x[j] = strix::core::onfly::bf16_bits_to_f32(w[j]);
    strix::core::onfly::quantise_q8_0_block(x, blk);
    scales[b] = std::uint16_t(blk[0]) | (std::uint16_t(blk[1]) << 8U);
    std::int8_t *out = codes + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j)
        out[j] = static_cast<std::int8_t>(blk[2U + j]);
}

// In-memory BF16 -> 16B-aligned SoA IU4 g64: packed nibbles[rows*(k/2)] followed by fp16 scales[rows*(k/64)]
// Uses shared core::onfly::quantise_group with iu4_scale_rule_fast_full (full [-8, 7] range).
__global__ void bf16_to_iu4_g64_soa_kernel(const std::uint16_t *__restrict__ src,
                                           std::uint8_t *__restrict__ packed,
                                           std::uint16_t *__restrict__ scales,
                                           size_t n_groups) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    float w[64];
    int q[64];
    const std::uint16_t *s = src + g * 64U;
#pragma unroll
    for (unsigned j = 0; j < 64U; ++j)
        w[j] = strix::core::onfly::bf16_bits_to_f32(s[j]);
    scales[g] = strix::core::onfly::quantise_group(w, strix::core::iu4_scale_rule_fast_full, q);
    std::uint8_t *out = packed + g * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j)
        out[j] = static_cast<std::uint8_t>((unsigned(q[2U * j]) & 15U) | ((unsigned(q[2U * j + 1U]) & 15U) << 4U));
}

// Coalesced BF16 dequant: 1 thread per uint32_t (8 nibbles -> 1 uint4 = 16B store).
// Launch with grid = (n_groups * 8 + 255) / 256, block = 256.
__global__ void dequant_iu4_g64_soa_to_bf16_kernel(const std::uint8_t *__restrict__ packed,
                                                   const std::uint16_t *__restrict__ scales,
                                                   std::uint16_t *__restrict__ dst,
                                                   size_t n_groups) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_groups * 8U) return;
    const size_t g = i >> 3U;
    const float d = strix::core::onfly::f16_bits_to_f32(scales[g]);
    const std::uint32_t w = reinterpret_cast<const std::uint32_t *>(packed)[i];
    auto q2b = [&](unsigned shift) -> std::uint32_t {
        const unsigned lo = (w >> shift) & 15U;
        const unsigned hi = (w >> (shift + 4U)) & 15U;
        const float q0 = float(lo < 8U ? int(lo) : int(lo) - 16);
        const float q1 = float(hi < 8U ? int(hi) : int(hi) - 16);
        return std::uint32_t(f32_to_bf16_rne(d * q0)) |
               (std::uint32_t(f32_to_bf16_rne(d * q1)) << 16U);
    };
    const uint4 out = make_uint4(q2b(0U), q2b(8U), q2b(16U), q2b(24U));
    reinterpret_cast<uint4 *>(dst)[i] = out;
}

__device__ __forceinline__ float dot_i8x4_f4(std::uint32_t packed, float4 xv) {
    const float w0 = float(static_cast<std::int8_t>(packed));
    const float w1 = float(static_cast<std::int8_t>(packed >> 8U));
    const float w2 = float(static_cast<std::int8_t>(packed >> 16U));
    const float w3 = float(static_cast<std::int8_t>(packed >> 24U));
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
}

// Decode 4 signed int8 weights once into float4 (fast register reuse across BM tokens)
__device__ __forceinline__ float4 decode_i8x4(std::uint32_t packed) {
    return make_float4(
        float(static_cast<std::int8_t>(packed)),
        float(static_cast<std::int8_t>(packed >> 8U)),
        float(static_cast<std::int8_t>(packed >> 16U)),
        float(static_cast<std::int8_t>(packed >> 24U)));
}

// Fast branchless signed 4-bit decode using arithmetic shift: (int(u << s)) >> 28
// 8 nibbles -> 2 float4s (hoisted outside BM loop!)
__device__ __forceinline__ void decode_i4x8(std::uint32_t packed, float4 &wa, float4 &wb) {
    const int p = static_cast<int>(packed);
    wa = make_float4(
        float((p << 28) >> 28),
        float((p << 24) >> 28),
        float((p << 20) >> 28),
        float((p << 16) >> 28));
    wb = make_float4(
        float((p << 12) >> 28),
        float((p << 8) >> 28),
        float((p << 4) >> 28),
        float(p >> 28));
}

__device__ __forceinline__ float dot_f4_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Fast Wave32 NT SoA Q8_0 GEMV/GEMM (BM = 1..4). Reads 16 int8 weights per uint4 NT load!
// Streams one uint32_t (4 int8s) at a time to keep VGPR pressure tiny.
template <int RPB = 4, int BM = 1>
__global__ void matmat_q8_0_soa_hip_kernel(const std::uint8_t *__restrict__ W, const float *__restrict__ X,
                                           float *__restrict__ Y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const unsigned n_blocks = k >> 5;
    const unsigned n16 = k >> 4;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + size_t(rows) * k) + size_t(r) * n_blocks;
    float sum[BM]{};
    auto do_step = [&](unsigned jj) {
        const uint4 wv = load_nt_u4(w4 + jj);
        const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
        const unsigned xb = jj << 2U;
        float g[BM]{};
        auto acc_w = [&](std::uint32_t word, unsigned off) {
            const float4 wa = decode_i8x4(word);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k) + off;
                g[m] += dot_f4_f4(wa, __ldg(x4));
            }
        };
        acc_w(wv.x, xb);
        acc_w(wv.y, xb + 1U);
        acc_w(wv.z, xb + 2U);
        acc_w(wv.w, xb + 3U);
#pragma unroll
        for (int m = 0; m < BM; ++m)
            sum[m] = fmaf(d, g[m], sum[m]);
    };
    unsigned j = lane;
    if constexpr (BM == 1) {
        for (; j + 96U < n16; j += 128U) {
            do_step(j); do_step(j + 32U); do_step(j + 64U); do_step(j + 96U);
        }
    } else {
        for (; j + 32U < n16; j += 64U) {
            do_step(j); do_step(j + 32U);
        }
    }
    for (; j < n16; j += 32U) do_step(j);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

// Shared row-group dispatcher for Wave32 NT SoA Q8_0 GEMV/GEMM (BM in {1, 2, 3, 4, 6, 8}).
inline void dispatch_matmat_q8_0_soa_hip(const std::uint8_t *w, const float *X, float *Y,
                                         unsigned T, unsigned k, unsigned rows, float clamp,
                                         hipStream_t stream) {
    const unsigned grid = (rows + 3U) / 4U;
    for (unsigned off = 0U; off < T;) {
        const unsigned rem = T - off;
        const float *xo = X + size_t(off) * k;
        float *yo = Y + size_t(off) * rows;
        if (rem >= 8U) {
            matmat_q8_0_soa_hip_kernel<4, 8><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 8U;
        } else if (rem >= 6U) {
            matmat_q8_0_soa_hip_kernel<4, 6><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 6U;
        } else if (rem >= 4U) {
            matmat_q8_0_soa_hip_kernel<4, 4><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 4U;
        } else if (rem == 3U) {
            matmat_q8_0_soa_hip_kernel<4, 3><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 3U;
        } else if (rem == 2U) {
            matmat_q8_0_soa_hip_kernel<4, 2><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 2U;
        } else {
            matmat_q8_0_soa_hip_kernel<4, 1><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 1U;
        }
    }
}

// Fast Wave32 NT SoA IU4 g64 GEMV/GEMM (BM in {1, 2, 3, 4, 6, 8}). Reads 32 int4 weights per uint4 NT load!
// Processes one uint32_t (8 nibbles = 2 float4s) at a time to keep VGPR pressure tiny (no spills on BM=2..4!).
// Multiplies FP16 group scale ONCE per uint4 per token.
template <int RPB = 4, int BM = 1>
__global__ void matmat_iu4_g64_soa_hip_kernel(const std::uint8_t *__restrict__ W, const float *__restrict__ X,
                                              float *__restrict__ Y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const unsigned n_groups = k >> 6;
    const unsigned n32 = k >> 5;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
    float sum[BM]{};
    if constexpr (BM >= 6) {
        for (unsigned jj = lane; jj < n32; jj += 32U) {
            const uint4 wv = load_nt_u4(w4 + jj);
            const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
            const unsigned xb = jj << 3U;
            float4 wa[4], wb[4];
            decode_i4x8(wv.x, wa[0], wb[0]);
            decode_i4x8(wv.y, wa[1], wb[1]);
            decode_i4x8(wv.z, wa[2], wb[2]);
            decode_i4x8(wv.w, wa[3], wb[3]);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                float g = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned off = xb + (w << 1U);
                    g += dot_f4_f4(wa[w], __ldg(x4 + off)) + dot_f4_f4(wb[w], __ldg(x4 + off + 1U));
                }
                sum[m] = fmaf(d, g, sum[m]);
            }
        }
    } else {
    auto do_step = [&](unsigned jj) {
        const uint4 wv = load_nt_u4(w4 + jj);
        const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
        const unsigned xb = jj << 3U;
        float g[BM]{};
        auto acc_word = [&](std::uint32_t word, unsigned xbase) {
            float4 wa, wb;
            decode_i4x8(word, wa, wb);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k) + xbase;
                g[m] += dot_f4_f4(wa, __ldg(x4)) + dot_f4_f4(wb, __ldg(x4 + 1U));
            }
        };
        acc_word(wv.x, xb);
        acc_word(wv.y, xb + 2U);
        acc_word(wv.z, xb + 4U);
        acc_word(wv.w, xb + 6U);
#pragma unroll
        for (int m = 0; m < BM; ++m)
            sum[m] = fmaf(d, g[m], sum[m]);
    };
    unsigned j = lane;
    if constexpr (BM == 1) {
        for (; j + 96U < n32; j += 128U) {
            do_step(j); do_step(j + 32U); do_step(j + 64U); do_step(j + 96U);
        }
    } else {
        for (; j + 32U < n32; j += 64U) {
            do_step(j); do_step(j + 32U);
        }
    }
    for (; j < n32; j += 32U) do_step(j);
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

// Shared row-group dispatcher for Wave32 NT SoA IU4 g64 GEMV/GEMM (BM in {1, 2, 3, 4, 6, 8}).
inline void dispatch_matmat_iu4_g64_soa_hip(const std::uint8_t *w, const float *X, float *Y,
                                            unsigned T, unsigned k, unsigned rows, float clamp,
                                            hipStream_t stream) {
    const unsigned grid = (rows + 3U) / 4U;
    for (unsigned off = 0U; off < T;) {
        const unsigned rem = T - off;
        const float *xo = X + size_t(off) * k;
        float *yo = Y + size_t(off) * rows;
        if (rem >= 8U) {
            matmat_iu4_g64_soa_hip_kernel<4, 8><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 8U;
        } else if (rem >= 6U) {
            matmat_iu4_g64_soa_hip_kernel<4, 6><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 6U;
        } else if (rem >= 4U) {
            matmat_iu4_g64_soa_hip_kernel<4, 4><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 4U;
        } else if (rem == 3U) {
            matmat_iu4_g64_soa_hip_kernel<4, 3><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 3U;
        } else if (rem == 2U) {
            matmat_iu4_g64_soa_hip_kernel<4, 2><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 2U;
        } else {
            matmat_iu4_g64_soa_hip_kernel<4, 1><<<grid, 128, 0, stream>>>(w, xo, yo, k, rows, clamp);
            off += 1U;
        }
    }
}

// Shared low-VGPR Wave32 NT uint4 + arithmetic-shift nibble decode row dot for IU4_G64_SOA.
template <int BM>
__device__ __forceinline__ void iu4_g64_soa_row_dot_hip(
    const std::uint8_t *__restrict__ W, const float *__restrict__ X,
    unsigned r, unsigned rows, unsigned k, unsigned lane, float (&sum)[BM]) {
    const unsigned n_groups = k >> 6;
    const unsigned n32 = k >> 5;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
    if constexpr (BM >= 6) {
        for (unsigned jj = lane; jj < n32; jj += 32U) {
            const uint4 wv = load_nt_u4(w4 + jj);
            const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
            const unsigned xb = jj << 3U;
            float4 wa[4], wb[4];
            decode_i4x8(wv.x, wa[0], wb[0]);
            decode_i4x8(wv.y, wa[1], wb[1]);
            decode_i4x8(wv.z, wa[2], wb[2]);
            decode_i4x8(wv.w, wa[3], wb[3]);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                float g = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned off = xb + (w << 1U);
                    g += dot_f4_f4(wa[w], __ldg(x4 + off)) + dot_f4_f4(wb[w], __ldg(x4 + off + 1U));
                }
                sum[m] = fmaf(d, g, sum[m]);
            }
        }
        return;
    }
    auto do_step = [&](unsigned jj) {
        const uint4 wv = load_nt_u4(w4 + jj);
        const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
        const unsigned xb = jj << 3U;
        float g[BM]{};
        auto acc_word = [&](std::uint32_t word, unsigned xbase) {
            float4 wa, wb;
            decode_i4x8(word, wa, wb);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k) + xbase;
                g[m] += dot_f4_f4(wa, __ldg(x4)) + dot_f4_f4(wb, __ldg(x4 + 1U));
            }
        };
        acc_word(wv.x, xb);
        acc_word(wv.y, xb + 2U);
        acc_word(wv.z, xb + 4U);
        acc_word(wv.w, xb + 6U);
#pragma unroll
        for (int m = 0; m < BM; ++m)
            sum[m] = fmaf(d, g[m], sum[m]);
    };
    unsigned j = lane;
    if constexpr (BM == 1) {
        for (; j + 96U < n32; j += 128U) {
            do_step(j); do_step(j + 32U); do_step(j + 64U); do_step(j + 96U);
        }
    } else {
        for (; j + 32U < n32; j += 64U) {
            do_step(j); do_step(j + 32U);
        }
    }
    for (; j < n32; j += 32U) do_step(j);
}

// Fused 6-matrix GDP projection in IU4_G64_SOA (1 launch instead of 6! BM = 1..4).
// Reuses the same low-VGPR Wave32 NT uint4 + arithmetic-shift nibble decode as output_head (238 GB/s).
template <int RPB = 4, int BM = 1>
__global__ void matmat_iu4_g64_soa_gdp6_hip_kernel(
    const std::uint8_t *__restrict__ Wq, float *__restrict__ Yq, unsigned rq,
    const std::uint8_t *__restrict__ Wk, float *__restrict__ Yk, unsigned rk,
    const std::uint8_t *__restrict__ Wv, float *__restrict__ Yv, unsigned rv,
    const std::uint8_t *__restrict__ Wb, float *__restrict__ Yb, unsigned rb,
    const std::uint8_t *__restrict__ Wa, float *__restrict__ Ya, unsigned ra,
    const std::uint8_t *__restrict__ Wg, float *__restrict__ Yg, unsigned rg,
    const float *__restrict__ X, unsigned k) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    if (r < rq) { W = Wq; Y = Yq; rows = rq; }
    else if ((r -= rq) < rk) { W = Wk; Y = Yk; rows = rk; }
    else if ((r -= rk) < rv) { W = Wv; Y = Yv; rows = rv; }
    else if ((r -= rv) < rb) { W = Wb; Y = Yb; rows = rb; }
    else if ((r -= rb) < ra) { W = Wa; Y = Ya; rows = ra; }
    else if ((r -= ra) < rg) { W = Wg; Y = Yg; rows = rg; }
    else return;
    float sum[BM]{};
    iu4_g64_soa_row_dot_hip<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

// Fused 4-matrix Attention projection in IU4_G64_SOA (1 launch instead of 4! BM = 1..4).
template <int RPB = 8, int BM = 1>
__global__ void matmat_iu4_g64_soa_attn4_hip_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const std::uint8_t *__restrict__ W2, float *__restrict__ Y2, unsigned R2,
    const std::uint8_t *__restrict__ W3, float *__restrict__ Y3, unsigned R3,
    const float *__restrict__ X, unsigned k) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else if ((r -= R1) < R2) { W = W2; Y = Y2; rows = R2; }
    else if ((r -= R2) < R3) { W = W3; Y = Y3; rows = R3; }
    else return;
    float sum[BM]{};
    iu4_g64_soa_row_dot_hip<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

// Fused 2-matrix MoE gate_inp + latent_down projection in IU4_G64_SOA (1 launch instead of 2! BM = 1..4).
template <int RPB = 8, int BM = 1>
__global__ void matmat_iu4_g64_soa_pair_hip_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const float *__restrict__ X, unsigned k) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else return;
    float sum[BM]{};
    iu4_g64_soa_row_dot_hip<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}
#else
// ---------------------------------------------------------------------------
// CUDA (sm_120a) in-memory Q8_0_SOA / IU4_G64_SOA converters & fast kernels
// ---------------------------------------------------------------------------
using ::strix::cuda::core::dense::cuda_f16_bits_to_f32;

__device__ __forceinline__ std::uint16_t cuda_f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float cuda_dot_f4_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

using ::strix::cuda::core::dense::cuda_decode_i8x4;

__device__ __forceinline__ void cuda_decode_i4x8(std::uint32_t packed, float4 &wa, float4 &wb) {
    // Bit-exact magic-bias LOP3 + FFMA: map signed [-8,7] -> unsigned [0,15] via XOR 8,
    // place into FP32 mantissa at 2^23 (0x4B000000), scale & subtract bias (zero I2F!).
    const std::uint32_t u = packed ^ 0x88888888U;
    constexpr std::uint32_t kBase = 0x4B000000U;
    wa.x = __uint_as_float((u & 0x0000000FU) | kBase) - 8388616.0f;
    wa.y = __fmaf_rn(__uint_as_float((u & 0x000000F0U) | kBase), 1.0f / 16.0f, -524296.0f);
    wa.z = __fmaf_rn(__uint_as_float((u & 0x00000F00U) | kBase), 1.0f / 256.0f, -32776.0f);
    wa.w = __fmaf_rn(__uint_as_float((u & 0x0000F000U) | kBase), 1.0f / 4096.0f, -2056.0f);
    const std::uint32_t uh = u >> 16U;
    wb.x = __uint_as_float((uh & 0x0000000FU) | kBase) - 8388616.0f;
    wb.y = __fmaf_rn(__uint_as_float((uh & 0x000000F0U) | kBase), 1.0f / 16.0f, -524296.0f);
    wb.z = __fmaf_rn(__uint_as_float((uh & 0x00000F00U) | kBase), 1.0f / 256.0f, -32776.0f);
    wb.w = __fmaf_rn(__uint_as_float((uh & 0x0000F000U) | kBase), 1.0f / 4096.0f, -2056.0f);
}

// In-memory BF16 -> 16B-aligned SoA Q8_0: int8 codes[rows*k] followed by fp16 scales[rows*(k/32)]
__global__ void bf16_to_q8_0_soa_cuda_kernel(const std::uint16_t *__restrict__ src,
                                             std::int8_t *__restrict__ codes,
                                             std::uint16_t *__restrict__ scales,
                                             size_t n_blocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    float x[32];
    float amax = 0.f;
    const std::uint16_t *w = src + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j) {
        const float v = bf16_to_f32(w[j]);
        x[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float d = amax / 127.0f;
    const float id = (d != 0.f) ? (1.0f / d) : 0.f;
    scales[b] = cuda_f32_to_f16_bits(d);
    std::int8_t *out = codes + b * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j) {
        int q = int(roundf(x[j] * id));
        q = max(-127, min(127, q));
        out[j] = static_cast<std::int8_t>(q);
    }
}

// In-memory BF16 -> 16B-aligned SoA IU4 g64: packed nibbles[rows*(k/2)] followed by fp16 scales[rows*(k/64)]
// Full [-8, 7] asymmetric-optimal range (mirrors core::iu4_scale_rule_fast_full).
__global__ void bf16_to_iu4_g64_soa_cuda_kernel(const std::uint16_t *__restrict__ src,
                                                std::uint8_t *__restrict__ packed,
                                                std::uint16_t *__restrict__ scales,
                                                size_t n_groups) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    float w[64];
    float pos = 0.f, neg = 0.f;
    const std::uint16_t *s = src + g * 64U;
#pragma unroll
    for (unsigned j = 0; j < 64U; ++j) {
        const float v = bf16_to_f32(s[j]);
        w[j] = v;
        if (v > pos) pos = v;
        if (-v > neg) neg = -v;
    }
    const float sp = pos / 7.0f;
    const float sn = neg / 8.0f;
    float scale = fmaxf(sp, sn);
    if (scale == 0.f) scale = 1.0f;
    else if (scale < 0x1p-24f) scale = 0x1p-24f;
    const std::uint16_t hb = cuda_f32_to_f16_bits(scale);
    scales[g] = hb;
    const float inv = 1.0f / cuda_f16_bits_to_f32(hb);
    std::uint8_t *out = packed + g * 32U;
#pragma unroll
    for (unsigned j = 0; j < 32U; ++j) {
        int q0 = __float2int_rn(w[2U * j] * inv);
        int q1 = __float2int_rn(w[2U * j + 1U] * inv);
        q0 = max(-8, min(7, q0));
        q1 = max(-8, min(7, q1));
        out[j] = static_cast<std::uint8_t>((unsigned(q0) & 15U) | ((unsigned(q1) & 15U) << 4U));
    }
}

// 8 threads per 64-weight IU4 group: each thread reads 8 nibbles (uint32_t) and stores 8 BF16 (uint4) coalesced.
__global__ void dequant_iu4_g64_soa_to_bf16_cuda_kernel(const std::uint8_t *__restrict__ packed,
                                                        const std::uint16_t *__restrict__ scales,
                                                        std::uint16_t *__restrict__ dst,
                                                        size_t n_groups) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t g = tid >> 3U;
    if (g >= n_groups) return;
    const float d = cuda_f16_bits_to_f32(__ldg(scales + g));
    const std::uint32_t word = __ldg(reinterpret_cast<const std::uint32_t *>(packed) + tid);
    float4 fa, fb;
    cuda_decode_i4x8(word, fa, fb);
    uint4 ov;
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(d * fa.x, d * fa.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(d * fa.z, d * fa.w));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(d * fb.x, d * fb.y));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(d * fb.z, d * fb.w));
    ov.x = *reinterpret_cast<const std::uint32_t *>(&b0);
    ov.y = *reinterpret_cast<const std::uint32_t *>(&b1);
    ov.z = *reinterpret_cast<const std::uint32_t *>(&b2);
    ov.w = *reinterpret_cast<const std::uint32_t *>(&b3);
    reinterpret_cast<uint4 *>(dst)[tid] = ov;
}

// Helper: compute dot product of one Q8_0_SOA row against BM tokens
template <int BM>
__device__ __forceinline__ void q8_0_soa_row_dot(const std::uint8_t *__restrict__ W,
                                                 const float *__restrict__ X,
                                                 unsigned r, unsigned rows, unsigned k,
                                                 unsigned lane, float sum[BM]) {
    const unsigned n_blocks = k >> 5;
    const unsigned n16 = k >> 4;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + size_t(rows) * k) + size_t(r) * n_blocks;
    auto do_step = [&](unsigned jj) {
        const uint4 wv = __ldg(w4 + jj);
        const float d = cuda_f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
        const unsigned xb = jj << 2U;
        float g[BM]{};
        auto acc_w = [&](std::uint32_t word, unsigned off) {
            const float4 wa = cuda_decode_i8x4(word);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k) + off;
                g[m] += cuda_dot_f4_f4(wa, __ldg(x4));
            }
        };
        acc_w(wv.x, xb);
        acc_w(wv.y, xb + 1U);
        acc_w(wv.z, xb + 2U);
        acc_w(wv.w, xb + 3U);
#pragma unroll
        for (int m = 0; m < BM; ++m)
            sum[m] = fmaf(d, g[m], sum[m]);
    };
    unsigned j = lane;
    if constexpr (BM == 1) {
        for (; j + 96U < n16; j += 128U) {
            do_step(j); do_step(j + 32U); do_step(j + 64U); do_step(j + 96U);
        }
    } else {
        for (; j + 32U < n16; j += 64U) {
            do_step(j); do_step(j + 32U);
        }
    }
    for (; j < n16; j += 32U) do_step(j);
}

// Helper: compute dot product of one IU4_G64_SOA row against BM tokens
template <int BM>
__device__ __forceinline__ void iu4_g64_soa_row_dot(const std::uint8_t *__restrict__ W,
                                                    const float *__restrict__ X,
                                                    unsigned r, unsigned rows, unsigned k,
                                                    unsigned lane, float sum[BM]) {
    const unsigned n_groups = k >> 6;
    const unsigned n32 = k >> 5;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
    auto do_step = [&](unsigned jj) {
        const uint4 wv = __ldg(w4 + jj);
        const float d = cuda_f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
        const unsigned xb = jj << 3U;
        float g[BM]{};
        auto acc_word = [&](std::uint32_t word, unsigned xbase) {
            float4 wa, wb;
            cuda_decode_i4x8(word, wa, wb);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k) + xbase;
                g[m] += cuda_dot_f4_f4(wa, __ldg(x4)) + cuda_dot_f4_f4(wb, __ldg(x4 + 1U));
            }
        };
        acc_word(wv.x, xb);
        acc_word(wv.y, xb + 2U);
        acc_word(wv.z, xb + 4U);
        acc_word(wv.w, xb + 6U);
#pragma unroll
        for (int m = 0; m < BM; ++m)
            sum[m] = fmaf(d, g[m], sum[m]);
    };
    unsigned j = lane;
    if constexpr (BM == 1) {
        for (; j + 96U < n32; j += 128U) {
            do_step(j); do_step(j + 32U); do_step(j + 64U); do_step(j + 96U);
        }
    } else {
        for (; j + 32U < n32; j += 64U) {
            do_step(j); do_step(j + 32U);
        }
    }
    for (; j < n32; j += 32U) do_step(j);
}

template <int RPB = 4, int BM = 1>
__global__ void matmat_q8_0_soa_cuda_kernel(const std::uint8_t *__restrict__ W, const float *__restrict__ X,
                                            float *__restrict__ Y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    float sum[BM]{};
    q8_0_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

// Fast Blackwell HFMA2 X-staging helper (zero extra launch, 100% CUDA Graph compatible)
__host__ __device__ __forceinline__ unsigned iu4_h2_smem_bytes(unsigned bm, unsigned k) {
    // 17 __half2s per 32-weight block (gcd(17, 32) == 1) eliminates 16-way smem bank conflicts!
    if ((k & 31U) != 0U) return 0U;
    const size_t b = size_t(bm) * size_t(k >> 5U) * 17U * sizeof(__half2);
    return (b <= 65536U) ? unsigned(b) : 0U;
}

struct CudaDynSmemKey {
    int device_id;
    const void *fn;
    bool operator==(const CudaDynSmemKey &other) const noexcept {
        return device_id == other.device_id && fn == other.fn;
    }
};

struct CudaDynSmemKeyHash {
    std::size_t operator()(const CudaDynSmemKey &k) const noexcept {
        const std::size_t h1 = std::hash<int>{}(k.device_id);
        const std::size_t h2 = std::hash<const void *>{}(k.fn);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6U) + (h1 >> 2U));
    }
};

struct CudaDynSmemCache {
    std::mutex mu;
    std::unordered_map<CudaDynSmemKey, unsigned, CudaDynSmemKeyHash> configured;
};

inline CudaDynSmemCache &cuda_dyn_smem_cache() {
    static CudaDynSmemCache cache;
    return cache;
}

inline std::unordered_map<CudaDynSmemKey, unsigned, CudaDynSmemKeyHash> &cuda_dyn_smem_tls_cache() {
    static thread_local std::unordered_map<CudaDynSmemKey, unsigned, CudaDynSmemKeyHash> tls;
    return tls;
}

template <typename KernelFn>
inline void ensure_cuda_dyn_smem(KernelFn fn, unsigned bytes) {
    if (bytes <= 49152U) return;
    int device_id = 0;
    gpu::check(cudaGetDevice(&device_id));
    const CudaDynSmemKey key{device_id, reinterpret_cast<const void *>(fn)};
    auto &tls = cuda_dyn_smem_tls_cache();
    if (const auto it = tls.find(key); it != tls.end() && bytes <= it->second) {
        return;
    }
    auto &shared = cuda_dyn_smem_cache();
    std::lock_guard<std::mutex> lock(shared.mu);
    unsigned &configured = shared.configured[key];
    if (bytes > configured) {
        const int need = int((bytes + 4095U) & ~4095U);
        gpu::check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, need));
        configured = unsigned(need);
    }
    tls[key] = configured;
}

template <int BM>
__device__ __forceinline__ void cuda_load_x_to_half_smem(const float *__restrict__ X,
                                                         __half *__restrict__ s_xh,
                                                         unsigned k) {
    const unsigned n32 = k >> 5U;
    const unsigned k2p = n32 * 17U;
    const unsigned row_pairs = n32 << 4U;
    __half2 *s2 = reinterpret_cast<__half2 *>(s_xh);
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        const float *Xm = X + size_t(m) * k;
        __half2 *sm = s2 + size_t(m) * k2p;
        for (unsigned rem = threadIdx.x; rem < row_pairs; rem += blockDim.x) {
            const unsigned j = rem >> 4U;
            const unsigned t = rem & 15U;
            const float2 v = __ldg(reinterpret_cast<const float2 *>(Xm + (j << 5U) + (t << 1U)));
            sm[j * 17U + t] = __float22half2_rn(v);
        }
    }
    __syncthreads();
}

// Fast IU4_G64_SOA dot product using LOP3 + HFMA2 (1,609.8 GB/s on sm_120a, 93.9% of HW read ceiling!)
template <int BM>
__device__ __forceinline__ void iu4_g64_soa_row_dot_h2(const std::uint8_t *__restrict__ W,
                                                       const __half *__restrict__ s_xh,
                                                       unsigned r, unsigned rows, unsigned k,
                                                       unsigned lane, float sum[BM]) {
    const unsigned n_groups = k >> 6U;
    const unsigned n32 = k >> 5U;
    const unsigned k2 = n32 * 17U;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
    const __half2 *s2_base = reinterpret_cast<const __half2 *>(s_xh);
    const __half2 bias = __float2half2_rn(-1032.0f);
    for (unsigned j = lane; j < n32; j += 32U) {
        const uint4 wv = __ldg(w4 + j);
        const float d = cuda_f16_bits_to_f32(__ldg(sc + (j >> 1U)));
        const unsigned xb = j * 17U;
        __half2 acc[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = __float2half2_rn(0.f);
        auto do_word = [&](std::uint32_t word, unsigned off) {
            const std::uint32_t u = word ^ 0x88888888U;
            const std::uint32_t p0 = ((u & 0x0000000FU) | ((u << 12U) & 0x000F0000U)) | 0x64006400U;
            const std::uint32_t p1 = (((u >> 8U) & 0x0000000FU) | ((u << 4U) & 0x000F0000U)) | 0x64006400U;
            const std::uint32_t p2 = (((u >> 16U) & 0x0000000FU) | ((u >> 4U) & 0x000F0000U)) | 0x64006400U;
            const std::uint32_t p3 = (((u >> 24U) & 0x0000000FU) | ((u >> 12U) & 0x000F0000U)) | 0x64006400U;
            const __half2 w0 = __hadd2(*reinterpret_cast<const __half2 *>(&p0), bias);
            const __half2 w1 = __hadd2(*reinterpret_cast<const __half2 *>(&p1), bias);
            const __half2 w2 = __hadd2(*reinterpret_cast<const __half2 *>(&p2), bias);
            const __half2 w3 = __hadd2(*reinterpret_cast<const __half2 *>(&p3), bias);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const __half2 *sx = s2_base + size_t(m) * k2 + off;
                acc[m] = __hfma2(w0, sx[0], acc[m]);
                acc[m] = __hfma2(w1, sx[1], acc[m]);
                acc[m] = __hfma2(w2, sx[2], acc[m]);
                acc[m] = __hfma2(w3, sx[3], acc[m]);
            }
        };
        do_word(wv.x, xb + 0U);
        do_word(wv.y, xb + 4U);
        do_word(wv.z, xb + 8U);
        do_word(wv.w, xb + 12U);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float2 af = __half22float2(acc[m]);
            sum[m] = fmaf(d, af.x + af.y, sum[m]);
        }
    }
}

template <int BM, int CHUNK_N32 = 32>
__device__ __forceinline__ void cuda_load_x_tile_to_half_smem(const float *__restrict__ X,
                                                               __half2 *__restrict__ s2,
                                                               unsigned k, unsigned j0, unsigned tile_n32) {
    constexpr unsigned kTileK2 = unsigned(CHUNK_N32) * 17U;
    const unsigned tile_elems = tile_n32 * 16U;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float *xm = X + size_t(m) * k;
        __half2 *dst = s2 + size_t(m) * kTileK2;
        for (unsigned idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            const unsigned jj = idx >> 4U;
            const unsigned t = idx & 15U;
            const float2 v = __ldg(reinterpret_cast<const float2 *>(xm + ((j0 + jj) << 5U) + (t << 1U)));
            dst[jj * 17U + t] = __float22half2_rn(v);
        }
    }
    __syncthreads();
}

template <int BM, int CHUNK_N32 = 32>
__device__ __forceinline__ void iu4_g64_soa_row_dot_h2_ktiled(const std::uint8_t *__restrict__ W,
                                                              const float *__restrict__ X,
                                                              __half2 *__restrict__ s2,
                                                              unsigned r, unsigned rows, unsigned k,
                                                              bool active, unsigned lane, float sum[BM]) {
    constexpr unsigned kTileK2 = unsigned(CHUNK_N32) * 17U;
    const unsigned n_groups = k >> 6U;
    const unsigned n32 = k >> 5U;
    const size_t packed_total = size_t(rows) * (k >> 1U);
    const uint4 *w4 = active ? reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U)) : nullptr;
    const std::uint16_t *sc = active ? (reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups) : nullptr;
    const __half2 bias = __float2half2_rn(-1032.0f);
    for (unsigned j0 = 0; j0 < n32; j0 += unsigned(CHUNK_N32)) {
        const unsigned tile_n32 = min(unsigned(CHUNK_N32), n32 - j0);
        cuda_load_x_tile_to_half_smem<BM, CHUNK_N32>(X, s2, k, j0, tile_n32);
        if (active) {
            for (unsigned jj = lane; jj < tile_n32; jj += 32U) {
                const unsigned j = j0 + jj;
                const uint4 wv = __ldg(w4 + j);
                const float d = cuda_f16_bits_to_f32(__ldg(sc + (j >> 1U)));
                const unsigned xb = jj * 17U;
                __half2 acc[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) acc[m] = __float2half2_rn(0.f);
                auto do_word = [&](std::uint32_t word, unsigned off) {
                    const std::uint32_t u = word ^ 0x88888888U;
                    const std::uint32_t p0 = ((u & 0x0000000FU) | ((u << 12U) & 0x000F0000U)) | 0x64006400U;
                    const std::uint32_t p1 = (((u >> 8U) & 0x0000000FU) | ((u << 4U) & 0x000F0000U)) | 0x64006400U;
                    const std::uint32_t p2 = (((u >> 16U) & 0x0000000FU) | ((u >> 4U) & 0x000F0000U)) | 0x64006400U;
                    const std::uint32_t p3 = (((u >> 24U) & 0x0000000FU) | ((u >> 12U) & 0x000F0000U)) | 0x64006400U;
                    const __half2 w0 = __hadd2(*reinterpret_cast<const __half2 *>(&p0), bias);
                    const __half2 w1 = __hadd2(*reinterpret_cast<const __half2 *>(&p1), bias);
                    const __half2 w2 = __hadd2(*reinterpret_cast<const __half2 *>(&p2), bias);
                    const __half2 w3 = __hadd2(*reinterpret_cast<const __half2 *>(&p3), bias);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        const __half2 *sx = s2 + size_t(m) * kTileK2 + off;
                        acc[m] = __hfma2(w0, sx[0], acc[m]);
                        acc[m] = __hfma2(w1, sx[1], acc[m]);
                        acc[m] = __hfma2(w2, sx[2], acc[m]);
                        acc[m] = __hfma2(w3, sx[3], acc[m]);
                    }
                };
                do_word(wv.x, xb + 0U);
                do_word(wv.y, xb + 4U);
                do_word(wv.z, xb + 8U);
                do_word(wv.w, xb + 12U);
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const float2 af = __half22float2(acc[m]);
                    sum[m] = fmaf(d, af.x + af.y, sum[m]);
                }
            }
        }
        if (j0 + unsigned(CHUNK_N32) < n32) __syncthreads();
    }
}

template <int RPB = 16, int BM = 8, int CHUNK_N32 = 32>
__global__ void matmat_iu4_g64_soa_ktiled_cuda_kernel(const std::uint8_t *__restrict__ W,
                                                      const float *__restrict__ X,
                                                      float *__restrict__ Y,
                                                      unsigned k, unsigned rows, float clamp) {
    extern __shared__ __half2 s2_dyn[];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    const bool active = (r < rows);
    float sum[BM]{};
    iu4_g64_soa_row_dot_h2_ktiled<BM, CHUNK_N32>(W, X, s2_dyn, r, rows, k, active, lane, sum);
    if (!active) return;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

template <int RPB = 16, int BM = 8, int CHUNK_N32 = 32>
__global__ void matmat_soa_gdp6_iu4_ktiled_cuda_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const std::uint8_t *__restrict__ W2, float *__restrict__ Y2, unsigned R2,
    const std::uint8_t *__restrict__ W3, float *__restrict__ Y3, unsigned R3,
    const std::uint8_t *__restrict__ W4, float *__restrict__ Y4, unsigned R4,
    const std::uint8_t *__restrict__ W5, float *__restrict__ Y5, unsigned R5,
    const float *__restrict__ X, unsigned k) {
    extern __shared__ __half2 s2_dyn[];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    bool active = true;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else if ((r -= R1) < R2) { W = W2; Y = Y2; rows = R2; }
    else if ((r -= R2) < R3) { W = W3; Y = Y3; rows = R3; }
    else if ((r -= R3) < R4) { W = W4; Y = Y4; rows = R4; }
    else if ((r -= R4) < R5) { W = W5; Y = Y5; rows = R5; }
    else active = false;
    float sum[BM]{};
    iu4_g64_soa_row_dot_h2_ktiled<BM, CHUNK_N32>(W, X, s2_dyn, r, rows, k, active, lane, sum);
    if (!active) return;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

template <int RPB = 16, int BM = 8, int CHUNK_N32 = 32>
__global__ void matmat_soa_attn4_iu4_ktiled_cuda_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const std::uint8_t *__restrict__ W2, float *__restrict__ Y2, unsigned R2,
    const std::uint8_t *__restrict__ W3, float *__restrict__ Y3, unsigned R3,
    const float *__restrict__ X, unsigned k) {
    extern __shared__ __half2 s2_dyn[];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    bool active = true;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else if ((r -= R1) < R2) { W = W2; Y = Y2; rows = R2; }
    else if ((r -= R2) < R3) { W = W3; Y = Y3; rows = R3; }
    else active = false;
    float sum[BM]{};
    iu4_g64_soa_row_dot_h2_ktiled<BM, CHUNK_N32>(W, X, s2_dyn, r, rows, k, active, lane, sum);
    if (!active) return;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

template <int RPB = 8, int BM = 8, int CHUNK_N32 = 32>
__global__ void matmat_soa_pair_iu4_ktiled_cuda_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const float *__restrict__ X, unsigned k) {
    extern __shared__ __half2 s2_dyn[];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    bool active = true;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else active = false;
    float sum[BM]{};
    iu4_g64_soa_row_dot_h2_ktiled<BM, CHUNK_N32>(W, X, s2_dyn, r, rows, k, active, lane, sum);
    if (!active) return;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

template <int RPB = 4, int BM = 1>
__global__ void matmat_iu4_g64_soa_cuda_kernel(const std::uint8_t *__restrict__ W, const float *__restrict__ X,
                                               float *__restrict__ Y, unsigned k, unsigned rows, float clamp) {
    extern __shared__ __half s_xh[];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    const bool use_h2 = (iu4_h2_smem_bytes(BM, k) > 0U);
    if (use_h2) cuda_load_x_to_half_smem<BM>(X, s_xh, k);
    if (r >= rows) return;
    float sum[BM]{};
    if (use_h2) iu4_g64_soa_row_dot_h2<BM>(W, s_xh, r, rows, k, lane, sum);
    else iu4_g64_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

// Fused multi-matrix SoA GEMV/GEMM kernels (Q8_0_SOA and IU4_G64_SOA)
template <bool IsIU4, int RPB = 4, int BM = 1>
__global__ void matmat_soa_gdp6_cuda_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const std::uint8_t *__restrict__ W2, float *__restrict__ Y2, unsigned R2,
    const std::uint8_t *__restrict__ W3, float *__restrict__ Y3, unsigned R3,
    const std::uint8_t *__restrict__ W4, float *__restrict__ Y4, unsigned R4,
    const std::uint8_t *__restrict__ W5, float *__restrict__ Y5, unsigned R5,
    const float *__restrict__ X, unsigned k) {
    extern __shared__ __half s_xh[];
    const bool use_h2 = IsIU4 && (iu4_h2_smem_bytes(BM, k) > 0U);
    if constexpr (IsIU4) {
        if (use_h2) cuda_load_x_to_half_smem<BM>(X, s_xh, k);
    }
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else if ((r -= R1) < R2) { W = W2; Y = Y2; rows = R2; }
    else if ((r -= R2) < R3) { W = W3; Y = Y3; rows = R3; }
    else if ((r -= R3) < R4) { W = W4; Y = Y4; rows = R4; }
    else if ((r -= R4) < R5) { W = W5; Y = Y5; rows = R5; }
    else return;
    float sum[BM]{};
    if constexpr (IsIU4) {
        if (use_h2) iu4_g64_soa_row_dot_h2<BM>(W, s_xh, r, rows, k, lane, sum);
        else iu4_g64_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
    } else q8_0_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

template <bool IsIU4, int RPB = 4, int BM = 1>
__global__ void matmat_soa_attn4_cuda_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const std::uint8_t *__restrict__ W2, float *__restrict__ Y2, unsigned R2,
    const std::uint8_t *__restrict__ W3, float *__restrict__ Y3, unsigned R3,
    const float *__restrict__ X, unsigned k) {
    extern __shared__ __half s_xh[];
    const bool use_h2 = IsIU4 && (iu4_h2_smem_bytes(BM, k) > 0U);
    if constexpr (IsIU4) {
        if (use_h2) cuda_load_x_to_half_smem<BM>(X, s_xh, k);
    }
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else if ((r -= R1) < R2) { W = W2; Y = Y2; rows = R2; }
    else if ((r -= R2) < R3) { W = W3; Y = Y3; rows = R3; }
    else return;
    float sum[BM]{};
    if constexpr (IsIU4) {
        if (use_h2) iu4_g64_soa_row_dot_h2<BM>(W, s_xh, r, rows, k, lane, sum);
        else iu4_g64_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
    } else q8_0_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

template <bool IsIU4, int RPB = 4, int BM = 1>
__global__ void matmat_soa_pair_cuda_kernel(
    const std::uint8_t *__restrict__ W0, float *__restrict__ Y0, unsigned R0,
    const std::uint8_t *__restrict__ W1, float *__restrict__ Y1, unsigned R1,
    const float *__restrict__ X, unsigned k) {
    extern __shared__ __half s_xh[];
    const bool use_h2 = IsIU4 && (iu4_h2_smem_bytes(BM, k) > 0U);
    if constexpr (IsIU4) {
        if (use_h2) cuda_load_x_to_half_smem<BM>(X, s_xh, k);
    }
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint8_t *W = nullptr;
    float *Y = nullptr;
    unsigned rows = 0;
    if (r < R0) { W = W0; Y = Y0; rows = R0; }
    else if ((r -= R0) < R1) { W = W1; Y = Y1; rows = R1; }
    else return;
    float sum[BM]{};
    if constexpr (IsIU4) {
        if (use_h2) iu4_g64_soa_row_dot_h2<BM>(W, s_xh, r, rows, k, lane, sum);
        else iu4_g64_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
    } else q8_0_soa_row_dot<BM>(W, X, r, rows, k, lane, sum);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = v;
    }
}

// Fast single-pass SoA LM head argmax (Q8_0_SOA: 0.80 GiB; IU4_G64_SOA: 0.40 GiB!)
template <bool IsIU4, int RPB = 8, int BM = 1>
__global__ void argmax_soa_batch_partial_cuda_kernel(
    const std::uint8_t *__restrict__ W, const float *__restrict__ X,
    float *__restrict__ part_val, unsigned *__restrict__ part_id,
    unsigned *__restrict__ bad_flag, unsigned k, unsigned vocab, unsigned valid_m = BM) {
    extern __shared__ __half s_xh[];
    __shared__ float s_val[BM][RPB];
    __shared__ unsigned s_id[BM][RPB];
    const bool use_h2 = IsIU4 && (iu4_h2_smem_bytes(BM, k) > 0U);
    if constexpr (IsIU4) {
        if (use_h2) cuda_load_x_to_half_smem<BM>(X, s_xh, k);
    }
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    float bv[BM];
    unsigned bi[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        bv[m] = -sf::u2f(0x7f800000U);
        bi[m] = 0U;
    }
    const unsigned stride = gridDim.x * RPB;
    for (unsigned r = blockIdx.x * RPB + wid; r < vocab; r += stride) {
        float sum[BM]{};
        if constexpr (IsIU4) {
            if (use_h2) iu4_g64_soa_row_dot_h2<BM>(W, s_xh, r, vocab, k, lane, sum);
            else iu4_g64_soa_row_dot<BM>(W, X, r, vocab, k, lane, sum);
        } else q8_0_soa_row_dot<BM>(W, X, r, vocab, k, lane, sum);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float v = warp_sum32(sum[m]);
            if (lane == 0U && (BM != 8 || unsigned(m) < valid_m)) {
                if (!isfinite(v)) atomicExch(bad_flag, 1U);
                else if (v > bv[m] || (v == bv[m] && r < bi[m])) { bv[m] = v; bi[m] = r; }
            }
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            s_val[m][wid] = bv[m];
            s_id[m][wid] = bi[m];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if constexpr (BM == 8) {
                if (unsigned(m) >= valid_m) break;
            }
            float fv = -sf::u2f(0x7f800000U);
            unsigned fi = 0U;
            for (int w = 0; w < RPB; ++w) {
                if (s_val[m][w] > fv || (s_val[m][w] == fv && s_id[m][w] < fi)) {
                    fv = s_val[m][w];
                    fi = s_id[m][w];
                }
            }
            part_val[size_t(m) * gridDim.x + blockIdx.x] = fv;
            part_id[size_t(m) * gridDim.x + blockIdx.x] = fi;
        }
    }
}

__global__ void split_pair_rows_kernel(const float *__restrict__ src,
                                       float *__restrict__ y0, unsigned r0,
                                       float *__restrict__ y1, unsigned r1) {
    const unsigned t = blockIdx.x;
    const unsigned tot = r0 + r1;
    const float *row = src + size_t(t) * tot;
    for (unsigned j = threadIdx.x; j < tot; j += blockDim.x) {
        const float v = row[j];
        if (j < r0) y0[size_t(t) * r0 + j] = v;
        else y1[size_t(t) * r1 + (j - r0)] = v;
    }
}
#endif

__global__ void map_shortlist_id_kernel(unsigned *__restrict__ id,
                                        const std::uint32_t *__restrict__ s2v) {
    if (threadIdx.x == 0U && blockIdx.x == 0U) {
        id[0] = s2v[id[0]];
    }
}

inline size_t tensor_bytes(const std::vector<std::uint64_t> &dims, GgmlType t) {
    size_t n = 1;
    for (auto d : dims) {
        if (!d || n > SIZE_MAX / size_t(d))
            throw std::runtime_error("invalid tensor dims");
        n *= size_t(d);
    }
    switch (t) {
    case GgmlType::F32:
        return n * 4;
    case GgmlType::F16:
    case GgmlType::BF16:
        return n * 2;
    case GgmlType::MXFP4:
        if (n % 32 != 0)
            throw std::runtime_error("MXFP4 element count not divisible by 32");
        return (n / 32) * 17;
    default:
        throw std::runtime_error("unsupported GGUF tensor type");
    }
}

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type = GgmlType::F32;
    std::uint64_t rel_offset = 0, abs_offset = 0;
    size_t nbytes = 0, shard_idx = 0;
    bool in_bounds = false, head_nonzero = false;
};

struct ShardMeta {
    std::string path;
    std::uint64_t file_size = 0, data_start = 0, expected_end = 0;
    std::uint32_t alignment = 32;
    std::uint64_t tensor_count = 0, kv_count = 0;
    size_t count_f32 = 0, count_bf16 = 0, count_mxfp4 = 0, count_zero_head = 0, count_past_eof = 0;
};

struct ModelConfig {
    unsigned n_layers = 40, hidden = 3072, vocab = 262144, hc_count = 3;
    unsigned attn_heads = 16, kv_heads = 1, head_dim = 256;
    unsigned idx_heads = 4, idx_dim = 128, idx_top_k = 2048;
    unsigned gdp_heads = 24, gdp_k = 128, gdp_v = 64, gdp_r = 3, gdp_t = 4;
    unsigned experts = 512, top_k = 10, latent = 768;
    float expert_scale = 3.16f, expert_clamp = 16.0f, rms_eps = 1e-5f, ln_eps = 1e-6f;
    unsigned bos_id = 1, eos_id = 2;
};

namespace gguf_io {
template <class T> T read_pod(std::ifstream &f) {
    T v{};
    if (!f.read(reinterpret_cast<char *>(&v), sizeof(T)))
        throw std::runtime_error("unexpected EOF reading GGUF header");
    return v;
}
inline std::string read_str(std::ifstream &f) {
    auto n = read_pod<std::uint64_t>(f);
    if (n > (1ULL << 28))
        throw std::runtime_error("GGUF string too large");
    std::string s(size_t(n), '\0');
    if (n && !f.read(s.data(), std::streamsize(n)))
        throw std::runtime_error("unexpected EOF reading GGUF string");
    return s;
}
inline void skip_val(std::ifstream &f, std::uint32_t vt) {
    switch (vt) {
    case 0:
    case 1:
    case 7:
        f.seekg(1, std::ios::cur);
        return;
    case 2:
    case 3:
        f.seekg(2, std::ios::cur);
        return;
    case 4:
    case 5:
    case 6:
        f.seekg(4, std::ios::cur);
        return;
    case 10:
    case 11:
    case 12:
        f.seekg(8, std::ios::cur);
        return;
    case 8: {
        auto n = read_pod<std::uint64_t>(f);
        f.seekg(std::streamoff(n), std::ios::cur);
        return;
    }
    case 9: {
        auto et = read_pod<std::uint32_t>(f);
        auto len = read_pod<std::uint64_t>(f);
        if (et <= 7 && et != 8) {
            static const size_t kSz[8] = {1, 1, 2, 2, 4, 4, 4, 1};
            f.seekg(std::streamoff(len * kSz[et]), std::ios::cur);
        } else if (et >= 10 && et <= 12) {
            f.seekg(std::streamoff(len * 8), std::ios::cur);
        } else {
            for (std::uint64_t i = 0; i < len; ++i)
                skip_val(f, et);
        }
        return;
    }
    default:
        throw std::runtime_error("unknown GGUF value type " + std::to_string(vt));
    }
}
inline std::uint64_t read_uint_val(std::ifstream &f, std::uint32_t vt) {
    switch (vt) {
    case 4:
        return read_pod<std::uint32_t>(f);
    case 5:
        return static_cast<std::uint64_t>(read_pod<std::int32_t>(f));
    case 10:
        return read_pod<std::uint64_t>(f);
    case 11:
        return static_cast<std::uint64_t>(read_pod<std::int64_t>(f));
    default:
        skip_val(f, vt);
        return 0;
    }
}
inline float read_float_val(std::ifstream &f, std::uint32_t vt) {
    switch (vt) {
    case 6:
        return read_pod<float>(f);
    case 12:
        return static_cast<float>(read_pod<double>(f));
    default:
        skip_val(f, vt);
        return 0.f;
    }
}
} // namespace gguf_io

struct GgufSet {
    ModelConfig cfg;
    std::vector<ShardMeta> shards;
    std::map<std::string, TensorInfo> tensors;
    std::vector<std::string> vocab_tokens;

    void parse_shard(const std::string &path, bool read_vocab, bool probe_heads) {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot open shard: " + path);
        f.seekg(0, std::ios::end);
        const std::streamoff end_pos = f.tellg();
        if (end_pos < 0)
            throw std::runtime_error("cannot determine shard size: " + path);
        const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
        f.seekg(0, std::ios::beg);
        char magic[4]{};
        f.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0)
            throw std::runtime_error("invalid GGUF magic in " + path);
        if (gguf_io::read_pod<std::uint32_t>(f) != 3)
            throw std::runtime_error("expected GGUF v3 in " + path);

        ShardMeta meta;
        meta.path = path;
        meta.file_size = file_size;
        meta.tensor_count = gguf_io::read_pod<std::uint64_t>(f);
        meta.kv_count = gguf_io::read_pod<std::uint64_t>(f);
        for (std::uint64_t i = 0; i < meta.kv_count; ++i) {
            auto key = gguf_io::read_str(f);
            auto vt = gguf_io::read_pod<std::uint32_t>(f);
            if (key == "general.alignment")
                meta.alignment = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.block_count")
                cfg.n_layers = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.embedding_length")
                cfg.hidden = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.vocab_size")
                cfg.vocab = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.hyper_connection.count")
                cfg.hc_count = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.attention.head_count")
                cfg.attn_heads = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.attention.key_length")
                cfg.head_dim = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.attention.indexer.head_count")
                cfg.idx_heads = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.attention.indexer.key_length")
                cfg.idx_dim = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.attention.indexer.top_k")
                cfg.idx_top_k = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.ssm.group_count")
                cfg.gdp_heads = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.ssm.state_size")
                cfg.gdp_k = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.ssm.conv_kernel")
                cfg.gdp_t = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.expert_count")
                cfg.experts = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.expert_used_count")
                cfg.top_k = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.moe_latent_size")
                cfg.latent = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "nemochonk.expert_weights_scale")
                cfg.expert_scale = gguf_io::read_float_val(f, vt);
            else if (key == "nemochonk.attention.layer_norm_rms_epsilon")
                cfg.rms_eps = gguf_io::read_float_val(f, vt);
            else if (key == "nemochonk.attention.layer_norm_epsilon")
                cfg.ln_eps = gguf_io::read_float_val(f, vt);
            else if (key == "tokenizer.ggml.bos_token_id")
                cfg.bos_id = unsigned(gguf_io::read_uint_val(f, vt));
            else if (key == "tokenizer.ggml.eos_token_id")
                cfg.eos_id = unsigned(gguf_io::read_uint_val(f, vt));
            else if (read_vocab && key == "tokenizer.ggml.tokens" && vt == 9) {
                auto et = gguf_io::read_pod<std::uint32_t>(f);
                auto len = gguf_io::read_pod<std::uint64_t>(f);
                if (et == 8) {
                    vocab_tokens.reserve(size_t(len));
                    for (std::uint64_t j = 0; j < len; ++j)
                        vocab_tokens.push_back(gguf_io::read_str(f));
                } else {
                    for (std::uint64_t j = 0; j < len; ++j)
                        gguf_io::skip_val(f, et);
                }
            } else {
                gguf_io::skip_val(f, vt);
            }
        }
        const size_t shard_idx = shards.size();
        std::vector<TensorInfo> local;
        local.reserve(size_t(meta.tensor_count));
        for (std::uint64_t i = 0; i < meta.tensor_count; ++i) {
            TensorInfo ti;
            ti.name = gguf_io::read_str(f);
            auto nd = gguf_io::read_pod<std::uint32_t>(f);
            ti.dims.resize(nd);
            for (std::uint32_t d = 0; d < nd; ++d)
                ti.dims[d] = gguf_io::read_pod<std::uint64_t>(f);
            ti.type = static_cast<GgmlType>(gguf_io::read_pod<std::uint32_t>(f));
            ti.rel_offset = gguf_io::read_pod<std::uint64_t>(f);
            ti.shard_idx = shard_idx;
            ti.nbytes = tensor_bytes(ti.dims, ti.type);
            if (ti.type == GgmlType::F32)
                ++meta.count_f32;
            else if (ti.type == GgmlType::BF16)
                ++meta.count_bf16;
            else if (ti.type == GgmlType::MXFP4)
                ++meta.count_mxfp4;
            else
                throw std::runtime_error("unsupported tensor dtype on " + ti.name);
            local.push_back(std::move(ti));
        }
        const std::streamoff raw_pos = f.tellg();
        if (raw_pos < 0)
            throw std::runtime_error("cannot determine shard data offset: " + path);
        const std::uint64_t pos = static_cast<std::uint64_t>(raw_pos);
        const std::uint64_t a = meta.alignment ? meta.alignment : 32;
        meta.data_start = ((pos + a - 1) / a) * a;
        meta.expected_end = meta.data_start;
        for (auto &ti : local) {
            ti.abs_offset = meta.data_start + ti.rel_offset;
            const std::uint64_t end = ti.abs_offset + ti.nbytes;
            meta.expected_end = std::max(meta.expected_end, end);
            ti.in_bounds = (end <= file_size);
            if (!ti.in_bounds)
                ++meta.count_past_eof;
            if (probe_heads && ti.abs_offset < file_size) {
                f.clear();
                f.seekg(std::streamoff(ti.abs_offset), std::ios::beg);
                Byte buf[64]{};
                size_t want = std::min<size_t>(sizeof(buf), std::min<size_t>(ti.nbytes, size_t(file_size - ti.abs_offset)));
                f.read(reinterpret_cast<char *>(buf), std::streamsize(want));
                for (size_t b = 0; b < want; ++b)
                    if (buf[b] != 0) {
                        ti.head_nonzero = true;
                        break;
                    }
                if (!ti.head_nonzero)
                    ++meta.count_zero_head;
            }
            tensors.emplace(ti.name, std::move(ti));
        }
        shards.push_back(std::move(meta));
    }

    bool all_intact() const {
        for (const auto &s : shards)
            if (s.file_size < s.expected_end || s.count_past_eof > 0)
                return false;
        return true;
    }
    const TensorInfo *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

// ---------------------------------------------------------------------------
// Double-buffered pinned-host async shard uploader
// ---------------------------------------------------------------------------
struct LoadSlice {
    std::uint64_t abs_offset = 0;
    size_t nbytes = 0;
};

template <class TensorList, class OnAlloc>
inline size_t load_shard_pinned_async(const std::string &path, const TensorList &list, OnAlloc &&on_alloc,
                                      size_t chunk_bytes = 64ULL << 20,
                                      const std::vector<LoadSlice> *slices = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot open shard: " + path);
    Byte *pin[2]{nullptr, nullptr};
#ifdef __HIPCC__
    auto alloc_pin = [&](Byte **ptr) { return hipHostMalloc(reinterpret_cast<void **>(ptr), chunk_bytes, 0); };
    auto free_pins = [&]() {
        if (pin[0]) (void)hipHostFree(pin[0]);
        if (pin[1]) (void)hipHostFree(pin[1]);
    };
#else
    auto alloc_pin = [&](Byte **ptr) { return cudaHostAlloc(reinterpret_cast<void **>(ptr), chunk_bytes, 0); };
    auto free_pins = [&]() {
        if (pin[0]) (void)cudaFreeHost(pin[0]);
        if (pin[1]) (void)cudaFreeHost(pin[1]);
    };
#endif
    gpu::check(alloc_pin(&pin[0]));
    auto e1 = alloc_pin(&pin[1]);
    if (e1 != STRIX_GN_API(Success)) {
        free_pins();
        throw std::runtime_error(STRIX_GN_API(GetErrorString)(e1));
    }
    STRIX_GN_API(Stream_t) stream = nullptr;
    STRIX_GN_API(Event_t) ev[2]{nullptr, nullptr};
    gpu::check(STRIX_GN_API(StreamCreateWithFlags)(&stream, STRIX_GN_API(StreamNonBlocking)));
    gpu::check(STRIX_GN_API(EventCreateWithFlags)(&ev[0], STRIX_GN_API(EventDisableTiming)));
    gpu::check(STRIX_GN_API(EventCreateWithFlags)(&ev[1], STRIX_GN_API(EventDisableTiming)));
    size_t uploaded = 0;
    int bi = 0;
    try {
        for (size_t idx = 0; idx < list.size(); ++idx) {
            const auto *ti = list[idx];
            if (!ti->in_bounds)
                throw std::runtime_error("tensor past EOF: " + ti->name);
            const std::uint64_t read_off = (slices && idx < slices->size()) ? (*slices)[idx].abs_offset : ti->abs_offset;
            const size_t read_bytes = (slices && idx < slices->size()) ? (*slices)[idx].nbytes : ti->nbytes;
            Byte *dst = [&]() -> Byte * {
                if constexpr (std::is_invocable_v<OnAlloc &, const TensorInfo *, size_t>)
                    return on_alloc(ti, read_bytes);
                else
                    return on_alloc(ti);
            }();
            f.seekg(std::streamoff(read_off), std::ios::beg);
            size_t done = 0;
            while (done < read_bytes) {
                const size_t step = std::min(chunk_bytes, read_bytes - done);
                gpu::check(STRIX_GN_API(EventSynchronize)(ev[bi]));
                if (!f.read(reinterpret_cast<char *>(pin[bi]), std::streamsize(step)))
                    throw std::runtime_error("short read on " + ti->name);
                gpu::check(STRIX_GN_API(MemcpyAsync)(dst + done, pin[bi], step,
                                                     STRIX_GN_API(MemcpyHostToDevice), stream));
                gpu::check(STRIX_GN_API(EventRecord)(ev[bi], stream));
                done += step;
                bi ^= 1;
            }
            uploaded += read_bytes;
        }
        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
    } catch (...) {
        (void)STRIX_GN_API(StreamSynchronize)(stream);
        (void)STRIX_GN_API(EventDestroy)(ev[0]);
        (void)STRIX_GN_API(EventDestroy)(ev[1]);
        (void)STRIX_GN_API(StreamDestroy)(stream);
        free_pins();
        throw;
    }
    (void)STRIX_GN_API(EventDestroy)(ev[0]);
    (void)STRIX_GN_API(EventDestroy)(ev[1]);
    (void)STRIX_GN_API(StreamDestroy)(stream);
    free_pins();
    return uploaded;
}

__global__ void f32_to_bf16_kernel(const float *__restrict__ src, std::uint16_t *__restrict__ dst, size_t n);

struct ResidentTensor {
    const TensorInfo *info = nullptr;
    GgmlType dtype = GgmlType::F32;
    std::unique_ptr<gpu::Buffer<Byte>> dev;
    std::unique_ptr<TensorInfo> owned_info;
};

struct ResidentStore {
    std::map<std::string, ResidentTensor> map;
    size_t total_bytes = 0;

    void load_shard_fast(const GgufSet &set, size_t shard_idx, unsigned ep_rank = 0U, unsigned ep_world = 1U,
                         bool tp_split_moe = false) {
        std::vector<const TensorInfo *> list;
        for (const auto &[_, ti] : set.tensors)
            if (ti.shard_idx == shard_idx)
                list.push_back(&ti);
        std::sort(list.begin(), list.end(),
                  [](const TensorInfo *a, const TensorInfo *b) { return a->abs_offset < b->abs_offset; });
        auto ends_with = [](const std::string &s, const char *suf) {
            const size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        std::vector<const TensorInfo *> tp_moe_list;
        if (tp_split_moe && ep_world == 2U) {
            std::vector<const TensorInfo *> regular;
            regular.reserve(list.size());
            for (const auto *ti : list) {
                const bool is_up = ends_with(ti->name, "ffn_up_exps.weight");
                const bool is_dn = ends_with(ti->name, "ffn_down_exps.weight");
                if ((is_up || is_dn) && ti->type == GgmlType::MXFP4 && ti->dims.size() >= 3 &&
                    ((is_up && (ti->dims[1] % 2U) == 0U) || (is_dn && (ti->dims[0] % 64U) == 0U))) {
                    tp_moe_list.push_back(ti);
                } else {
                    regular.push_back(ti);
                }
            }
            list.swap(regular);
        }
        std::vector<LoadSlice> slices;
        const std::vector<LoadSlice> *slices_ptr = nullptr;
        if (ep_world > 1U) {
            slices.reserve(list.size());
            for (const auto *ti : list) {
                LoadSlice sl{ti->abs_offset, ti->nbytes};
                if ((ends_with(ti->name, "ffn_up_exps.weight") || ends_with(ti->name, "ffn_down_exps.weight")) &&
                    ti->dims.size() >= 3 && (ti->dims[2] % ep_world) == 0) {
                    const size_t n_exp = size_t(ti->dims[2]);
                    const size_t local_exp = n_exp / ep_world;
                    const size_t exp_stride = ti->nbytes / n_exp;
                    sl.abs_offset = ti->abs_offset + std::uint64_t(ep_rank) * std::uint64_t(local_exp) * exp_stride;
                    sl.nbytes = local_exp * exp_stride;
                } else if (ti->name == "output.weight" && ti->dims.size() >= 2 && (ti->dims[1] % ep_world) == 0) {
                    const size_t n_rows = size_t(ti->dims[1]);
                    const size_t local_rows = n_rows / ep_world;
                    const size_t row_stride = ti->nbytes / n_rows;
                    sl.abs_offset = ti->abs_offset + std::uint64_t(ep_rank) * std::uint64_t(local_rows) * row_stride;
                    sl.nbytes = local_rows * row_stride;
                }
                slices.push_back(sl);
            }
            slices_ptr = &slices;
        }
        total_bytes += load_shard_pinned_async(
            set.shards.at(shard_idx).path, list,
            [&](const TensorInfo *ti, size_t alloc_bytes) -> Byte * {
                auto buf = std::make_unique<gpu::Buffer<Byte>>(alloc_bytes);
                Byte *p = buf->p;
                map.emplace(ti->name, ResidentTensor{ti, ti->type, std::move(buf)});
                return p;
            },
            64ULL << 20, slices_ptr);
        if (!tp_moe_list.empty()) {
            const std::string &path = set.shards.at(shard_idx).path;
            std::ifstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("cannot open shard for tp_split MoE: " + path);
            STRIX_GN_API(Stream_t) stream = nullptr;
            gpu::check(STRIX_GN_API(StreamCreateWithFlags)(&stream, STRIX_GN_API(StreamNonBlocking)));
#ifdef __HIPCC__
            Byte *pin_src = nullptr;
            Byte *pin_dst = nullptr;
            size_t pin_bytes = 4ULL << 20;
            gpu::check(hipHostMalloc(reinterpret_cast<void **>(&pin_src), pin_bytes, 0));
            gpu::check(hipHostMalloc(reinterpret_cast<void **>(&pin_dst), pin_bytes, 0));
            auto free_pins = [&]() {
                if (pin_src) (void)hipHostFree(pin_src);
                if (pin_dst) (void)hipHostFree(pin_dst);
            };
#else
            Byte *pin_src = nullptr;
            Byte *pin_dst = nullptr;
            size_t pin_bytes = 4ULL << 20;
            gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&pin_src), pin_bytes, 0));
            gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&pin_dst), pin_bytes, 0));
            auto free_pins = [&]() {
                if (pin_src) (void)cudaFreeHost(pin_src);
                if (pin_dst) (void)cudaFreeHost(pin_dst);
            };
#endif
            try {
                for (const auto *ti : tp_moe_list) {
                    const bool is_up = ends_with(ti->name, "ffn_up_exps.weight");
                    const size_t n_exp = size_t(ti->dims[2]);
                    const size_t exp_stride = ti->nbytes / n_exp;
                    const size_t local_exp_bytes = exp_stride / 2U;
                    if (exp_stride > pin_bytes) {
                        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
                        free_pins();
                        pin_bytes = exp_stride;
#ifdef __HIPCC__
                        gpu::check(hipHostMalloc(reinterpret_cast<void **>(&pin_src), pin_bytes, 0));
                        gpu::check(hipHostMalloc(reinterpret_cast<void **>(&pin_dst), pin_bytes, 0));
#else
                        gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&pin_src), pin_bytes, 0));
                        gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&pin_dst), pin_bytes, 0));
#endif
                    }
                    const size_t alloc_bytes = n_exp * local_exp_bytes;
                    auto buf = std::make_unique<gpu::Buffer<Byte>>(alloc_bytes);
                    Byte *dev_p = buf->p;
                    if (is_up) {
                        // Up: [K=latent, N=inter, E] — rank r takes rows [r*local_inter .. (r+1)*local_inter)
                        // Contiguous half of each expert!
                        const std::uint64_t r_off = std::uint64_t(ep_rank) * std::uint64_t(local_exp_bytes);
                        for (size_t e = 0; e < n_exp; ++e) {
                            f.seekg(std::streamoff(ti->abs_offset + std::uint64_t(e) * exp_stride + r_off), std::ios::beg);
                            if (!f.read(reinterpret_cast<char *>(pin_dst), std::streamsize(local_exp_bytes)))
                                throw std::runtime_error("short read on tp_split " + ti->name);
                            gpu::check(STRIX_GN_API(MemcpyAsync)(dev_p + e * local_exp_bytes, pin_dst,
                                                                 local_exp_bytes, STRIX_GN_API(MemcpyHostToDevice), stream));
                            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
                        }
                    } else {
                        // Down: [K=inter, N=latent, E] — rank r takes cols [r*half_rb .. (r+1)*half_rb) of each row
                        const size_t rows = size_t(ti->dims[1]);
                        const size_t row_bytes = exp_stride / rows;
                        const size_t half_rb = row_bytes / 2U;
                        const size_t col_off = size_t(ep_rank) * half_rb;
                        f.seekg(std::streamoff(ti->abs_offset), std::ios::beg);
                        for (size_t e = 0; e < n_exp; ++e) {
                            if (!f.read(reinterpret_cast<char *>(pin_src), std::streamsize(exp_stride)))
                                throw std::runtime_error("short read on tp_split " + ti->name);
                            for (size_t r = 0; r < rows; ++r) {
                                std::memcpy(pin_dst + r * half_rb, pin_src + r * row_bytes + col_off, half_rb);
                            }
                            gpu::check(STRIX_GN_API(MemcpyAsync)(dev_p + e * local_exp_bytes, pin_dst,
                                                                 local_exp_bytes, STRIX_GN_API(MemcpyHostToDevice), stream));
                            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
                        }
                    }
                    auto oi = std::make_unique<TensorInfo>(*ti);
                    if (is_up) oi->dims[1] /= 2U;
                    else oi->dims[0] /= 2U;
                    oi->nbytes = alloc_bytes;
                    ResidentTensor rt;
                    rt.info = oi.get();
                    rt.dtype = ti->type;
                    rt.dev = std::move(buf);
                    rt.owned_info = std::move(oi);
                    map.emplace(ti->name, std::move(rt));
                    total_bytes += alloc_bytes;
                }
            } catch (...) {
                (void)STRIX_GN_API(StreamSynchronize)(stream);
                (void)STRIX_GN_API(StreamDestroy)(stream);
                free_pins();
                throw;
            }
            (void)STRIX_GN_API(StreamSynchronize)(stream);
            (void)STRIX_GN_API(StreamDestroy)(stream);
            free_pins();
        }
    }
    const ResidentTensor &req(const std::string &name) const {
        auto it = map.find(name);
        if (it == map.end())
            throw std::runtime_error("missing tensor: " + name);
        return it->second;
    }
    const float *f32(const std::string &name) const {
        const auto &t = req(name);
        if (t.info->type != GgmlType::F32)
            throw std::runtime_error("expected F32: " + name);
        return reinterpret_cast<const float *>(t.dev->p);
    }
    const void *mat_ptr(const std::string &name, GgmlType &out_type) const {
        const auto &t = req(name);
        out_type = t.dtype;
        return t.dev->p;
    }
    void cast_f32_mat_to_bf16(const std::string &name, STRIX_GN_API(Stream_t) stream) {
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::F32) return;
        size_t n = 1;
        for (auto d : it->second.info->dims) n *= size_t(d);
        auto bf = std::make_unique<gpu::Buffer<Byte>>(n * 2);
        const float *src = reinterpret_cast<const float *>(it->second.dev->p);
        std::uint16_t *dst = reinterpret_cast<std::uint16_t *>(bf->p);
        const unsigned blocks = unsigned(std::min<size_t>(((n >> 2) + 255) / 256 + 1, 65535));
        f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
        it->second.dev = std::move(bf);
        it->second.dtype = GgmlType::BF16;
    }
#ifdef __HIPCC__
    void quantize_dense_tensor(const std::string &name, DenseFmt fmt, STRIX_GN_API(Stream_t) stream,
                               size_t &bytes_before, size_t &bytes_after, unsigned &count) {
        if (fmt == DenseFmt::BF16) return;
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::BF16) return;
        if (it->second.info->dims.size() < 2) return;
        for (size_t di = 2; di < it->second.info->dims.size(); ++di)
            if (it->second.info->dims[di] != 1) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = size_t(it->second.info->dims[1]);
        if (fmt == DenseFmt::IU4 && (k % 64U) == 0U) {
            const size_t n_groups = rows * (k / 64U);
            const size_t packed_b = rows * (k / 2U);
            const size_t scale_b = n_groups * 2U;
            auto out = std::make_unique<gpu::Buffer<Byte>>(packed_b + scale_b);
            const unsigned blocks = unsigned((n_groups + 255U) / 256U);
            bf16_to_iu4_g64_soa_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(it->second.dev->p),
                out->p, reinterpret_cast<std::uint16_t *>(out->p + packed_b), n_groups);
            bytes_before += rows * k * 2U;
            bytes_after += packed_b + scale_b;
            total_bytes = total_bytes - rows * k * 2U + packed_b + scale_b;
            it->second.dev = std::move(out);
            it->second.dtype = GgmlType::IU4_G64_SOA;
            ++count;
        } else if ((k % 32U) == 0U) {
            const size_t n_blocks = rows * (k / 32U);
            const size_t code_b = rows * k;
            const size_t scale_b = n_blocks * 2U;
            auto out = std::make_unique<gpu::Buffer<Byte>>(code_b + scale_b);
            const unsigned blocks = unsigned((n_blocks + 255U) / 256U);
            bf16_to_q8_0_soa_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(it->second.dev->p),
                reinterpret_cast<std::int8_t *>(out->p),
                reinterpret_cast<std::uint16_t *>(out->p + code_b), n_blocks);
            bytes_before += rows * k * 2U;
            bytes_after += code_b + scale_b;
            total_bytes = total_bytes - rows * k * 2U + code_b + scale_b;
            it->second.dev = std::move(out);
            it->second.dtype = GgmlType::Q8_0_SOA;
            ++count;
        }
    }
    void quantize_all_dense(DenseFmt fmt, STRIX_GN_API(Stream_t) stream, const char *label) {
        if (fmt == DenseFmt::BF16) return;
        size_t before = 0, after = 0;
        unsigned count = 0;
        std::vector<std::string> names;
        names.reserve(map.size());
        for (const auto &[nm, _] : map)
            if (is_dense_proj_tensor(nm)) names.push_back(nm);
        for (const auto &nm : names)
            quantize_dense_tensor(nm, fmt, stream, before, after, count);
        gpu::check(hipStreamSynchronize(stream));
        std::cout << label << " dense quant -> " << dense_fmt_name(fmt) << ": " << count << " tensors, "
                  << std::fixed << std::setprecision(2)
                  << (double(before) / double(1ULL << 30)) << " -> "
                  << (double(after) / double(1ULL << 30)) << " GiB ("
                  << (after > 0 ? double(before) / double(after) : 0.0) << "x smaller, zero disk repack)\n";
    }
    void pack_bf16_band128_tensor(const std::string &name, STRIX_GN_API(Stream_t) stream,
                                  size_t &bytes_before, size_t &bytes_after,
                                  size_t &escapes_total, unsigned &count) {
        namespace band = strix::weight::bf16_band;
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::BF16 || !it->second.dev) return;
        if (!it->second.info || it->second.info->dims.size() < 2) return;
        for (size_t di = 2; di < it->second.info->dims.size(); ++di)
            if (it->second.info->dims[di] != 1) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = size_t(it->second.info->dims[1]);
        if (rows == 0U || k == 0U || (rows % 16U) != 0U || (k % band::kSuperWeights) != 0U) return;
        const size_t raw_bytes = rows * k * sizeof(std::uint16_t);
        std::vector<std::uint16_t> h_bf16(rows * k);
        gpu::check(hipMemcpyAsync(h_bf16.data(), it->second.dev->p, raw_bytes, hipMemcpyDeviceToHost, stream));
        gpu::check(hipStreamSynchronize(stream));
        auto image = band::pack_matrix(h_bf16, rows, k);
        if (image.bytes.empty() || image.bytes.size() >= raw_bytes) return;
        auto out = std::make_unique<gpu::Buffer<Byte>>(image.bytes.size());
        gpu::check(hipMemcpyAsync(out->p, image.bytes.data(), image.bytes.size(), hipMemcpyHostToDevice, stream));
        gpu::check(hipStreamSynchronize(stream));
        bytes_before += raw_bytes;
        bytes_after += image.bytes.size();
        escapes_total += image.plan.escapes;
        total_bytes = total_bytes - raw_bytes + image.bytes.size();
        // Drop raw BF16 copy immediately once packed so VRAM strictly decreases.
        it->second.dev = std::move(out);
        it->second.dtype = GgmlType::BF16_BAND128;
        ++count;
    }
    void pack_all_dense_bf16_band128(STRIX_GN_API(Stream_t) stream, const char *label) {
        size_t before = 0, after = 0, escapes = 0;
        unsigned count = 0;
        std::vector<std::string> names;
        names.reserve(map.size());
        for (const auto &[nm, _] : map)
            if (is_dense_proj_tensor(nm)) names.push_back(nm);
        for (const auto &nm : names)
            pack_bf16_band128_tensor(nm, stream, before, after, escapes, count);
        std::cout << label << " dense pack -> bf16_band128: " << count << " tensors, "
                  << std::fixed << std::setprecision(2)
                  << (double(before) / double(1ULL << 30)) << " -> "
                  << (double(after) / double(1ULL << 30)) << " GiB ("
                  << (before > 0 ? 100.0 * double(before - after) / double(before) : 0.0)
                  << "% saved, escapes=" << escapes << ")\n";
    }
    struct A4W4Weight {
        std::unique_ptr<gpu::Buffer<Byte>> codes;
        std::unique_ptr<gpu::Buffer<float>> steps;
        unsigned in = 0, n = 0;
    };
    std::map<std::string, A4W4Weight> a4_map;
    void build_all_a4w4_dense(STRIX_GN_API(Stream_t) stream, const char *label) {
        namespace iu4d = strix::core::iu4a4_dense;
        auto t0 = Clock::now();
        unsigned count = 0;
        size_t total_b = 0;
        for (const auto &[nm, rt] : map) {
            if (rt.dtype != GgmlType::IU4_G64_SOA || !rt.info || rt.info->dims.size() < 2) continue;
            const unsigned k = unsigned(rt.info->dims[0]);
            const unsigned rows = unsigned(rt.info->dims[1]);
            if (!iu4d::supported(k, rows)) continue;
            A4W4Weight aw;
            aw.in = k;
            aw.n = rows;
            const size_t cb = iu4d::weight_code_bytes(k, rows);
            const size_t sb = iu4d::weight_step_bytes(k, rows);
            aw.codes = std::make_unique<gpu::Buffer<Byte>>(cb);
            aw.steps = std::make_unique<gpu::Buffer<float>>(sb / sizeof(float));
            const auto *bytes = static_cast<const std::uint8_t *>(rt.dev->p);
            const auto *scales = reinterpret_cast<const std::uint16_t *>(bytes + (size_t(rows) * k) / 2U);
            iu4d::enqueue_requantise(bytes, scales, k, rows, aw.codes->p, aw.steps->p, stream);
            a4_map.emplace(nm, std::move(aw));
            total_b += cb + sb;
            ++count;
        }
        gpu::check(hipStreamSynchronize(stream));
        if (count > 0) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::cout << label << " A4W4 (iu4a4_dense 118.8 TOPS) load-time requant: " << count
                      << " tensors, " << std::fixed << std::setprecision(2)
                      << (double(total_b) / double(1ULL << 30)) << " GiB in " << ms << " ms\n";
        }
    }
    void tp2_slice_bf16_rows(const std::string &name, size_t row0, size_t row_count,
                             STRIX_GN_API(Stream_t) stream) {
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::BF16 || !it->second.info ||
            it->second.info->dims.size() < 2) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t old_rows = size_t(it->second.info->dims[1]);
        if (row0 + row_count > old_rows)
            throw std::runtime_error("tp2_slice_bf16_rows out of bounds: " + name);
        const size_t row_b = k * 2U;
        const size_t new_b = row_count * row_b;
        auto out = std::make_unique<gpu::Buffer<Byte>>(new_b);
        gpu::check(hipMemcpyAsync(out->p, it->second.dev->p + row0 * row_b, new_b,
                                  hipMemcpyDeviceToDevice, stream));
        auto oi = std::make_unique<TensorInfo>(*it->second.info);
        oi->dims[1] = std::uint64_t(row_count);
        oi->nbytes = new_b;
        total_bytes = total_bytes - it->second.dev->n + new_b;
        it->second.dev = std::move(out);
        it->second.info = oi.get();
        it->second.owned_info = std::move(oi);
    }
    void tp2_slice_bf16_cols(const std::string &name, size_t col0, size_t col_count,
                             STRIX_GN_API(Stream_t) stream) {
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::BF16 || !it->second.info ||
            it->second.info->dims.size() < 2) return;
        const size_t old_k = size_t(it->second.info->dims[0]);
        const size_t rows = size_t(it->second.info->dims[1]);
        if (col0 + col_count > old_k)
            throw std::runtime_error("tp2_slice_bf16_cols out of bounds: " + name);
        const size_t new_b = rows * col_count * 2U;
        auto out = std::make_unique<gpu::Buffer<Byte>>(new_b);
        gpu::check(hipMemcpy2DAsync(out->p, col_count * 2U,
                                    it->second.dev->p + col0 * 2U, old_k * 2U,
                                    col_count * 2U, rows, hipMemcpyDeviceToDevice, stream));
        auto oi = std::make_unique<TensorInfo>(*it->second.info);
        oi->dims[0] = std::uint64_t(col_count);
        oi->nbytes = new_b;
        total_bytes = total_bytes - it->second.dev->n + new_b;
        it->second.dev = std::move(out);
        it->second.info = oi.get();
        it->second.owned_info = std::move(oi);
    }
    void tp2_slice_bf16_r_heads(const std::string &name, size_t r_count, size_t full_h,
                                size_t h0, size_t local_h, size_t head_dim,
                                STRIX_GN_API(Stream_t) stream) {
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::BF16 || !it->second.info ||
            it->second.info->dims.size() < 2) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t old_rows = size_t(it->second.info->dims[1]);
        if (old_rows != r_count * full_h * head_dim)
            throw std::runtime_error("tp2_slice_bf16_r_heads shape mismatch: " + name);
        const size_t new_rows = r_count * local_h * head_dim;
        const size_t row_b = k * 2U;
        const size_t chunk_b = local_h * head_dim * row_b;
        const size_t src_stride_b = full_h * head_dim * row_b;
        const size_t src_off_b = h0 * head_dim * row_b;
        auto out = std::make_unique<gpu::Buffer<Byte>>(new_rows * row_b);
        for (size_t r = 0; r < r_count; ++r) {
            gpu::check(hipMemcpyAsync(out->p + r * chunk_b,
                                      it->second.dev->p + r * src_stride_b + src_off_b,
                                      chunk_b, hipMemcpyDeviceToDevice, stream));
        }
        auto oi = std::make_unique<TensorInfo>(*it->second.info);
        oi->dims[1] = std::uint64_t(new_rows);
        oi->nbytes = new_rows * row_b;
        total_bytes = total_bytes - it->second.dev->n + (new_rows * row_b);
        it->second.dev = std::move(out);
        it->second.info = oi.get();
        it->second.owned_info = std::move(oi);
    }
    void tp2_slice_f32_1d(const std::string &name, size_t off, size_t cnt,
                          STRIX_GN_API(Stream_t) stream) {
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::F32 || !it->second.info) return;
        const size_t new_b = cnt * sizeof(float);
        auto out = std::make_unique<gpu::Buffer<Byte>>(new_b);
        gpu::check(hipMemcpyAsync(out->p, it->second.dev->p + off * sizeof(float), new_b,
                                  hipMemcpyDeviceToDevice, stream));
        auto oi = std::make_unique<TensorInfo>(*it->second.info);
        oi->dims[0] = std::uint64_t(cnt);
        oi->nbytes = new_b;
        total_bytes = total_bytes - it->second.dev->n + new_b;
        it->second.dev = std::move(out);
        it->second.info = oi.get();
        it->second.owned_info = std::move(oi);
    }
    void tp2_slice_gdp_conv1d(const std::string &name, size_t full_h, size_t h0, size_t local_h,
                              STRIX_GN_API(Stream_t) stream) {
        // dims = [4, 16896]: Q[full_h*128], K[3*full_h*128], V[3*full_h*64]
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::F32 || !it->second.info ||
            it->second.info->dims.size() < 2) return;
        const size_t taps = size_t(it->second.info->dims[0]);
        const size_t old_ch = size_t(it->second.info->dims[1]);
        const size_t q_tot = full_h * 128U, k_tot = 3U * full_h * 128U, v_tot = 3U * full_h * 64U;
        if (old_ch != q_tot + k_tot + v_tot)
            throw std::runtime_error("tp2_slice_gdp_conv1d shape mismatch: " + name);
        const size_t new_ch = local_h * (128U + 384U + 192U);
        const size_t ch_b = taps * sizeof(float);
        auto out = std::make_unique<gpu::Buffer<Byte>>(new_ch * ch_b);
        size_t dst_ch = 0;
        // Q
        gpu::check(hipMemcpyAsync(out->p + dst_ch * ch_b,
                                  it->second.dev->p + (h0 * 128U) * ch_b,
                                  local_h * 128U * ch_b, hipMemcpyDeviceToDevice, stream));
        dst_ch += local_h * 128U;
        // K: [R=3, full_h, 128]
        for (size_t r = 0; r < 3U; ++r) {
            gpu::check(hipMemcpyAsync(out->p + dst_ch * ch_b,
                                      it->second.dev->p + (q_tot + r * full_h * 128U + h0 * 128U) * ch_b,
                                      local_h * 128U * ch_b, hipMemcpyDeviceToDevice, stream));
            dst_ch += local_h * 128U;
        }
        // V: [R=3, full_h, 64]
        for (size_t r = 0; r < 3U; ++r) {
            gpu::check(hipMemcpyAsync(out->p + dst_ch * ch_b,
                                      it->second.dev->p + (q_tot + k_tot + r * full_h * 64U + h0 * 64U) * ch_b,
                                      local_h * 64U * ch_b, hipMemcpyDeviceToDevice, stream));
            dst_ch += local_h * 64U;
        }
        auto oi = std::make_unique<TensorInfo>(*it->second.info);
        oi->dims[1] = std::uint64_t(new_ch);
        oi->nbytes = new_ch * ch_b;
        total_bytes = total_bytes - it->second.dev->n + (new_ch * ch_b);
        it->second.dev = std::move(out);
        it->second.info = oi.get();
        it->second.owned_info = std::move(oi);
    }
    void quantize_output_head_q8(STRIX_GN_API(Stream_t) stream, size_t rows_override = 0) {
        auto it = map.find("output.weight");
        if (it == map.end() || it->second.dtype != GgmlType::BF16) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = rows_override ? rows_override : size_t(it->second.info->dims[1]);
        if ((k % 32U) != 0U) return;
        const size_t n_blocks = rows * (k / 32U);
        const size_t out_b = n_blocks * 34U;
        auto out = std::make_unique<gpu::Buffer<Byte>>(out_b);
        const unsigned blocks = unsigned((n_blocks + 255U) / 256U);
        bf16_to_q8_0_ggml_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(it->second.dev->p), out->p, n_blocks);
        gpu::check(hipStreamSynchronize(stream));
        const size_t old_b = rows * k * 2U;
        total_bytes = total_bytes - old_b + out_b;
        it->second.dev = std::move(out);
        it->second.dtype = GgmlType::Q8_0;
        std::cout << "output.weight quant -> q8_0: " << std::fixed << std::setprecision(2)
                  << (double(old_b) / double(1ULL << 30)) << " -> "
                  << (double(out_b) / double(1ULL << 30)) << " GiB ("
                  << (double(old_b) / double(out_b)) << "x smaller)\n";
    }
    std::unique_ptr<gpu::Buffer<Byte>> build_head_iu4_soa(const std::uint16_t *src_bf16,
                                                          size_t rows, size_t k,
                                                          STRIX_GN_API(Stream_t) stream) {
        const size_t n_groups = rows * (k / 64U);
        const size_t packed_b = rows * (k / 2U);
        const size_t out_b = packed_b + n_groups * sizeof(std::uint16_t);
        auto out = std::make_unique<gpu::Buffer<Byte>>(out_b);
        const unsigned blocks = unsigned((n_groups + 255U) / 256U);
        bf16_to_iu4_g64_soa_kernel<<<blocks, 256, 0, stream>>>(
            src_bf16, out->p, reinterpret_cast<std::uint16_t *>(out->p + packed_b), n_groups);
        gpu::check(hipStreamSynchronize(stream));
        return out;
    }
    void quantize_output_head_iu4(STRIX_GN_API(Stream_t) stream, size_t rows_override = 0) {
        auto it = map.find("output.weight");
        if (it == map.end() || it->second.dtype != GgmlType::BF16) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = rows_override ? rows_override : size_t(it->second.info->dims[1]);
        if ((k % 64U) != 0U) return;
        auto out = build_head_iu4_soa(
            reinterpret_cast<const std::uint16_t *>(it->second.dev->p), rows, k, stream);
        const size_t out_b = out->n;
        const size_t old_b = rows * k * 2U;
        total_bytes = total_bytes - old_b + out_b;
        it->second.dev = std::move(out);
        it->second.dtype = GgmlType::IU4_G64_SOA;
        std::cout << "output.weight quant -> iu4_g64_soa: " << std::fixed << std::setprecision(2)
                  << (double(old_b) / double(1ULL << 30)) << " -> "
                  << (double(out_b) / double(1ULL << 30)) << " GiB ("
                  << (double(out_b) / double(1ULL << 20)) << " MiB, "
                  << (double(old_b) / double(out_b)) << "x smaller, zero disk repack)\n";
    }
    std::unique_ptr<gpu::Buffer<Byte>> build_draft_head_iu4(STRIX_GN_API(Stream_t) stream) {
        auto it = map.find("output.weight");
        if (it == map.end() || it->second.dtype != GgmlType::BF16) return nullptr;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = size_t(it->second.info->dims[1]);
        if ((k % 64U) != 0U) return nullptr;
        auto out = build_head_iu4_soa(
            reinterpret_cast<const std::uint16_t *>(it->second.dev->p), rows, k, stream);
        std::cout << "draft LM head -> iu4_g64_soa: " << std::fixed << std::setprecision(1)
                  << (double(out->n) / double(1ULL << 20)) << " MiB (separate draft head, exact target)\n";
        return out;
    }
    bool build_draft_shortlist_iu4_hip_from_gguf(const GgufSet &set,
                                                 const strix::spec::DraftShortlist &sl,
                                                 STRIX_GN_API(Stream_t) stream,
                                                 std::unique_ptr<gpu::Buffer<Byte>> &out_head,
                                                 std::unique_ptr<gpu::Buffer<std::uint32_t>> &out_s2v,
                                                 unsigned *out_local_k = nullptr) {
        const TensorInfo *ti = set.find("output.weight");
        if (!ti || !sl.valid() || ti->type != GgmlType::BF16 || ti->dims.size() < 2) return false;
        const size_t k = size_t(ti->dims[0]);
        const size_t rows = size_t(ti->dims[1]);
        if (rows != sl.vocab_size || (k % 64U) != 0U) return false;
        const size_t top_k = sl.top_k;
        const size_t bf16_rb = k * 2U;
        const size_t packed_rb = k / 2U;
        const size_t scale_rb = (k / 64U) * 2U;
        const size_t packed_out_b = top_k * packed_rb;
        const size_t scale_out_b = top_k * scale_rb;
        std::ifstream f(set.shards.at(ti->shard_idx).path, std::ios::binary);
        if (!f) return false;
        std::vector<std::uint8_t> g_bf16(top_k * bf16_rb);
        for (size_t i = 0; i < top_k; ++i) {
            const std::uint32_t gid = sl.shortlist_to_vocab[i];
            if (gid >= rows) return false;
            f.seekg(std::streamoff(ti->abs_offset + std::uint64_t(gid) * bf16_rb), std::ios::beg);
            if (!f.read(reinterpret_cast<char *>(g_bf16.data() + i * bf16_rb), std::streamsize(bf16_rb)))
                return false;
        }
        gpu::Buffer<Byte> d_g_bf16(g_bf16.size());
        gpu::check(hipMemcpyAsync(d_g_bf16.p, g_bf16.data(), g_bf16.size(),
                                  hipMemcpyHostToDevice, stream));
        out_head = std::make_unique<gpu::Buffer<Byte>>(packed_out_b + scale_out_b);
        const size_t n_groups = top_k * (k / 64U);
        const unsigned blocks = unsigned((n_groups + 255U) / 256U);
        bf16_to_iu4_g64_soa_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(d_g_bf16.p),
            out_head->p, reinterpret_cast<std::uint16_t *>(out_head->p + packed_out_b), n_groups);
        out_s2v = std::make_unique<gpu::Buffer<std::uint32_t>>(top_k);
        gpu::check(hipMemcpyAsync(out_s2v->p, sl.shortlist_to_vocab.data(),
                                  top_k * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));
        gpu::check(hipStreamSynchronize(stream));
        if (out_local_k) *out_local_k = unsigned(top_k);
        std::cout << "draft LM head shortlist -> iu4_g64_soa (replicated, 0 USB4 sync): top_k=" << top_k << "/" << rows
                  << " (" << std::fixed << std::setprecision(2)
                  << (double(out_head->n) / double(1000.0 * 1000.0)) << " MB / "
                  << (double(out_head->n) / double(1ULL << 20)) << " MiB, "
                  << std::setprecision(2) << sl.head_read_reduction() << "x smaller draft head, exact target)\n";
        return true;
    }
    bool build_draft_shortlist_iu4_hip(const strix::spec::DraftShortlist &sl,
                                       STRIX_GN_API(Stream_t) stream,
                                       std::unique_ptr<gpu::Buffer<Byte>> &out_head,
                                       std::unique_ptr<gpu::Buffer<std::uint32_t>> &out_s2v,
                                       unsigned ep_vocab_start = 0U,
                                       unsigned ep_vocab_count = 0U,
                                       unsigned *out_local_k = nullptr) {
        auto it = map.find("output.weight");
        if (it == map.end() || !sl.valid()) return false;
        const size_t k = size_t(it->second.info->dims[0]);
        const bool is_sharded = (ep_vocab_count > 0U && ep_vocab_count < sl.vocab_size);
        const size_t rows = is_sharded ? size_t(ep_vocab_count) : size_t(it->second.info->dims[1]);
        if ((!is_sharded && rows != sl.vocab_size) || (k % 64U) != 0U) return false;
        strix::spec::DraftShortlist local_sl;
        std::vector<std::uint32_t> global_s2v;
        const strix::spec::DraftShortlist *gather_sl = &sl;
        const std::uint32_t *s2v_src = sl.shortlist_to_vocab.data();
        if (is_sharded) {
            const std::uint32_t v0 = ep_vocab_start;
            const std::uint32_t v1 = ep_vocab_start + ep_vocab_count;
            std::vector<std::uint32_t> local_ids;
            for (std::uint32_t gid : sl.shortlist_to_vocab) {
                if (gid >= v0 && gid < v1) {
                    local_ids.push_back(gid - v0);
                    global_s2v.push_back(gid);
                }
            }
            if (local_ids.empty()) {
                out_head.reset();
                out_s2v.reset();
                if (out_local_k) *out_local_k = 0U;
                std::cout << "draft LM head shortlist (EP2 shard): local_k=0/" << sl.top_k
                          << " (0.00 MiB on this rank; winner received via exchange_argmax)\n";
                return true;
            }
            local_sl = strix::spec::build_draft_shortlist_from_ranked_ids(local_ids, rows);
            gather_sl = &local_sl;
            s2v_src = global_s2v.data();
        }
        const size_t top_k = gather_sl->top_k;
        const size_t packed_rb = k / 2U;
        const size_t scale_rb = (k / 64U) * 2U;
        const size_t packed_out_b = top_k * packed_rb;
        const size_t scale_out_b = top_k * scale_rb;
        out_head = std::make_unique<gpu::Buffer<Byte>>(packed_out_b + scale_out_b);
        if (it->second.dtype == GgmlType::IU4_G64_SOA) {
            const Byte *src_dev = it->second.dev->p;
            std::vector<std::uint8_t> h_packed(rows * packed_rb);
            std::vector<std::uint8_t> h_scales(rows * scale_rb);
            gpu::check(hipMemcpyAsync(h_packed.data(), src_dev, h_packed.size(),
                                      hipMemcpyDeviceToHost, stream));
            gpu::check(hipMemcpyAsync(h_scales.data(), src_dev + rows * packed_rb, h_scales.size(),
                                      hipMemcpyDeviceToHost, stream));
            gpu::check(hipStreamSynchronize(stream));
            auto g_packed = strix::spec::gather_draft_head_rows(*gather_sl, h_packed, packed_rb);
            auto g_scales = strix::spec::gather_draft_head_rows(*gather_sl, h_scales, scale_rb);
            gpu::check(hipMemcpyAsync(out_head->p, g_packed.data(), packed_out_b,
                                      hipMemcpyHostToDevice, stream));
            gpu::check(hipMemcpyAsync(out_head->p + packed_out_b, g_scales.data(), scale_out_b,
                                      hipMemcpyHostToDevice, stream));
        } else if (it->second.dtype == GgmlType::BF16) {
            const size_t bf16_rb = k * 2U;
            std::vector<std::uint8_t> h_bf16(rows * bf16_rb);
            gpu::check(hipMemcpyAsync(h_bf16.data(), it->second.dev->p, h_bf16.size(),
                                      hipMemcpyDeviceToHost, stream));
            gpu::check(hipStreamSynchronize(stream));
            auto g_bf16 = strix::spec::gather_draft_head_rows(*gather_sl, h_bf16, bf16_rb);
            gpu::Buffer<Byte> d_g_bf16(g_bf16.size());
            gpu::check(hipMemcpyAsync(d_g_bf16.p, g_bf16.data(), g_bf16.size(),
                                      hipMemcpyHostToDevice, stream));
            const size_t n_groups = top_k * (k / 64U);
            const unsigned blocks = unsigned((n_groups + 255U) / 256U);
            bf16_to_iu4_g64_soa_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(d_g_bf16.p),
                out_head->p, reinterpret_cast<std::uint16_t *>(out_head->p + packed_out_b), n_groups);
            gpu::check(hipStreamSynchronize(stream));
        } else {
            out_head.reset();
            return false;
        }
        out_s2v = std::make_unique<gpu::Buffer<std::uint32_t>>(top_k);
        gpu::check(hipMemcpyAsync(out_s2v->p, s2v_src,
                                  top_k * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream));
        gpu::check(hipStreamSynchronize(stream));
        if (out_local_k) *out_local_k = unsigned(top_k);
        std::cout << "draft LM head shortlist -> iu4_g64_soa: top_k=" << top_k << "/" << rows
                  << (is_sharded ? " (EP2 shard)" : "")
                  << " (" << std::fixed << std::setprecision(2)
                  << (double(out_head->n) / double(1000.0 * 1000.0)) << " MB / "
                  << (double(out_head->n) / double(1ULL << 20)) << " MiB, "
                  << std::setprecision(2) << sl.head_read_reduction() << "x smaller draft head, exact target)\n";
        return true;
    }
#else
    void quantize_dense_tensor(const std::string &name, DenseFmt fmt, STRIX_GN_API(Stream_t) stream,
                               size_t &bytes_before, size_t &bytes_after, unsigned &count) {
        if (fmt == DenseFmt::BF16) return;
        auto it = map.find(name);
        if (it == map.end() || it->second.dtype != GgmlType::BF16) return;
        if (it->second.info->dims.size() < 2) return;
        for (size_t di = 2; di < it->second.info->dims.size(); ++di)
            if (it->second.info->dims[di] != 1) return;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = size_t(it->second.info->dims[1]);
        if (fmt == DenseFmt::IU4 && (k % 64U) == 0U) {
            const size_t n_groups = rows * (k / 64U);
            const size_t packed_b = rows * (k / 2U);
            const size_t scale_b = n_groups * 2U;
            auto out = std::make_unique<gpu::Buffer<Byte>>(packed_b + scale_b);
            const unsigned blocks = unsigned((n_groups + 255U) / 256U);
            bf16_to_iu4_g64_soa_cuda_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(it->second.dev->p),
                out->p, reinterpret_cast<std::uint16_t *>(out->p + packed_b), n_groups);
            bytes_before += rows * k * 2U;
            bytes_after += packed_b + scale_b;
            total_bytes = total_bytes - rows * k * 2U + packed_b + scale_b;
            it->second.dev = std::move(out);
            it->second.dtype = GgmlType::IU4_G64_SOA;
            ++count;
        } else if ((k % 32U) == 0U) {
            const size_t n_blocks = rows * (k / 32U);
            const size_t code_b = rows * k;
            const size_t scale_b = n_blocks * 2U;
            auto out = std::make_unique<gpu::Buffer<Byte>>(code_b + scale_b);
            const unsigned blocks = unsigned((n_blocks + 255U) / 256U);
            bf16_to_q8_0_soa_cuda_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(it->second.dev->p),
                reinterpret_cast<std::int8_t *>(out->p),
                reinterpret_cast<std::uint16_t *>(out->p + code_b), n_blocks);
            bytes_before += rows * k * 2U;
            bytes_after += code_b + scale_b;
            total_bytes = total_bytes - rows * k * 2U + code_b + scale_b;
            it->second.dev = std::move(out);
            it->second.dtype = GgmlType::Q8_0_SOA;
            ++count;
        }
    }
    void quantize_all_dense(DenseFmt fmt, STRIX_GN_API(Stream_t) stream, const char *label) {
        if (fmt == DenseFmt::BF16) return;
        size_t before = 0, after = 0;
        unsigned count = 0;
        std::vector<std::string> names;
        names.reserve(map.size());
        for (const auto &[nm, _] : map)
            if (is_dense_proj_tensor(nm)) names.push_back(nm);
        for (const auto &nm : names)
            quantize_dense_tensor(nm, fmt, stream, before, after, count);
        gpu::check(cudaStreamSynchronize(stream));
        std::cout << label << " dense quant -> " << dense_fmt_name(fmt) << ": " << count << " tensors, "
                  << std::fixed << std::setprecision(2)
                  << (double(before) / double(1ULL << 30)) << " -> "
                  << (double(after) / double(1ULL << 30)) << " GiB ("
                  << (after > 0 ? double(before) / double(after) : 0.0) << "x smaller, zero disk repack)\n";
    }
    void quantize_output_head_soa(DenseFmt fmt, STRIX_GN_API(Stream_t) stream) {
        if (fmt == DenseFmt::BF16) return;
        size_t before = 0, after = 0;
        unsigned count = 0;
        quantize_dense_tensor("output.weight", fmt, stream, before, after, count);
        gpu::check(cudaStreamSynchronize(stream));
        if (count > 0) {
            std::cout << "output.weight quant -> " << dense_fmt_name(fmt) << "_soa: " << std::fixed
                      << std::setprecision(2) << (double(before) / double(1ULL << 30)) << " -> "
                      << (double(after) / double(1ULL << 30)) << " GiB ("
                      << (double(before) / double(after)) << "x smaller)\n";
        }
    }
    // Build a separate IU4_G64_SOA copy of output.weight for MTP draft head without modifying target head.
    // Keeps target tokens 127/127 bit-exact against target-only (K=0).
    std::unique_ptr<gpu::Buffer<Byte>> build_draft_head_iu4_cuda(const std::uint16_t *src_bf16,
                                                                 size_t rows, size_t k,
                                                                 STRIX_GN_API(Stream_t) stream) {
        if ((k % 64U) != 0U) return nullptr;
        const size_t n_groups = rows * (k / 64U);
        const size_t packed_b = rows * (k / 2U);
        const size_t scale_b = n_groups * 2U;
        auto out = std::make_unique<gpu::Buffer<Byte>>(packed_b + scale_b);
        const unsigned blocks = unsigned((n_groups + 255U) / 256U);
        bf16_to_iu4_g64_soa_cuda_kernel<<<blocks, 256, 0, stream>>>(
            src_bf16, out->p, reinterpret_cast<std::uint16_t *>(out->p + packed_b), n_groups);
        gpu::check(cudaStreamSynchronize(stream));
        std::cout << "draft LM head -> iu4_g64_soa: " << std::fixed << std::setprecision(1)
                  << (double(out->n) / double(1ULL << 20)) << " MiB (separate draft head, exact target)\n";
        return out;
    }
    // Materialize a contiguous top-K IU4_G64_SOA draft head using strix::spec::gather_draft_head_rows.
    // Target verification continues to use the full-vocabulary output.weight (128/128 exact).
    bool build_draft_shortlist_iu4_cuda(const strix::spec::DraftShortlist &sl,
                                        STRIX_GN_API(Stream_t) stream,
                                        std::unique_ptr<gpu::Buffer<Byte>> &out_head,
                                        std::unique_ptr<gpu::Buffer<std::uint32_t>> &out_s2v) {
        auto it = map.find("output.weight");
        if (it == map.end() || !sl.valid()) return false;
        const size_t k = size_t(it->second.info->dims[0]);
        const size_t rows = size_t(it->second.info->dims[1]);
        if (rows != sl.vocab_size || (k % 64U) != 0U) return false;
        const size_t top_k = sl.top_k;
        const size_t packed_rb = k / 2U;
        const size_t scale_rb = (k / 64U) * 2U;
        const size_t packed_out_b = top_k * packed_rb;
        const size_t scale_out_b = top_k * scale_rb;
        out_head = std::make_unique<gpu::Buffer<Byte>>(packed_out_b + scale_out_b);
        if (it->second.dtype == GgmlType::IU4_G64_SOA) {
            const Byte *src_dev = it->second.dev->p;
            std::vector<std::uint8_t> h_packed(rows * packed_rb);
            std::vector<std::uint8_t> h_scales(rows * scale_rb);
            gpu::check(cudaMemcpyAsync(h_packed.data(), src_dev, h_packed.size(),
                                       cudaMemcpyDeviceToHost, stream));
            gpu::check(cudaMemcpyAsync(h_scales.data(), src_dev + rows * packed_rb, h_scales.size(),
                                       cudaMemcpyDeviceToHost, stream));
            gpu::check(cudaStreamSynchronize(stream));
            auto g_packed = strix::spec::gather_draft_head_rows(sl, h_packed, packed_rb);
            auto g_scales = strix::spec::gather_draft_head_rows(sl, h_scales, scale_rb);
            gpu::check(cudaMemcpyAsync(out_head->p, g_packed.data(), packed_out_b,
                                       cudaMemcpyHostToDevice, stream));
            gpu::check(cudaMemcpyAsync(out_head->p + packed_out_b, g_scales.data(), scale_out_b,
                                       cudaMemcpyHostToDevice, stream));
        } else if (it->second.dtype == GgmlType::BF16) {
            const size_t bf16_rb = k * 2U;
            std::vector<std::uint8_t> h_bf16(rows * bf16_rb);
            gpu::check(cudaMemcpyAsync(h_bf16.data(), it->second.dev->p, h_bf16.size(),
                                       cudaMemcpyDeviceToHost, stream));
            gpu::check(cudaStreamSynchronize(stream));
            auto g_bf16 = strix::spec::gather_draft_head_rows(sl, h_bf16, bf16_rb);
            gpu::Buffer<Byte> d_g_bf16(g_bf16.size());
            gpu::check(cudaMemcpyAsync(d_g_bf16.p, g_bf16.data(), g_bf16.size(),
                                       cudaMemcpyHostToDevice, stream));
            const size_t n_groups = top_k * (k / 64U);
            const unsigned blocks = unsigned((n_groups + 255U) / 256U);
            bf16_to_iu4_g64_soa_cuda_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(d_g_bf16.p),
                out_head->p, reinterpret_cast<std::uint16_t *>(out_head->p + packed_out_b), n_groups);
            gpu::check(cudaStreamSynchronize(stream));
        } else {
            out_head.reset();
            return false;
        }
        out_s2v = std::make_unique<gpu::Buffer<std::uint32_t>>(top_k);
        gpu::check(cudaMemcpyAsync(out_s2v->p, sl.shortlist_to_vocab.data(),
                                   top_k * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
        gpu::check(cudaStreamSynchronize(stream));
        std::cout << "draft LM head shortlist -> iu4_g64_soa: top_k=" << top_k << "/" << rows
                  << " (" << std::fixed << std::setprecision(2)
                  << (double(out_head->n) / double(1000.0 * 1000.0)) << " MB / "
                  << (double(out_head->n) / double(1ULL << 20)) << " MiB, "
                  << std::setprecision(2) << sl.head_read_reduction() << "x smaller draft head, exact target)\n";
        return true;
    }
#endif
    void split_all_mxfp4_to_soa(STRIX_GN_API(Stream_t) stream, const char *label);
};

// ---------------------------------------------------------------------------
// CUDA / HIP Graph wrapper
// ---------------------------------------------------------------------------
struct DecodeGraph {
    STRIX_GN_API(Graph_t) graph = nullptr;
    STRIX_GN_API(GraphExec_t) exec = nullptr;
    bool captured = false;
    DecodeGraph() = default;
    DecodeGraph(const DecodeGraph &) = delete;
    DecodeGraph &operator=(const DecodeGraph &) = delete;
    ~DecodeGraph() { reset(); }
    void reset() {
        if (exec) { (void)STRIX_GN_API(GraphExecDestroy)(exec); exec = nullptr; }
        if (graph) { (void)STRIX_GN_API(GraphDestroy)(graph); graph = nullptr; }
        captured = false;
    }
    template <class Fn> void launch(STRIX_GN_API(Stream_t) stream, Fn &&fn) {
        if (captured) {
            gpu::check(STRIX_GN_API(GraphLaunch)(exec, stream));
            return;
        }
        gpu::check(STRIX_GN_API(StreamBeginCapture)(stream, STRIX_GN_API(StreamCaptureModeGlobal)));
        fn();
        gpu::check(STRIX_GN_API(StreamEndCapture)(stream, &graph));
        gpu::check(STRIX_GN_API(GraphInstantiate)(&exec, graph, nullptr, nullptr, 0));
        captured = true;
        gpu::check(STRIX_GN_API(GraphLaunch)(exec, stream));
    }
};

// ---------------------------------------------------------------------------
// cuBLAS / hipBLAS BF16 / F32 GEMM wrapper
// ---------------------------------------------------------------------------
__global__ void bf16_to_f32_kernel(const std::uint16_t *__restrict__ src, float *__restrict__ dst, size_t n);

struct CublasCtx {
#if defined(__HIPCC__) && defined(STRIX_NANO_USE_HIPBLAS)
    static constexpr int kMoeStreams = 4;
    hipblasHandle_t handle = nullptr;
    hipblasHandle_t moe_handles[kMoeStreams]{};
    hipStream_t moe_streams[kMoeStreams]{};
    hipEvent_t moe_fork_ev{}, moe_join_ev[kMoeStreams]{};
    // gfx1151 WMMA fast path: hipblasGemmEx(BF16, BF16 -> BF16, COMPUTE_32F) is ~10x faster than BF16 -> F32!
    mutable std::uint16_t *c_bf16 = nullptr;
    mutable size_t c_bf16_cap = 0;
    mutable std::uint16_t *moe_c_bf16[kMoeStreams]{};
    mutable size_t moe_c_bf16_cap[kMoeStreams]{};
    void ensure_c_buf(std::uint16_t *&buf, size_t &cap, size_t need) const {
        if (cap >= need) return;
        if (buf) (void)hipFree(buf);
        const size_t alloc_n = std::max(need, size_t(1ULL << 20));
        gpu::check(hipMalloc(reinterpret_cast<void **>(&buf), alloc_n * sizeof(std::uint16_t)));
        cap = alloc_n;
    }
    CublasCtx() {
        if (hipblasCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("hipblasCreate failed");
        for (int i = 0; i < kMoeStreams; ++i) {
            if (hipblasCreate(&moe_handles[i]) != HIPBLAS_STATUS_SUCCESS)
                throw std::runtime_error("hipblasCreate(moe) failed");
            gpu::check(hipStreamCreateWithFlags(&moe_streams[i], hipStreamNonBlocking));
            if (hipblasSetStream(moe_handles[i], moe_streams[i]) != HIPBLAS_STATUS_SUCCESS)
                throw std::runtime_error("hipblasSetStream(moe) failed");
            gpu::check(hipEventCreateWithFlags(&moe_join_ev[i], hipEventDisableTiming));
        }
        gpu::check(hipEventCreateWithFlags(&moe_fork_ev, hipEventDisableTiming));
        if (const char *pq = strix::envcfg::lookup_unrecorded("STRIX_NANO_PROBE_HW_QUEUES");
            pq != nullptr && pq[0] == '1') {
            const auto rep = strix::hip::core::probe_streams_concurrent(moe_streams, kMoeStreams);
            std::cout << rep.summary() << "\n";
        }
    }
    ~CublasCtx() {
        if (c_bf16) (void)hipFree(c_bf16);
        for (int i = 0; i < kMoeStreams; ++i) {
            if (moe_c_bf16[i]) (void)hipFree(moe_c_bf16[i]);
            (void)hipEventDestroy(moe_join_ev[i]);
            if (moe_handles[i]) (void)hipblasDestroy(moe_handles[i]);
            if (moe_streams[i]) (void)hipStreamDestroy(moe_streams[i]);
        }
        (void)hipEventDestroy(moe_fork_ev);
        if (handle) (void)hipblasDestroy(handle);
    }
    CublasCtx(const CublasCtx &) = delete;
    CublasCtx &operator=(const CublasCtx &) = delete;
    void set_stream(hipStream_t s) const {
        if (hipblasSetStream(handle, s) != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("hipblasSetStream failed");
    }
    void gemm_bf16_bf16_raw(hipblasHandle_t h, const void *W_bf16, const std::uint16_t *X_bf16,
                            std::uint16_t *Y_bf16, unsigned M, unsigned k, unsigned rows) const {
        const float alpha = 1.f, beta = 0.f;
        hipblasStatus_t st = hipblasGemmEx(
            h, HIPBLAS_OP_T, HIPBLAS_OP_N, int(rows), int(M), int(k), &alpha, W_bf16, HIP_R_16BF, int(k),
            X_bf16, HIP_R_16BF, int(k), &beta, Y_bf16, HIP_R_16BF, int(rows), HIPBLAS_COMPUTE_32F,
            HIPBLAS_GEMM_DEFAULT);
        if (st != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("hipblasGemmEx(BF16->BF16) failed: " + std::to_string(int(st)));
    }
    void gemm_bf16_f32(const void *W_bf16, const std::uint16_t *X_bf16, float *Y_f32, unsigned M,
                       unsigned k, unsigned rows, hipStream_t stream) const {
        if (M == 0) return;
        set_stream(stream);
        const size_t n = size_t(M) * rows;
        ensure_c_buf(c_bf16, c_bf16_cap, n);
        gemm_bf16_bf16_raw(handle, W_bf16, X_bf16, c_bf16, M, k, rows);
        const unsigned blocks = unsigned(std::min<size_t>(((n >> 2) + 255) / 256 + 1, 65535));
        bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(c_bf16, Y_f32, n);
    }
    void gemm_bf16_f32_on_moe(int sidx, const void *W_bf16, const std::uint16_t *X_bf16, float *Y_f32,
                              unsigned M, unsigned k, unsigned rows) const {
        if (M == 0) return;
        const size_t n = size_t(M) * rows;
        ensure_c_buf(moe_c_bf16[sidx], moe_c_bf16_cap[sidx], n);
        gemm_bf16_bf16_raw(moe_handles[sidx], W_bf16, X_bf16, moe_c_bf16[sidx], M, k, rows);
        const unsigned blocks = unsigned(std::min<size_t>(((n >> 2) + 255) / 256 + 1, 65535));
        bf16_to_f32_kernel<<<blocks, 256, 0, moe_streams[sidx]>>>(moe_c_bf16[sidx], Y_f32, n);
    }
    void gemm_bf16_bf16_on_moe(int sidx, const void *W_bf16, const std::uint16_t *X_bf16, std::uint16_t *Y_bf16,
                               unsigned M, unsigned k, unsigned rows) const {
        if (M == 0) return;
        gemm_bf16_bf16_raw(moe_handles[sidx], W_bf16, X_bf16, Y_bf16, M, k, rows);
    }
    void moe_fork(hipStream_t main_s) const {
        gpu::check(hipEventRecord(moe_fork_ev, main_s));
        for (int i = 0; i < kMoeStreams; ++i)
            gpu::check(hipStreamWaitEvent(moe_streams[i], moe_fork_ev, 0));
    }
    void moe_join(hipStream_t main_s) const {
        for (int i = 0; i < kMoeStreams; ++i) {
            gpu::check(hipEventRecord(moe_join_ev[i], moe_streams[i]));
            gpu::check(hipStreamWaitEvent(main_s, moe_join_ev[i], 0));
        }
    }
    void gemm_f32(const void *W_f32, const float *X_f32, float *Y_f32, unsigned M, unsigned k,
                  unsigned rows, hipStream_t stream) const {
        if (M == 0) return;
        set_stream(stream);
        const float alpha = 1.f, beta = 0.f;
        hipblasStatus_t st = hipblasGemmEx(
            handle, HIPBLAS_OP_T, HIPBLAS_OP_N, int(rows), int(M), int(k), &alpha, W_f32, HIP_R_32F, int(k),
            X_f32, HIP_R_32F, int(k), &beta, Y_f32, HIP_R_32F, int(rows), HIPBLAS_COMPUTE_32F,
            HIPBLAS_GEMM_DEFAULT);
        if (st != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("hipblasGemmEx(F32) failed: " + std::to_string(int(st)));
    }
#elif !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
    static constexpr int kMoeStreams = 4;
    cublasHandle_t handle = nullptr;
    cublasHandle_t moe_handles[kMoeStreams]{};
    cudaStream_t moe_streams[kMoeStreams]{};
    cudaEvent_t moe_fork_ev{}, moe_join_ev[kMoeStreams]{};
    CublasCtx() {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasCreate failed");
        for (int i = 0; i < kMoeStreams; ++i) {
            if (cublasCreate(&moe_handles[i]) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cublasCreate(moe) failed");
            gpu::check(cudaStreamCreateWithFlags(&moe_streams[i], cudaStreamNonBlocking));
            if (cublasSetStream(moe_handles[i], moe_streams[i]) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cublasSetStream(moe) failed");
            gpu::check(cudaEventCreateWithFlags(&moe_join_ev[i], cudaEventDisableTiming));
        }
        gpu::check(cudaEventCreateWithFlags(&moe_fork_ev, cudaEventDisableTiming));
    }
    ~CublasCtx() {
        (void)cudaEventDestroy(moe_fork_ev);
        for (int i = 0; i < kMoeStreams; ++i) {
            (void)cudaEventDestroy(moe_join_ev[i]);
            if (moe_handles[i]) (void)cublasDestroy(moe_handles[i]);
            if (moe_streams[i]) (void)cudaStreamDestroy(moe_streams[i]);
        }
        if (handle) (void)cublasDestroy(handle);
    }
    CublasCtx(const CublasCtx &) = delete;
    CublasCtx &operator=(const CublasCtx &) = delete;
    void set_stream(cudaStream_t s) const {
        if (cublasSetStream(handle, s) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasSetStream failed");
    }
    void gemm_bf16_f32(const void *W_bf16, const std::uint16_t *X_bf16, float *Y_f32, unsigned M,
                       unsigned k, unsigned rows, cudaStream_t stream) const {
        if (M == 0) return;
        set_stream(stream);
        const float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(M), int(k), &alpha, W_bf16, CUDA_R_16BF, int(k),
            X_bf16, CUDA_R_16BF, int(k), &beta, Y_f32, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx(BF16) failed: " + std::to_string(int(st)));
    }
    void gemm_bf16_f32_on_moe(int sidx, const void *W_bf16, const std::uint16_t *X_bf16, float *Y_f32,
                              unsigned M, unsigned k, unsigned rows) const {
        if (M == 0) return;
        const float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmEx(
            moe_handles[sidx], CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(M), int(k), &alpha, W_bf16, CUDA_R_16BF, int(k),
            X_bf16, CUDA_R_16BF, int(k), &beta, Y_f32, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx(BF16-moe) failed: " + std::to_string(int(st)));
    }
    void moe_fork(cudaStream_t main_s) const {
        gpu::check(cudaEventRecord(moe_fork_ev, main_s));
        for (int i = 0; i < kMoeStreams; ++i)
            gpu::check(cudaStreamWaitEvent(moe_streams[i], moe_fork_ev, 0));
    }
    void moe_join(cudaStream_t main_s) const {
        for (int i = 0; i < kMoeStreams; ++i) {
            gpu::check(cudaEventRecord(moe_join_ev[i], moe_streams[i]));
            gpu::check(cudaStreamWaitEvent(main_s, moe_join_ev[i], 0));
        }
    }
    void gemm_f32(const void *W_f32, const float *X_f32, float *Y_f32, unsigned M, unsigned k,
                  unsigned rows, cudaStream_t stream) const {
        if (M == 0) return;
        set_stream(stream);
        const float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(M), int(k), &alpha, W_f32, CUDA_R_32F, int(k),
            X_f32, CUDA_R_32F, int(k), &beta, Y_f32, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx(F32/TF32) failed: " + std::to_string(int(st)));
    }
#endif
};

// ---------------------------------------------------------------------------
// Core device kernels (decode + batched prefill + Blackwell TC MoE + reg GDP)
// ---------------------------------------------------------------------------
__global__ void bf16_to_f32_kernel(const std::uint16_t *__restrict__ src, float *__restrict__ dst, size_t n) {
    const size_t idx4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride4 = size_t(gridDim.x) * blockDim.x;
    const size_t n4 = n >> 2;
    const uint2 *s2 = reinterpret_cast<const uint2 *>(src);
    float4 *d4 = reinterpret_cast<float4 *>(dst);
    for (size_t i = idx4; i < n4; i += stride4) {
        const uint2 v = s2[i];
        d4[i] = make_float4(bf16_to_f32(std::uint16_t(v.x)), bf16_to_f32(std::uint16_t(v.x >> 16)),
                            bf16_to_f32(std::uint16_t(v.y)), bf16_to_f32(std::uint16_t(v.y >> 16)));
    }
    for (size_t idx = (n4 << 2) + idx4; idx < n; idx += stride4)
        dst[idx] = bf16_to_f32(src[idx]);
}

__global__ void f32_to_bf16_kernel(const float *__restrict__ src, std::uint16_t *__restrict__ dst, size_t n) {
    const size_t idx4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride4 = size_t(gridDim.x) * blockDim.x;
    const size_t n4 = n >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(src);
    uint2 *d2 = reinterpret_cast<uint2 *>(dst);
    for (size_t i = idx4; i < n4; i += stride4) {
        const float4 v = s4[i];
        const unsigned b0 = f32_to_bf16_rne(v.x), b1 = f32_to_bf16_rne(v.y);
        const unsigned b2 = f32_to_bf16_rne(v.z), b3 = f32_to_bf16_rne(v.w);
        d2[i] = make_uint2(b0 | (b1 << 16U), b2 | (b3 << 16U));
    }
    for (size_t idx = (n4 << 2) + idx4; idx < n; idx += stride4)
        dst[idx] = f32_to_bf16_rne(src[idx]);
}

__global__ void apply_sq_clamp_f32_to_bf16_kernel(const float *__restrict__ src,
                                                  std::uint16_t *__restrict__ dst, size_t n, float clamp) {
    const size_t idx4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride4 = size_t(gridDim.x) * blockDim.x;
    const size_t n4 = n >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(src);
    uint2 *d2 = reinterpret_cast<uint2 *>(dst);
    for (size_t i = idx4; i < n4; i += stride4) {
        const float4 v = s4[i];
        const unsigned b0 = f32_to_bf16_rne(apply_sq_clamp(v.x, clamp));
        const unsigned b1 = f32_to_bf16_rne(apply_sq_clamp(v.y, clamp));
        const unsigned b2 = f32_to_bf16_rne(apply_sq_clamp(v.z, clamp));
        const unsigned b3 = f32_to_bf16_rne(apply_sq_clamp(v.w, clamp));
        d2[i] = make_uint2(b0 | (b1 << 16U), b2 | (b3 << 16U));
    }
    for (size_t idx = (n4 << 2) + idx4; idx < n; idx += stride4)
        dst[idx] = f32_to_bf16_rne(apply_sq_clamp(src[idx], clamp));
}

__global__ void apply_sq_clamp_bf16_inplace_kernel(std::uint16_t *__restrict__ y, size_t n, float clamp) {
    const size_t idx4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride4 = size_t(gridDim.x) * blockDim.x;
    const size_t n4 = n >> 2;
    uint2 *y2 = reinterpret_cast<uint2 *>(y);
    for (size_t i = idx4; i < n4; i += stride4) {
        const uint2 v = y2[i];
        const unsigned b0 = f32_to_bf16_rne(apply_sq_clamp(bf16_to_f32(std::uint16_t(v.x)), clamp));
        const unsigned b1 = f32_to_bf16_rne(apply_sq_clamp(bf16_to_f32(std::uint16_t(v.x >> 16)), clamp));
        const unsigned b2 = f32_to_bf16_rne(apply_sq_clamp(bf16_to_f32(std::uint16_t(v.y)), clamp));
        const unsigned b3 = f32_to_bf16_rne(apply_sq_clamp(bf16_to_f32(std::uint16_t(v.y >> 16)), clamp));
        y2[i] = make_uint2(b0 | (b1 << 16U), b2 | (b3 << 16U));
    }
    for (size_t idx = (n4 << 2) + idx4; idx < n; idx += stride4)
        y[idx] = f32_to_bf16_rne(apply_sq_clamp(bf16_to_f32(y[idx]), clamp));
}

__global__ void apply_sq_clamp_inplace_kernel(float *__restrict__ y, size_t n, float clamp) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += stride)
        y[idx] = apply_sq_clamp(y[idx], clamp);
}

// Vectorized BF16 GEMV (decode) — smem-cached x + __ldg uint4 streaming loads
template <int RPB = 8>
__global__ void matvec_bf16_kernel(const std::uint16_t *__restrict__ W, const float *__restrict__ x,
                                   float *__restrict__ y, unsigned k, unsigned rows, float clamp) {
#ifdef __HIPCC__
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const std::uint16_t *wrow = W + size_t(r) * k;
    float sum = 0.f;
    if ((k & 7U) == 0U) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        const unsigned n8 = k >> 3;
        unsigned j = lane;
        for (; j + 96U < n8; j += 128U) {
            const uint4 wv0 = load_nt_u4(w4 + j);
            const uint4 wv1 = load_nt_u4(w4 + j + 32U);
            const uint4 wv2 = load_nt_u4(w4 + j + 64U);
            const uint4 wv3 = load_nt_u4(w4 + j + 96U);
            auto acc8 = [&](const uint4 wv, unsigned jj) {
                const float4 xa = __ldg(x4 + jj * 2), xb = __ldg(x4 + jj * 2 + 1);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.x)), xa.x, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.y)), xa.z, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.z)), xb.x, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.w)), xb.z, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
            };
            acc8(wv0, j); acc8(wv1, j + 32U); acc8(wv2, j + 64U); acc8(wv3, j + 96U);
        }
        for (; j < n8; j += 32U) {
            const uint4 wv = load_nt_u4(w4 + j);
            const float4 xa = __ldg(x4 + j * 2), xb = __ldg(x4 + j * 2 + 1);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x)), xa.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y)), xa.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z)), xb.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w)), xb.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U)
            sum = fmaf(bf16_to_f32(wrow[j]), x[j], sum);
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[r] = apply_sq_clamp(sum, clamp);
#else
    extern __shared__ float s_x[];
    const bool use_smem = (k <= 12288U) && ((k & 7U) == 0U);
    if (use_smem) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        float4 *sx4 = reinterpret_cast<float4 *>(s_x);
        const unsigned k4 = k >> 2;
        for (unsigned j = threadIdx.x; j < k4; j += blockDim.x)
            sx4[j] = __ldg(x4 + j);
        __syncthreads();
    }
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const std::uint16_t *wrow = W + size_t(r) * k;
    float sum = 0.f;
    if ((k & 7U) == 0U) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        const float4 *x4 = use_smem ? reinterpret_cast<const float4 *>(s_x)
                                    : reinterpret_cast<const float4 *>(x);
        const unsigned k8 = k >> 3;
        for (unsigned j = lane; j < k8; j += 32U) {
            const uint4 wv = __ldg(w4 + j);
            const float4 xa = x4[j * 2], xb = x4[j * 2 + 1];
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x)), xa.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y)), xa.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z)), xb.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w)), xb.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U)
            sum = fmaf(bf16_to_f32(wrow[j]), x[j], sum);
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[r] = apply_sq_clamp(sum, clamp);
#endif
}

// Helper for fused multi-matrix BF16 GEMV sharing ONE smem-cached input vector x
__device__ __forceinline__ float bf16_dot_row_smem(const std::uint16_t *__restrict__ wrow,
                                                   const float4 *__restrict__ sx4, unsigned k8,
                                                   unsigned lane) {
    const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
    float sum = 0.f;
    for (unsigned j = lane; j < k8; j += 32U) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = sx4[j * 2], xb = sx4[j * 2 + 1];
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.x)), xa.x, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.y)), xa.z, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.z)), xb.x, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.w)), xb.z, sum);
        sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
    }
    return warp_sum32(sum);
}

// Fused multi-matrix BF16 GEMM for small M in [2..4] (MTP verify!)
// Reads each weight row ONCE across all M tokens with __ldg uint4 loads!
template <int RPB = 8, int BM = 4>
__device__ __forceinline__ void bf16_dot_row_small(const std::uint16_t *__restrict__ wrow,
                                                   const float *__restrict__ X, unsigned M,
                                                   unsigned k, unsigned lane, float *yout_base,
                                                   unsigned out_stride) {
    float sum[BM]{};
    const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
    const unsigned k8 = k >> 3;
    for (unsigned j = lane; j < k8; j += 32U) {
        const uint4 wv = __ldg(w4 + j);
        const float f0 = bf16_to_f32(std::uint16_t(wv.x)), f1 = bf16_to_f32(std::uint16_t(wv.x >> 16));
        const float f2 = bf16_to_f32(std::uint16_t(wv.y)), f3 = bf16_to_f32(std::uint16_t(wv.y >> 16));
        const float f4 = bf16_to_f32(std::uint16_t(wv.z)), f5 = bf16_to_f32(std::uint16_t(wv.z >> 16));
        const float f6 = bf16_to_f32(std::uint16_t(wv.w)), f7 = bf16_to_f32(std::uint16_t(wv.w >> 16));
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < M) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                const float4 xa = __ldg(x4 + j * 2), xb = __ldg(x4 + j * 2 + 1);
                float s = sum[m];
                s = fmaf(f0, xa.x, s); s = fmaf(f1, xa.y, s); s = fmaf(f2, xa.z, s); s = fmaf(f3, xa.w, s);
                s = fmaf(f4, xb.x, s); s = fmaf(f5, xb.y, s); s = fmaf(f6, xb.z, s); s = fmaf(f7, xb.w, s);
                sum[m] = s;
            }
        }
    }
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        if (m < M) {
            const float v = warp_sum32(sum[m]);
            if (lane == 0) yout_base[size_t(m) * out_stride] = v;
        }
    }
}

template <int RPB = 8, int BM = 4>
__global__ void matmat_bf16_gdp6_small_kernel(
    const std::uint16_t *__restrict__ Wq, float *__restrict__ yq, unsigned rq,
    const std::uint16_t *__restrict__ Wk, float *__restrict__ yk, unsigned rk,
    const std::uint16_t *__restrict__ Wv, float *__restrict__ yv, unsigned rv,
    const std::uint16_t *__restrict__ Wb, float *__restrict__ yb, unsigned rb,
    const std::uint16_t *__restrict__ Wa, float *__restrict__ ya, unsigned ra,
    const std::uint16_t *__restrict__ Wg, float *__restrict__ yg, unsigned rg,
    const float *__restrict__ X, unsigned M, unsigned k) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint16_t *wrow = nullptr;
    float *yout = nullptr;
    unsigned stride = 0;
    if (r < rq) { wrow = Wq + size_t(r) * k; yout = yq + r; stride = rq; }
    else if ((r -= rq) < rk) { wrow = Wk + size_t(r) * k; yout = yk + r; stride = rk; }
    else if ((r -= rk) < rv) { wrow = Wv + size_t(r) * k; yout = yv + r; stride = rv; }
    else if ((r -= rv) < rg) { wrow = Wg + size_t(r) * k; yout = yg + r; stride = rg; }
    else if ((r -= rg) < rb) { wrow = Wb + size_t(r) * k; yout = yb + r; stride = rb; }
    else if ((r -= rb) < ra) { wrow = Wa + size_t(r) * k; yout = ya + r; stride = ra; }
    else return;
    bf16_dot_row_small<RPB, BM>(wrow, X, M, k, lane, yout, stride);
}

template <int RPB = 8, int BM = 4>
__global__ void matmat_bf16_attn4_small_kernel(
    const std::uint16_t *__restrict__ Wq, float *__restrict__ yq, unsigned rq,
    const std::uint16_t *__restrict__ Wk, float *__restrict__ yk, unsigned rk,
    const std::uint16_t *__restrict__ Wv, float *__restrict__ yv, unsigned rv,
    const std::uint16_t *__restrict__ Wi, float *__restrict__ yi, unsigned ri,
    const float *__restrict__ X, unsigned M, unsigned k) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint16_t *wrow = nullptr;
    float *yout = nullptr;
    unsigned stride = 0;
    if (r < rq) { wrow = Wq + size_t(r) * k; yout = yq + r; stride = rq; }
    else if ((r -= rq) < rk) { wrow = Wk + size_t(r) * k; yout = yk + r; stride = rk; }
    else if ((r -= rk) < rv) { wrow = Wv + size_t(r) * k; yout = yv + r; stride = rv; }
    else if ((r -= rv) < ri) { wrow = Wi + size_t(r) * k; yout = yi + r; stride = ri; }
    else return;
    bf16_dot_row_small<RPB, BM>(wrow, X, M, k, lane, yout, stride);
}

template <int RPB = 8, int BM = 4>
__global__ void matmat_bf16_pair_small_kernel(
    const std::uint16_t *__restrict__ W0, float *__restrict__ y0, unsigned r0,
    const std::uint16_t *__restrict__ W1, float *__restrict__ y1, unsigned r1,
    const float *__restrict__ X, unsigned M, unsigned k) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint16_t *wrow = nullptr;
    float *yout = nullptr;
    unsigned stride = 0;
    if (r < r0) { wrow = W0 + size_t(r) * k; yout = y0 + r; stride = r0; }
    else if ((r -= r0) < r1) { wrow = W1 + size_t(r) * k; yout = y1 + r; stride = r1; }
    else return;
    bf16_dot_row_small<RPB, BM>(wrow, X, M, k, lane, yout, stride);
}

// Fused 6-matrix GDP projection GEMV (q, k, v, beta, alpha, gate) in ONE launch!
// Loads x ONCE into smem; saturates all 188 SMs even for tiny beta/alpha rows.
template <int RPB = 8>
__global__ void matvec_bf16_gdp6_kernel(
    const std::uint16_t *__restrict__ Wq, float *__restrict__ yq, unsigned rq,
    const std::uint16_t *__restrict__ Wk, float *__restrict__ yk, unsigned rk,
    const std::uint16_t *__restrict__ Wv, float *__restrict__ yv, unsigned rv,
    const std::uint16_t *__restrict__ Wb, float *__restrict__ yb, unsigned rb,
    const std::uint16_t *__restrict__ Wa, float *__restrict__ ya, unsigned ra,
    const std::uint16_t *__restrict__ Wg, float *__restrict__ yg, unsigned rg,
    const float *__restrict__ x, unsigned k) {
    extern __shared__ float s_x[];
    const unsigned k4 = k >> 2, k8 = k >> 3;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *sx4 = reinterpret_cast<float4 *>(s_x);
    for (unsigned j = threadIdx.x; j < k4; j += blockDim.x)
        sx4[j] = __ldg(x4 + j);
    __syncthreads();

    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint16_t *wrow = nullptr;
    float *yout = nullptr;
    if (r < rq) { wrow = Wq + size_t(r) * k; yout = yq + r; }
    else if ((r -= rq) < rk) { wrow = Wk + size_t(r) * k; yout = yk + r; }
    else if ((r -= rk) < rv) { wrow = Wv + size_t(r) * k; yout = yv + r; }
    else if ((r -= rv) < rg) { wrow = Wg + size_t(r) * k; yout = yg + r; }
    else if ((r -= rg) < rb) { wrow = Wb + size_t(r) * k; yout = yb + r; }
    else if ((r -= rb) < ra) { wrow = Wa + size_t(r) * k; yout = ya + r; }
    else return;
    const float s = bf16_dot_row_smem(wrow, sx4, k8, lane);
    if (lane == 0) *yout = s;
}

// Fused 4-matrix Attention projection GEMV (q, k, v, idx_k) in ONE launch!
template <int RPB = 8>
__global__ void matvec_bf16_attn4_kernel(
    const std::uint16_t *__restrict__ Wq, float *__restrict__ yq, unsigned rq,
    const std::uint16_t *__restrict__ Wk, float *__restrict__ yk, unsigned rk,
    const std::uint16_t *__restrict__ Wv, float *__restrict__ yv, unsigned rv,
    const std::uint16_t *__restrict__ Wi, float *__restrict__ yi, unsigned ri,
    const float *__restrict__ x, unsigned k) {
    extern __shared__ float s_x[];
    const unsigned k4 = k >> 2, k8 = k >> 3;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *sx4 = reinterpret_cast<float4 *>(s_x);
    for (unsigned j = threadIdx.x; j < k4; j += blockDim.x)
        sx4[j] = __ldg(x4 + j);
    __syncthreads();

    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint16_t *wrow = nullptr;
    float *yout = nullptr;
    if (r < rq) { wrow = Wq + size_t(r) * k; yout = yq + r; }
    else if ((r -= rq) < rk) { wrow = Wk + size_t(r) * k; yout = yk + r; }
    else if ((r -= rk) < rv) { wrow = Wv + size_t(r) * k; yout = yv + r; }
    else if ((r -= rv) < ri) { wrow = Wi + size_t(r) * k; yout = yi + r; }
    else return;
    const float s = bf16_dot_row_smem(wrow, sx4, k8, lane);
    if (lane == 0) *yout = s;
}

// Fused 2-matrix BF16 GEMV sharing ONE input x (e.g. ffn_gate_inp + ffn_latent_down)
template <int RPB = 8>
__global__ void matvec_bf16_pair_kernel(
    const std::uint16_t *__restrict__ W0, float *__restrict__ y0, unsigned r0,
    const std::uint16_t *__restrict__ W1, float *__restrict__ y1, unsigned r1,
    const float *__restrict__ x, unsigned k) {
    extern __shared__ float s_x[];
    const unsigned k4 = k >> 2, k8 = k >> 3;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *sx4 = reinterpret_cast<float4 *>(s_x);
    for (unsigned j = threadIdx.x; j < k4; j += blockDim.x)
        sx4[j] = __ldg(x4 + j);
    __syncthreads();

    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    unsigned r = blockIdx.x * RPB + wid;
    const std::uint16_t *wrow = nullptr;
    float *yout = nullptr;
    if (r < r0) { wrow = W0 + size_t(r) * k; yout = y0 + r; }
    else if ((r -= r0) < r1) { wrow = W1 + size_t(r) * k; yout = y1 + r; }
    else return;
    const float s = bf16_dot_row_smem(wrow, sx4, k8, lane);
    if (lane == 0) *yout = s;
}

template <int RPB = 4>
__global__ void matvec_f32_kernel(const float *__restrict__ W, const float *__restrict__ x,
                                  float *__restrict__ y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const float *wrow = W + size_t(r) * k;
    float sum = 0.f;
    if ((k & 3U) == 0U) {
        const float4 *w4 = reinterpret_cast<const float4 *>(wrow);
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        for (unsigned j = lane; j < (k >> 2); j += 32U) {
            const float4 wv = w4[j], xv = x4[j];
            sum = fmaf(wv.x, xv.x, sum);
            sum = fmaf(wv.y, xv.y, sum);
            sum = fmaf(wv.z, xv.z, sum);
            sum = fmaf(wv.w, xv.w, sum);
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U)
            sum = fmaf(wrow[j], x[j], sum);
    }
    sum = warp_sum32(sum);
    if (lane == 0) y[r] = apply_sq_clamp(sum, clamp);
}

// Exact-M branchless BF16 small-batch GEMM for gfx1151 Wave32 (MTP verify M=2,3,4).
// Reads W ONCE via non-temporal uint4 loads (4x unrolled when possible) and reuses across all M tokens!
template <int RPB = 4, int BM = 2>
__global__ void matmat_bf16_exact_hip_kernel(const std::uint16_t *__restrict__ W, const float *__restrict__ X,
                                             float *__restrict__ Y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const std::uint16_t *wrow = W + size_t(r) * k;
    float sum[BM]{};
    if ((k & 7U) == 0U) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        const unsigned n8 = k >> 3;
        unsigned j = lane;
        auto do_step = [&](unsigned jj) {
#ifdef __HIPCC__
            const uint4 wv = load_nt_u4(w4 + jj);
#else
            const uint4 wv = w4[jj];
#endif
            const float f0 = bf16_to_f32(std::uint16_t(wv.x)), f1 = bf16_to_f32(std::uint16_t(wv.x >> 16));
            const float f2 = bf16_to_f32(std::uint16_t(wv.y)), f3 = bf16_to_f32(std::uint16_t(wv.y >> 16));
            const float f4 = bf16_to_f32(std::uint16_t(wv.z)), f5 = bf16_to_f32(std::uint16_t(wv.z >> 16));
            const float f6 = bf16_to_f32(std::uint16_t(wv.w)), f7 = bf16_to_f32(std::uint16_t(wv.w >> 16));
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                const float4 xa = __ldg(x4 + jj * 2), xb = __ldg(x4 + jj * 2 + 1);
                float s = sum[m];
                s = fmaf(f0, xa.x, s); s = fmaf(f1, xa.y, s); s = fmaf(f2, xa.z, s); s = fmaf(f3, xa.w, s);
                s = fmaf(f4, xb.x, s); s = fmaf(f5, xb.y, s); s = fmaf(f6, xb.z, s); s = fmaf(f7, xb.w, s);
                sum[m] = s;
            }
        };
        for (; j + 32U < n8; j += 64U) {
            do_step(j);
            do_step(j + 32U);
        }
        for (; j < n8; j += 32U) do_step(j);
    } else {
        for (unsigned j = lane; j < k; j += 32U) {
            const float wf = bf16_to_f32(wrow[j]);
#pragma unroll
            for (int m = 0; m < BM; ++m) sum[m] = fmaf(wf, X[size_t(m) * k + j], sum[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float v = warp_sum32(sum[m]);
        if (lane == 0) Y[size_t(m) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

template <int RPB = 8, int BM = 4>
__global__ void matmat_bf16_small_kernel(const std::uint16_t *__restrict__ W, const float *__restrict__ X,
                                         float *__restrict__ Y, unsigned M, unsigned k, unsigned rows,
                                         float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    const unsigned m0 = blockIdx.y * BM;
    if (r >= rows || m0 >= M) return;
    const unsigned m_cnt = min(unsigned(BM), M - m0);
    const std::uint16_t *wrow = W + size_t(r) * k;
    float sum[BM]{};
    if ((k & 7U) == 0U) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        const unsigned k8 = k >> 3;
        for (unsigned j = lane; j < k8; j += 32U) {
#ifdef __HIPCC__
            const uint4 wv = load_nt_u4(w4 + j);
#else
            const uint4 wv = __ldg(w4 + j);
#endif
            const float f0 = bf16_to_f32(std::uint16_t(wv.x)), f1 = bf16_to_f32(std::uint16_t(wv.x >> 16));
            const float f2 = bf16_to_f32(std::uint16_t(wv.y)), f3 = bf16_to_f32(std::uint16_t(wv.y >> 16));
            const float f4 = bf16_to_f32(std::uint16_t(wv.z)), f5 = bf16_to_f32(std::uint16_t(wv.z >> 16));
            const float f6 = bf16_to_f32(std::uint16_t(wv.w)), f7 = bf16_to_f32(std::uint16_t(wv.w >> 16));
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m0 + m) * k);
                    const float4 xa = __ldg(x4 + j * 2), xb = __ldg(x4 + j * 2 + 1);
                    float s = sum[m];
                    s = fmaf(f0, xa.x, s); s = fmaf(f1, xa.y, s); s = fmaf(f2, xa.z, s); s = fmaf(f3, xa.w, s);
                    s = fmaf(f4, xb.x, s); s = fmaf(f5, xb.y, s); s = fmaf(f6, xb.z, s); s = fmaf(f7, xb.w, s);
                    sum[m] = s;
                }
            }
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U) {
            const float wf = bf16_to_f32(__ldg(wrow + j));
#pragma unroll
            for (unsigned m = 0; m < BM; ++m)
                if (m < m_cnt) sum[m] = fmaf(wf, __ldg(X + size_t(m0 + m) * k + j), sum[m]);
        }
    }
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            const float v = warp_sum32(sum[m]);
            if (lane == 0) Y[size_t(m0 + m) * rows + r] = apply_sq_clamp(v, clamp);
        }
    }
}

template <int RPB = 4, int BM = 4>
__global__ void matmat_f32_small_kernel(const float *__restrict__ W, const float *__restrict__ X,
                                        float *__restrict__ Y, unsigned M, unsigned k, unsigned rows,
                                        float clamp) {
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    const unsigned m0 = blockIdx.y * BM;
    if (r >= rows || m0 >= M) return;
    const unsigned m_cnt = min(unsigned(BM), M - m0);
    const float *wrow = W + size_t(r) * k;
    float sum[BM]{};
    if ((k & 3U) == 0U) {
        const float4 *w4 = reinterpret_cast<const float4 *>(wrow);
        for (unsigned j = lane; j < (k >> 2); j += 32U) {
            const float4 wv = w4[j];
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const float4 xv = reinterpret_cast<const float4 *>(X + size_t(m0 + m) * k)[j];
                    float s = sum[m];
                    s = fmaf(wv.x, xv.x, s); s = fmaf(wv.y, xv.y, s); s = fmaf(wv.z, xv.z, s); s = fmaf(wv.w, xv.w, s);
                    sum[m] = s;
                }
            }
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U) {
            const float wf = wrow[j];
#pragma unroll
            for (unsigned m = 0; m < BM; ++m)
                if (m < m_cnt) sum[m] = fmaf(wf, X[size_t(m0 + m) * k + j], sum[m]);
        }
    }
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            const float v = warp_sum32(sum[m]);
            if (lane == 0) Y[size_t(m0 + m) * rows + r] = apply_sq_clamp(v, clamp);
        }
    }
}

// ---------------------------------------------------------------------------
// Bit-exact MXFP4 (b17) -> BF16 batch dequantization kernel for Tensor Cores
// Every e2m1 * e8m0 value is EXACT in BF16 (2 mantissa bits vs 7, same exp).
// Grid: (ceil(total_blocks / 8), group_cnt), Block: 256 (1 thread per 1 b17 byte-pair? No, 8 blocks/CTA, 32 threads/block!)
// ---------------------------------------------------------------------------
__global__ void dequant_b17_group_to_bf16_kernel(const Byte *__restrict__ src_exps,
                                                 const unsigned *__restrict__ d_eids,
                                                 std::uint16_t *__restrict__ dst_bf16,
                                                 unsigned rows, unsigned k) {
    const unsigned g = blockIdx.y;
    const unsigned eid = d_eids[g];
    const unsigned nblocks_row = k >> 5;
    const size_t total_blocks = size_t(rows) * nblocks_row;
    const size_t blk_idx = size_t(blockIdx.x) * 8U + (threadIdx.x >> 5);
    if (blk_idx >= total_blocks)
        return;
    const unsigned lane = threadIdx.x & 31U;
    const Byte *bp = src_exps + (size_t(eid) * total_blocks + blk_idx) * 17U;
    const float scale = sf::e8m0(bp[0]);
    const Byte packed = bp[1 + (lane & 15U)];
    const unsigned nib = (lane < 16U) ? (packed & 15U) : (packed >> 4);
    const float val = e2m1_lut(nib) * scale;
    dst_bf16[(size_t(g) * total_blocks + blk_idx) * 32U + lane] = f32_to_bf16_rne(val);
}

#ifndef __HIPCC__
// ---------------------------------------------------------------------------
// Blackwell (sm_120a) Native MXFP4 (b17) x MXFP8 (e4m3) MoE Prefill
// Reuses mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X
// Directly reads GGUF b17 ([1B ue8m0 | 16B split e2m1]) with ZERO weight repack
// and ZERO host cudaStreamSynchronize!
//
// Nibble layout match: GGUF b17 stores elem[m] in low nibble of bp[1+m] and
// elem[m+16] in high nibble of bp[1+m]. For lane t in [0..3], loading 4 bytes
// w = u32(bp[1+4*t..4+4*t]) directly yields:
//   frag_lo (cols 4*t+0..3)   = (w & 0x0f0f0f0fU) << 2  (bits 5:2)
//   frag_hi (cols 4*t+16..19) = (w & 0xf0f0f0f0U) >> 2  (bits 5:2)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned b17_load_u32_unaligned(const Byte *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const unsigned shift = unsigned(addr & 3U);
    if (shift == 0U) return *reinterpret_cast<const unsigned *>(p);
    const unsigned *aligned = reinterpret_cast<const unsigned *>(addr & ~uintptr_t(3U));
    return __funnelshift_r(__ldg(aligned), __ldg(aligned + 1), shift * 8U);
}

template <unsigned TILE_M = 8U>
__device__ __forceinline__ bool moe_b17_tile_lookup(unsigned tile_idx, const unsigned *__restrict__ offsets,
                                                    unsigned experts, unsigned &out_eid,
                                                    unsigned &out_start, unsigned &out_end) {
    constexpr unsigned SHIFT = (TILE_M == 32U) ? 5U : (TILE_M == 16U) ? 4U : 3U;
    unsigned lo = 0U, hi = experts;
    while (lo + 1U < hi) {
        const unsigned mid = (lo + hi) >> 1;
        if ((offsets[mid] >> SHIFT) + mid <= tile_idx) lo = mid;
        else hi = mid;
    }
    const unsigned b0 = offsets[lo], b1 = offsets[lo + 1U];
    const unsigned local_tile = tile_idx - ((b0 >> SHIFT) + lo);
    const unsigned start = b0 + (local_tile << SHIFT);
    if (start >= b1) return false;
    out_eid = lo;
    out_start = start;
    out_end = b1;
    return true;
}

// Pack F32 rows [rows, k] -> planar MXFP8 (e4m3 codes + ue8m0 scales) matching m16n8k32 B operand layout.
__global__ void pack_rows_e4m3_cuda_kernel(const float *__restrict__ src,
                                           Byte *__restrict__ dst_codes,
                                           Byte *__restrict__ dst_scales,
                                           unsigned rows, unsigned k) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const unsigned row = blockIdx.x;
    if (row >= rows) return;
    const unsigned grp_id = threadIdx.x >> 2;
    const unsigned t = threadIdx.x & 3U;
    const unsigned ng = k >> 5;
    const unsigned mask = 15U << (threadIdx.x & 28U);
    const float *x = src + size_t(row) * k;
    Byte *c = dst_codes + size_t(row) * k;
    Byte *s = dst_scales + size_t(row) * ng;
    for (unsigned g = grp_id; g < ng; g += (blockDim.x >> 2)) {
        const unsigned base = g << 5;
        float vals[8];
        float amax = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            vals[j] = x[base + 4U * t + j];
            vals[j + 4] = x[base + 16U + 4U * t + j];
            amax = fmaxf(amax, fmaxf(fabsf(vals[j]), fabsf(vals[j + 4])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        const unsigned sb = min(253U, max(1U, (__float_as_uint(amax / 448.f) + 0x7fffffU) >> 23));
        const float inv_s = __uint_as_float((254U - sb) << 23);
        unsigned b0 = 0U, b1 = 0U;
#pragma unroll
        for (unsigned j = 0; j < 4; j += 2) {
            unsigned short p0, p1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(p0) : "f"(vals[j + 1] * inv_s), "f"(vals[j] * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(p1) : "f"(vals[j + 5] * inv_s), "f"(vals[j + 4] * inv_s));
            b0 |= unsigned(p0) << (8U * j);
            b1 |= unsigned(p1) << (8U * j);
        }
        unsigned *words = reinterpret_cast<unsigned *>(c + base);
        words[t] = b0;
        words[t + 4] = b1;
        if (t == 0U) s[g] = static_cast<Byte>(sb);
    }
#else
    (void)src; (void)dst_codes; (void)dst_scales; (void)rows; (void)k;
#endif
}

// Fused MoE UP projection: b17 MXFP4 x packed MXFP8 z -> apply_sq_clamp -> in-register MXFP8 act!
// M_TILES=4 (32 rows per CTA, 4x weight reuse vs M=8), N_TILES=2 (32 cols/warp for in-reg MXFP8 pack).
// Grid: (inter / 128, experts + (total_slots + 31) / 32), Block: 128 (4 warps)
__global__ void moe_b17_up_mxf8f6f4_kernel(const Byte *__restrict__ up_exps,
                                           const unsigned *__restrict__ offsets,
                                           const unsigned *__restrict__ sorted_tok,
                                           const Byte *__restrict__ z_codes,
                                           const Byte *__restrict__ z_scales,
                                           Byte *__restrict__ act_codes,
                                           Byte *__restrict__ act_scales,
                                           unsigned experts, unsigned k, unsigned inter, float clamp) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    constexpr unsigned M_TILES = 4U, TILE_M = 8U * M_TILES;
    unsigned eid = 0U, start = 0U, end = 0U;
    if (!moe_b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = (lane >> 2) & 7U;
    const unsigned t = lane & 3U;
    const unsigned out0 = (blockIdx.x * 4U + wid) * 32U;
    const unsigned ng = k >> 5;
    const size_t row_bytes = size_t(ng) * 17U;
    const Byte *exp_base = up_exps + size_t(eid) * inter * row_bytes;

    const Byte *zc[M_TILES], *zs[M_TILES];
#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
        const unsigned tok_id = sorted_tok[min(start + 8U * m + g, end - 1U)];
        zc[m] = z_codes + size_t(tok_id) * k;
        zs[m] = z_scales + size_t(tok_id) * ng;
    }

    const Byte *bp_r0[2], *bp_r1[2];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt) {
        const unsigned r0 = out0 + nt * 16U + g;
        bp_r0[nt] = exp_base + size_t(r0) * row_bytes;
        bp_r1[nt] = bp_r0[nt] + 8U * row_bytes;
    }

    float acc[M_TILES][2][4]{};
    for (unsigned bk = 0; bk < ng; ++bk) {
        unsigned b0[M_TILES], b1[M_TILES], sb[M_TILES];
#pragma unroll
        for (unsigned m = 0; m < M_TILES; ++m) {
            const unsigned *b_ptr = reinterpret_cast<const unsigned *>(zc[m] + (bk << 5));
            b0[m] = __ldg(b_ptr + t);
            b1[m] = __ldg(b_ptr + t + 4U);
            sb[m] = unsigned(__ldg(zs[m] + bk));
        }
        const unsigned boff = bk * 17U;
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) {
            const Byte *p0 = bp_r0[nt] + boff;
            const Byte *p1 = bp_r1[nt] + boff;
            const unsigned w0 = b17_load_u32_unaligned(p0 + 1U + 4U * t);
            const unsigned w1 = b17_load_u32_unaligned(p1 + 1U + 4U * t);
            const unsigned f0 = (w0 & 0x0f0f0f0fU) << 2;
            const unsigned f1 = (w1 & 0x0f0f0f0fU) << 2;
            const unsigned f2 = (w0 & 0xf0f0f0f0U) >> 2;
            const unsigned f3 = (w1 & 0xf0f0f0f0U) >> 2;
            const unsigned sa = unsigned(((t & 1U) == 0U) ? __ldg(p0) : __ldg(p1));
#pragma unroll
            for (unsigned m = 0; m < M_TILES; ++m) {
                float *c = acc[m][nt];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                    ".f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(f0), "r"(f1), "r"(f2), "r"(f3),
                      "r"(b0[m]), "r"(b1[m]), "r"(sa), "r"(sb[m]));
            }
        }
    }

    // In-register apply_sq_clamp + MXFP8 (e4m3 + ue8m0) pack across the 8 threads sharing t (g=0..7).
    const unsigned ng_inter = inter >> 5;
#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
#pragma unroll
        for (unsigned mp = 0; mp < 2; ++mp) {
            const float v0 = apply_sq_clamp(acc[m][0][mp], clamp);
            const float v1 = apply_sq_clamp(acc[m][0][mp + 2], clamp);
            const float v2 = apply_sq_clamp(acc[m][1][mp], clamp);
            const float v3 = apply_sq_clamp(acc[m][1][mp + 2], clamp);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 16));
            const unsigned sb = min(253U, max(1U, (__float_as_uint(amax / 448.f) + 0x7fffffU) >> 23));
            const float inv_s = __uint_as_float((254U - sb) << 23);
            const unsigned dst = start + 8U * m + 2U * t + mp;
            if (dst < end) {
                unsigned short p01, p23;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(p01) : "f"(v1 * inv_s), "f"(v0 * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(p23) : "f"(v3 * inv_s), "f"(v2 * inv_s));
                Byte *dc = act_codes + size_t(dst) * inter + out0 + g;
                dc[0] = static_cast<Byte>(p01 & 0xffU);
                dc[8] = static_cast<Byte>((p01 >> 8) & 0xffU);
                dc[16] = static_cast<Byte>(p23 & 0xffU);
                dc[24] = static_cast<Byte>((p23 >> 8) & 0xffU);
                if (g == 0U) act_scales[size_t(dst) * ng_inter + (out0 >> 5)] = static_cast<Byte>(sb);
            }
        }
    }
#else
    (void)up_exps; (void)offsets; (void)sorted_tok; (void)z_codes; (void)z_scales;
    (void)act_codes; (void)act_scales; (void)experts; (void)k; (void)inter; (void)clamp;
#endif
}

// MoE DOWN projection: b17 MXFP4 x packed MXFP8 act -> FP32 sorted slots.
// M_TILES=4 (32 rows/CTA, 4x weight reuse), N_TILES=2 (32 cols/warp, 2x act reuse).
// Grid: (latent / 128, experts + (total_slots + 31) / 32), Block: 128 (4 warps)
__global__ void moe_b17_down_mxf8f6f4_kernel(const Byte *__restrict__ dn_exps,
                                             const unsigned *__restrict__ offsets,
                                             const Byte *__restrict__ act_codes,
                                             const Byte *__restrict__ act_scales,
                                             float *__restrict__ dst_slots,
                                             unsigned experts, unsigned inter, unsigned latent) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    constexpr unsigned M_TILES = 4U, TILE_M = 8U * M_TILES;
    unsigned eid = 0U, start = 0U, end = 0U;
    if (!moe_b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = (lane >> 2) & 7U;
    const unsigned t = lane & 3U;
    const unsigned out0 = (blockIdx.x * 4U + wid) * 32U;
    const unsigned ng = inter >> 5;
    const size_t row_bytes = size_t(ng) * 17U;
    const Byte *exp_base = dn_exps + size_t(eid) * latent * row_bytes;

    const Byte *bp_r0[2], *bp_r1[2];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt) {
        bp_r0[nt] = exp_base + size_t(out0 + nt * 16U + g) * row_bytes;
        bp_r1[nt] = bp_r0[nt] + 8U * row_bytes;
    }
    const Byte *ac[M_TILES], *as[M_TILES];
#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
        const unsigned row_idx = min(start + 8U * m + g, end - 1U);
        ac[m] = act_codes + size_t(row_idx) * inter;
        as[m] = act_scales + size_t(row_idx) * ng;
    }

    float acc[M_TILES][2][4]{};
    for (unsigned bk = 0; bk < ng; ++bk) {
        unsigned b0[M_TILES], b1[M_TILES], sb[M_TILES];
#pragma unroll
        for (unsigned m = 0; m < M_TILES; ++m) {
            const unsigned *b_ptr = reinterpret_cast<const unsigned *>(ac[m] + (bk << 5));
            b0[m] = __ldg(b_ptr + t);
            b1[m] = __ldg(b_ptr + t + 4U);
            sb[m] = unsigned(__ldg(as[m] + bk));
        }
        const unsigned boff = bk * 17U;
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) {
            const Byte *p0 = bp_r0[nt] + boff;
            const Byte *p1 = bp_r1[nt] + boff;
            const unsigned w0 = b17_load_u32_unaligned(p0 + 1U + 4U * t);
            const unsigned w1 = b17_load_u32_unaligned(p1 + 1U + 4U * t);
            const unsigned f0 = (w0 & 0x0f0f0f0fU) << 2;
            const unsigned f1 = (w1 & 0x0f0f0f0fU) << 2;
            const unsigned f2 = (w0 & 0xf0f0f0f0U) >> 2;
            const unsigned f3 = (w1 & 0xf0f0f0f0U) >> 2;
            const unsigned sa = unsigned(((t & 1U) == 0U) ? __ldg(p0) : __ldg(p1));
#pragma unroll
            for (unsigned m = 0; m < M_TILES; ++m) {
                float *c = acc[m][nt];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                    ".f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(f0), "r"(f1), "r"(f2), "r"(f3),
                      "r"(b0[m]), "r"(b1[m]), "r"(sa), "r"(sb[m]));
            }
        }
    }

#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned dst = start + 8U * m + 2U * t + (j & 1U);
                if (dst < end)
                    dst_slots[size_t(dst) * latent + out0 + nt * 16U + g + 8U * (j >> 1)] = acc[m][nt][j];
            }
        }
    }
#else
    (void)dn_exps; (void)offsets; (void)act_codes; (void)act_scales;
    (void)dst_slots; (void)experts; (void)inter; (void)latent;
#endif
}

#endif // !__HIPCC__

__global__ void b17_to_mxfp4_soa_cuda_kernel(const Byte *__restrict__ b17,
                                             Byte *__restrict__ codes_out,
                                             Byte *__restrict__ scales_out,
                                             size_t total_blocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const Byte *src = b17 + b * 17U;
    scales_out[b] = src[0];
    uint4 v;
    v.x = unsigned(src[1]) | (unsigned(src[2]) << 8) | (unsigned(src[3]) << 16) | (unsigned(src[4]) << 24);
    v.y = unsigned(src[5]) | (unsigned(src[6]) << 8) | (unsigned(src[7]) << 16) | (unsigned(src[8]) << 24);
    v.z = unsigned(src[9]) | (unsigned(src[10]) << 8) | (unsigned(src[11]) << 16) | (unsigned(src[12]) << 24);
    v.w = unsigned(src[13]) | (unsigned(src[14]) << 8) | (unsigned(src[15]) << 16) | (unsigned(src[16]) << 24);
    reinterpret_cast<uint4 *>(codes_out)[b] = v;
}

inline void ResidentStore::split_all_mxfp4_to_soa(STRIX_GN_API(Stream_t) stream, const char *label) {
    unsigned count = 0;
    size_t total_b = 0;
    auto t0 = Clock::now();
    std::vector<std::string> names;
    names.reserve(map.size());
    for (const auto &[nm, rt] : map) {
        if (rt.dtype == GgmlType::MXFP4 && rt.info && rt.info->dims.size() >= 2 &&
            (rt.info->dims[0] % 32U) == 0U) {
            names.push_back(nm);
        }
    }
    for (const auto &nm : names) {
        auto it = map.find(nm);
        const size_t cols = size_t(it->second.info->dims[0]);
        size_t rows = 1;
        for (size_t d = 1; d < it->second.info->dims.size(); ++d) rows *= size_t(it->second.info->dims[d]);
        const auto layout = strix::moe::make_mxfp4_soa_layout(rows, cols);
        if (layout.total_bytes != it->second.dev->n) continue;
        auto out = std::make_unique<gpu::Buffer<Byte>>(layout.total_bytes);
        const unsigned blocks = unsigned((layout.total_blocks + 255U) / 256U);
        b17_to_mxfp4_soa_cuda_kernel<<<blocks, 256, 0, stream>>>(
            it->second.dev->p, out->p + layout.codes_offset, out->p + layout.scales_offset, layout.total_blocks);
        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        it->second.dev = std::move(out);
        it->second.dtype = GgmlType::MXFP4_SOA;
        total_b += layout.total_bytes;
        ++count;
    }
    if (count > 0) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::cout << label << " MXFP4 b17 -> MXFP4_SOA (16B-aligned planar, 0 extra VRAM): "
                  << count << " tensors, " << std::fixed << std::setprecision(2)
                  << (double(total_b) / double(1ULL << 30)) << " GiB in " << ms << " ms\n";
    }
}

#ifndef __HIPCC__

__global__ void dequant_mxfp4_soa_group_to_bf16_kernel(const Byte *__restrict__ src_exps,
                                                       const unsigned *__restrict__ d_eids,
                                                       std::uint16_t *__restrict__ dst_bf16,
                                                       unsigned experts, unsigned rows, unsigned k) {
    const unsigned g = blockIdx.y;
    const unsigned eid = d_eids[g];
    const unsigned nblocks_row = k >> 5;
    const size_t total_blocks = size_t(rows) * nblocks_row;
    const size_t all_blocks = size_t(experts) * total_blocks;
    const size_t blk_idx = size_t(blockIdx.x) * 8U + (threadIdx.x >> 5);
    if (blk_idx >= total_blocks) return;
    const unsigned lane = threadIdx.x & 31U;
    const size_t abs_blk = size_t(eid) * total_blocks + blk_idx;
    const Byte *codes = src_exps + abs_blk * 16U;
    const Byte *scales = src_exps + all_blocks * 16U;
    const float scale = sf::e8m0(scales[abs_blk]);
    const Byte packed = codes[lane & 15U];
    const unsigned nib = (lane < 16U) ? (packed & 15U) : (packed >> 4);
    dst_bf16[(size_t(g) * total_blocks + blk_idx) * 32U + lane] = f32_to_bf16_rne(e2m1_lut(nib) * scale);
}

// Planar MXFP4_SOA x MXFP8 (e4m3) MoE Prefill UP (16B-aligned uint32/uint4 code loads!)
template <unsigned M_TILES = 4U>
__global__ void moe_mxfp4_soa_up_mxf8f6f4_kernel(const Byte *__restrict__ up_exps,
                                                 const unsigned *__restrict__ offsets,
                                                 const unsigned *__restrict__ sorted_tok,
                                                 const Byte *__restrict__ z_codes,
                                                 const Byte *__restrict__ z_scales,
                                                 Byte *__restrict__ act_codes,
                                                 Byte *__restrict__ act_scales,
                                                 unsigned experts, unsigned k, unsigned inter, float clamp) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    constexpr unsigned TILE_M = 8U * M_TILES;
    unsigned eid = 0U, start = 0U, end = 0U;
    if (!moe_b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = (lane >> 2) & 7U;
    const unsigned t = lane & 3U;
    const unsigned out0 = (blockIdx.x * 4U + wid) * 32U;
    const unsigned ng = inter >> 5;
    const unsigned ng_k = k >> 5;
    const size_t exp_blocks = size_t(inter) * ng_k;
    const Byte *codes_base = up_exps + size_t(eid) * exp_blocks * 16U;
    const Byte *scales_base = up_exps + size_t(experts) * exp_blocks * 16U + size_t(eid) * exp_blocks;

    const Byte *zc[M_TILES], *zs[M_TILES];
#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
        const unsigned tok_id = sorted_tok[min(start + 8U * m + g, end - 1U)];
        zc[m] = z_codes + size_t(tok_id) * k;
        zs[m] = z_scales + size_t(tok_id) * ng_k;
    }

    const Byte *cp_r0[2], *cp_r1[2];
    const Byte *sp_r0[2], *sp_r1[2];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt) {
        const unsigned r0 = out0 + nt * 16U + g;
        const size_t off0 = size_t(r0) * ng_k;
        cp_r0[nt] = codes_base + off0 * 16U;
        cp_r1[nt] = cp_r0[nt] + size_t(8U * ng_k) * 16U;
        sp_r0[nt] = scales_base + off0;
        sp_r1[nt] = sp_r0[nt] + 8U * ng_k;
    }

    float acc[M_TILES][2][4]{};
    for (unsigned bk = 0; bk < ng_k; ++bk) {
        unsigned b0[M_TILES], b1[M_TILES], sb[M_TILES];
#pragma unroll
        for (unsigned m = 0; m < M_TILES; ++m) {
            const unsigned *b_ptr = reinterpret_cast<const unsigned *>(zc[m] + (bk << 5));
            b0[m] = __ldg(b_ptr + t);
            b1[m] = __ldg(b_ptr + t + 4U);
            sb[m] = unsigned(__ldg(zs[m] + bk));
        }
        const unsigned coff = bk * 16U;
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) {
            const unsigned w0 = __ldg(reinterpret_cast<const unsigned *>(cp_r0[nt] + coff) + t);
            const unsigned w1 = __ldg(reinterpret_cast<const unsigned *>(cp_r1[nt] + coff) + t);
            const unsigned f0 = (w0 & 0x0f0f0f0fU) << 2;
            const unsigned f1 = (w1 & 0x0f0f0f0fU) << 2;
            const unsigned f2 = (w0 & 0xf0f0f0f0U) >> 2;
            const unsigned f3 = (w1 & 0xf0f0f0f0U) >> 2;
            const unsigned sa = unsigned(((t & 1U) == 0U) ? __ldg(sp_r0[nt] + bk) : __ldg(sp_r1[nt] + bk));
#pragma unroll
            for (unsigned m = 0; m < M_TILES; ++m) {
                float *c = acc[m][nt];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                    ".f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(f0), "r"(f1), "r"(f2), "r"(f3),
                      "r"(b0[m]), "r"(b1[m]), "r"(sa), "r"(sb[m]));
            }
        }
    }

#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
#pragma unroll
        for (unsigned mp = 0; mp < 2; ++mp) {
            const float v0 = apply_sq_clamp(acc[m][0][mp], clamp);
            const float v1 = apply_sq_clamp(acc[m][0][mp + 2], clamp);
            const float v2 = apply_sq_clamp(acc[m][1][mp], clamp);
            const float v3 = apply_sq_clamp(acc[m][1][mp + 2], clamp);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 16));
            const unsigned sb = min(253U, max(1U, (__float_as_uint(amax / 448.f) + 0x7fffffU) >> 23));
            const float inv_s = __uint_as_float((254U - sb) << 23);
            const unsigned dst = start + 8U * m + 2U * t + mp;
            if (dst < end) {
                unsigned short p01, p23;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(p01) : "f"(v1 * inv_s), "f"(v0 * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(p23) : "f"(v3 * inv_s), "f"(v2 * inv_s));
                Byte *dc = act_codes + size_t(dst) * inter + out0 + g;
                dc[0] = static_cast<Byte>(p01 & 0xffU);
                dc[8] = static_cast<Byte>((p01 >> 8) & 0xffU);
                dc[16] = static_cast<Byte>(p23 & 0xffU);
                dc[24] = static_cast<Byte>((p23 >> 8) & 0xffU);
                if (g == 0U) act_scales[size_t(dst) * ng + (out0 >> 5)] = static_cast<Byte>(sb);
            }
        }
    }
#else
    (void)up_exps; (void)offsets; (void)sorted_tok; (void)z_codes; (void)z_scales;
    (void)act_codes; (void)act_scales; (void)experts; (void)k; (void)inter; (void)clamp;
#endif
}

// Planar MXFP4_SOA x MXFP8 (e4m3) MoE Prefill DOWN (16B-aligned uint32/uint4 code loads!)
template <unsigned M_TILES = 4U>
__global__ void moe_mxfp4_soa_down_mxf8f6f4_kernel(const Byte *__restrict__ dn_exps,
                                                   const unsigned *__restrict__ offsets,
                                                   const Byte *__restrict__ act_codes,
                                                   const Byte *__restrict__ act_scales,
                                                   float *__restrict__ dst_slots,
                                                   unsigned experts, unsigned inter, unsigned latent) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    constexpr unsigned TILE_M = 8U * M_TILES;
    unsigned eid = 0U, start = 0U, end = 0U;
    if (!moe_b17_tile_lookup<TILE_M>(blockIdx.y, offsets, experts, eid, start, end)) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = (lane >> 2) & 7U;
    const unsigned t = lane & 3U;
    const unsigned out0 = (blockIdx.x * 4U + wid) * 32U;
    const unsigned ng = inter >> 5;
    const size_t exp_blocks = size_t(latent) * ng;
    const Byte *codes_base = dn_exps + size_t(eid) * exp_blocks * 16U;
    const Byte *scales_base = dn_exps + size_t(experts) * exp_blocks * 16U + size_t(eid) * exp_blocks;

    const Byte *cp_r0[2], *cp_r1[2];
    const Byte *sp_r0[2], *sp_r1[2];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt) {
        const size_t off0 = size_t(out0 + nt * 16U + g) * ng;
        cp_r0[nt] = codes_base + off0 * 16U;
        cp_r1[nt] = cp_r0[nt] + size_t(8U * ng) * 16U;
        sp_r0[nt] = scales_base + off0;
        sp_r1[nt] = sp_r0[nt] + 8U * ng;
    }
    const Byte *ac[M_TILES], *as[M_TILES];
#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
        const unsigned row_idx = min(start + 8U * m + g, end - 1U);
        ac[m] = act_codes + size_t(row_idx) * inter;
        as[m] = act_scales + size_t(row_idx) * ng;
    }

    float acc[M_TILES][2][4]{};
    for (unsigned bk = 0; bk < ng; ++bk) {
        unsigned b0[M_TILES], b1[M_TILES], sb[M_TILES];
#pragma unroll
        for (unsigned m = 0; m < M_TILES; ++m) {
            const unsigned *b_ptr = reinterpret_cast<const unsigned *>(ac[m] + (bk << 5));
            b0[m] = __ldg(b_ptr + t);
            b1[m] = __ldg(b_ptr + t + 4U);
            sb[m] = unsigned(__ldg(as[m] + bk));
        }
        const unsigned coff = bk * 16U;
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) {
            const unsigned w0 = __ldg(reinterpret_cast<const unsigned *>(cp_r0[nt] + coff) + t);
            const unsigned w1 = __ldg(reinterpret_cast<const unsigned *>(cp_r1[nt] + coff) + t);
            const unsigned f0 = (w0 & 0x0f0f0f0fU) << 2;
            const unsigned f1 = (w1 & 0x0f0f0f0fU) << 2;
            const unsigned f2 = (w0 & 0xf0f0f0f0U) >> 2;
            const unsigned f3 = (w1 & 0xf0f0f0f0U) >> 2;
            const unsigned sa = unsigned(((t & 1U) == 0U) ? __ldg(sp_r0[nt] + bk) : __ldg(sp_r1[nt] + bk));
#pragma unroll
            for (unsigned m = 0; m < M_TILES; ++m) {
                float *c = acc[m][nt];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                    ".f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(f0), "r"(f1), "r"(f2), "r"(f3),
                      "r"(b0[m]), "r"(b1[m]), "r"(sa), "r"(sb[m]));
            }
        }
    }

#pragma unroll
    for (unsigned m = 0; m < M_TILES; ++m) {
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned dst = start + 8U * m + 2U * t + (j & 1U);
                if (dst < end)
                    dst_slots[size_t(dst) * latent + out0 + nt * 16U + g + 8U * (j >> 1)] = acc[m][nt][j];
            }
        }
    }
#else
    (void)dn_exps; (void)offsets; (void)act_codes; (void)act_scales;
    (void)dst_slots; (void)experts; (void)inter; (void)latent;
#endif
}
#endif // !__HIPCC__

// Gather rows from FP32 src[sorted_tok[pos], width] -> BF16 dst[pos, width]
__global__ void gather_f32_to_bf16_kernel(const float *__restrict__ src,
                                          const unsigned *__restrict__ sorted_tok,
                                          std::uint16_t *__restrict__ dst, unsigned total_slots,
                                          unsigned width) {
    const unsigned pos = blockIdx.y;
    if (pos >= total_slots) return;
    const float *s = src + size_t(sorted_tok[pos]) * width;
    std::uint16_t *d = dst + size_t(pos) * width;
    for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        d[j] = f32_to_bf16_rne(s[j]);
}

// Build inverse map orig_to_sorted[sorted_orig_slot[pos]] = pos
__global__ void invert_perm_kernel(const unsigned *__restrict__ sorted_orig_slot,
                                   unsigned *__restrict__ orig_to_sorted, unsigned total_slots) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos < total_slots)
        orig_to_sorted[sorted_orig_slot[pos]] = pos;
}

#ifdef __HIPCC__
__global__ void extract_screened_reply_single_kernel(
    const HipGreedyRowsReply *__restrict__ rep, unsigned *__restrict__ out_id,
    unsigned *__restrict__ bad_flag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_id[0] = rep[0].token;
        if (rep[0].status != 0U) *bad_flag = 1U;
    }
}
__global__ void extract_screened_reply_batch_kernel(
    const HipGreedyRowsReply *__restrict__ rep, unsigned M, unsigned *__restrict__ out_ids,
    unsigned *__restrict__ bad_flag) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        out_ids[i] = rep[i].token;
        if (rep[i].status != 0U) atomicExch(bad_flag, 1U);
    }
}
#endif

// ---------------------------------------------------------------------------
// MoE b17 device-indirect grouped (decode) & compact (MTP verify T<=8)
// ---------------------------------------------------------------------------
template <int RPB = 4>
__global__ void moe_b17_up_grouped_kernel(const Byte *__restrict__ up_exps, const unsigned *__restrict__ d_ids,
                                          const float *__restrict__ z, float *__restrict__ d_act,
                                          unsigned latent, unsigned inter, float clamp) {
    const unsigned slot = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned nblocks = latent >> 5;
    const Byte *wrow = up_exps + (size_t(d_ids[slot]) * inter + r) * nblocks * 17U;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_act[size_t(slot) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int RPB = 4>
__global__ void moe_b17_down_grouped_kernel(const Byte *__restrict__ dn_exps, const unsigned *__restrict__ d_ids,
                                            const float *__restrict__ d_act, float *__restrict__ d_slots,
                                            unsigned inter, unsigned latent) {
    const unsigned slot = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned nblocks = inter >> 5;
    const Byte *wrow = dn_exps + (size_t(d_ids[slot]) * latent + r) * nblocks * 17U;
    const float *act_row = d_act + size_t(slot) * inter;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_slots[size_t(slot) * latent + r] = sum;
}

// On-device deduplication of active experts for MTP verify (T <= 8, total_slots <= 64).
// Static launch grid + early exit when u >= *d_uniq_count => 100% HIP/CUDA Graph capturable!
__global__ void moe_dedup_slots_kernel(const unsigned *__restrict__ d_ids, unsigned total_slots,
                                       unsigned *__restrict__ d_uniq_eid,
                                       std::uint64_t *__restrict__ d_uniq_mask,
                                       unsigned *__restrict__ d_uniq_count) {
    if (blockIdx.x != 0) return;
    __shared__ unsigned s_ids[64];
    __shared__ unsigned s_is_first[64];
    __shared__ std::uint64_t s_mask[64];
    const unsigned s = threadIdx.x;
    if (s < 64U) {
        s_ids[s] = (s < total_slots) ? d_ids[s] : 0xFFFFFFFFU;
        s_is_first[s] = 0U;
        s_mask[s] = 0ULL;
    }
    __syncthreads();
    if (s < total_slots && s < 64U) {
        const unsigned e = s_ids[s];
        bool first = true;
        for (unsigned j = 0; j < s; ++j) {
            if (s_ids[j] == e) {
                first = false;
                break;
            }
        }
        if (first) {
            std::uint64_t mask = 0ULL;
            for (unsigned j = s; j < total_slots; ++j) {
                if (s_ids[j] == e) mask |= (std::uint64_t(1) << j);
            }
            s_is_first[s] = 1U;
            s_mask[s] = mask;
        }
    }
    __syncthreads();
    if (total_slots == 0U) {
        if (s == 0U) *d_uniq_count = 0U;
        return;
    }
    if (s < total_slots && s < 64U) {
        unsigned pos = 0U;
        for (unsigned j = 0; j < s; ++j) pos += s_is_first[j];
        if (s_is_first[s]) {
            d_uniq_eid[pos] = s_ids[s];
            d_uniq_mask[pos] = s_mask[s];
        }
        if (s + 1U == total_slots) {
            *d_uniq_count = pos + s_is_first[s];
        }
    }
}

#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
__global__ void moe_dedup_slots_ep_kernel(const unsigned *__restrict__ d_ids, unsigned total_slots,
                                          unsigned *__restrict__ d_uniq_eid,
                                          std::uint64_t *__restrict__ d_uniq_mask,
                                          unsigned *__restrict__ d_uniq_count) {
    if (blockIdx.x != 0) return;
    __shared__ unsigned s_ids[64];
    __shared__ unsigned s_is_first[64];
    __shared__ std::uint64_t s_mask[64];
    const unsigned s = threadIdx.x;
    if (s < 64U) {
        s_ids[s] = (s < total_slots) ? d_ids[s] : 0xFFFFFFFFU;
        s_is_first[s] = 0U;
        s_mask[s] = 0ULL;
    }
    __syncthreads();
    if (s < total_slots && s < 64U) {
        const unsigned e = s_ids[s];
        if (e != 0xFFFFFFFFU) {
            bool first = true;
            for (unsigned j = 0; j < s; ++j) {
                if (s_ids[j] == e) {
                    first = false;
                    break;
                }
            }
            if (first) {
                std::uint64_t mask = 0ULL;
                for (unsigned j = s; j < total_slots; ++j) {
                    if (s_ids[j] == e) mask |= (std::uint64_t(1) << j);
                }
                s_is_first[s] = 1U;
                s_mask[s] = mask;
            }
        }
    }
    __syncthreads();
    if (total_slots == 0U) {
        if (s == 0U) *d_uniq_count = 0U;
        return;
    }
    if (s < total_slots && s < 64U) {
        unsigned pos = 0U;
        for (unsigned j = 0; j < s; ++j) pos += s_is_first[j];
        if (s_is_first[s]) {
            d_uniq_eid[pos] = s_ids[s];
            d_uniq_mask[pos] = s_mask[s];
        }
        if (s + 1U == total_slots) {
            *d_uniq_count = pos + s_is_first[s];
        }
    }
}
#endif

template <int RPB = 4, int MAX_T = 4>
__global__ void moe_b17_up_compact_dedup_kernel(const Byte *__restrict__ up_exps,
                                                const unsigned *__restrict__ d_uniq_eid,
                                                const std::uint64_t *__restrict__ d_uniq_mask,
                                                const unsigned *__restrict__ d_uniq_count,
                                                const float *__restrict__ z_b,
                                                float *__restrict__ d_act_orig,
                                                unsigned latent, unsigned inter, unsigned top_k,
                                                float clamp) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned eid = d_uniq_eid[u];
    std::uint64_t mask = d_uniq_mask[u];
    unsigned slots[MAX_T];
    unsigned toks[MAX_T];
    float sums[MAX_T]{};
    int ns = 0;
    while (mask && ns < MAX_T) {
        const int s = __ffsll(static_cast<long long>(mask)) - 1;
        slots[ns] = unsigned(s);
        toks[ns] = unsigned(s) / top_k;
        ++ns;
        mask &= (mask - 1ULL);
    }
    const unsigned nblocks = latent >> 5;
    const Byte *wrow = up_exps + (size_t(eid) * inter + r) * nblocks * 17U;
    if (ns == 1) {
        const float *z = z_b + size_t(toks[0]) * latent;
        float sum = 0.f;
        for (unsigned b = lane; b < nblocks; b += 32U)
            sum += b17_dot32(wrow + b * 17U, z + b * 32U);
        sum = warp_sum32(sum);
        if (lane == 0) d_act_orig[size_t(slots[0]) * inter + r] = apply_sq_clamp(sum, clamp);
        return;
    }
    for (unsigned b = lane; b < nblocks; b += 32U) {
#ifndef __HIPCC__
        float scale;
        std::uint32_t d[4];
        cuda_b17_load_aligned(wrow + b * 17U, scale, d);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float4 wl, wh;
            cuda_e2m1x8_to_f32x8(d[g], wl, wh);
            for (int t = 0; t < ns; ++t) {
                const float4 *x4 = reinterpret_cast<const float4 *>(z_b + size_t(toks[t]) * latent + b * 32U);
                const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                float acc = fmaf(wl.x, xl.x, fmaf(wl.y, xl.y, fmaf(wl.z, xl.z, wl.w * xl.w)));
                acc = fmaf(wh.x, xh.x, fmaf(wh.y, xh.y, fmaf(wh.z, xh.z, fmaf(wh.w, xh.w, acc))));
                sums[t] = fmaf(acc, scale, sums[t]);
            }
        }
#else
        const Byte *blk = wrow + b * 17U;
        const float scale = ldexpf(1.f, int(blk[0]) - 127);
        const Byte *q = blk + 1;
        // Stream 4 bytes (8 weights) at a time — zero float w[32] VGPR spill!
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const Byte b0 = q[g * 4 + 0], b1 = q[g * 4 + 1], b2 = q[g * 4 + 2], b3 = q[g * 4 + 3];
            const float wl0 = e2m1_lut(b0 & 15U), wl1 = e2m1_lut(b1 & 15U), wl2 = e2m1_lut(b2 & 15U), wl3 = e2m1_lut(b3 & 15U);
            const float wh0 = e2m1_lut(b0 >> 4U), wh1 = e2m1_lut(b1 >> 4U), wh2 = e2m1_lut(b2 >> 4U), wh3 = e2m1_lut(b3 >> 4U);
            for (int t = 0; t < ns; ++t) {
                const float4 *x4 = reinterpret_cast<const float4 *>(z_b + size_t(toks[t]) * latent + b * 32U);
                const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                sums[t] = fmaf(acc, scale, sums[t]);
            }
        }
#endif
    }
    for (int t = 0; t < ns; ++t) {
        const float v = warp_sum32(sums[t]);
        if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(v, clamp);
    }
}

template <int RPB = 4, int MAX_T = 4>
__global__ void moe_b17_down_compact_dedup_kernel(const Byte *__restrict__ dn_exps,
                                                  const unsigned *__restrict__ d_uniq_eid,
                                                  const std::uint64_t *__restrict__ d_uniq_mask,
                                                  const unsigned *__restrict__ d_uniq_count,
                                                  const float *__restrict__ d_act_orig,
                                                  float *__restrict__ d_slots_orig,
                                                  unsigned inter, unsigned latent) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned eid = d_uniq_eid[u];
    std::uint64_t mask = d_uniq_mask[u];
    unsigned slots[MAX_T];
    float sums[MAX_T]{};
    int ns = 0;
    while (mask && ns < MAX_T) {
        const int s = __ffsll(static_cast<long long>(mask)) - 1;
        slots[ns] = unsigned(s);
        ++ns;
        mask &= (mask - 1ULL);
    }
    const unsigned nblocks = inter >> 5;
    const Byte *wrow = dn_exps + (size_t(eid) * latent + r) * nblocks * 17U;
    if (ns == 1) {
        const float *act_row = d_act_orig + size_t(slots[0]) * inter;
        float sum = 0.f;
        for (unsigned b = lane; b < nblocks; b += 32U)
            sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
        sum = warp_sum32(sum);
        if (lane == 0) d_slots_orig[size_t(slots[0]) * latent + r] = sum;
        return;
    }
    for (unsigned b = lane; b < nblocks; b += 32U) {
#ifndef __HIPCC__
        float scale;
        std::uint32_t d[4];
        cuda_b17_load_aligned(wrow + b * 17U, scale, d);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float4 wl, wh;
            cuda_e2m1x8_to_f32x8(d[g], wl, wh);
            for (int t = 0; t < ns; ++t) {
                const float4 *x4 = reinterpret_cast<const float4 *>(d_act_orig + size_t(slots[t]) * inter + b * 32U);
                const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                float acc = fmaf(wl.x, xl.x, fmaf(wl.y, xl.y, fmaf(wl.z, xl.z, wl.w * xl.w)));
                acc = fmaf(wh.x, xh.x, fmaf(wh.y, xh.y, fmaf(wh.z, xh.z, fmaf(wh.w, xh.w, acc))));
                sums[t] = fmaf(acc, scale, sums[t]);
            }
        }
#else
        const Byte *blk = wrow + b * 17U;
        const float scale = ldexpf(1.f, int(blk[0]) - 127);
        const Byte *q = blk + 1;
        // Stream 4 bytes (8 weights) at a time — zero float w[32] VGPR spill!
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const Byte b0 = q[g * 4 + 0], b1 = q[g * 4 + 1], b2 = q[g * 4 + 2], b3 = q[g * 4 + 3];
            const float wl0 = e2m1_lut(b0 & 15U), wl1 = e2m1_lut(b1 & 15U), wl2 = e2m1_lut(b2 & 15U), wl3 = e2m1_lut(b3 & 15U);
            const float wh0 = e2m1_lut(b0 >> 4U), wh1 = e2m1_lut(b1 >> 4U), wh2 = e2m1_lut(b2 >> 4U), wh3 = e2m1_lut(b3 >> 4U);
            for (int t = 0; t < ns; ++t) {
                const float4 *x4 = reinterpret_cast<const float4 *>(d_act_orig + size_t(slots[t]) * inter + b * 32U);
                const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                sums[t] = fmaf(acc, scale, sums[t]);
            }
        }
#endif
    }
    for (int t = 0; t < ns; ++t) {
        const float v = warp_sum32(sums[t]);
        if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = v;
    }
}

#ifndef __HIPCC__
__device__ __forceinline__ float b17_dot32_ih2(const Byte *__restrict__ p, const __half2 *__restrict__ x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const unsigned off = unsigned(addr) & 3U;
    const std::uint32_t *wp = reinterpret_cast<const std::uint32_t *>(addr & ~uintptr_t(3U));
    const std::uint32_t w0 = __ldg(wp + 0);
    const std::uint32_t w1 = __ldg(wp + 1);
    const std::uint32_t w2 = __ldg(wp + 2);
    const std::uint32_t w3 = __ldg(wp + 3);
    const std::uint32_t w4 = __ldg(wp + 4);
    const float scale = sf::e8m0((w0 >> (off * 8U)) & 0xFFU);
    std::uint32_t d[4];
    if (off == 3U) {
        d[0] = w1; d[1] = w2; d[2] = w3; d[3] = w4;
    } else {
        const unsigned sh = (off + 1U) * 8U;
        d[0] = __funnelshift_r(w0, w1, sh);
        d[1] = __funnelshift_r(w1, w2, sh);
        d[2] = __funnelshift_r(w2, w3, sh);
        d[3] = __funnelshift_r(w3, w4, sh);
    }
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
    float scale;
    std::uint32_t d[4];
    cuda_b17_load_aligned(p, scale, d);
    __half2 acc = __float2half2_rn(0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 wl, wh;
        cuda_e2m1x8_to_f32x8(d[i], wl, wh);
        const float2 a0 = __half22float2(x2[i * 4 + 0]);
        const float2 a1 = __half22float2(x2[i * 4 + 1]);
        const float2 a2 = __half22float2(x2[i * 4 + 2]);
        const float2 a3 = __half22float2(x2[i * 4 + 3]);
        acc = __hadd2(acc, __float22half2_rn(make_float2(
            wl.x * a0.x + wl.y * a1.x + wl.z * a2.x + wl.w * a3.x,
            wh.x * a0.y + wh.y * a1.y + wh.z * a2.y + wh.w * a3.y)));
    }
    const float2 af = __half22float2(acc);
    return (af.x + af.y) * scale;
#endif
}

__device__ __forceinline__ void cuda_stage_interleaved_h2(const float *__restrict__ in,
                                                          __half2 *__restrict__ out,
                                                          unsigned nblocks) {
    // 17 __half2s per 32-weight block (gcd(17, 32) == 1) eliminates 8-way/2-way smem bank conflicts!
    const unsigned total = nblocks * 16U;
    for (unsigned idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const unsigned b = idx >> 4U;
        const unsigned i = idx & 15U;
        out[b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
    }
    __syncthreads();
}

// Eliminates the 25% warp tail on latent=768 (nblocks=24): 4-lane sub-warp x 6 blocks/lane = 100% active lanes!
// Interleaved half2 smem feeds cvt.rn.f16x2.e2m1x2 directly into __hfma2 (1,155 GB/s vs 810 GB/s baseline).
template <int RPB = 64>
__global__ void moe_b17_up_sub4_ih2_kernel(const Byte *__restrict__ up_exps, const unsigned *__restrict__ d_ids,
                                           const float *__restrict__ z_b, float *__restrict__ d_act,
                                           unsigned latent, unsigned inter, float clamp, unsigned top_k = 0U) {
    __shared__ __half2 sz2[24 * 17];
    const unsigned orig = blockIdx.y;
    const unsigned tok = top_k ? (orig / top_k) : 0U;
    cuda_stage_interleaved_h2(z_b + size_t(tok) * latent, sz2, 24U);
    const unsigned sub = threadIdx.x >> 2, lane = threadIdx.x & 3U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= inter) return;
    const Byte *wrow = up_exps + (size_t(d_ids[orig]) * inter + r) * size_t(24U * 17U);
    float sum = 0.f;
#pragma unroll
    for (unsigned b = lane; b < 24U; b += 4U)
        sum += b17_dot32_ih2(wrow + b * 17U, sz2 + b * 17U);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    if (lane == 0) d_act[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
}

// 16-lane sub-warp + interleaved half2 smem for inter=4096 (nblocks=128): 1,147 GB/s vs 694 GB/s baseline!
template <int RPB = 16>
__global__ void moe_b17_down_sub16_ih2_kernel(const Byte *__restrict__ dn_exps, const unsigned *__restrict__ d_ids,
                                              const float *__restrict__ d_act, float *__restrict__ d_slots,
                                              unsigned inter, unsigned latent) {
    __shared__ __half2 sa2[128 * 17];
    const unsigned orig = blockIdx.y;
    cuda_stage_interleaved_h2(d_act + size_t(orig) * inter, sa2, 128U);
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= latent) return;
    const Byte *wrow = dn_exps + (size_t(d_ids[orig]) * latent + r) * size_t(128U * 17U);
    float sum = 0.f;
#pragma unroll
    for (unsigned b = lane; b < 128U; b += 16U)
        sum += b17_dot32_ih2(wrow + b * 17U, sa2 + b * 17U);
    sum += __shfl_xor_sync(0xffffffffU, sum, 8);
    sum += __shfl_xor_sync(0xffffffffU, sum, 4);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    if (lane == 0) d_slots[size_t(orig) * latent + r] = sum;
}

// Planar 16B-aligned MXFP4_SOA dot32: 1x LDG.E.128 (uint4) + 1x LDG.E.U8 scale (zero funnelshifts!)
__device__ __forceinline__ float mxfp4_soa_dot32_ih2(const uint4 *__restrict__ codes_ptr,
                                                     const Byte *__restrict__ scale_ptr,
                                                     const __half2 *__restrict__ x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint4 v = __ldg(codes_ptr);
    const float scale = sf::e8m0(__ldg(scale_ptr));
    const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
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
    (void)codes_ptr; (void)scale_ptr; (void)x2;
    return 0.f;
#endif
}

template <int RPB = 64>
__global__ void moe_mxfp4_soa_up_sub4_ih2_kernel(const Byte *__restrict__ up_exps,
                                                 const unsigned *__restrict__ d_ids,
                                                 const float *__restrict__ z_b,
                                                 float *__restrict__ d_act,
                                                 unsigned experts, unsigned latent, unsigned inter,
                                                 float clamp, unsigned top_k = 0U) {
    __shared__ __half2 sz2[24 * 17];
    const unsigned orig = blockIdx.y;
    const unsigned tok = top_k ? (orig / top_k) : 0U;
    cuda_stage_interleaved_h2(z_b + size_t(tok) * latent, sz2, 24U);
    const unsigned sub = threadIdx.x >> 2, lane = threadIdx.x & 3U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= inter) return;
    const size_t row_blk = (size_t(d_ids[orig]) * inter + r) * 24U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
    const Byte *scales = up_exps + size_t(experts) * inter * 24U * 16U + row_blk;
    float sum = 0.f;
#pragma unroll
    for (unsigned b = lane; b < 24U; b += 4U)
        sum += mxfp4_soa_dot32_ih2(codes + b, scales + b, sz2 + b * 17U);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    if (lane == 0) d_act[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int RPB = 16>
__global__ void moe_mxfp4_soa_down_sub16_ih2_kernel(const Byte *__restrict__ dn_exps,
                                                    const unsigned *__restrict__ d_ids,
                                                    const float *__restrict__ d_act,
                                                    float *__restrict__ d_slots,
                                                    unsigned experts, unsigned inter, unsigned latent) {
    __shared__ __half2 sa2[128 * 17];
    const unsigned orig = blockIdx.y;
    cuda_stage_interleaved_h2(d_act + size_t(orig) * inter, sa2, 128U);
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= latent) return;
    const size_t row_blk = (size_t(d_ids[orig]) * latent + r) * 128U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * latent * 128U * 16U + row_blk;
    float sum = 0.f;
#pragma unroll
    for (unsigned b = lane; b < 128U; b += 16U)
        sum += mxfp4_soa_dot32_ih2(codes + b, scales + b, sa2 + b * 17U);
    sum += __shfl_xor_sync(0xffffffffU, sum, 8);
    sum += __shfl_xor_sync(0xffffffffU, sum, 4);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    if (lane == 0) d_slots[size_t(orig) * latent + r] = sum;
}

// Lossless skip-zero MXFP4_SOA W2 kernel (0 extra VRAM, untouched row-major weights/scales, 100% bit-exact).
// Tracks 32-elem block non-zero mask during interleaved half2 staging via __ballot_sync (0 extra global loads/syncs)
// and skips the MXFP4 weight load + scale load + unpack + FMA whenever all 32 activations in block b are zero.
template <int RPB = 16>
__global__ void moe_mxfp4_soa_down_sub16_ih2_skip_kernel(const Byte *__restrict__ dn_exps,
                                                         const unsigned *__restrict__ d_ids,
                                                         const float *__restrict__ d_act,
                                                         float *__restrict__ d_slots,
                                                         unsigned experts, unsigned inter, unsigned latent) {
    __shared__ __half2 sa2[128 * 17];
    __shared__ std::uint8_t blk_nz[128];
    const unsigned orig = blockIdx.y;
    const float *in = d_act + size_t(orig) * inter;
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned half_shift = (threadIdx.x & 16U);
#pragma unroll
    for (unsigned iter = 0U; iter < 8U; ++iter) {
        const unsigned b = iter * 16U + sub;
        const __half2 h2 = __float22half2_rn(make_float2(__ldg(in + b * 32U + lane),
                                                         __ldg(in + b * 32U + 16U + lane)));
        sa2[b * 17U + lane] = h2;
        const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&h2);
        const unsigned wm = __ballot_sync(0xffffffffU, (bits & 0x7FFF7FFFU) != 0U);
        if (lane == 0U) blk_nz[b] = (((wm >> half_shift) & 0xFFFFU) != 0U) ? 1U : 0U;
    }
    __syncthreads();
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= latent) return;
    const size_t row_blk = (size_t(d_ids[orig]) * latent + r) * 128U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * latent * 128U * 16U + row_blk;
    float sum = 0.f;
#pragma unroll
    for (unsigned b = lane; b < 128U; b += 16U) {
        if (blk_nz[b])
            sum += mxfp4_soa_dot32_ih2(codes + b, scales + b, sa2 + b * 17U);
    }
    sum += __shfl_xor_sync(0xffffffffU, sum, 8);
    sum += __shfl_xor_sync(0xffffffffU, sum, 4);
    sum += __shfl_xor_sync(0xffffffffU, sum, 2);
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    if (lane == 0) d_slots[size_t(orig) * latent + r] = sum;
}

// Diagnostic kernel (STRIX_NANO_W2_SPARSITY_STATS=1): exact post-W1 (ReLU^2) activation sparsity across granularities.
// d_stats[0..8]: slots, nz_f32, nz_f16, nz_h2(2), nz_u32(8), nz_16, nz_32, nz_64, nz_slot(4096).
__global__ void moe_w2_sparsity_stats_kernel(const float *__restrict__ d_act,
                                             unsigned inter,
                                             unsigned long long *__restrict__ d_stats) {
    __shared__ std::uint8_t blk_nz[128];
    const unsigned orig = blockIdx.x;
    const float *in = d_act + size_t(orig) * inter;
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned half_shift = (threadIdx.x & 16U);
    unsigned c_f32 = 0U, c_f16 = 0U, c_h2 = 0U, c_u32 = 0U, c_16 = 0U, c_32 = 0U;
#pragma unroll
    for (unsigned iter = 0U; iter < 8U; ++iter) {
        const unsigned b = iter * 16U + sub;
        const float f0 = __ldg(in + b * 32U + lane);
        const float f1 = __ldg(in + b * 32U + 16U + lane);
        c_f32 += (f0 != 0.f) + (f1 != 0.f);
        const __half2 h2 = __float22half2_rn(make_float2(f0, f1));
        const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&h2);
        c_f16 += ((bits & 0x7FFFU) != 0U) + (((bits >> 16) & 0x7FFFU) != 0U);
        const unsigned nz = (bits & 0x7FFF7FFFU) != 0U;
        c_h2 += nz;
        const unsigned wm = __ballot_sync(0xffffffffU, nz);
        if (lane == 0U) {
            const unsigned hm = (wm >> half_shift) & 0xFFFFU;
            c_u32 += ((hm & 0x000FU) != 0U) + ((hm & 0x00F0U) != 0U) +
                     ((hm & 0x0F00U) != 0U) + ((hm & 0xF000U) != 0U);
            c_16 += ((hm & 0x00FFU) != 0U) + ((hm & 0xFF00U) != 0U);
            const unsigned bnz = (hm != 0U);
            c_32 += bnz;
            blk_nz[b] = static_cast<std::uint8_t>(bnz);
        }
    }
    __syncthreads();
    unsigned c_64 = 0U, c_slot = 0U;
    if (threadIdx.x < 64U) {
        c_64 = (blk_nz[threadIdx.x * 2U] | blk_nz[threadIdx.x * 2U + 1U]) != 0U;
    }
    if (threadIdx.x == 0U) {
        unsigned any = 0U;
        for (unsigned b = 0U; b < 128U; ++b) any |= blk_nz[b];
        c_slot = (any != 0U);
    }
    // Warp reduce and accumulate into d_stats
    auto red_add = [&](unsigned v, int idx) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
        if ((threadIdx.x & 31U) == 0U && v) atomicAdd(d_stats + idx, static_cast<unsigned long long>(v));
    };
    if (threadIdx.x == 0U) atomicAdd(d_stats + 0, 1ULL);
    red_add(c_f32, 1);
    red_add(c_f16, 2);
    red_add(c_h2, 3);
    red_add(c_u32, 4);
    red_add(c_16, 5);
    red_add(c_32, 6);
    red_add(c_64, 7);
    if (threadIdx.x == 0U && c_slot) atomicAdd(d_stats + 8, 1ULL);
}

// Joint sparsity across deduplicated tokens sharing an expert (for C=8 dedup128).
// d_stats[9..12]: total_uniq_blk32, nz_uniq_blk32, total_uniq_blk64, nz_uniq_blk64.
__global__ void moe_w2_dedup128_sparsity_stats_kernel(const std::uint64_t *__restrict__ d_uniq_mask,
                                                      const unsigned *__restrict__ d_uniq_count,
                                                      const float *__restrict__ d_act_orig,
                                                      unsigned inter,
                                                      unsigned long long *__restrict__ d_stats) {
    const unsigned u = blockIdx.x;
    if (u >= *d_uniq_count) return;
    __shared__ std::uint8_t blk_nz[128];
    unsigned slots[8];
    int ns = 0;
    for (int word = 0; word < 2; ++word) {
        std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
        while (mask && ns < 8) {
            const int bit = __ffsll(static_cast<long long>(mask)) - 1;
            slots[ns++] = unsigned(word * 64 + bit);
            mask &= (mask - 1ULL);
        }
    }
    if (threadIdx.x < 128U) blk_nz[threadIdx.x] = 0U;
    __syncthreads();
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned half_shift = (threadIdx.x & 16U);
    for (int t = 0; t < ns; ++t) {
        const float *in = d_act_orig + size_t(slots[t]) * inter;
#pragma unroll
        for (unsigned iter = 0U; iter < 8U; ++iter) {
            const unsigned b = iter * 16U + sub;
            const __half2 h2 = __float22half2_rn(make_float2(__ldg(in + b * 32U + lane),
                                                             __ldg(in + b * 32U + 16U + lane)));
            const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&h2);
            const unsigned wm = __ballot_sync(0xffffffffU, (bits & 0x7FFF7FFFU) != 0U);
            if (lane == 0U && (((wm >> half_shift) & 0xFFFFU) != 0U)) blk_nz[b] = 1U;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        unsigned nz32 = 0U, nz64 = 0U;
        for (unsigned b = 0U; b < 128U; ++b) nz32 += blk_nz[b];
        for (unsigned j = 0U; j < 64U; ++j) nz64 += (blk_nz[j * 2U] | blk_nz[j * 2U + 1U]);
        atomicAdd(d_stats + 9, 128ULL);
        atomicAdd(d_stats + 10, static_cast<unsigned long long>(nz32));
        atomicAdd(d_stats + 11, 64ULL);
        atomicAdd(d_stats + 12, static_cast<unsigned long long>(nz64));
    }
}

// Active-expert deduplicated planar MXFP4_SOA UP for BM=2..4 (CUDA-Graph safe, static grid)
template <int RPB = 64, int MAX_T = 4>
__global__ void moe_mxfp4_soa_up_sub4_dedup_ih2_kernel(const Byte *__restrict__ up_exps,
                                                       const unsigned *__restrict__ d_uniq_eid,
                                                       const std::uint64_t *__restrict__ d_uniq_mask,
                                                       const unsigned *__restrict__ d_uniq_count,
                                                       const float *__restrict__ z_b,
                                                       float *__restrict__ d_act_orig,
                                                       unsigned experts, unsigned latent, unsigned inter,
                                                       unsigned top_k, float clamp) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    __shared__ __half2 sz2[MAX_T][24 * 17];
    std::uint64_t mask = d_uniq_mask[u];
    unsigned slots[MAX_T];
    unsigned toks[MAX_T];
    int ns = 0;
    while (mask && ns < MAX_T) {
        const int s = __ffsll(static_cast<long long>(mask)) - 1;
        slots[ns] = unsigned(s);
        toks[ns] = unsigned(s) / top_k;
        ++ns;
        mask &= (mask - 1ULL);
    }
    for (int t = 0; t < ns; ++t) {
        const float *in = z_b + size_t(toks[t]) * latent;
        for (unsigned idx = threadIdx.x; idx < 24U * 16U; idx += blockDim.x) {
            const unsigned b = idx >> 4U;
            const unsigned i = idx & 15U;
            sz2[t][b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
        }
    }
    __syncthreads();
    const unsigned sub = threadIdx.x >> 2, lane = threadIdx.x & 3U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= inter) return;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * inter + r) * 24U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
    const Byte *scales = up_exps + size_t(experts) * inter * 24U * 16U + row_blk;
    float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
    for (unsigned b = lane; b < 24U; b += 4U) {
        const uint4 v = __ldg(codes + b);
        const float scale = sf::e8m0(__ldg(scales + b));
        unsigned h[16];
        const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm("{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
        }
        const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < ns) {
                const __half2 *x2 = sz2[t] + b * 17U;
                __half2 acc0 = __float2half2_rn(0.f);
                __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                    acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
                }
                const float2 af = __half22float2(__hadd2(acc0, acc1));
                sums[t] = fmaf(af.x + af.y, scale, sums[t]);
            }
        }
    }
#endif
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < ns) {
            float s = sums[t];
            s += __shfl_xor_sync(0xffffffffU, s, 2);
            s += __shfl_xor_sync(0xffffffffU, s, 1);
            if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(s, clamp);
        }
    }
}

// Active-expert deduplicated planar MXFP4_SOA DOWN for BM=2..4 (CUDA-Graph safe, static grid)
template <int RPB = 16, int MAX_T = 4>
__global__ void moe_mxfp4_soa_down_sub16_dedup_ih2_kernel(const Byte *__restrict__ dn_exps,
                                                          const unsigned *__restrict__ d_uniq_eid,
                                                          const std::uint64_t *__restrict__ d_uniq_mask,
                                                          const unsigned *__restrict__ d_uniq_count,
                                                          const float *__restrict__ d_act_orig,
                                                          float *__restrict__ d_slots_orig,
                                                          unsigned experts, unsigned inter, unsigned latent) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    __shared__ __half2 sa2[MAX_T][128 * 17];
    std::uint64_t mask = d_uniq_mask[u];
    unsigned slots[MAX_T];
    int ns = 0;
    while (mask && ns < MAX_T) {
        const int s = __ffsll(static_cast<long long>(mask)) - 1;
        slots[ns] = unsigned(s);
        ++ns;
        mask &= (mask - 1ULL);
    }
    for (int t = 0; t < ns; ++t) {
        const float *in = d_act_orig + size_t(slots[t]) * inter;
        for (unsigned idx = threadIdx.x; idx < 128U * 16U; idx += blockDim.x) {
            const unsigned b = idx >> 4U;
            const unsigned i = idx & 15U;
            sa2[t][b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
        }
    }
    __syncthreads();
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= latent) return;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * latent + r) * 128U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * latent * 128U * 16U + row_blk;
    float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
    for (unsigned b = lane; b < 128U; b += 16U) {
        const uint4 v = __ldg(codes + b);
        const float scale = sf::e8m0(__ldg(scales + b));
        unsigned h[16];
        const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm("{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
        }
        const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
        for (int t = 0; t < ns; ++t) {
            const __half2 *x2 = sa2[t] + b * 17U;
            __half2 acc0 = __float2half2_rn(0.f);
            __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
            }
            const float2 af = __half22float2(__hadd2(acc0, acc1));
            sums[t] = fmaf(af.x + af.y, scale, sums[t]);
        }
    }
#endif
    for (int t = 0; t < ns; ++t) {
        float s = sums[t];
        s += __shfl_xor_sync(0xffffffffU, s, 8);
        s += __shfl_xor_sync(0xffffffffU, s, 4);
        s += __shfl_xor_sync(0xffffffffU, s, 2);
        s += __shfl_xor_sync(0xffffffffU, s, 1);
        if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = s;
    }
}

// 128-bit mask active-expert deduplicated planar MXFP4_SOA UP for C=8 (total_slots <= 128, up to 8 tokens/expert).
template <int RPB = 64, int MAX_T = 8>
__global__ void moe_mxfp4_soa_up_sub4_dedup128_ih2_kernel(const Byte *__restrict__ up_exps,
                                                          const unsigned *__restrict__ d_uniq_eid,
                                                          const std::uint64_t *__restrict__ d_uniq_mask,
                                                          const unsigned *__restrict__ d_uniq_count,
                                                          const float *__restrict__ z_b,
                                                          float *__restrict__ d_act_orig,
                                                          unsigned experts, unsigned latent, unsigned inter,
                                                          unsigned top_k, float clamp) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    __shared__ __half2 sz2[MAX_T][24 * 17];
    unsigned slots[MAX_T];
    unsigned toks[MAX_T];
    int ns = 0;
    for (int word = 0; word < 2; ++word) {
        std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
        while (mask && ns < MAX_T) {
            const int bit = __ffsll(static_cast<long long>(mask)) - 1;
            const unsigned s = unsigned(word * 64 + bit);
            slots[ns] = s;
            toks[ns] = s / top_k;
            ++ns;
            mask &= (mask - 1ULL);
        }
    }
    for (int t = 0; t < ns; ++t) {
        const float *in = z_b + size_t(toks[t]) * latent;
        for (unsigned idx = threadIdx.x; idx < 24U * 16U; idx += blockDim.x) {
            const unsigned b = idx >> 4U;
            const unsigned i = idx & 15U;
            sz2[t][b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
        }
    }
    __syncthreads();
    const unsigned sub = threadIdx.x >> 2, lane = threadIdx.x & 3U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= inter) return;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * inter + r) * 24U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
    const Byte *scales = up_exps + size_t(experts) * inter * 24U * 16U + row_blk;
    float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
    for (unsigned b = lane; b < 24U; b += 4U) {
        const uint4 v = __ldg(codes + b);
        const float scale = sf::e8m0(__ldg(scales + b));
        unsigned h[16];
        const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm("{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
        }
        const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < ns) {
                const __half2 *x2 = sz2[t] + b * 17U;
                __half2 acc0 = __float2half2_rn(0.f);
                __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                    acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
                }
                const float2 af = __half22float2(__hadd2(acc0, acc1));
                sums[t] = fmaf(af.x + af.y, scale, sums[t]);
            }
        }
    }
#endif
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < ns) {
            float s = sums[t];
            s += __shfl_xor_sync(0xffffffffU, s, 2);
            s += __shfl_xor_sync(0xffffffffU, s, 1);
            if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(s, clamp);
        }
    }
}

// 128-bit mask active-expert deduplicated planar MXFP4_SOA DOWN for C=8 (dynamic smem for up to 8 tokens/expert).
template <int RPB = 16, int MAX_T = 8>
__global__ void moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel(const Byte *__restrict__ dn_exps,
                                                             const unsigned *__restrict__ d_uniq_eid,
                                                             const std::uint64_t *__restrict__ d_uniq_mask,
                                                             const unsigned *__restrict__ d_uniq_count,
                                                             const float *__restrict__ d_act_orig,
                                                             float *__restrict__ d_slots_orig,
                                                             unsigned experts, unsigned inter, unsigned latent) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    extern __shared__ __half2 sa2_dyn[];
    constexpr unsigned kStride = 128U * 17U;
    unsigned slots[MAX_T];
    int ns = 0;
    for (int word = 0; word < 2; ++word) {
        std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
        while (mask && ns < MAX_T) {
            const int bit = __ffsll(static_cast<long long>(mask)) - 1;
            slots[ns] = unsigned(word * 64 + bit);
            ++ns;
            mask &= (mask - 1ULL);
        }
    }
    for (int t = 0; t < ns; ++t) {
        const float *in = d_act_orig + size_t(slots[t]) * inter;
        __half2 *dst = sa2_dyn + size_t(t) * kStride;
        for (unsigned idx = threadIdx.x; idx < 128U * 16U; idx += blockDim.x) {
            const unsigned b = idx >> 4U;
            const unsigned i = idx & 15U;
            dst[b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
        }
    }
    __syncthreads();
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= latent) return;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * latent + r) * 128U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * latent * 128U * 16U + row_blk;
    float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
    for (unsigned b = lane; b < 128U; b += 16U) {
        const uint4 v = __ldg(codes + b);
        const float scale = sf::e8m0(__ldg(scales + b));
        unsigned h[16];
        const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm("{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
        }
        const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < ns) {
                const __half2 *x2 = sa2_dyn + size_t(t) * kStride + b * 17U;
                __half2 acc0 = __float2half2_rn(0.f);
                __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                    acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
                }
                const float2 af = __half22float2(__hadd2(acc0, acc1));
                sums[t] = fmaf(af.x + af.y, scale, sums[t]);
            }
        }
    }
#endif
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < ns) {
            float s = sums[t];
            s += __shfl_xor_sync(0xffffffffU, s, 8);
            s += __shfl_xor_sync(0xffffffffU, s, 4);
            s += __shfl_xor_sync(0xffffffffU, s, 2);
            s += __shfl_xor_sync(0xffffffffU, s, 1);
            if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = s;
        }
    }
}

// Lossless skip-zero 128-bit dedup MXFP4_SOA DOWN for C=8 (0 extra VRAM, untouched row-major weights/scales, 100% bit-exact).
// Accumulates per-block active-token bitmask in registers during staging (0 extra global loads, 0 extra __syncthreads())
// and skips weight load + unpack + FMA whenever all active tokens for this expert are zero in block b (and skips per-token FMA).
template <int RPB = 64, int MAX_T = 8>
__global__ void moe_mxfp4_soa_down_sub16_dedup128_ih2_skip_kernel(const Byte *__restrict__ dn_exps,
                                                                  const unsigned *__restrict__ d_uniq_eid,
                                                                  const std::uint64_t *__restrict__ d_uniq_mask,
                                                                  const unsigned *__restrict__ d_uniq_count,
                                                                  const float *__restrict__ d_act_orig,
                                                                  float *__restrict__ d_slots_orig,
                                                                  unsigned experts, unsigned inter, unsigned latent) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    extern __shared__ __half2 sa2_dyn[];
    __shared__ std::uint8_t blk_tmask[128];
    constexpr unsigned kStride = 128U * 17U;
    unsigned slots[MAX_T];
    int ns = 0;
    for (int word = 0; word < 2; ++word) {
        std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
        while (mask && ns < MAX_T) {
            const int bit = __ffsll(static_cast<long long>(mask)) - 1;
            slots[ns] = unsigned(word * 64 + bit);
            ++ns;
            mask &= (mask - 1ULL);
        }
    }
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned half_shift = (threadIdx.x & 16U);
    std::uint8_t tm0 = 0U, tm1 = 0U;
    for (int t = 0; t < ns; ++t) {
        const float *in = d_act_orig + size_t(slots[t]) * inter;
        __half2 *dst = sa2_dyn + size_t(t) * kStride;
        const std::uint8_t tbit = static_cast<std::uint8_t>(1U << t);
        {
            const unsigned b = sub;
            const __half2 h2 = __float22half2_rn(make_float2(__ldg(in + b * 32U + lane),
                                                             __ldg(in + b * 32U + 16U + lane)));
            dst[b * 17U + lane] = h2;
            const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&h2);
            const unsigned wm = __ballot_sync(0xffffffffU, (bits & 0x7FFF7FFFU) != 0U);
            if (((wm >> half_shift) & 0xFFFFU) != 0U) tm0 |= tbit;
        }
        {
            const unsigned b = 64U + sub;
            const __half2 h2 = __float22half2_rn(make_float2(__ldg(in + b * 32U + lane),
                                                             __ldg(in + b * 32U + 16U + lane)));
            dst[b * 17U + lane] = h2;
            const std::uint32_t bits = *reinterpret_cast<const std::uint32_t *>(&h2);
            const unsigned wm = __ballot_sync(0xffffffffU, (bits & 0x7FFF7FFFU) != 0U);
            if (((wm >> half_shift) & 0xFFFFU) != 0U) tm1 |= tbit;
        }
    }
    if (lane == 0U) {
        blk_tmask[sub] = tm0;
        blk_tmask[64U + sub] = tm1;
    }
    __syncthreads();
    const unsigned r = blockIdx.x * RPB + sub;
    if (r >= latent) return;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * latent + r) * 128U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * latent * 128U * 16U + row_blk;
    float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
    for (unsigned b = lane; b < 128U; b += 16U) {
        const unsigned tm = blk_tmask[b];
        if (!tm) continue;
        const uint4 v = __ldg(codes + b);
        const float scale = sf::e8m0(__ldg(scales + b));
        unsigned h[16];
        const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm("{ .reg .b8 b0, b1, b2, b3;\n"
                "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
        }
        const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (tm & (1U << t)) {
                const __half2 *x2 = sa2_dyn + size_t(t) * kStride + b * 17U;
                __half2 acc0 = __float2half2_rn(0.f);
                __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                    acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                    acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
                }
                const float2 af = __half22float2(__hadd2(acc0, acc1));
                sums[t] = fmaf(af.x + af.y, scale, sums[t]);
            }
        }
    }
#endif
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < ns) {
            float s = sums[t];
            s += __shfl_xor_sync(0xffffffffU, s, 8);
            s += __shfl_xor_sync(0xffffffffU, s, 4);
            s += __shfl_xor_sync(0xffffffffU, s, 2);
            s += __shfl_xor_sync(0xffffffffU, s, 1);
            if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = s;
        }
    }
}

// Multiword mask active-expert deduplicated planar MXFP4_SOA UP (chunked TILE_T=8, zero dropped tokens).
template <int RPB = 64, int MAX_T = 8, int MASK_WORDS = 4>
__global__ void moe_mxfp4_soa_up_sub4_dedup256_ih2_kernel(const Byte *__restrict__ up_exps,
                                                          const unsigned *__restrict__ d_uniq_eid,
                                                          const std::uint64_t *__restrict__ d_uniq_mask,
                                                          const unsigned *__restrict__ d_uniq_count,
                                                          const float *__restrict__ z_b,
                                                          float *__restrict__ d_act_orig,
                                                          unsigned experts, unsigned latent, unsigned inter,
                                                          unsigned top_k, float clamp) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    __shared__ __half2 sz2[MAX_T][24 * 17];
    const unsigned sub = threadIdx.x >> 2, lane = threadIdx.x & 3U;
    const unsigned r = blockIdx.x * RPB + sub;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * inter + r) * 24U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
    const Byte *scales = up_exps + size_t(experts) * inter * 24U * 16U + row_blk;
    int word = 0;
    std::uint64_t cur_mask = d_uniq_mask[u * MASK_WORDS + 0U];
    while (true) {
        unsigned slots[MAX_T];
        unsigned toks[MAX_T];
        int ns = 0;
        while (ns < MAX_T) {
            while (cur_mask == 0ULL) {
                ++word;
                if (word >= MASK_WORDS) break;
                cur_mask = d_uniq_mask[u * MASK_WORDS + unsigned(word)];
            }
            if (word >= MASK_WORDS) break;
            const int bit = __ffsll(static_cast<long long>(cur_mask)) - 1;
            const unsigned s = unsigned(word * 64 + bit);
            slots[ns] = s;
            toks[ns] = s / top_k;
            ++ns;
            cur_mask &= (cur_mask - 1ULL);
        }
        if (ns == 0) break;
        for (int t = 0; t < ns; ++t) {
            const float *in = z_b + size_t(toks[t]) * latent;
            for (unsigned idx = threadIdx.x; idx < 24U * 16U; idx += blockDim.x) {
                const unsigned b = idx >> 4U;
                const unsigned i = idx & 15U;
                sz2[t][b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
            }
        }
        __syncthreads();
        if (r < inter) {
            float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
            for (unsigned b = lane; b < 24U; b += 4U) {
                const uint4 v = __ldg(codes + b);
                const float scale = sf::e8m0(__ldg(scales + b));
                unsigned h[16];
                const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    asm("{ .reg .b8 b0, b1, b2, b3;\n"
                        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                        : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
                }
                const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < ns) {
                        const __half2 *x2 = sz2[t] + b * 17U;
                        __half2 acc0 = __float2half2_rn(0.f);
                        __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                            acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                            acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                            acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
                        }
                        const float2 af = __half22float2(__hadd2(acc0, acc1));
                        sums[t] = fmaf(af.x + af.y, scale, sums[t]);
                    }
                }
            }
#endif
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < ns) {
                    float s = sums[t];
                    s += __shfl_xor_sync(0xffffffffU, s, 2);
                    s += __shfl_xor_sync(0xffffffffU, s, 1);
                    if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(s, clamp);
                }
            }
        }
        if (word >= MASK_WORDS && cur_mask == 0ULL) break;
        __syncthreads();
    }
}

// Multiword mask active-expert deduplicated planar MXFP4_SOA DOWN (chunked TILE_T=8, dynamic smem 69,632 B).
template <int RPB = 64, int MAX_T = 8, int MASK_WORDS = 4>
__global__ void moe_mxfp4_soa_down_sub16_dedup256_ih2_kernel(const Byte *__restrict__ dn_exps,
                                                             const unsigned *__restrict__ d_uniq_eid,
                                                             const std::uint64_t *__restrict__ d_uniq_mask,
                                                             const unsigned *__restrict__ d_uniq_count,
                                                             const float *__restrict__ d_act_orig,
                                                             float *__restrict__ d_slots_orig,
                                                             unsigned experts, unsigned inter, unsigned latent) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    extern __shared__ __half2 sa2_dyn[];
    constexpr unsigned kStride = 128U * 17U;
    const unsigned sub = threadIdx.x >> 4, lane = threadIdx.x & 15U;
    const unsigned r = blockIdx.x * RPB + sub;
    const size_t row_blk = (size_t(d_uniq_eid[u]) * latent + r) * 128U;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * latent * 128U * 16U + row_blk;
    int word = 0;
    std::uint64_t cur_mask = d_uniq_mask[u * MASK_WORDS + 0U];
    while (true) {
        unsigned slots[MAX_T];
        int ns = 0;
        while (ns < MAX_T) {
            while (cur_mask == 0ULL) {
                ++word;
                if (word >= MASK_WORDS) break;
                cur_mask = d_uniq_mask[u * MASK_WORDS + unsigned(word)];
            }
            if (word >= MASK_WORDS) break;
            const int bit = __ffsll(static_cast<long long>(cur_mask)) - 1;
            slots[ns] = unsigned(word * 64 + bit);
            ++ns;
            cur_mask &= (cur_mask - 1ULL);
        }
        if (ns == 0) break;
        for (int t = 0; t < ns; ++t) {
            const float *in = d_act_orig + size_t(slots[t]) * inter;
            __half2 *dst = sa2_dyn + size_t(t) * kStride;
            for (unsigned idx = threadIdx.x; idx < 128U * 16U; idx += blockDim.x) {
                const unsigned b = idx >> 4U;
                const unsigned i = idx & 15U;
                dst[b * 17U + i] = __float22half2_rn(make_float2(__ldg(in + b * 32U + i), __ldg(in + b * 32U + 16U + i)));
            }
        }
        __syncthreads();
        if (r < latent) {
            float sums[MAX_T]{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
            for (unsigned b = lane; b < 128U; b += 16U) {
                const uint4 v = __ldg(codes + b);
                const float scale = sf::e8m0(__ldg(scales + b));
                unsigned h[16];
                const std::uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    asm("{ .reg .b8 b0, b1, b2, b3;\n"
                        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                        : "=r"(h[i * 4 + 0]), "=r"(h[i * 4 + 1]), "=r"(h[i * 4 + 2]), "=r"(h[i * 4 + 3]) : "r"(d[i]));
                }
                const __half2 *wh2 = reinterpret_cast<const __half2 *>(h);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < ns) {
                        const __half2 *x2 = sa2_dyn + size_t(t) * kStride + b * 17U;
                        __half2 acc0 = __float2half2_rn(0.f);
                        __half2 acc1 = __float2half2_rn(0.f);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc0 = __hfma2(wh2[i * 4 + 0], x2[i * 4 + 0], acc0);
                            acc1 = __hfma2(wh2[i * 4 + 1], x2[i * 4 + 1], acc1);
                            acc0 = __hfma2(wh2[i * 4 + 2], x2[i * 4 + 2], acc0);
                            acc1 = __hfma2(wh2[i * 4 + 3], x2[i * 4 + 3], acc1);
                        }
                        const float2 af = __half22float2(__hadd2(acc0, acc1));
                        sums[t] = fmaf(af.x + af.y, scale, sums[t]);
                    }
                }
            }
#endif
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < ns) {
                    float s = sums[t];
                    s += __shfl_xor_sync(0xffffffffU, s, 8);
                    s += __shfl_xor_sync(0xffffffffU, s, 4);
                    s += __shfl_xor_sync(0xffffffffU, s, 2);
                    s += __shfl_xor_sync(0xffffffffU, s, 1);
                    if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = s;
                }
            }
        }
        if (word >= MASK_WORDS && cur_mask == 0ULL) break;
        __syncthreads();
    }
}
#endif

// Coalesced 16-byte aligned uint4 staging of W into shared memory (up<8>, dn<4>)
// + smem-cached z/act_row (zero unaligned 17B global stride, 100% bit-exact!).
template <int RPB = 8>
__global__ void moe_b17_up_fast_kernel(const Byte *__restrict__ up_exps, const unsigned *__restrict__ d_ids,
                                       const float *__restrict__ z_b, float *__restrict__ d_act,
                                       unsigned latent, unsigned inter, float clamp, unsigned top_k = 0U) {
#ifndef __HIPCC__
    const unsigned nblocks = latent >> 5;
    const unsigned row_bytes = nblocks * 17U;
    const unsigned orig = blockIdx.y;
    const unsigned tok = top_k ? (orig / top_k) : 0U;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const Byte *wrow = up_exps + (size_t(d_ids[orig]) * inter + r) * size_t(row_bytes);
    const float *z = z_b + size_t(tok) * latent;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_act[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
#else
    extern __shared__ Byte smem_raw[];
    float *s_z = reinterpret_cast<float *>(smem_raw);
    const unsigned nblocks = latent >> 5;
    const unsigned row_bytes = nblocks * 17U;
    const unsigned orig = blockIdx.y;
    const unsigned tok = top_k ? (orig / top_k) : 0U;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r0 = blockIdx.x * RPB;
    const unsigned r_cnt = min(unsigned(RPB), inter - r0);

    const unsigned lat4 = latent >> 2;
    const float4 *z4 = reinterpret_cast<const float4 *>(z_b + size_t(tok) * latent);
    float4 *sz4 = reinterpret_cast<float4 *>(s_z);
    for (unsigned j = threadIdx.x; j < lat4; j += blockDim.x)
        sz4[j] = __ldg(z4 + j);

    const size_t base_off = (size_t(d_ids[orig]) * inter + r0) * size_t(row_bytes);
    const Byte *g_base = up_exps + base_off;
    const unsigned head_pad = unsigned(reinterpret_cast<uintptr_t>(g_base) & 15U);
    Byte *s_w = smem_raw + ((latent * sizeof(float) + 15U) & ~15U) + head_pad;
    const unsigned total_bytes = r_cnt * row_bytes;
    const unsigned aligned_skip = (16U - head_pad) & 15U;
    if (aligned_skip > 0 && threadIdx.x < aligned_skip && threadIdx.x < total_bytes)
        s_w[threadIdx.x] = __ldg(g_base + threadIdx.x);
    if (total_bytes > aligned_skip) {
        const unsigned body = total_bytes - aligned_skip;
        const unsigned n16 = body >> 4;
        const uint4 *g16 = reinterpret_cast<const uint4 *>(g_base + aligned_skip);
        uint4 *sw16 = reinterpret_cast<uint4 *>(s_w + aligned_skip);
        for (unsigned j = threadIdx.x; j < n16; j += blockDim.x)
            sw16[j] = __ldg(g16 + j);
        const unsigned tail_off = aligned_skip + (n16 << 4);
        for (unsigned j = tail_off + threadIdx.x; j < total_bytes; j += blockDim.x)
            s_w[j] = __ldg(g_base + j);
    }
    __syncthreads();

    for (unsigned rr = wid; rr < r_cnt; rr += (blockDim.x >> 5)) {
        const Byte *wrow = s_w + rr * row_bytes;
        float sum = 0.f;
        for (unsigned b = lane; b < nblocks; b += 32U)
            sum += b17_dot32(wrow + b * 17U, s_z + b * 32U);
        sum = warp_sum32(sum);
        if (lane == 0) d_act[size_t(orig) * inter + r0 + rr] = apply_sq_clamp(sum, clamp);
    }
#endif
}

template <int RPB = 4>
__global__ void moe_b17_down_fast_kernel(const Byte *__restrict__ dn_exps, const unsigned *__restrict__ d_ids,
                                         const float *__restrict__ d_act, float *__restrict__ d_slots,
                                         unsigned inter, unsigned latent) {
#ifndef __HIPCC__
    const unsigned nblocks = inter >> 5;
    const unsigned row_bytes = nblocks * 17U;
    const unsigned orig = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const Byte *wrow = dn_exps + (size_t(d_ids[orig]) * latent + r) * size_t(row_bytes);
    const float *act_row = d_act + size_t(orig) * inter;
    float sum = 0.f;
    if (nblocks == 128U) {
        const float s0 = b17_dot32(wrow + lane * 17U, act_row + lane * 32U);
        const float s1 = b17_dot32(wrow + (lane + 32U) * 17U, act_row + (lane + 32U) * 32U);
        const float s2 = b17_dot32(wrow + (lane + 64U) * 17U, act_row + (lane + 64U) * 32U);
        const float s3 = b17_dot32(wrow + (lane + 96U) * 17U, act_row + (lane + 96U) * 32U);
        sum = (s0 + s1) + (s2 + s3);
    } else {
        unsigned b = lane;
        for (; b + 32U < nblocks; b += 64U) {
            sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
            sum += b17_dot32(wrow + (b + 32U) * 17U, act_row + (b + 32U) * 32U);
        }
        for (; b < nblocks; b += 32U)
            sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
    }
    sum = warp_sum32(sum);
    if (lane == 0) d_slots[size_t(orig) * latent + r] = sum;
#else
    extern __shared__ Byte smem_raw[];
    float *s_a = reinterpret_cast<float *>(smem_raw);
    const unsigned nblocks = inter >> 5;
    const unsigned row_bytes = nblocks * 17U;
    const unsigned orig = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r0 = blockIdx.x * RPB;
    const unsigned r_cnt = min(unsigned(RPB), latent - r0);

    const unsigned int4_n = inter >> 2;
    const float4 *a4 = reinterpret_cast<const float4 *>(d_act + size_t(orig) * inter);
    float4 *sa4 = reinterpret_cast<float4 *>(s_a);
    for (unsigned j = threadIdx.x; j < int4_n; j += blockDim.x)
        sa4[j] = __ldg(a4 + j);

    const size_t base_off = (size_t(d_ids[orig]) * latent + r0) * size_t(row_bytes);
    const Byte *g_base = dn_exps + base_off;
    const unsigned head_pad = unsigned(reinterpret_cast<uintptr_t>(g_base) & 15U);
    Byte *s_w = smem_raw + ((inter * sizeof(float) + 15U) & ~15U) + head_pad;
    const unsigned total_bytes = r_cnt * row_bytes;
    const unsigned aligned_skip = (16U - head_pad) & 15U;
    if (aligned_skip > 0 && threadIdx.x < aligned_skip && threadIdx.x < total_bytes)
        s_w[threadIdx.x] = __ldg(g_base + threadIdx.x);
    if (total_bytes > aligned_skip) {
        const unsigned body = total_bytes - aligned_skip;
        const unsigned n16 = body >> 4;
        const uint4 *g16 = reinterpret_cast<const uint4 *>(g_base + aligned_skip);
        uint4 *sw16 = reinterpret_cast<uint4 *>(s_w + aligned_skip);
        for (unsigned j = threadIdx.x; j < n16; j += blockDim.x)
            sw16[j] = __ldg(g16 + j);
        const unsigned tail_off = aligned_skip + (n16 << 4);
        for (unsigned j = tail_off + threadIdx.x; j < total_bytes; j += blockDim.x)
            s_w[j] = __ldg(g_base + j);
    }
    __syncthreads();

    for (unsigned rr = wid; rr < r_cnt; rr += (blockDim.x >> 5)) {
        const Byte *wrow = s_w + rr * row_bytes;
        float sum = 0.f;
        for (unsigned b = lane; b < nblocks; b += 32U)
            sum += b17_dot32(wrow + b * 17U, s_a + b * 32U);
        sum = warp_sum32(sum);
        if (lane == 0) d_slots[size_t(orig) * latent + r0 + rr] = sum;
    }
#endif
}
template <int RPB = 4>
__global__ void moe_b17_up_compact_kernel(const Byte *__restrict__ up_exps, const unsigned *__restrict__ d_ids_b,
                                          const float *__restrict__ z_b, float *__restrict__ d_act_orig,
                                          unsigned latent, unsigned inter, unsigned top_k, float clamp) {
    const unsigned orig = blockIdx.y, tok = orig / top_k;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned nblocks = latent >> 5;
    const Byte *wrow = up_exps + (size_t(d_ids_b[orig]) * inter + r) * nblocks * 17U;
    const float *z = z_b + size_t(tok) * latent;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_act_orig[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int RPB = 4>
__global__ void moe_b17_down_compact_kernel(const Byte *__restrict__ dn_exps, const unsigned *__restrict__ d_ids_b,
                                            const float *__restrict__ d_act_orig, float *__restrict__ d_slots_orig,
                                            unsigned inter, unsigned latent) {
    const unsigned orig = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned nblocks = inter >> 5;
    const Byte *wrow = dn_exps + (size_t(d_ids_b[orig]) * latent + r) * nblocks * 17U;
    const float *act_row = d_act_orig + size_t(orig) * inter;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_slots_orig[size_t(orig) * latent + r] = sum;
}

#ifdef __HIPCC__
template <int RPB = 4>
__global__ void moe_mxfp4_soa_up_compact_kernel(const Byte *__restrict__ up_exps,
                                                const unsigned *__restrict__ d_ids_b,
                                                const float *__restrict__ z_b,
                                                float *__restrict__ d_act_orig,
                                                unsigned experts, unsigned latent, unsigned inter,
                                                unsigned top_k, float clamp) {
    const unsigned orig = blockIdx.y, tok = orig / top_k;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned nblocks = latent >> 5;
    const size_t exp_blocks = size_t(inter) * nblocks;
    const size_t row_blk = size_t(d_ids_b[orig]) * exp_blocks + size_t(r) * nblocks;
    const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
    const Byte *scales = up_exps + size_t(experts) * exp_blocks * 16U + row_blk;
    const float *z = z_b + size_t(tok) * latent;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += mxfp4_soa_dot32_hip(codes + b, scales[b], z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_act_orig[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int RPB = 4>
__global__ void moe_mxfp4_soa_down_compact_kernel(const Byte *__restrict__ dn_exps,
                                                  const unsigned *__restrict__ d_ids_b,
                                                  const float *__restrict__ d_act_orig,
                                                  float *__restrict__ d_slots_orig,
                                                  unsigned experts, unsigned inter, unsigned latent) {
    const unsigned orig = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned nblocks = inter >> 5;
    const size_t exp_blocks = size_t(latent) * nblocks;
    const size_t row_blk = size_t(d_ids_b[orig]) * exp_blocks + size_t(r) * nblocks;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * exp_blocks * 16U + row_blk;
    const float *act_row = d_act_orig + size_t(orig) * inter;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += mxfp4_soa_dot32_hip(codes + b, scales[b], act_row + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_slots_orig[size_t(orig) * latent + r] = sum;
}

template <int RPB = 4, int MAX_T = 4>
__global__ void moe_mxfp4_soa_up_compact_dedup_kernel(const Byte *__restrict__ up_exps,
                                                      const unsigned *__restrict__ d_uniq_eid,
                                                      const std::uint64_t *__restrict__ d_uniq_mask,
                                                      const unsigned *__restrict__ d_uniq_count,
                                                      const float *__restrict__ z_b,
                                                      float *__restrict__ d_act_orig,
                                                      unsigned experts, unsigned latent, unsigned inter,
                                                      unsigned top_k, float clamp) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned eid = d_uniq_eid[u];
    std::uint64_t mask = d_uniq_mask[u];
    unsigned slots[MAX_T];
    unsigned toks[MAX_T];
    float sums[MAX_T]{};
    int ns = 0;
    while (mask && ns < MAX_T) {
        const int s = __ffsll(static_cast<long long>(mask)) - 1;
        slots[ns] = unsigned(s);
        toks[ns] = unsigned(s) / top_k;
        ++ns;
        mask &= (mask - 1ULL);
    }
    const unsigned nblocks = latent >> 5;
    const size_t exp_blocks = size_t(inter) * nblocks;
    const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
    const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
    const Byte *scales = up_exps + size_t(experts) * exp_blocks * 16U + row_blk;
    if (ns == 1) {
        const float *z = z_b + size_t(toks[0]) * latent;
        float sum = 0.f;
        for (unsigned b = lane; b < nblocks; b += 32U)
            sum += mxfp4_soa_dot32_hip(codes + b, scales[b], z + b * 32U);
        sum = warp_sum32(sum);
        if (lane == 0) d_act_orig[size_t(slots[0]) * inter + r] = apply_sq_clamp(sum, clamp);
        return;
    }
    for (unsigned b = lane; b < nblocks; b += 32U) {
        const float scale = sf::e8m0(scales[b]);
        const uint4 q4 = codes[b];
        const std::uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t w = words[g];
            const Byte b0 = Byte(w), b1 = Byte(w >> 8U), b2 = Byte(w >> 16U), b3 = Byte(w >> 24U);
            const float wl0 = e2m1_lut(b0 & 15U), wl1 = e2m1_lut(b1 & 15U), wl2 = e2m1_lut(b2 & 15U), wl3 = e2m1_lut(b3 & 15U);
            const float wh0 = e2m1_lut(b0 >> 4U), wh1 = e2m1_lut(b1 >> 4U), wh2 = e2m1_lut(b2 >> 4U), wh3 = e2m1_lut(b3 >> 4U);
            for (int t = 0; t < ns; ++t) {
                const float4 *x4 = reinterpret_cast<const float4 *>(z_b + size_t(toks[t]) * latent + b * 32U);
                const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                sums[t] = fmaf(acc, scale, sums[t]);
            }
        }
    }
    for (int t = 0; t < ns; ++t) {
        const float v = warp_sum32(sums[t]);
        if (lane == 0) d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp(v, clamp);
    }
}

template <int RPB = 4, int MAX_T = 4>
__global__ void moe_mxfp4_soa_down_compact_dedup_kernel(const Byte *__restrict__ dn_exps,
                                                        const unsigned *__restrict__ d_uniq_eid,
                                                        const std::uint64_t *__restrict__ d_uniq_mask,
                                                        const unsigned *__restrict__ d_uniq_count,
                                                        const float *__restrict__ d_act_orig,
                                                        float *__restrict__ d_slots_orig,
                                                        unsigned experts, unsigned inter, unsigned latent) {
    const unsigned u = blockIdx.y;
    if (u >= *d_uniq_count) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned eid = d_uniq_eid[u];
    std::uint64_t mask = d_uniq_mask[u];
    unsigned slots[MAX_T];
    float sums[MAX_T]{};
    int ns = 0;
    while (mask && ns < MAX_T) {
        const int s = __ffsll(static_cast<long long>(mask)) - 1;
        slots[ns] = unsigned(s);
        ++ns;
        mask &= (mask - 1ULL);
    }
    const unsigned nblocks = inter >> 5;
    const size_t exp_blocks = size_t(latent) * nblocks;
    const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
    const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
    const Byte *scales = dn_exps + size_t(experts) * exp_blocks * 16U + row_blk;
    if (ns == 1) {
        const float *act_row = d_act_orig + size_t(slots[0]) * inter;
        float sum = 0.f;
        for (unsigned b = lane; b < nblocks; b += 32U)
            sum += mxfp4_soa_dot32_hip(codes + b, scales[b], act_row + b * 32U);
        sum = warp_sum32(sum);
        if (lane == 0) d_slots_orig[size_t(slots[0]) * latent + r] = sum;
        return;
    }
    for (unsigned b = lane; b < nblocks; b += 32U) {
        const float scale = sf::e8m0(scales[b]);
        const uint4 q4 = codes[b];
        const std::uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t w = words[g];
            const Byte b0 = Byte(w), b1 = Byte(w >> 8U), b2 = Byte(w >> 16U), b3 = Byte(w >> 24U);
            const float wl0 = e2m1_lut(b0 & 15U), wl1 = e2m1_lut(b1 & 15U), wl2 = e2m1_lut(b2 & 15U), wl3 = e2m1_lut(b3 & 15U);
            const float wh0 = e2m1_lut(b0 >> 4U), wh1 = e2m1_lut(b1 >> 4U), wh2 = e2m1_lut(b2 >> 4U), wh3 = e2m1_lut(b3 >> 4U);
            for (int t = 0; t < ns; ++t) {
                const float4 *x4 = reinterpret_cast<const float4 *>(d_act_orig + size_t(slots[t]) * inter + b * 32U);
                const float4 xl = __ldg(x4 + g), xh = __ldg(x4 + g + 4);
                float acc = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, wl3 * xl.w)));
                acc = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc))));
                sums[t] = fmaf(acc, scale, sums[t]);
            }
        }
    }
    for (int t = 0; t < ns; ++t) {
        const float v = warp_sum32(sums[t]);
        if (lane == 0) d_slots_orig[size_t(slots[t]) * latent + r] = v;
    }
}
#endif

__global__ void moe_combine_rmsnorm_kernel(const float *__restrict__ d_slots, const float *__restrict__ d_weights,
                                           const float *__restrict__ gain, float *__restrict__ out,
                                           unsigned latent, unsigned top_k, float scale, float eps) {
    __shared__ float smem[32];
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < latent; j += blockDim.x) {
        float acc = 0.f;
        for (unsigned i = 0; i < top_k; ++i)
            acc += scale * d_weights[i] * d_slots[size_t(i) * latent + j];
        out[j] = acc;
        ss += acc * acc;
    }
    const float inv_rms = rsqrtf(block_sum(ss, smem) / float(latent) + eps);
    for (unsigned j = threadIdx.x; j < latent; j += blockDim.x)
        out[j] = out[j] * gain[j] * inv_rms;
}

__global__ void moe_combine_rmsnorm_batch_kernel(const float *__restrict__ d_slots_sorted,
                                                 const unsigned *__restrict__ orig_to_sorted,
                                                 const float *__restrict__ d_weights_b,
                                                 const float *__restrict__ gain, float *__restrict__ out_b,
                                                 unsigned latent, unsigned top_k, float scale, float eps) {
    __shared__ float smem[32];
    const unsigned tok = blockIdx.x;
    const float *d_weights = d_weights_b + size_t(tok) * top_k;
    float *out = out_b + size_t(tok) * latent;
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < latent; j += blockDim.x) {
        float acc = 0.f;
        for (unsigned i = 0; i < top_k; ++i) {
            const unsigned orig = tok * top_k + i;
            const unsigned src_slot = orig_to_sorted ? orig_to_sorted[orig] : orig;
            acc += scale * d_weights[i] * d_slots_sorted[size_t(src_slot) * latent + j];
        }
        out[j] = acc;
        ss += acc * acc;
    }
    const float inv_rms = rsqrtf(block_sum(ss, smem) / float(latent) + eps);
    for (unsigned j = threadIdx.x; j < latent; j += blockDim.x)
        out[j] = out[j] * gain[j] * inv_rms;
}

__global__ void moe_group_count_kernel(const unsigned *__restrict__ d_ids_b, unsigned total_slots,
                                       unsigned *__restrict__ counts) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots) atomicAdd(&counts[d_ids_b[i]], 1U);
}

__global__ void moe_group_scan_kernel(const unsigned *__restrict__ counts, unsigned *__restrict__ offsets,
                                      unsigned *__restrict__ cursors, unsigned n_experts) {
    __shared__ unsigned smem[1024];
    const unsigned tid = threadIdx.x;
    smem[tid] = (tid < n_experts) ? counts[tid] : 0U;
    __syncthreads();
    for (unsigned step = 1; step < blockDim.x; step <<= 1) {
        unsigned v = (tid >= step) ? smem[tid - step] : 0U;
        __syncthreads();
        smem[tid] += v;
        __syncthreads();
    }
    if (tid < n_experts) {
        const unsigned excl = (tid == 0) ? 0U : smem[tid - 1];
        offsets[tid] = excl;
        cursors[tid] = excl;
    }
    if (tid == n_experts - 1) offsets[n_experts] = smem[tid];
}

__global__ void moe_group_scatter_kernel(const unsigned *__restrict__ d_ids_b, unsigned total_slots,
                                         unsigned *__restrict__ cursors,
                                         unsigned *__restrict__ sorted_orig_slot,
                                         unsigned *__restrict__ sorted_tok, unsigned top_k) {
    const unsigned orig = blockIdx.x * blockDim.x + threadIdx.x;
    if (orig >= total_slots) return;
    const unsigned pos = atomicAdd(&cursors[d_ids_b[orig]], 1U);
    sorted_orig_slot[pos] = orig;
    sorted_tok[pos] = orig / top_k;
}

#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
static constexpr unsigned kEpInvalidExpert = 0xFFFFFFFFU;

__global__ void ep_remap_ids_kernel(const unsigned *__restrict__ global_ids,
                                    unsigned *__restrict__ local_ids,
                                    unsigned n, unsigned ep_start, unsigned ep_count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned id = global_ids[i];
    local_ids[i] = (id >= ep_start && id < ep_start + ep_count) ? (id - ep_start) : kEpInvalidExpert;
}

__global__ void moe_group_count_ep_kernel(const unsigned *__restrict__ d_local_ids, unsigned total_slots,
                                          unsigned *__restrict__ counts) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_slots) return;
    const unsigned lid = d_local_ids[i];
    if (lid != kEpInvalidExpert) atomicAdd(&counts[lid], 1U);
}

__global__ void moe_group_scatter_ep_kernel(const unsigned *__restrict__ d_local_ids, unsigned total_slots,
                                            unsigned *__restrict__ cursors,
                                            unsigned *__restrict__ sorted_orig_slot,
                                            unsigned *__restrict__ sorted_tok,
                                            unsigned *__restrict__ orig_to_sorted, unsigned top_k) {
    const unsigned orig = blockIdx.x * blockDim.x + threadIdx.x;
    if (orig >= total_slots) return;
    const unsigned lid = d_local_ids[orig];
    if (lid == kEpInvalidExpert) return;
    const unsigned pos = atomicAdd(&cursors[lid], 1U);
    sorted_orig_slot[pos] = orig;
    sorted_tok[pos] = orig / top_k;
    orig_to_sorted[orig] = pos;
}

template <int RPB = 4>
__global__ void moe_b17_up_compact_ep_kernel(const Byte *__restrict__ up_exps,
                                             const unsigned *__restrict__ d_local_ids,
                                             const float *__restrict__ z_b, float *__restrict__ d_act_orig,
                                             unsigned latent, unsigned inter, unsigned top_k, float clamp) {
    const unsigned orig = blockIdx.y;
    const unsigned lid = d_local_ids[orig];
    if (lid == kEpInvalidExpert) return;
    const unsigned tok = orig / top_k;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    if (r >= inter) return;
    const unsigned nblocks = latent >> 5;
    const Byte *wrow = up_exps + (size_t(lid) * inter + r) * nblocks * 17U;
    const float *z = z_b + size_t(tok) * latent;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_act_orig[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int RPB = 4>
__global__ void moe_b17_down_compact_ep_kernel(const Byte *__restrict__ dn_exps,
                                               const unsigned *__restrict__ d_local_ids,
                                               const float *__restrict__ d_act_orig,
                                               float *__restrict__ d_slots_orig,
                                               unsigned inter, unsigned latent) {
    const unsigned orig = blockIdx.y;
    const unsigned lid = d_local_ids[orig];
    if (lid == kEpInvalidExpert) return;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;
    const unsigned nblocks = inter >> 5;
    const Byte *wrow = dn_exps + (size_t(lid) * latent + r) * nblocks * 17U;
    const float *act_row = d_act_orig + size_t(orig) * inter;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0) d_slots_orig[size_t(orig) * latent + r] = sum;
}

// Partial MoE weighted sum (NO RMSNorm yet — RMSNorm runs after EP2 all-reduce!).
// When orig_to_sorted != nullptr (prefill), skips slots where orig_to_sorted[orig] == kEpInvalidExpert.
// When orig_to_sorted == nullptr (decode), skips slots where d_local_ids[orig] == kEpInvalidExpert.
__global__ void moe_combine_partial_batch_kernel(const float *__restrict__ d_slots,
                                                 const unsigned *__restrict__ orig_to_sorted,
                                                 const unsigned *__restrict__ d_local_ids,
                                                 const float *__restrict__ d_weights_b,
                                                 float *__restrict__ out_b,
                                                 unsigned latent, unsigned top_k, float scale) {
    const unsigned tok = blockIdx.x;
    const float *d_weights = d_weights_b + size_t(tok) * top_k;
    float *out = out_b + size_t(tok) * latent;
    for (unsigned j = threadIdx.x; j < latent; j += blockDim.x) {
        float acc = 0.f;
        for (unsigned i = 0; i < top_k; ++i) {
            const unsigned orig = tok * top_k + i;
            if (orig_to_sorted) {
                const unsigned src_slot = orig_to_sorted[orig];
                if (src_slot != kEpInvalidExpert)
                    acc += scale * d_weights[i] * d_slots[size_t(src_slot) * latent + j];
            } else if (d_local_ids[orig] != kEpInvalidExpert) {
                acc += scale * d_weights[i] * d_slots[size_t(orig) * latent + j];
            }
        }
        out[j] = acc;
    }
}

__global__ void rmsnorm_rows_inplace_kernel(float *__restrict__ x_b, const float *__restrict__ gain,
                                            unsigned width, float eps) {
    __shared__ float smem[32];
    const unsigned tok = blockIdx.x;
    float *x = x_b + size_t(tok) * width;
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = x[j];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(ss, smem) / float(width) + eps);
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x)
        x[j] = x[j] * gain[j] * inv_rms;
}

__global__ void ep_add_offset_kernel(unsigned *__restrict__ ids, unsigned n, unsigned offset) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] += offset;
}
#endif

// ---------------------------------------------------------------------------
// Norms, HC, Embed, Routing
// ---------------------------------------------------------------------------
__global__ void rmsnorm_fast_kernel(const float *__restrict__ src, float *__restrict__ dst,
                                    const float *__restrict__ gain, unsigned n, float eps,
                                    float *__restrict__ dst1 = nullptr,
                                    const float *__restrict__ gain1 = nullptr) {
    __shared__ float smem[32];
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = src[j];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(n) + eps);
    if (dst1 != nullptr) {
        for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
            const float v = src[j];
            dst[j] = v * gain[j] * inv;
            dst1[j] = v * gain1[j] * inv;
        }
    } else {
        for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
            dst[j] = src[j] * gain[j] * inv;
    }
}

__global__ void layernorm_fast_kernel(const float *__restrict__ src, float *__restrict__ dst,
                                      const float *__restrict__ gain, const float *__restrict__ bias,
                                      unsigned n, float eps) {
    __shared__ float smem[32];
    float sum = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) sum += src[j];
    const float mean = block_sum(sum, smem) / float(n);
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float a = src[j] - mean;
        ss += a * a;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(n) + eps);
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        dst[j] = (src[j] - mean) * gain[j] * inv + (bias ? bias[j] : 0.f);
}

__global__ void layernorm_batch_kernel(const float *__restrict__ src_b, float *__restrict__ dst_b,
                                       const float *__restrict__ gain, const float *__restrict__ bias,
                                       unsigned n, float eps) {
    __shared__ float smem[32];
    const unsigned t = blockIdx.x;
    const float *src = src_b + size_t(t) * n;
    float *dst = dst_b + size_t(t) * n;
    float sum = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) sum += src[j];
    const float mean = block_sum(sum, smem) / float(n);
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float a = src[j] - mean;
        ss += a * a;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(n) + eps);
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        dst[j] = (src[j] - mean) * gain[j] * inv + (bias ? bias[j] : 0.f);
}

__global__ void hc_read_rmsnorm_fused_kernel(const float *__restrict__ lanes, const float *__restrict__ w,
                                             const float *__restrict__ gain, float *__restrict__ dst,
                                             unsigned H, unsigned n_lanes, float eps) {
    __shared__ float smem[32];
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float s = 0.f;
        for (unsigned i = 0; i < n_lanes; ++i) s += w[i] * lanes[size_t(i) * H + j];
        dst[j] = s;
        ss += s * s;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) dst[j] = dst[j] * gain[j] * inv;
}

__global__ void hc_read_rmsnorm_batch_kernel(const float *__restrict__ lanes_b, const float *__restrict__ w,
                                             const float *__restrict__ gain, float *__restrict__ dst_b,
                                             unsigned H, unsigned n_lanes, float eps) {
    __shared__ float smem[32];
    const unsigned t = blockIdx.x;
    const float *lanes = lanes_b + size_t(t) * n_lanes * H;
    float *dst = dst_b + size_t(t) * H;
    if (n_lanes == 3U && H == 3072U && blockDim.x == 256U) {
        // Specialized fast path: 3072 floats = 768 float4s = 3 float4s/thread, ZERO global readback!
        const float w0 = __ldg(w + 0), w1 = __ldg(w + 1), w2 = __ldg(w + 2);
        const float4 *l0 = reinterpret_cast<const float4 *>(lanes);
        const float4 *l1 = reinterpret_cast<const float4 *>(lanes + H);
        const float4 *l2 = reinterpret_cast<const float4 *>(lanes + 2 * H);
        const float4 *g4 = reinterpret_cast<const float4 *>(gain);
        float4 *d4 = reinterpret_cast<float4 *>(dst);
        float4 v[3];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 a = __ldg(l0 + idx), b = __ldg(l1 + idx), c = __ldg(l2 + idx);
            v[i].x = w0 * a.x + w1 * b.x + w2 * c.x;
            v[i].y = w0 * a.y + w1 * b.y + w2 * c.y;
            v[i].z = w0 * a.z + w1 * b.z + w2 * c.z;
            v[i].w = w0 * a.w + w1 * b.w + w2 * c.w;
            ss = fmaf(v[i].x, v[i].x, ss);
            ss = fmaf(v[i].y, v[i].y, ss);
            ss = fmaf(v[i].z, v[i].z, ss);
            ss = fmaf(v[i].w, v[i].w, ss);
        }
        const float inv = rsqrtf(block_sum(ss, smem) / 3072.f + eps);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 gv = __ldg(g4 + idx);
            d4[idx] = make_float4(v[i].x * gv.x * inv, v[i].y * gv.y * inv,
                                  v[i].z * gv.z * inv, v[i].w * gv.w * inv);
        }
        return;
    }
    if (n_lanes == 3U && H == 3200U && blockDim.x == 256U) {
        // Specialized fast path for Nano-95B (H=3200 = 800 float4s, 4 float4s/thread, ZERO global readback!)
        const float w0 = __ldg(w + 0), w1 = __ldg(w + 1), w2 = __ldg(w + 2);
        const float4 *l0 = reinterpret_cast<const float4 *>(lanes);
        const float4 *l1 = reinterpret_cast<const float4 *>(lanes + H);
        const float4 *l2 = reinterpret_cast<const float4 *>(lanes + 2 * H);
        const float4 *g4 = reinterpret_cast<const float4 *>(gain);
        float4 *d4 = reinterpret_cast<float4 *>(dst);
        float4 v[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            if (idx < 800U) {
                const float4 a = __ldg(l0 + idx), b = __ldg(l1 + idx), c = __ldg(l2 + idx);
                v[i].x = w0 * a.x + w1 * b.x + w2 * c.x;
                v[i].y = w0 * a.y + w1 * b.y + w2 * c.y;
                v[i].z = w0 * a.z + w1 * b.z + w2 * c.z;
                v[i].w = w0 * a.w + w1 * b.w + w2 * c.w;
                ss = fmaf(v[i].x, v[i].x, ss);
                ss = fmaf(v[i].y, v[i].y, ss);
                ss = fmaf(v[i].z, v[i].z, ss);
                ss = fmaf(v[i].w, v[i].w, ss);
            }
        }
        const float inv = rsqrtf(block_sum(ss, smem) / 3200.f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            if (idx < 800U) {
                const float4 gv = __ldg(g4 + idx);
                d4[idx] = make_float4(v[i].x * gv.x * inv, v[i].y * gv.y * inv,
                                      v[i].z * gv.z * inv, v[i].w * gv.w * inv);
            }
        }
        return;
    }
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float s = 0.f;
        for (unsigned i = 0; i < n_lanes; ++i) s += w[i] * lanes[size_t(i) * H + j];
        dst[j] = s;
        ss += s * s;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) dst[j] = dst[j] * gain[j] * inv;
}

// Fused dual HC read + RMSNorm: reads pf.lanes ONCE and emits both dst_a (shortcut) and dst_b (x).
__global__ void hc_read_rmsnorm_pair_batch_kernel(const float *__restrict__ lanes_b,
                                                  const float *__restrict__ w_a,
                                                  const float *__restrict__ gain_a,
                                                  float *__restrict__ dst_a_b,
                                                  const float *__restrict__ w_b,
                                                  const float *__restrict__ gain_b,
                                                  float *__restrict__ dst_b_b,
                                                  unsigned H, unsigned n_lanes, float eps) {
    __shared__ float smem_a[32];
    __shared__ float smem_b[32];
    const unsigned t = blockIdx.x;
    const float *lanes = lanes_b + size_t(t) * n_lanes * H;
    float *dst_a = dst_a_b + size_t(t) * H;
    float *dst_b = dst_b_b + size_t(t) * H;
    if (n_lanes == 3U && H == 3072U && blockDim.x == 256U) {
        // Exact fast path for Nano-95B (H=3072 = 768 float4s = 3 float4s/thread, zero global readback)
        const float wa0 = __ldg(w_a + 0), wa1 = __ldg(w_a + 1), wa2 = __ldg(w_a + 2);
        const float wb0 = __ldg(w_b + 0), wb1 = __ldg(w_b + 1), wb2 = __ldg(w_b + 2);
        const float4 *l0 = reinterpret_cast<const float4 *>(lanes);
        const float4 *l1 = l0 + 768U;
        const float4 *l2 = l1 + 768U;
        const float4 *ga4 = reinterpret_cast<const float4 *>(gain_a);
        const float4 *gb4 = reinterpret_cast<const float4 *>(gain_b);
        float4 *da4 = reinterpret_cast<float4 *>(dst_a);
        float4 *db4 = reinterpret_cast<float4 *>(dst_b);
        float4 va[3], vb[3];
        float ssa = 0.f, ssb = 0.f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 a = __ldg(l0 + idx), b = __ldg(l1 + idx), c = __ldg(l2 + idx);
            va[i] = make_float4(wa0 * a.x + wa1 * b.x + wa2 * c.x,
                                wa0 * a.y + wa1 * b.y + wa2 * c.y,
                                wa0 * a.z + wa1 * b.z + wa2 * c.z,
                                wa0 * a.w + wa1 * b.w + wa2 * c.w);
            vb[i] = make_float4(wb0 * a.x + wb1 * b.x + wb2 * c.x,
                                wb0 * a.y + wb1 * b.y + wb2 * c.y,
                                wb0 * a.z + wb1 * b.z + wb2 * c.z,
                                wb0 * a.w + wb1 * b.w + wb2 * c.w);
            ssa = fmaf(va[i].x, va[i].x, fmaf(va[i].y, va[i].y, fmaf(va[i].z, va[i].z, fmaf(va[i].w, va[i].w, ssa))));
            ssb = fmaf(vb[i].x, vb[i].x, fmaf(vb[i].y, vb[i].y, fmaf(vb[i].z, vb[i].z, fmaf(vb[i].w, vb[i].w, ssb))));
        }
        const float inv_a = rsqrtf(block_sum(ssa, smem_a) / 3072.f + eps);
        const float inv_b = rsqrtf(block_sum(ssb, smem_b) / 3072.f + eps);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 gva = __ldg(ga4 + idx);
            const float4 gvb = __ldg(gb4 + idx);
            da4[idx] = make_float4(va[i].x * gva.x * inv_a, va[i].y * gva.y * inv_a,
                                   va[i].z * gva.z * inv_a, va[i].w * gva.w * inv_a);
            db4[idx] = make_float4(vb[i].x * gvb.x * inv_b, vb[i].y * gvb.y * inv_b,
                                   vb[i].z * gvb.z * inv_b, vb[i].w * gvb.w * inv_b);
        }
        return;
    }
    if (n_lanes == 3U && H == 3200U && blockDim.x == 256U) {
        const float wa0 = __ldg(w_a + 0), wa1 = __ldg(w_a + 1), wa2 = __ldg(w_a + 2);
        const float wb0 = __ldg(w_b + 0), wb1 = __ldg(w_b + 1), wb2 = __ldg(w_b + 2);
        const float4 *l0 = reinterpret_cast<const float4 *>(lanes);
        const float4 *l1 = reinterpret_cast<const float4 *>(lanes + H);
        const float4 *l2 = reinterpret_cast<const float4 *>(lanes + 2 * H);
        const float4 *ga4 = reinterpret_cast<const float4 *>(gain_a);
        const float4 *gb4 = reinterpret_cast<const float4 *>(gain_b);
        float4 *da4 = reinterpret_cast<float4 *>(dst_a);
        float4 *db4 = reinterpret_cast<float4 *>(dst_b);
        float4 va[4], vb[4];
        float ssa = 0.f, ssb = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            if (idx < 800U) {
                const float4 a = __ldg(l0 + idx), b = __ldg(l1 + idx), c = __ldg(l2 + idx);
                va[i] = make_float4(wa0 * a.x + wa1 * b.x + wa2 * c.x,
                                    wa0 * a.y + wa1 * b.y + wa2 * c.y,
                                    wa0 * a.z + wa1 * b.z + wa2 * c.z,
                                    wa0 * a.w + wa1 * b.w + wa2 * c.w);
                vb[i] = make_float4(wb0 * a.x + wb1 * b.x + wb2 * c.x,
                                    wb0 * a.y + wb1 * b.y + wb2 * c.y,
                                    wb0 * a.z + wb1 * b.z + wb2 * c.z,
                                    wb0 * a.w + wb1 * b.w + wb2 * c.w);
                ssa = fmaf(va[i].x, va[i].x, fmaf(va[i].y, va[i].y, fmaf(va[i].z, va[i].z, fmaf(va[i].w, va[i].w, ssa))));
                ssb = fmaf(vb[i].x, vb[i].x, fmaf(vb[i].y, vb[i].y, fmaf(vb[i].z, vb[i].z, fmaf(vb[i].w, vb[i].w, ssb))));
            }
        }
        const float inv_a = rsqrtf(block_sum(ssa, smem_a) / 3200.f + eps);
        const float inv_b = rsqrtf(block_sum(ssb, smem_b) / 3200.f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            if (idx < 800U) {
                const float4 gva = __ldg(ga4 + idx);
                const float4 gvb = __ldg(gb4 + idx);
                da4[idx] = make_float4(va[i].x * gva.x * inv_a, va[i].y * gva.y * inv_a,
                                       va[i].z * gva.z * inv_a, va[i].w * gva.w * inv_a);
                db4[idx] = make_float4(vb[i].x * gvb.x * inv_b, vb[i].y * gvb.y * inv_b,
                                       vb[i].z * gvb.z * inv_b, vb[i].w * gvb.w * inv_b);
            }
        }
        return;
    }
    float ssa = 0.f, ssb = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float sa = 0.f, sb = 0.f;
        for (unsigned i = 0; i < n_lanes; ++i) {
            const float lv = lanes[size_t(i) * H + j];
            sa += w_a[i] * lv;
            sb += w_b[i] * lv;
        }
        dst_a[j] = sa; ssa += sa * sa;
        dst_b[j] = sb; ssb += sb * sb;
    }
    const float inv_a = rsqrtf(block_sum(ssa, smem_a) / float(H) + eps);
    const float inv_b = rsqrtf(block_sum(ssb, smem_b) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        dst_a[j] = dst_a[j] * gain_a[j] * inv_a;
        dst_b[j] = dst_b[j] * gain_b[j] * inv_b;
    }
}

// Fused HC write_add (b_b == nullptr) + next HC read + RMSNorm in 1 CTA/token (zero extra pf.lanes readback!)
// Fused FFN hc_write_add(a + optional b) -> optional hc_read_rmsnorm(dst0) + hc_read_rmsnorm(dst1).
// Eliminates 39 tiny launches and 39 lanes[] HBM round-trips per decode token across l=0..n_layers-2.
// Exact fast path for Nano-95B (H=3072 = 768 float4s = 3 float4s/thread, n_lanes=3, zero global readback).
__global__ void hc_write_add_read_rmsnorm_pair_batch_kernel(
    float *__restrict__ lanes_b, const float *__restrict__ mix, const float *__restrict__ w_write,
    const float *__restrict__ a_b, const float *__restrict__ b_b,
    const float *__restrict__ w_read0, const float *__restrict__ gain0, float *__restrict__ dst0_b,
    const float *__restrict__ w_read1, const float *__restrict__ gain1, float *__restrict__ dst1_b,
    unsigned H, unsigned n_lanes, float eps) {
    __shared__ float smem0[32];
    __shared__ float smem1[32];
    const unsigned t = blockIdx.x;
    float *lanes = lanes_b + size_t(t) * n_lanes * H;
    const float *a_ptr = a_b + size_t(t) * H;
    const float *b_ptr = b_b ? (b_b + size_t(t) * H) : nullptr;
    float *dst0 = dst0_b ? (dst0_b + size_t(t) * H) : nullptr;
    float *dst1 = dst1_b ? (dst1_b + size_t(t) * H) : nullptr;
    if (n_lanes == 3U && H == 3072U && blockDim.x == 256U) {
        float4 *l0 = reinterpret_cast<float4 *>(lanes);
        float4 *l1 = l0 + 768U;
        float4 *l2 = l1 + 768U;
        const float4 *a4 = reinterpret_cast<const float4 *>(a_ptr);
        const float4 *b4 = b_ptr ? reinterpret_cast<const float4 *>(b_ptr) : nullptr;
        const float ww0 = __ldg(w_write + 0), ww1 = __ldg(w_write + 1), ww2 = __ldg(w_write + 2);
        const float m00 = __ldg(mix + 0), m01 = __ldg(mix + 1), m02 = __ldg(mix + 2);
        const float m10 = __ldg(mix + 3), m11 = __ldg(mix + 4), m12 = __ldg(mix + 5);
        const float m20 = __ldg(mix + 6), m21 = __ldg(mix + 7), m22 = __ldg(mix + 8);
        const float wr00 = __ldg(w_read0 + 0), wr01 = __ldg(w_read0 + 1), wr02 = __ldg(w_read0 + 2);
        const float wr10 = w_read1 ? __ldg(w_read1 + 0) : 0.f;
        const float wr11 = w_read1 ? __ldg(w_read1 + 1) : 0.f;
        const float wr12 = w_read1 ? __ldg(w_read1 + 2) : 0.f;
        float4 v0[3], v1[3];
        float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            float4 y = __ldg(a4 + idx);
            if (b4) {
                const float4 bv = __ldg(b4 + idx);
                y.x += bv.x; y.y += bv.y; y.z += bv.z; y.w += bv.w;
            }
            const float4 o0 = l0[idx], o1 = l1[idx], o2 = l2[idx];
            const float4 n0 = make_float4(ww0 * y.x + m00 * o0.x + m01 * o1.x + m02 * o2.x,
                                          ww0 * y.y + m00 * o0.y + m01 * o1.y + m02 * o2.y,
                                          ww0 * y.z + m00 * o0.z + m01 * o1.z + m02 * o2.z,
                                          ww0 * y.w + m00 * o0.w + m01 * o1.w + m02 * o2.w);
            const float4 n1 = make_float4(ww1 * y.x + m10 * o0.x + m11 * o1.x + m12 * o2.x,
                                          ww1 * y.y + m10 * o0.y + m11 * o1.y + m12 * o2.y,
                                          ww1 * y.z + m10 * o0.z + m11 * o1.z + m12 * o2.z,
                                          ww1 * y.w + m10 * o0.w + m11 * o1.w + m12 * o2.w);
            const float4 n2 = make_float4(ww2 * y.x + m20 * o0.x + m21 * o1.x + m22 * o2.x,
                                          ww2 * y.y + m20 * o0.y + m21 * o1.y + m22 * o2.y,
                                          ww2 * y.z + m20 * o0.z + m21 * o1.z + m22 * o2.z,
                                          ww2 * y.w + m20 * o0.w + m21 * o1.w + m22 * o2.w);
            l0[idx] = n0; l1[idx] = n1; l2[idx] = n2;
            v0[i] = make_float4(wr00 * n0.x + wr01 * n1.x + wr02 * n2.x,
                                wr00 * n0.y + wr01 * n1.y + wr02 * n2.y,
                                wr00 * n0.z + wr01 * n1.z + wr02 * n2.z,
                                wr00 * n0.w + wr01 * n1.w + wr02 * n2.w);
            ss0 = fmaf(v0[i].x, v0[i].x, fmaf(v0[i].y, v0[i].y, fmaf(v0[i].z, v0[i].z, fmaf(v0[i].w, v0[i].w, ss0))));
            if (w_read1) {
                v1[i] = make_float4(wr10 * n0.x + wr11 * n1.x + wr12 * n2.x,
                                    wr10 * n0.y + wr11 * n1.y + wr12 * n2.y,
                                    wr10 * n0.z + wr11 * n1.z + wr12 * n2.z,
                                    wr10 * n0.w + wr11 * n1.w + wr12 * n2.w);
                ss1 = fmaf(v1[i].x, v1[i].x, fmaf(v1[i].y, v1[i].y, fmaf(v1[i].z, v1[i].z, fmaf(v1[i].w, v1[i].w, ss1))));
            }
        }
        const float inv0 = rsqrtf(block_sum(ss0, smem0) / 3072.f + eps);
        const float inv1 = w_read1 ? rsqrtf(block_sum(ss1, smem1) / 3072.f + eps) : 0.f;
        const float4 *g0 = reinterpret_cast<const float4 *>(gain0);
        const float4 *g1 = gain1 ? reinterpret_cast<const float4 *>(gain1) : nullptr;
        float4 *d0 = reinterpret_cast<float4 *>(dst0);
        float4 *d1 = dst1 ? reinterpret_cast<float4 *>(dst1) : nullptr;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 gv0 = __ldg(g0 + idx);
            d0[idx] = make_float4(v0[i].x * inv0 * gv0.x, v0[i].y * inv0 * gv0.y,
                                  v0[i].z * inv0 * gv0.z, v0[i].w * inv0 * gv0.w);
            if (w_read1) {
                const float4 gv1 = __ldg(g1 + idx);
                d1[idx] = make_float4(v1[i].x * inv1 * gv1.x, v1[i].y * inv1 * gv1.y,
                                      v1[i].z * inv1 * gv1.z, v1[i].w * inv1 * gv1.w);
            }
        }
        return;
    }
    // Generic fallback
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float y = a_ptr[j] + (b_ptr ? b_ptr[j] : 0.f);
        float old[8];
        for (unsigned r = 0; r < n_lanes; ++r) old[r] = lanes[r * H + j];
        for (unsigned r = 0; r < n_lanes; ++r) {
            float acc = w_write[r] * y;
            for (unsigned c = 0; c < n_lanes; ++c) acc = fmaf(mix[r * n_lanes + c], old[c], acc);
            lanes[r * H + j] = acc;
        }
    }
    __syncthreads();
    float ss0 = 0.f, ss1 = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float acc0 = 0.f, acc1 = 0.f;
        for (unsigned r = 0; r < n_lanes; ++r) {
            const float lv = lanes[r * H + j];
            acc0 = fmaf(w_read0[r], lv, acc0);
            if (w_read1) acc1 = fmaf(w_read1[r], lv, acc1);
        }
        dst0[j] = acc0; ss0 = fmaf(acc0, acc0, ss0);
        if (w_read1) { dst1[j] = acc1; ss1 = fmaf(acc1, acc1, ss1); }
    }
    const float inv0 = rsqrtf(block_sum(ss0, smem0) / float(H) + eps);
    const float inv1 = w_read1 ? rsqrtf(block_sum(ss1, smem1) / float(H) + eps) : 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        dst0[j] *= inv0 * gain0[j];
        if (w_read1) dst1[j] *= inv1 * gain1[j];
    }
}

__global__ void hc_write_add_read_rmsnorm_batch_kernel(float *__restrict__ lanes_b,
                                                       const float *__restrict__ mix,
                                                       const float *__restrict__ w_write,
                                                       const float *__restrict__ a_b,
                                                       const float *__restrict__ w_read,
                                                       const float *__restrict__ gain,
                                                       float *__restrict__ dst_b,
                                                       unsigned H, unsigned n_lanes, float eps
#ifdef __HIPCC__
                                                       , _Float16 *__restrict__ fp16_out = nullptr
#endif
                                                       ) {
    __shared__ float smem[32];
    const unsigned t = blockIdx.x;
    float *lanes = lanes_b + size_t(t) * n_lanes * H;
    const float *a_ptr = a_b + size_t(t) * H;
    float *dst = dst_b + size_t(t) * H;
    if (n_lanes == 3U && H == 3072U && blockDim.x == 256U) {
        // Exact fast path for Nano-95B (H=3072 = 768 float4s = 3 float4s/thread, zero global readback)
        float4 *l0 = reinterpret_cast<float4 *>(lanes);
        float4 *l1 = l0 + 768U;
        float4 *l2 = l1 + 768U;
        const float4 *a4 = reinterpret_cast<const float4 *>(a_ptr);
        const float4 *g4 = reinterpret_cast<const float4 *>(gain);
        float4 *d4 = reinterpret_cast<float4 *>(dst);
        const float ww0 = __ldg(w_write + 0), ww1 = __ldg(w_write + 1), ww2 = __ldg(w_write + 2);
        const float m00 = __ldg(mix + 0), m01 = __ldg(mix + 1), m02 = __ldg(mix + 2);
        const float m10 = __ldg(mix + 3), m11 = __ldg(mix + 4), m12 = __ldg(mix + 5);
        const float m20 = __ldg(mix + 6), m21 = __ldg(mix + 7), m22 = __ldg(mix + 8);
        const float wr0 = __ldg(w_read + 0), wr1 = __ldg(w_read + 1), wr2 = __ldg(w_read + 2);
        float4 v[3];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 y = __ldg(a4 + idx);
            const float4 o0 = l0[idx], o1 = l1[idx], o2 = l2[idx];
            const float4 n0 = make_float4(ww0 * y.x + m00 * o0.x + m01 * o1.x + m02 * o2.x,
                                          ww0 * y.y + m00 * o0.y + m01 * o1.y + m02 * o2.y,
                                          ww0 * y.z + m00 * o0.z + m01 * o1.z + m02 * o2.z,
                                          ww0 * y.w + m00 * o0.w + m01 * o1.w + m02 * o2.w);
            const float4 n1 = make_float4(ww1 * y.x + m10 * o0.x + m11 * o1.x + m12 * o2.x,
                                          ww1 * y.y + m10 * o0.y + m11 * o1.y + m12 * o2.y,
                                          ww1 * y.z + m10 * o0.z + m11 * o1.z + m12 * o2.z,
                                          ww1 * y.w + m10 * o0.w + m11 * o1.w + m12 * o2.w);
            const float4 n2 = make_float4(ww2 * y.x + m20 * o0.x + m21 * o1.x + m22 * o2.x,
                                          ww2 * y.y + m20 * o0.y + m21 * o1.y + m22 * o2.y,
                                          ww2 * y.z + m20 * o0.z + m21 * o1.z + m22 * o2.z,
                                          ww2 * y.w + m20 * o0.w + m21 * o1.w + m22 * o2.w);
            l0[idx] = n0; l1[idx] = n1; l2[idx] = n2;
            v[i] = make_float4(wr0 * n0.x + wr1 * n1.x + wr2 * n2.x,
                               wr0 * n0.y + wr1 * n1.y + wr2 * n2.y,
                               wr0 * n0.z + wr1 * n1.z + wr2 * n2.z,
                               wr0 * n0.w + wr1 * n1.w + wr2 * n2.w);
            ss = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, smem) / 3072.f + eps);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            const float4 gv = __ldg(g4 + idx);
            float4 ov = make_float4(v[i].x * gv.x * inv, v[i].y * gv.y * inv,
                                    v[i].z * gv.z * inv, v[i].w * gv.w * inv);
            d4[idx] = ov;
#ifdef __HIPCC__
            if (fp16_out) {
                const unsigned g = idx >> 4U;
                const unsigned col = (idx & 15U) << 2U;
                _Float16 *xt = fp16_out + (size_t(g) * gridDim.x + t) * 64U + col;
                asm volatile("" : "+v"(ov.x), "+v"(ov.y), "+v"(ov.z), "+v"(ov.w));
                xt[0] = static_cast<_Float16>(ov.x);
                xt[1] = static_cast<_Float16>(ov.y);
                xt[2] = static_cast<_Float16>(ov.z);
                xt[3] = static_cast<_Float16>(ov.w);
            }
#endif
        }
        return;
    }
    if (n_lanes == 3U && H == 3200U && blockDim.x == 256U) {
        float4 *l0 = reinterpret_cast<float4 *>(lanes);
        float4 *l1 = l0 + 800U;
        float4 *l2 = l1 + 800U;
        const float4 *a4 = reinterpret_cast<const float4 *>(a_ptr);
        const float4 *g4 = reinterpret_cast<const float4 *>(gain);
        float4 *d4 = reinterpret_cast<float4 *>(dst);
        const float ww0 = __ldg(w_write + 0), ww1 = __ldg(w_write + 1), ww2 = __ldg(w_write + 2);
        const float m00 = __ldg(mix + 0), m01 = __ldg(mix + 1), m02 = __ldg(mix + 2);
        const float m10 = __ldg(mix + 3), m11 = __ldg(mix + 4), m12 = __ldg(mix + 5);
        const float m20 = __ldg(mix + 6), m21 = __ldg(mix + 7), m22 = __ldg(mix + 8);
        const float wr0 = __ldg(w_read + 0), wr1 = __ldg(w_read + 1), wr2 = __ldg(w_read + 2);
        float4 v[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            if (idx < 800U) {
                const float4 y = __ldg(a4 + idx);
                const float4 o0 = l0[idx], o1 = l1[idx], o2 = l2[idx];
                const float4 n0 = make_float4(ww0 * y.x + m00 * o0.x + m01 * o1.x + m02 * o2.x,
                                              ww0 * y.y + m00 * o0.y + m01 * o1.y + m02 * o2.y,
                                              ww0 * y.z + m00 * o0.z + m01 * o1.z + m02 * o2.z,
                                              ww0 * y.w + m00 * o0.w + m01 * o1.w + m02 * o2.w);
                const float4 n1 = make_float4(ww1 * y.x + m10 * o0.x + m11 * o1.x + m12 * o2.x,
                                              ww1 * y.y + m10 * o0.y + m11 * o1.y + m12 * o2.y,
                                              ww1 * y.z + m10 * o0.z + m11 * o1.z + m12 * o2.z,
                                              ww1 * y.w + m10 * o0.w + m11 * o1.w + m12 * o2.w);
                const float4 n2 = make_float4(ww2 * y.x + m20 * o0.x + m21 * o1.x + m22 * o2.x,
                                              ww2 * y.y + m20 * o0.y + m21 * o1.y + m22 * o2.y,
                                              ww2 * y.z + m20 * o0.z + m21 * o1.z + m22 * o2.z,
                                              ww2 * y.w + m20 * o0.w + m21 * o1.w + m22 * o2.w);
                l0[idx] = n0; l1[idx] = n1; l2[idx] = n2;
                v[i] = make_float4(wr0 * n0.x + wr1 * n1.x + wr2 * n2.x,
                                   wr0 * n0.y + wr1 * n1.y + wr2 * n2.y,
                                   wr0 * n0.z + wr1 * n1.z + wr2 * n2.z,
                                   wr0 * n0.w + wr1 * n1.w + wr2 * n2.w);
                ss = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, ss))));
            }
        }
        const float inv = rsqrtf(block_sum(ss, smem) / 3200.f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned idx = threadIdx.x + unsigned(i) * 256U;
            if (idx < 800U) {
                const float4 gv = __ldg(g4 + idx);
                float4 ov = make_float4(v[i].x * gv.x * inv, v[i].y * gv.y * inv,
                                        v[i].z * gv.z * inv, v[i].w * gv.w * inv);
                d4[idx] = ov;
#ifdef __HIPCC__
                if (fp16_out) {
                    const unsigned g = idx >> 4U;
                    const unsigned col = (idx & 15U) << 2U;
                    _Float16 *xt = fp16_out + (size_t(g) * gridDim.x + t) * 64U + col;
                    asm volatile("" : "+v"(ov.x), "+v"(ov.y), "+v"(ov.z), "+v"(ov.w));
                    xt[0] = static_cast<_Float16>(ov.x);
                    xt[1] = static_cast<_Float16>(ov.y);
                    xt[2] = static_cast<_Float16>(ov.z);
                    xt[3] = static_cast<_Float16>(ov.w);
                }
#endif
            }
        }
        return;
    }
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float y = a_ptr[j];
        float old[8];
        for (unsigned i = 0; i < n_lanes; ++i) old[i] = lanes[size_t(i) * H + j];
        float r = 0.f;
        for (unsigned i = 0; i < n_lanes; ++i) {
            float acc = w_write[i] * y;
            for (unsigned k = 0; k < n_lanes; ++k) acc += mix[i * n_lanes + k] * old[k];
            lanes[size_t(i) * H + j] = acc;
            r += w_read[i] * acc;
        }
        dst[j] = r;
        ss += r * r;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float ov = dst[j] * gain[j] * inv;
        dst[j] = ov;
#ifdef __HIPCC__
        if (fp16_out) {
            asm volatile("" : "+v"(ov));
            fp16_out[(size_t(j >> 6U) * gridDim.x + t) * 64U + (j & 63U)] = static_cast<_Float16>(ov);
        }
#endif
    }
}

__global__ void hc_read_batch_kernel(const float *__restrict__ lanes_b, const float *__restrict__ w,
                                     float *__restrict__ out_b, unsigned H, unsigned n_lanes) {
    const unsigned t = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const float *lanes = lanes_b + size_t(t) * n_lanes * H;
    float s = 0.f;
    for (unsigned i = 0; i < n_lanes; ++i) s += w[i] * lanes[size_t(i) * H + j];
    out_b[size_t(t) * H + j] = s;
}

__global__ void hc_write_add_fused_kernel(float *__restrict__ lanes, const float *__restrict__ mix,
                                          const float *__restrict__ w, const float *__restrict__ a,
                                          const float *__restrict__ b, unsigned H, unsigned n_lanes) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const float y = a[j] + (b ? b[j] : 0.f);
    float old[8];
    for (unsigned i = 0; i < n_lanes; ++i) old[i] = lanes[size_t(i) * H + j];
    for (unsigned i = 0; i < n_lanes; ++i) {
        float acc = w[i] * y;
        for (unsigned k = 0; k < n_lanes; ++k) acc += mix[i * n_lanes + k] * old[k];
        lanes[size_t(i) * H + j] = acc;
    }
}

inline unsigned hc_write_blocks(unsigned H, unsigned n_lanes) {
    if (n_lanes == 3U && (H & 3U) == 0U) return ((H >> 2U) + 255U) / 256U;
    return (H + 255U) / 256U;
}

__global__ void hc_write_add_batch_kernel(float *__restrict__ lanes_b, const float *__restrict__ mix,
                                          const float *__restrict__ w, const float *__restrict__ a_b,
                                          const float *__restrict__ b_b, unsigned H, unsigned n_lanes) {
    const unsigned t = blockIdx.y;
    if (n_lanes == 3U && (H & 3U) == 0U) {
        const unsigned h4 = H >> 2U;
        const unsigned j4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (j4 >= h4) return;
        float4 *l0 = reinterpret_cast<float4 *>(lanes_b + size_t(t) * 3U * H);
        float4 *l1 = l0 + h4;
        float4 *l2 = l1 + h4;
        const float4 *a4 = reinterpret_cast<const float4 *>(a_b + size_t(t) * H);
        const float4 a = __ldg(a4 + j4);
        float4 y = a;
        if (b_b) {
            const float4 b = __ldg(reinterpret_cast<const float4 *>(b_b + size_t(t) * H) + j4);
            y.x += b.x; y.y += b.y; y.z += b.z; y.w += b.w;
        }
        const float4 o0 = l0[j4], o1 = l1[j4], o2 = l2[j4];
        const float w0 = __ldg(w + 0), w1 = __ldg(w + 1), w2 = __ldg(w + 2);
        const float m00 = __ldg(mix + 0), m01 = __ldg(mix + 1), m02 = __ldg(mix + 2);
        const float m10 = __ldg(mix + 3), m11 = __ldg(mix + 4), m12 = __ldg(mix + 5);
        const float m20 = __ldg(mix + 6), m21 = __ldg(mix + 7), m22 = __ldg(mix + 8);
        l0[j4] = make_float4(w0 * y.x + m00 * o0.x + m01 * o1.x + m02 * o2.x,
                             w0 * y.y + m00 * o0.y + m01 * o1.y + m02 * o2.y,
                             w0 * y.z + m00 * o0.z + m01 * o1.z + m02 * o2.z,
                             w0 * y.w + m00 * o0.w + m01 * o1.w + m02 * o2.w);
        l1[j4] = make_float4(w1 * y.x + m10 * o0.x + m11 * o1.x + m12 * o2.x,
                             w1 * y.y + m10 * o0.y + m11 * o1.y + m12 * o2.y,
                             w1 * y.z + m10 * o0.z + m11 * o1.z + m12 * o2.z,
                             w1 * y.w + m10 * o0.w + m11 * o1.w + m12 * o2.w);
        l2[j4] = make_float4(w2 * y.x + m20 * o0.x + m21 * o1.x + m22 * o2.x,
                             w2 * y.y + m20 * o0.y + m21 * o1.y + m22 * o2.y,
                             w2 * y.z + m20 * o0.z + m21 * o1.z + m22 * o2.z,
                             w2 * y.w + m20 * o0.w + m21 * o1.w + m22 * o2.w);
        return;
    }
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    float *lanes = lanes_b + size_t(t) * n_lanes * H;
    const float y = a_b[size_t(t) * H + j] + (b_b ? b_b[size_t(t) * H + j] : 0.f);
    float old[8];
    for (unsigned i = 0; i < n_lanes; ++i) old[i] = lanes[size_t(i) * H + j];
    for (unsigned i = 0; i < n_lanes; ++i) {
        float acc = w[i] * y;
        for (unsigned k = 0; k < n_lanes; ++k) acc += mix[i * n_lanes + k] * old[k];
        lanes[size_t(i) * H + j] = acc;
    }
}

__global__ void embed_replicate_device_kernel(const std::uint16_t *__restrict__ emb,
                                              const unsigned *__restrict__ d_token_id,
                                              float *__restrict__ x_out, float *__restrict__ lanes,
                                              unsigned H, unsigned n_lanes) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const float v = bf16_to_f32(emb[size_t(*d_token_id) * H + j]);
    if (x_out) x_out[j] = v;
    if (lanes) {
        for (unsigned i = 0; i < n_lanes; ++i) lanes[size_t(i) * H + j] = v;
    }
}

__global__ void embed_replicate_batch_kernel(const std::uint16_t *__restrict__ emb,
                                             const unsigned *__restrict__ d_token_ids,
                                             float *__restrict__ lanes_b, unsigned T, unsigned H,
                                             unsigned n_lanes, unsigned local_pos = 0U) {
    const unsigned t = blockIdx.x;
    if (t >= T) return;
    const unsigned tid = d_token_ids ? d_token_ids[t] : t;
    float *lbase = lanes_b + size_t(local_pos + t) * n_lanes * H;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float v = bf16_to_f32(emb[size_t(tid) * H + j]);
        for (unsigned i = 0; i < n_lanes; ++i) lbase[size_t(i) * H + j] = v;
    }
}

__global__ void mtp_concat_norm_kernel(const float *__restrict__ emb, const float *__restrict__ h,
                                       const float *__restrict__ enorm, const float *__restrict__ hnorm,
                                       float *__restrict__ dst, unsigned H, float eps, bool h_first = false) {
    __shared__ float smem[32];
    float sse = 0.f, ssh = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float ev = emb[j], hv = h[j];
        sse += ev * ev;
        ssh += hv * hv;
    }
    const float inve = rsqrtf(block_sum(sse, smem) / float(H) + eps);
    __syncthreads();
    const float invh = rsqrtf(block_sum(ssh, smem) / float(H) + eps);
    const unsigned e_off = h_first ? H : 0U;
    const unsigned h_off = h_first ? 0U : H;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        dst[e_off + j] = emb[j] * enorm[j] * inve;
        dst[h_off + j] = h[j] * hnorm[j] * invh;
    }
}

__global__ void mtp_concat_norm_batch_kernel(const std::uint16_t *__restrict__ emb_table,
                                             const unsigned *__restrict__ tok_ids,
                                             const float *__restrict__ h_all,
                                             const float *__restrict__ enorm, const float *__restrict__ hnorm,
                                             float *__restrict__ dst, unsigned H, float eps, bool h_first = false) {
    const unsigned tok = blockIdx.x;
    const std::uint16_t *e_row = emb_table + size_t(tok_ids[tok]) * H;
    const float *h = h_all + size_t(tok) * H;
    float *d = dst + size_t(tok) * (2U * H);
    __shared__ float smem[32];
    float sse = 0.f, ssh = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float ev = bf16_to_f32(e_row[j]), hv = h[j];
        sse += ev * ev;
        ssh += hv * hv;
    }
    const float inve = rsqrtf(block_sum(sse, smem) / float(H) + eps);
    __syncthreads();
    const float invh = rsqrtf(block_sum(ssh, smem) / float(H) + eps);
    const unsigned e_off = h_first ? H : 0U;
    const unsigned h_off = h_first ? 0U : H;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        d[e_off + j] = bf16_to_f32(e_row[j]) * enorm[j] * inve;
        d[h_off + j] = h[j] * hnorm[j] * invh;
    }
}

__global__ void rmsnorm_batch_kernel(const float *__restrict__ src, float *__restrict__ dst,
                                     const float *__restrict__ w, unsigned H, float eps) {
    const unsigned tok = blockIdx.x;
    const float *s = src + size_t(tok) * H;
    float *d = dst + size_t(tok) * H;
    __shared__ float smem[32];
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float v = s[j];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x)
        d[j] = s[j] * w[j] * inv;
}

__global__ void mtp_add2_kernel(float *__restrict__ dst, const float *__restrict__ a,
                                const float *__restrict__ b, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] += a[j] + (b ? b[j] : 0.f);
}

__global__ void mtp_inc_pos_kernel(const unsigned *__restrict__ src, unsigned *__restrict__ dst, unsigned off) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = *src + off;
}

__global__ void mtp_build_verify_ids_kernel(const unsigned *__restrict__ cur_tok,
                                            const unsigned *__restrict__ draft_ids,
                                            unsigned *__restrict__ verify_ids, unsigned K) {
    if (blockIdx.x == 0 && threadIdx.x <= K)
        verify_ids[threadIdx.x] = (threadIdx.x == 0) ? *cur_tok : draft_ids[threadIdx.x - 1];
}

// Register-cached top-K routing: loads all n <= 512 logits + biases into registers ONCE (zero global reloads!)
__global__ void route_fast_batch_kernel(float *__restrict__ logits_b, const float *__restrict__ bias,
                                        unsigned n, unsigned k, unsigned *__restrict__ ids_b,
                                        float *__restrict__ weights_b) {
    const unsigned tok = blockIdx.x, lane = threadIdx.x;
    float *logits = logits_b + size_t(tok) * n;
    unsigned *ids = ids_b + size_t(tok) * k;
    float *weights = weights_b + size_t(tok) * k;
    float peak = -sf::u2f(0x7f800000U);

    if (n <= 512U) {
        float lv[16], sv[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const unsigned i = lane + unsigned(t) * 32U;
            if (i < n) {
                lv[t] = logits[i];
                sv[t] = lv[t] + bias[i];
            } else {
                lv[t] = -sf::u2f(0x7f800000U);
                sv[t] = -sf::u2f(0x7f800000U);
            }
        }
        for (unsigned j = 0; j < k; ++j) {
            float best_val = -sf::u2f(0x7f800000U);
            unsigned best_idx = 0;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const unsigned i = lane + unsigned(t) * 32U;
                if (sv[t] > best_val || (sv[t] == best_val && i < best_idx)) {
                    best_val = sv[t];
                    best_idx = i;
                }
            }
#ifdef __HIPCC__
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_down(best_val, d, 32);
                const unsigned oi = __shfl_down(best_idx, d, 32);
                if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
            }
            best_idx = __shfl(best_idx, 0, 32);
#else
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
                const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
                if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
            }
            best_idx = __shfl_sync(0xffffffffU, best_idx, 0);
#endif
            float a_lane = 0.f;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                if (lane + unsigned(t) * 32U == best_idx) {
                    a_lane = lv[t];
                    sv[t] = -sf::u2f(0x7f800000U);
                }
            }
#ifdef __HIPCC__
            float a = __shfl(a_lane, int(best_idx & 31U), 32);
#else
            float a = __shfl_sync(0xffffffffU, a_lane, int(best_idx & 31U));
#endif
            if (lane == 0) {
                ids[j] = best_idx;
                a = fminf(a, 0.f) - log1pf(expf(-fabsf(a)));
                weights[j] = a;
                peak = fmaxf(peak, a);
            }
        }
        if (lane == 0) {
            float sum = 0.f;
            for (unsigned j = 0; j < k; ++j) { const float e = expf(weights[j] - peak); weights[j] = e; sum += e; }
            for (unsigned j = 0; j < k; ++j) weights[j] /= sum;
        }
        return;
    }

    for (unsigned j = 0; j < k; ++j) {
        float best_val = -sf::u2f(0x7f800000U);
        unsigned best_idx = 0;
        for (unsigned i = lane; i < n; i += 32U) {
            const float s = logits[i] + bias[i];
            if (s > best_val || (s == best_val && i < best_idx)) { best_val = s; best_idx = i; }
        }
#ifdef __HIPCC__
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down(best_val, d, 32);
            const unsigned oi = __shfl_down(best_idx, d, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
        }
#else
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
            const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
            if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
        }
#endif
        if (lane == 0) {
            ids[j] = best_idx;
            float a = logits[best_idx];
            logits[best_idx] = -sf::u2f(0x7f800000U);
            a = fminf(a, 0.f) - log1pf(expf(-fabsf(a)));
            weights[j] = a;
            peak = fmaxf(peak, a);
        }
#ifndef __HIPCC__
        __syncwarp();
#endif
    }
    if (lane == 0) {
        float sum = 0.f;
        for (unsigned j = 0; j < k; ++j) { const float e = expf(weights[j] - peak); weights[j] = e; sum += e; }
        for (unsigned j = 0; j < k; ++j) weights[j] /= sum;
    }
}

#ifndef __HIPCC__
// In-router fused warp-ballot active-expert deduplication for BM=2..4 (total_slots <= 64).
// 1 CTA with T warps runs top-k in parallel, then warp 0 runs __ballot_sync dedup in registers
// (zero extra kernel launch, 100% CUDA-Graph safe).
// Note: Keeping 1 CTA intentionally avoids unsafe cross-CTA spin barriers or adding a second
// dedup launch; multi-CTA top-k (2-4 blocks) would require either a PDL-chained dedup kernel
// or an atomic last-CTA barrier validated on GPU for CUDA-Graph safety and bit-exactness.
__global__ void route_dedup_fast_batch_kernel(float *__restrict__ logits_b, const float *__restrict__ bias,
                                              unsigned n, unsigned k, unsigned T,
                                              unsigned *__restrict__ ids_b, float *__restrict__ weights_b,
                                              unsigned *__restrict__ d_uniq_eid,
                                              std::uint64_t *__restrict__ d_uniq_mask,
                                              unsigned *__restrict__ d_uniq_count) {
    // Both callers bound T * k to 64. Each warp owns its lane-zero scratch slice.
    __shared__ unsigned s_ids[64];
    __shared__ float s_weights[64];
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    if (wid < T) {
        float *logits = logits_b + size_t(wid) * n;
        unsigned *ids = ids_b + size_t(wid) * k;
        float *weights = s_weights + wid * k;
        float peak = -sf::u2f(0x7f800000U);
        float lv[16], sv[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const unsigned i = lane + unsigned(t) * 32U;
            if (i < n) {
                lv[t] = logits[i];
                sv[t] = lv[t] + bias[i];
            } else {
                lv[t] = -sf::u2f(0x7f800000U);
                sv[t] = -sf::u2f(0x7f800000U);
            }
        }
        for (unsigned j = 0; j < k; ++j) {
            float best_val = -sf::u2f(0x7f800000U);
            unsigned best_idx = 0;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const unsigned i = lane + unsigned(t) * 32U;
                if (sv[t] > best_val || (sv[t] == best_val && i < best_idx)) {
                    best_val = sv[t];
                    best_idx = i;
                }
            }
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
                const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
                if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
            }
            best_idx = __shfl_sync(0xffffffffU, best_idx, 0);
            float a_lane = 0.f;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                if (lane + unsigned(t) * 32U == best_idx) {
                    a_lane = lv[t];
                    sv[t] = -sf::u2f(0x7f800000U);
                }
            }
            float a = __shfl_sync(0xffffffffU, a_lane, int(best_idx & 31U));
            if (lane == 0) {
                ids[j] = best_idx;
                s_ids[wid * k + j] = best_idx;
                a = fminf(a, 0.f) - __logf(1.f + __expf(-fabsf(a)));
                weights[j] = a;
                peak = fmaxf(peak, a);
            }
        }
        if (lane == 0) {
            float sum = 0.f;
            for (unsigned j = 0; j < k; ++j) { const float e = __expf(weights[j] - peak); weights[j] = e; sum += e; }
            const float inv_sum = 1.f / sum;
            for (unsigned j = 0; j < k; ++j) weights_b[wid * k + j] = weights[j] * inv_sum;
        }
    }
    __syncthreads();
    if (wid != 0U) return;
    const unsigned total_slots = T * k;
    const unsigned e_lo = (lane < total_slots) ? s_ids[lane] : 0xffffffffU;
    if (total_slots <= 32U) {
        if (lane < total_slots) {
            const unsigned active = (total_slots == 32U) ? 0xffffffffU : ((1U << total_slots) - 1U);
            const unsigned m = __match_any_sync(active, e_lo);
            const bool is_head = (__ffs(m) - 1 == int(lane));
            const unsigned head_mask = __ballot_sync(active, is_head);
            if (is_head) {
                const unsigned out_idx = unsigned(__popc(head_mask & ((1U << lane) - 1U)));
                d_uniq_eid[out_idx] = e_lo;
                d_uniq_mask[out_idx] = std::uint64_t(m);
            }
            if (lane == 0U) *d_uniq_count = unsigned(__popc(head_mask));
        }
        return;
    }
    unsigned done_lo = 0U, done_hi = 0U;
    unsigned ucount = 0U;
    const unsigned e_hi = (lane + 32U < total_slots) ? s_ids[lane + 32U] : 0xffffffffU;
    for (unsigned s0 = 0U; s0 < total_slots; ++s0) {
        const bool already = (s0 < 32U) ? (((done_lo >> s0) & 1U) != 0U)
                                        : (((done_hi >> (s0 - 32U)) & 1U) != 0U);
        if (already) continue;
        const unsigned e = s_ids[s0];
        const unsigned m_lo = __ballot_sync(0xffffffffU, e_lo == e);
        const unsigned m_hi = (total_slots > 32U) ? __ballot_sync(0xffffffffU, e_hi == e) : 0U;
        done_lo |= m_lo;
        done_hi |= m_hi;
        if (lane == 0U) {
            d_uniq_eid[ucount] = e;
            d_uniq_mask[ucount] = std::uint64_t(m_lo) | (std::uint64_t(m_hi) << 32U);
        }
        ++ucount;
    }
    if (lane == 0U) *d_uniq_count = ucount;
}

// One CTA, at most 512 experts. Each slot sets exactly one bit, so the
// histogram key is the mask popcount even across multiple MAX_T drains.
template <int MASK_WORDS>
__device__ __forceinline__ void moe_emit_uniq_lpt(const unsigned *ids, unsigned total_slots,
                                                  unsigned *eid, std::uint64_t *mask, unsigned *count) {
    constexpr unsigned capacity = 64U * MASK_WORDS;
    __shared__ unsigned bits[2 * MASK_WORDS][512];
    __shared__ unsigned offsets[capacity];
    const unsigned tid = threadIdx.x;
    for (unsigned e = tid; e < 512U; e += blockDim.x) {
#pragma unroll
        for (int w = 0; w < 2 * MASK_WORDS; ++w) bits[w][e] = 0U;
    }
    for (unsigned i = tid; i < capacity; i += blockDim.x) offsets[i] = 0U;
    __syncthreads();
    for (unsigned s = tid; s < total_slots; s += blockDim.x)
        atomicOr(&bits[s >> 5U][ids[s]], 1U << (s & 31U));
    __syncthreads();

    // Two experts per thread in the 256-thread route and builder CTAs.
    unsigned loads[2] = {};
#pragma unroll
    for (unsigned i = 0; i < 2U; ++i) {
        const unsigned e = tid + i * 256U;
#pragma unroll
        for (int w = 0; w < 2 * MASK_WORDS; ++w) loads[i] += unsigned(__popc(bits[w][e]));
        if (loads[i]) atomicAdd(&offsets[loads[i] - 1U], 1U);
    }
    __syncthreads();
    // Warp zero computes exclusive bucket starts from heaviest to lightest.
    if (tid < 32U) {
        unsigned base = 0U;
        for (unsigned end = capacity; end; end -= 32U) {
            const unsigned key = end - 1U - tid;
            const unsigned n = offsets[key];
            unsigned sum = n;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const unsigned prev = __shfl_up_sync(0xffffffffU, sum, d);
                if (tid >= unsigned(d)) sum += prev;
            }
            offsets[key] = base + sum - n;
            base += __shfl_sync(0xffffffffU, sum, 31);
        }
        if (!tid) *count = base;
    }
    __syncthreads();
    // Ties may issue in any order. Both consumers scatter to original slots.
#pragma unroll
    for (unsigned i = 0; i < 2U; ++i) {
        if (!loads[i]) continue;
        const unsigned e = tid + i * 256U;
        const unsigned u = atomicAdd(&offsets[loads[i] - 1U], 1U);
        eid[u] = e;
#pragma unroll
        for (int w = 0; w < MASK_WORDS; ++w)
            mask[u * MASK_WORDS + unsigned(w)] = std::uint64_t(bits[2 * w][e]) |
                                                (std::uint64_t(bits[2 * w + 1][e]) << 32U);
    }
}

__global__ void route_dedup_fast_batch128_kernel(float *__restrict__ logits_b, const float *__restrict__ bias,
                                                 unsigned n, unsigned k, unsigned T,
                                                 unsigned *__restrict__ ids_b, float *__restrict__ weights_b,
                                                 unsigned *__restrict__ d_uniq_eid,
                                                 std::uint64_t *__restrict__ d_uniq_mask,
                                                 unsigned *__restrict__ d_uniq_count) {
    __shared__ unsigned s_ids[128];
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    if (wid < T) {
        float *logits = logits_b + size_t(wid) * n;
        unsigned *ids = ids_b + size_t(wid) * k;
        float *weights = weights_b + size_t(wid) * k;
        float peak = -sf::u2f(0x7f800000U);
        float lv[16], sv[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const unsigned i = lane + unsigned(t) * 32U;
            if (i < n) {
                lv[t] = logits[i];
                sv[t] = lv[t] + bias[i];
            } else {
                lv[t] = -sf::u2f(0x7f800000U);
                sv[t] = -sf::u2f(0x7f800000U);
            }
        }
        for (unsigned j = 0; j < k; ++j) {
            float best_val = -sf::u2f(0x7f800000U);
            unsigned best_idx = 0;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const unsigned i = lane + unsigned(t) * 32U;
                if (sv[t] > best_val || (sv[t] == best_val && i < best_idx)) {
                    best_val = sv[t];
                    best_idx = i;
                }
            }
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
                const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
                if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
            }
            best_idx = __shfl_sync(0xffffffffU, best_idx, 0);
            float a_lane = 0.f;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                if (lane + unsigned(t) * 32U == best_idx) {
                    a_lane = lv[t];
                    sv[t] = -sf::u2f(0x7f800000U);
                }
            }
            float a = __shfl_sync(0xffffffffU, a_lane, int(best_idx & 31U));
            if (lane == 0) {
                ids[j] = best_idx;
                s_ids[wid * k + j] = best_idx;
                a = fminf(a, 0.f) - log1pf(expf(-fabsf(a)));
                weights[j] = a;
                peak = fmaxf(peak, a);
            }
        }
        if (lane == 0) {
            float sum = 0.f;
            for (unsigned j = 0; j < k; ++j) { const float e = expf(weights[j] - peak); weights[j] = e; sum += e; }
            for (unsigned j = 0; j < k; ++j) weights[j] /= sum;
        }
    }
    __syncthreads();
    moe_emit_uniq_lpt<2>(s_ids, T * k, d_uniq_eid, d_uniq_mask, d_uniq_count);
}

template <int MASK_WORDS>
__global__ void moe_build_uniq_kernel(const unsigned *__restrict__ d_ids, unsigned total_slots,
                                      unsigned *__restrict__ d_uniq_eid,
                                      std::uint64_t *__restrict__ d_uniq_mask,
                                      unsigned *__restrict__ d_uniq_count) {
    moe_emit_uniq_lpt<MASK_WORDS>(d_ids, total_slots, d_uniq_eid, d_uniq_mask, d_uniq_count);
}
#endif // !__HIPCC__

// ---------------------------------------------------------------------------
// 3-Stage Register-Resident Parallel GDP Prefill (1536 CTAs on 188 SMs!)
// ---------------------------------------------------------------------------
__global__ void pack_gdp_qkv_batch_kernel(const float *__restrict__ q_b, const float *__restrict__ k_b,
                                          const float *__restrict__ v_b, const float *__restrict__ tc,
                                          const float *__restrict__ beta_rh_b, float *__restrict__ out_qkv_b,
                                          float *__restrict__ out_taps, float *__restrict__ out_beta_b,
                                          unsigned heads) {
    constexpr unsigned KD = 128, VD = 64, R = 3, QW = 128, KW = 384, W = 704, TCONV = 4;
    const unsigned h = blockIdx.x, tok = blockIdx.y;
    if (h >= heads) return;
    const float *q = q_b + size_t(tok) * heads * QW;
    const float *k = k_b + size_t(tok) * heads * KW;
    const float *v = v_b + size_t(tok) * heads * (R * VD);
    const float *beta_rh = beta_rh_b + size_t(tok) * heads * R;
    float *out_qkv = out_qkv_b + size_t(tok) * heads * W;
    float *out_beta = out_beta_b + size_t(tok) * heads * R;
    if (threadIdx.x < R) out_beta[h * R + threadIdx.x] = beta_rh[threadIdx.x * heads + h];
    for (unsigned i = threadIdx.x; i < W; i += blockDim.x) {
        const unsigned dst = h * W + i;
        float val;
        unsigned src;
        if (i < QW) { src = h * QW + i; val = q[src]; }
        else if (i < QW + KW) {
            const unsigned ki = i - QW, r = ki / KD, d = ki % KD;
            const unsigned koff = (r * heads + h) * KD + d;
            src = heads * QW + koff; val = k[koff];
        } else {
            const unsigned vi = i - QW - KW, r = vi / VD, d = vi % VD;
            const unsigned voff = (r * heads + h) * VD + d;
            src = heads * (QW + KW) + voff; val = v[voff];
        }
        out_qkv[dst] = val;
        if (tok == 0) {
            for (unsigned t = 0; t < TCONV; ++t) out_taps[dst * TCONV + t] = tc[src * TCONV + t];
        }
    }
}

// Fused prefill GDP pack + conv1d+SiLU + Q/K L2 norm + gate precompute (CUDA, !save_snaps, T > 8).
// Eliminates gdp_qkv intermediate write/read (~35 GB HBM @ PF 8K), gdp_taps copy, and xconv L2-norm round-trip (~27 GB HBM).
// Zero shared memory, zero __syncthreads(): warps 0..3 own Q,K0..K2 (4 ch/lane), warps 4..6 own V0..V2 (2 ch/lane),
// warp 7 computes retain/beta for all BT tokens in parallel. Each thread slides a 4-tap window in registers.
template <int K, int V, int R, int TCONV, int BT = 16>
__global__ void __launch_bounds__(256)
gdp_pack_conv_l2_gates_prefill_kernel(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ tc, const float *__restrict__ beta_rh, float *__restrict__ decay_io,
    const float *__restrict__ log_a, const float *__restrict__ dt_bias,
    const float *__restrict__ prev_hist, float *__restrict__ out_hist,
    float *__restrict__ out_xconv, float *__restrict__ out_beta,
    unsigned heads, unsigned n_tok, float qk_eps, float floor_val) {
    constexpr int QW = K, KW = K * R, W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned tok0 = blockIdx.y * BT;
    if (h >= heads || tok0 >= n_tok) return;
    const unsigned t_end = min(tok0 + unsigned(BT), n_tok);
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;

    // Warp 7: precompute retain[tok, h] and beta[tok, h, 0..R-1] for the BT tokens in parallel.
    if (wid == 7U) {
        const float la_exp = expf(__ldg(log_a + h));
        const float bias_h = __ldg(dt_bias + h);
        for (unsigned ti = lane; ti < (t_end - tok0); ti += 32U) {
            const unsigned tok = tok0 + ti;
            const float dt = __ldg(decay_io + size_t(tok) * heads + h) + bias_h;
            decay_io[size_t(tok) * heads + h] =
                expf(fmaxf(floor_val, -la_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
            const float *bin = beta_rh + size_t(tok) * (size_t(R) * heads) + h;
            float *bout = out_beta + (size_t(tok) * heads + h) * R;
#pragma unroll
            for (int r = 0; r < R; ++r)
                bout[r] = 1.f / (1.f + expf(-__ldg(bin + size_t(r) * heads)));
        }
        return;
    }

    const bool is_qk = (wid <= unsigned(R));
    const unsigned n_per_lane = is_qk ? (K / 32) : (V / 32);  // 4 for Q/K, 2 for V
    const unsigned ch_base_in_head = is_qk ? (wid * K) : (QW + KW + (wid - unsigned(R + 1)) * V);

    // Input base pointer and token stride for this warp's segment (Q, K_r, or V_r).
    const float *in_base;
    size_t in_tok_stride;
    unsigned src_base;
    if (wid == 0U) {
        in_base = q_in + h * QW;
        in_tok_stride = size_t(heads) * QW;
        src_base = h * QW;
    } else if (is_qk) {
        const unsigned r = wid - 1U;
        const unsigned koff = (r * heads + h) * K;
        in_base = k_in + koff;
        in_tok_stride = size_t(heads) * KW;
        src_base = heads * QW + koff;
    } else {
        const unsigned r = wid - unsigned(R + 1);
        const unsigned voff = (r * heads + h) * V;
        in_base = v_in + voff;
        in_tok_stride = size_t(heads) * (size_t(R) * V);
        src_base = heads * (QW + KW) + voff;
    }

    // Load 4-tap conv weights and seed sliding window [tok0-3 .. tok0-1] once per tile.
    float w[4][TCONV];
    float p[4][TCONV - 1];
    const unsigned hc_base = h * W + ch_base_in_head;
#pragma unroll
    for (unsigned j = 0; j < 4U; ++j) {
        if (j < n_per_lane) {
            const unsigned d = lane + 32U * j;
            const unsigned src = src_base + d;
            const unsigned c = hc_base + d;
#pragma unroll
            for (int t = 0; t < TCONV; ++t) w[j][t] = __ldg(tc + size_t(src) * TCONV + t);
#pragma unroll
            for (int t = 0; t < TCONV - 1; ++t) {
                const int st = int(tok0) + t - (TCONV - 1);
                p[j][t] = (st < 0) ? __ldg(prev_hist + size_t(c) * TCONV + (st + TCONV))
                                   : __ldg(in_base + size_t(st) * in_tok_stride + d);
            }
        }
    }

    const size_t out_tok_stride = size_t(heads) * W;
    for (unsigned tok = tok0; tok < t_end; ++tok) {
        float y[4];
        float ss = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            if (j < n_per_lane) {
                const unsigned d = lane + 32U * j;
                const float cur = __ldg(in_base + size_t(tok) * in_tok_stride + d);
                float a = 0.f;
#pragma unroll
                for (int t = 0; t < TCONV - 1; ++t) a = fmaf(p[j][t], w[j][t], a);
                a = fmaf(cur, w[j][TCONV - 1], a);
                // Shift sliding window in registers.
#pragma unroll
                for (int t = 0; t < TCONV - 2; ++t) p[j][t] = p[j][t + 1];
                p[j][TCONV - 2] = cur;
                const float v = a / (1.f + __expf(-a));
                y[j] = v;
                if (is_qk) ss = fmaf(v, v, ss);
            }
        }
        float *out_ptr = out_xconv + size_t(tok) * out_tok_stride + hc_base;
        if (is_qk) {
            ss = warp_bcast32(warp_sum32(ss), 0) + qk_eps;
            const float inv = rsqrtf(ss);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                if (j < n_per_lane) out_ptr[lane + 32U * j] = y[j] * inv;
            }
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                if (j < n_per_lane) out_ptr[lane + 32U * j] = y[j];
            }
        }
    }

    // Last tile saves final 4-tap history window directly (eliminates gdp_hist_tmp copy!).
    if (t_end == n_tok) {
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            if (j < n_per_lane) {
                const unsigned d = lane + 32U * j;
                const unsigned c = hc_base + d;
                // p[j][0..2] holds tokens [n_tok-3 .. n_tok-1]; slot 0 holds n_tok-4 (matches gdp_conv_silu_parallel_kernel).
                const int st0 = int(n_tok) - TCONV;
                out_hist[size_t(c) * TCONV + 0] = (st0 < 0)
                    ? __ldg(prev_hist + size_t(c) * TCONV + (st0 + TCONV))
                    : __ldg(in_base + size_t(st0) * in_tok_stride + d);
#pragma unroll
                for (int t = 1; t < TCONV; ++t)
                    out_hist[size_t(c) * TCONV + t] = p[j][t - 1];
            }
        }
    }
}

// Fused single-token GDP pack + conv1d+SiLU + Q/K L2 norm + gate precompute (4 launches -> 1 launch!)
// Grid: (gdp_heads = 24), Block: 256. Zero intermediate global round-trips!
template <int K, int V, int R, int TCONV>
__global__ void gdp_pack_conv_l2_gates_decode_kernel(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ tc, const float *__restrict__ beta_rh, const float *__restrict__ decay_in,
    const float *__restrict__ log_a, const float *__restrict__ dt_bias,
    float *__restrict__ history, float *__restrict__ out_xconv,
    float *__restrict__ out_beta, float *__restrict__ out_retain,
    unsigned heads, float qk_eps, float floor_val) {
    constexpr int QW = K, KW = K * R, W = K + (K + V) * R;
    __shared__ float s_x[W];
    const unsigned h = blockIdx.x, tid = threadIdx.x;
    if (h >= heads) return;

    // 1. Precompute beta[h, r] and retain[h] in thread 0..R-1
    if (tid == 0) {
        const float la_exp = expf(__ldg(log_a + h));
        const float dt = __ldg(decay_in + h) + __ldg(dt_bias + h);
        out_retain[h] = expf(fmaxf(floor_val, -la_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
    }
    if (tid < R) {
        const float b = __ldg(beta_rh + tid * heads + h);
        out_beta[h * R + tid] = 1.f / (1.f + expf(-b));
    }

    // 2. Pack q/k/v -> conv1d+SiLU directly into s_x[] and update history[] in-place
    for (unsigned i = tid; i < W; i += blockDim.x) {
        float val;
        unsigned src;
        if (i < QW) { src = h * QW + i; val = __ldg(q_in + src); }
        else if (i < QW + KW) {
            const unsigned ki = i - QW, r = ki / K, d = ki % K;
            const unsigned koff = (r * heads + h) * K + d;
            src = heads * QW + koff; val = __ldg(k_in + koff);
        } else {
            const unsigned vi = i - QW - KW, r = vi / V, d = vi % V;
            const unsigned voff = (r * heads + h) * V + d;
            src = heads * (QW + KW) + voff; val = __ldg(v_in + voff);
        }
        const unsigned c = h * W + i;
        float p[TCONV];
#pragma unroll
        for (int t = 0; t < TCONV - 1; ++t) p[t] = history[c * TCONV + t + 1];
        p[TCONV - 1] = val;
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < TCONV; ++t) {
            history[c * TCONV + t] = p[t];
            a = fmaf(p[t], __ldg(tc + src * TCONV + t), a);
        }
        s_x[i] = a / (1.f + expf(-a));
    }
    __syncthreads();

    // 3. L2-normalize Q and K_0..K_{R-1} in shared memory (warps 0..R)
    const unsigned wid = tid >> 5, lane = tid & 31U;
    if (wid <= R) {
        float *base = s_x + wid * K;
        float ss = 0.f;
        for (int i = int(lane); i < K; i += 32) {
            const float v = base[i];
            ss = fmaf(v, v, ss);
        }
        ss = warp_bcast32(warp_sum32(ss), 0) + qk_eps;
        const float inv = 1.f / sqrtf(ss);
        for (int i = int(lane); i < K; i += 32) base[i] *= inv;
    }
    __syncthreads();

    // 4. Write normalized x_conv out once (coalesced!)
    for (unsigned i = tid; i < W; i += blockDim.x)
        out_xconv[h * W + i] = s_x[i];
}

// Stage 1a: FULLY PARALLEL Conv1d + SiLU across ALL (tok, channel)!
// Previously ran a serial 2048-step loop with 67.5 KB stride across only 144 CTAs.
// Now every (head, tok_tile, ch) runs in parallel across 1000+ CTAs!
// For decode/MTP (snap_hist != nullptr or n_tok <= 8), keeps exact single-block snapshot path.
template <int K, int V, int R, int TCONV>
__global__ void gdp_conv_silu_parallel_kernel(const float *__restrict__ prev_hist,
                                              float *__restrict__ out_hist,
                                              const float *__restrict__ input_b,
                                              const float *__restrict__ taps,
                                              float *__restrict__ x_conv_b,
                                              unsigned heads, unsigned n_tok) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= W) return;
    const unsigned tok = blockIdx.z;
    if (tok >= n_tok) return;
    const unsigned c = h * W + i;
    const size_t stride = size_t(heads) * W;

    float w[TCONV];
#pragma unroll
    for (int t = 0; t < TCONV; ++t) w[t] = __ldg(taps + c * TCONV + t);

    float a = 0.f;
#pragma unroll
    for (int t = 0; t < TCONV; ++t) {
        const int src_tok = int(tok) + t - (TCONV - 1);
        const float v = (src_tok < 0)
                            ? __ldg(prev_hist + c * TCONV + (src_tok + TCONV))
                            : __ldg(input_b + size_t(src_tok) * stride + c);
        a = fmaf(v, w[t], a);
    }
    x_conv_b[size_t(tok) * stride + c] = a / (1.f + __expf(-a));

    if (tok == n_tok - 1U) {
#pragma unroll
        for (int t = 0; t < TCONV; ++t) {
            const int src_tok = int(n_tok) + t - TCONV;
            out_hist[c * TCONV + t] = (src_tok < 0)
                                          ? __ldg(prev_hist + c * TCONV + (src_tok + TCONV))
                                          : __ldg(input_b + size_t(src_tok) * stride + c);
        }
    }
}

// Stage 1a (serial snapshot path for small T / MTP verify)
template <int K, int V, int R, int TCONV>
__global__ void gdp_conv_silu_batch_kernel(float *__restrict__ history, const float *__restrict__ input_b,
                                           const float *__restrict__ taps, float *__restrict__ x_conv_b,
                                           unsigned heads, unsigned n_tok, float *__restrict__ snap_hist,
                                           unsigned snap_stride_hist) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= W) return;
    const unsigned c = h * W + i;
    float p[TCONV], w[TCONV];
#pragma unroll
    for (int t = 0; t < TCONV; ++t) {
        p[t] = history[c * TCONV + t];
        w[t] = taps[c * TCONV + t];
    }
    for (unsigned tok = 0; tok < n_tok; ++tok) {
        const float inp = input_b[size_t(tok) * heads * W + c];
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < TCONV - 1; ++t) p[t] = p[t + 1];
        p[TCONV - 1] = inp;
#pragma unroll
        for (int t = 0; t < TCONV; ++t) a = fmaf(p[t], w[t], a);
        x_conv_b[size_t(tok) * heads * W + c] = a / (1.f + expf(-a));
        if (snap_hist) {
            float *dh = snap_hist + size_t(tok) * snap_stride_hist + c * TCONV;
#pragma unroll
            for (int t = 0; t < TCONV; ++t) dh[t] = p[t];
        }
    }
#pragma unroll
    for (int t = 0; t < TCONV; ++t) history[c * TCONV + t] = p[t];
}

// Stage 1b: L2 normalize Q and K_0..K_{R-1} in parallel across all (head, tok)
template <int K, int V, int R>
__global__ void gdp_qk_l2norm_batch_kernel(float *__restrict__ x_conv_b, unsigned heads, float qk_eps) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x, tok = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    if (wid > R) return;
    float *base = x_conv_b + size_t(tok) * heads * W + h * W + wid * K;
    float ss = 0.f;
    for (int i = int(lane); i < K; i += 32) {
        const float v = base[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_bcast32(warp_sum32(ss), 0) + qk_eps;
    const float inv = 1.f / sqrtf(ss);
    for (int i = int(lane); i < K; i += 32) base[i] *= inv;
}

// Stage 1c: Precompute retain[tok, h] and inv_beta[tok, h, r] once per (h, tok)
// instead of recomputing expf/log1pf/div 64x redundantly inside gdp_state_recur_reg_kernel!
template <int R>
__global__ void gdp_precompute_gates_kernel(float *__restrict__ decay_b, float *__restrict__ beta_b,
                                            const float *__restrict__ log_a, const float *__restrict__ bias,
                                            unsigned heads, unsigned n_tok, float floor_val) {
    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= n_tok) return;
    const float la_exp = expf(log_a[h]);
    const float dt = decay_b[size_t(tok) * heads + h] + bias[h];
    decay_b[size_t(tok) * heads + h] =
        expf(fmaxf(floor_val, -la_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
    float *bp = beta_b + (size_t(tok) * heads + h) * R;
#pragma unroll
    for (int r = 0; r < R; ++r)
        bp[r] = 1.f / (1.f + expf(-bp[r]));
}

// Stage 2: Warp-per-v register-resident state recurrence!
// ZERO __syncthreads(), ZERO shared memory, ZERO expf/log1pf/div in inner loop!
// WARPS_PER_BLK=8 puts 8 v-rows of the same head h in one CTA (high L1 hit rate on q/k!).
// grid = (gdp_heads, V/8) = 24 * 8 = 192 CTAs (1.02 waves on 188 SMs!).
inline bool gdp_fp16_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_NANO_GDP_FP16", false);
    return enabled;
}

inline size_t gdp_mem_elem_bytes() { return gdp_fp16_enabled() ? 2U : sizeof(float); }

#ifdef __HIPCC__
using GdpHalf = _Float16;
using strix::hip::core::nano_slot::GdpStateLane;
#else
using GdpHalf = __half;
template <typename StateT> struct GdpStateLane;
template <> struct GdpStateLane<float> {
    using Pack = float4;
    __device__ static __forceinline__ Pack pack(float4 s) { return s; }
    __device__ static __forceinline__ float4 unpack(Pack s) { return s; }
};
template <> struct GdpStateLane<__half> {
    using Pack = uint2;
    __device__ static __forceinline__ Pack pack(float4 s) {
        const __half2 pairs[2] = {__floats2half2_rn(s.x, s.y), __floats2half2_rn(s.z, s.w)};
        Pack bits;
        memcpy(&bits, pairs, sizeof(bits));
        return bits;
    }
    __device__ static __forceinline__ float4 unpack(Pack bits) {
        __half2 pairs[2];
        memcpy(pairs, &bits, sizeof(bits));
        const float2 lo = __half22float2(pairs[0]);
        const float2 hi = __half22float2(pairs[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
};
#endif

template <typename Launch>
inline void dispatch_gdp_state(Launch launch) {
    if (gdp_fp16_enabled()) launch(static_cast<GdpHalf *>(nullptr));
    else launch(static_cast<float *>(nullptr));
}

template <int K, int V, int R, int WARPS_PER_BLK = 8, typename StateT = float>
__global__ void gdp_state_recur_reg_kernel(StateT *__restrict__ memory, const float *__restrict__ x_b,
                                           const float *__restrict__ inv_beta_b, const float *__restrict__ retain_b,
                                           const float *__restrict__ gate_b, float *__restrict__ y_raw_b,
                                           unsigned heads, unsigned n_tok, StateT *__restrict__ snap_mem,
                                           unsigned snap_stride_mem) {
    constexpr int W = K + (K + V) * R;
    static_assert(K == 128, "specialized for K=128 (float4 per lane)");
    const unsigned h = blockIdx.x;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned v = blockIdx.y * WARPS_PER_BLK + wid;
    if (v >= V) return;

    const float inv_sqrt_k = 1.f / sqrtf(float(K));
    const size_t s_row_off = (size_t(h) * V + v) * K;
    using Lane = GdpStateLane<StateT>;
    using Pack = typename Lane::Pack;
    auto *row = reinterpret_cast<Pack *>(memory + s_row_off);
    float4 s = Lane::unpack(row[lane]);

    const size_t x_tok_stride = size_t(heads) * W;
    const size_t b_tok_stride = size_t(heads) * R;
    const size_t g_tok_stride = size_t(heads) * V;
    const float *x = x_b + h * W;
    const float *ib = inv_beta_b + h * R;
    const float *ret_p = retain_b + h;
    const float *gate_p = gate_b + h * V + v;
    float *y_p = y_raw_b + h * V + v;

    for (unsigned tok = 0; tok < n_tok; ++tok) {
        const float retain = __ldg(ret_p);
        s.x *= retain; s.y *= retain; s.z *= retain; s.w *= retain;
        const float4 q4 = __ldg(reinterpret_cast<const float4 *>(x) + lane);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 k4 = __ldg(reinterpret_cast<const float4 *>(x + (r + 1) * K) + lane);
            float dot = fmaf(k4.x, s.x, fmaf(k4.y, s.y, fmaf(k4.z, s.z, k4.w * s.w)));
            dot = warp_allreduce_sum32(dot);
            const float d = (__ldg(x + (1 + R) * K + r * V + v) - dot) * __ldg(ib + r);
            s.x = fmaf(k4.x, d, s.x);
            s.y = fmaf(k4.y, d, s.y);
            s.z = fmaf(k4.z, d, s.z);
            s.w = fmaf(k4.w, d, s.w);
        }
        float a = fmaf(q4.x, s.x, fmaf(q4.y, s.y, fmaf(q4.z, s.z, q4.w * s.w)));
        a = warp_sum32(a);
        if (lane == 0) {
            const float g = __ldg(gate_p);
            *y_p = a * inv_sqrt_k * (g / (1.f + __expf(-g)));
        }
        if (tok + 1U < n_tok) {
            const Pack packed = Lane::pack(s);
            if (snap_mem)
                reinterpret_cast<Pack *>(snap_mem + size_t(tok) * snap_stride_mem + s_row_off)[lane] = packed;
            s = Lane::unpack(packed);
        }
        x += x_tok_stride;
        ib += b_tok_stride;
        ret_p += heads;
        gate_p += g_tok_stride;
        y_p += g_tok_stride;
    }
    row[lane] = Lane::pack(s);
}

#ifndef __HIPCC__
// Multi-slot (T = C, 1 token per slot) GDP conv1d+silu kernel: slot c owns history + c * hist_stride.
// Grid: (heads, ceil(W/128), C), Block: 128.
template <int K, int V, int R, int TCONV>
__global__ void gdp_conv_silu_multislot_kernel(float *__restrict__ hist_slots,
                                               const float *__restrict__ qkv_b,
                                               const float *__restrict__ taps,
                                               float *__restrict__ x_conv_b,
                                               unsigned heads, size_t hist_stride) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned c = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned slot = blockIdx.z;
    if (c >= W) return;
    const unsigned ch = h * W + c;
    float *history = hist_slots + size_t(slot) * hist_stride;
    float p[TCONV];
    float w[TCONV];
#pragma unroll
    for (int t = 0; t < TCONV; ++t) {
        p[t] = history[ch * TCONV + t];
        w[t] = taps[ch * TCONV + t];
    }
#pragma unroll
    for (int t = 0; t < TCONV - 1; ++t) p[t] = p[t + 1];
    p[TCONV - 1] = qkv_b[size_t(slot) * heads * W + ch];
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < TCONV; ++t) a = fmaf(p[t], w[t], a);
    x_conv_b[size_t(slot) * heads * W + ch] = a / (1.f + expf(-a));
#pragma unroll
    for (int t = 0; t < TCONV; ++t) history[ch * TCONV + t] = p[t];
}

// Multi-slot (T = C, 1 token per slot) GDP register-resident state recurrence!
// Slot c owns memory + c * mem_stride. Grid: (heads, V/WARPS_PER_BLK, C), Block: 256.
template <int K, int V, int R, int WARPS_PER_BLK = 8, typename StateT = float>
__global__ void gdp_state_recur_multislot_reg_kernel(StateT *__restrict__ mem_slots,
                                                     const float *__restrict__ x_b,
                                                     const float *__restrict__ inv_beta_b,
                                                     const float *__restrict__ retain_b,
                                                     const float *__restrict__ gate_b,
                                                     float *__restrict__ y_raw_b,
                                                     unsigned heads, size_t mem_stride) {
    constexpr int W = K + (K + V) * R;
    static_assert(K == 128, "specialized for K=128 (float4 per lane)");
    const unsigned h = blockIdx.x;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned v = blockIdx.y * WARPS_PER_BLK + wid;
    const unsigned slot = blockIdx.z;
    if (v >= V) return;

    const float inv_sqrt_k = 1.f / sqrtf(float(K));
    const size_t s_row_off = (size_t(h) * V + v) * K;
    StateT *memory = mem_slots + size_t(slot) * mem_stride;
    using Lane = GdpStateLane<StateT>;
    using Pack = typename Lane::Pack;
    auto *row = reinterpret_cast<Pack *>(memory + s_row_off);
    float4 s = Lane::unpack(row[lane]);

    const float *x = x_b + size_t(slot) * heads * W + h * W;
    const float *ib = inv_beta_b + (size_t(slot) * heads + h) * R;
    const float retain = __ldg(retain_b + size_t(slot) * heads + h);
    const float *gate_p = gate_b + size_t(slot) * heads * V + h * V + v;
    float *y_p = y_raw_b + size_t(slot) * heads * V + h * V + v;

    s.x *= retain; s.y *= retain; s.z *= retain; s.w *= retain;
    const float4 q4 = __ldg(reinterpret_cast<const float4 *>(x) + lane);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 k4 = __ldg(reinterpret_cast<const float4 *>(x + (r + 1) * K) + lane);
        float dot = fmaf(k4.x, s.x, fmaf(k4.y, s.y, fmaf(k4.z, s.z, k4.w * s.w)));
        dot = warp_allreduce_sum32(dot);
        const float d = (__ldg(x + (1 + R) * K + r * V + v) - dot) * __ldg(ib + r);
        s.x = fmaf(k4.x, d, s.x);
        s.y = fmaf(k4.y, d, s.y);
        s.z = fmaf(k4.z, d, s.z);
        s.w = fmaf(k4.w, d, s.w);
    }
    float a = fmaf(q4.x, s.x, fmaf(q4.y, s.y, fmaf(q4.z, s.z, q4.w * s.w)));
    a = warp_sum32(a);
    if (lane == 0) {
        const float g = __ldg(gate_p);
        *y_p = a * inv_sqrt_k * (g / (1.f + __expf(-g)));
    }
    row[lane] = Lane::pack(s);
}

// Multi-slot MTP K=1 (T = 2*C, interleaved [slot*2+0, slot*2+1]) GDP conv1d+SiLU with post-t0 snapshot.
template <int K, int V, int R, int TCONV>
__global__ void gdp_conv_silu_multislot_verify2_kernel(float *__restrict__ hist_slots,
                                                       float *__restrict__ hist_snap_slots,
                                                       const float *__restrict__ qkv_b,
                                                       const float *__restrict__ taps,
                                                       float *__restrict__ x_conv_b,
                                                       unsigned heads, size_t hist_stride) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned c = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned slot = blockIdx.z;
    if (c >= W) return;
    const unsigned ch = h * W + c;
    float *history = hist_slots + size_t(slot) * hist_stride;
    float *snap = hist_snap_slots + size_t(slot) * hist_stride;
    float p[TCONV];
    float w[TCONV];
#pragma unroll
    for (int t = 0; t < TCONV; ++t) {
        p[t] = history[ch * TCONV + t];
        w[t] = taps[ch * TCONV + t];
    }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const size_t tok = size_t(slot) * 2U + unsigned(sub);
#pragma unroll
        for (int t = 0; t < TCONV - 1; ++t) p[t] = p[t + 1];
        p[TCONV - 1] = qkv_b[tok * heads * W + ch];
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < TCONV; ++t) a = fmaf(p[t], w[t], a);
        x_conv_b[tok * heads * W + ch] = a / (1.f + expf(-a));
        if (sub == 0) {
#pragma unroll
            for (int t = 0; t < TCONV; ++t) snap[ch * TCONV + t] = p[t];
        } else {
#pragma unroll
            for (int t = 0; t < TCONV; ++t) history[ch * TCONV + t] = p[t];
        }
    }
}

// Multi-slot MTP K=1 (T = 2*C, interleaved [slot*2+0, slot*2+1]) GDP recurrence with post-t0 snapshot.
template <int K, int V, int R, int WARPS_PER_BLK = 8, typename StateT = float>
__global__ void gdp_state_recur_multislot_verify2_reg_kernel(StateT *__restrict__ mem_slots,
                                                             StateT *__restrict__ mem_snap_slots,
                                                             const float *__restrict__ x_b,
                                                             const float *__restrict__ inv_beta_b,
                                                             const float *__restrict__ retain_b,
                                                             const float *__restrict__ gate_b,
                                                             float *__restrict__ y_raw_b,
                                                             unsigned heads, size_t mem_stride) {
    constexpr int W = K + (K + V) * R;
    static_assert(K == 128, "specialized for K=128 (float4 per lane)");
    const unsigned h = blockIdx.x;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned v = blockIdx.y * WARPS_PER_BLK + wid;
    const unsigned slot = blockIdx.z;
    if (v >= V) return;

    const float inv_sqrt_k = 1.f / sqrtf(float(K));
    const size_t s_row_off = (size_t(h) * V + v) * K;
    StateT *memory = mem_slots + size_t(slot) * mem_stride;
    StateT *snap = mem_snap_slots + size_t(slot) * mem_stride;
    using Lane = GdpStateLane<StateT>;
    using Pack = typename Lane::Pack;
    auto *row = reinterpret_cast<Pack *>(memory + s_row_off);
    float4 s = Lane::unpack(row[lane]);

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const size_t tok = size_t(slot) * 2U + unsigned(sub);
        const float *x = x_b + tok * heads * W + h * W;
        const float *ib = inv_beta_b + (tok * heads + h) * R;
        const float retain = __ldg(retain_b + tok * heads + h);
        const float *gate_p = gate_b + tok * heads * V + h * V + v;
        float *y_p = y_raw_b + tok * heads * V + h * V + v;

        s.x *= retain; s.y *= retain; s.z *= retain; s.w *= retain;
        const float4 q4 = __ldg(reinterpret_cast<const float4 *>(x) + lane);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 k4 = __ldg(reinterpret_cast<const float4 *>(x + (r + 1) * K) + lane);
            float dot = fmaf(k4.x, s.x, fmaf(k4.y, s.y, fmaf(k4.z, s.z, k4.w * s.w)));
            dot = warp_allreduce_sum32(dot);
            const float d = (__ldg(x + (1 + R) * K + r * V + v) - dot) * __ldg(ib + r);
            s.x = fmaf(k4.x, d, s.x);
            s.y = fmaf(k4.y, d, s.y);
            s.z = fmaf(k4.z, d, s.z);
            s.w = fmaf(k4.w, d, s.w);
        }
        float a = fmaf(q4.x, s.x, fmaf(q4.y, s.y, fmaf(q4.z, s.z, q4.w * s.w)));
        a = warp_sum32(a);
        if (lane == 0) {
            const float g = __ldg(gate_p);
            *y_p = a * inv_sqrt_k * (g / (1.f + __expf(-g)));
        }
        if (sub == 0) {
            const Pack packed = Lane::pack(s);
            reinterpret_cast<Pack *>(snap + s_row_off)[lane] = packed;
            s = Lane::unpack(packed);
        }
    }
    row[lane] = Lane::pack(s);
}

__global__ void gdp_restore_slot_snap_kernel(float *__restrict__ state_slots,
                                             const float *__restrict__ snap_slots,
                                             const unsigned *__restrict__ d_accept,
                                             size_t stride) {
    const unsigned slot = blockIdx.y;
    if (d_accept[slot] != 0U) return;
    const size_t n4 = stride >> 2U;
    float4 *dst = reinterpret_cast<float4 *>(state_slots + size_t(slot) * stride);
    const float4 *src = reinterpret_cast<const float4 *>(snap_slots + size_t(slot) * stride);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = src[i];
}

__global__ void mtp_dec_pos_slots_kernel(const unsigned *__restrict__ d_pos_slots,
                                         unsigned *__restrict__ d_mtp_pos_slots, unsigned C) {
    const unsigned c = threadIdx.x;
    if (c < C) d_mtp_pos_slots[c] = d_pos_slots[c] - 1U;
}

__global__ void mtp_interleave_verify_ids_kernel(const unsigned *__restrict__ d_tok_slots,
                                                 const unsigned *__restrict__ d_draft_slots,
                                                 unsigned *__restrict__ d_out_ids, unsigned C) {
    const unsigned c = threadIdx.x;
    if (c < C) {
        d_out_ids[c * 2U + 0U] = d_tok_slots[c];
        d_out_ids[c * 2U + 1U] = d_draft_slots[c];
    }
}

__global__ void mtp_concat_norm_batch_kernel(const float *__restrict__ emb_b,
                                             const float *__restrict__ prev_h_b,
                                             const float *__restrict__ enorm,
                                             const float *__restrict__ hnorm,
                                             float *__restrict__ out_b,
                                             unsigned H, float eps, bool h_first) {
    const unsigned tok = blockIdx.x;
    const float *emb = emb_b + size_t(tok) * H;
    const float *prev_h = prev_h_b + size_t(tok) * H;
    float *out = out_b + size_t(tok) * (H * 2U);
    __shared__ float se[8], sh[8];
    const unsigned tid = threadIdx.x, wid = tid >> 5, lane = tid & 31U;
    float sse = 0.f, ssh = 0.f;
    for (unsigned i = tid; i < H; i += blockDim.x) {
        const float ve = emb[i], vh = prev_h[i];
        sse = fmaf(ve, ve, sse);
        ssh = fmaf(vh, vh, ssh);
    }
    sse = warp_sum32(sse);
    ssh = warp_sum32(ssh);
    if (lane == 0) { se[wid] = sse; sh[wid] = ssh; }
    __syncthreads();
    if (tid == 0) {
        float te = 0.f, th = 0.f;
        for (int w = 0; w < 8; ++w) { te += se[w]; th += sh[w]; }
        se[0] = rsqrtf(te / float(H) + eps);
        sh[0] = rsqrtf(th / float(H) + eps);
    }
    __syncthreads();
    const float ie = se[0], ih = sh[0];
    float *oe = h_first ? (out + H) : out;
    float *oh = h_first ? out : (out + H);
    for (unsigned i = tid; i < H; i += blockDim.x) {
        oe[i] = emb[i] * ie * enorm[i];
        oh[i] = prev_h[i] * ih * hnorm[i];
    }
}

__global__ void rmsnorm_rows_kernel(const float *__restrict__ src_b, float *__restrict__ dst_b,
                                    const float *__restrict__ gain, unsigned n, float eps) {
    __shared__ float smem[32];
    const unsigned tok = blockIdx.x;
    const float *src = src_b + size_t(tok) * n;
    float *dst = dst_b + size_t(tok) * n;
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = src[j];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(n) + eps);
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        dst[j] = src[j] * gain[j] * inv;
}

__global__ void mtp_add2_batch_kernel(float *__restrict__ h_b, const float *__restrict__ a_b,
                                      const float *__restrict__ b_b, unsigned n_total) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_total) h_b[i] += a_b[i] + (b_b ? b_b[i] : 0.f);
}

__global__ void map_shortlist_ids_batch_kernel(unsigned *__restrict__ ids,
                                               const unsigned *__restrict__ to_vocab,
                                               unsigned n) {
    const unsigned i = threadIdx.x;
    if (i < n) ids[i] = to_vocab[ids[i]];
}

__global__ void mtp_copy_prev_h_slots_kernel(float *__restrict__ prev_h_slots,
                                             const float *__restrict__ h_verify_b,
                                             const unsigned *__restrict__ d_accept,
                                             unsigned H) {
    const unsigned slot = blockIdx.y;
    const unsigned acc = d_accept[slot] ? 1U : 0U;
    const float *src = h_verify_b + size_t(slot * 2U + acc) * H;
    float *dst = prev_h_slots + size_t(slot) * H;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}
#endif

// Stage 3: Per-(head, tok) RMSNorm over V=64
template <int V>
__global__ void gdp_out_rmsnorm_batch_kernel(const float *__restrict__ y_raw_b,
                                             const float *__restrict__ gain, float *__restrict__ out_b,
                                             unsigned heads, float eps) {
    __shared__ float smem[4];
    const unsigned h = blockIdx.x, tok = blockIdx.y, j = threadIdx.x;
    const unsigned b = h * V + j;
    const float yj = y_raw_b[size_t(tok) * heads * V + b];
    float ss = warp_sum32(yj * yj);
    if ((j & 31U) == 0U) smem[j >> 5] = ss;
    __syncthreads();
    const float tot = smem[0] + smem[1];
    out_b[size_t(tok) * heads * V + b] = yj * gain[b] / sqrtf(tot / float(V) + eps);
}

#ifndef __HIPCC__
// ---------------------------------------------------------------------------
// Chunkwise WY Tensor Core scan for 3-reflection Householder GDP (sm_120a)
// Replaces serial for(tok = 0..T-1) * 3 loop (362 ms -> ~15-25 ms at 8K).
// Chunk size C=16 tokens -> M = R*C = 48 rank-1 steps per chunk.
// ---------------------------------------------------------------------------
namespace gdp_wy {

constexpr int kK = 128;
constexpr int kV = 64;
constexpr int kR = 3;
constexpr int kC = 16;
constexpr int kM = kR * kC;  // 48
constexpr int kW = kK + (kK + kV) * kR;  // 704

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ unsigned load_h2_u32(const __half *p) {
    return *reinterpret_cast<const unsigned *>(p);
}

__device__ __forceinline__ unsigned pack_h2_half(__half lo, __half hi) {
    return unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16U);
}

__device__ __forceinline__ void cp_async16_wy(void *dst, const void *src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_async_commit_wy() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait_wy() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma_f16_acc(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                            unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Parallel WY prep kernel: grid = (heads, num_chunks), block = 256 (8 warps).
// Computes per-(head, chunk): W0[48,128], K_dec[48,128], U[48,64], Q_dec[16,128], P[16,48], eL.
__global__ void gdp_wy_prep_kernel(const float *__restrict__ x_b,
                                   const float *__restrict__ beta_b,
                                   const float *__restrict__ retain_b,
                                   __half *__restrict__ wy_W,
                                   __half *__restrict__ wy_K,
                                   __half *__restrict__ wy_U,
                                   __half *__restrict__ wy_Q,
                                   __half *__restrict__ wy_P,
                                   float *__restrict__ wy_eL,
                                   unsigned heads, unsigned n_tok, unsigned num_chunks) {
    __shared__ __half s_K[kM][136];
    __shared__ __half s_Q[kC][136];
    __shared__ float s_A[kM][kM];
    __shared__ __half s_V[kM][kV];
    __shared__ __half s_T[kM][56];
    __shared__ float s_g[kC];
    __shared__ float s_decay[kC];
    __shared__ float s_inv_decay[kC];
    __shared__ float s_beta[kM];
    __shared__ float s_exp_d[kC][kC];

    const unsigned h = blockIdx.x;
    const unsigned ch = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3U;

    const unsigned tok0 = ch * kC;
    const unsigned c_len = (tok0 < n_tok) ? min(unsigned(kC), n_tok - tok0) : 0U;
    const unsigned m_len = c_len * kR;

    // 1. Cumulative log-decay prefix and step betas
    if (tid == 0) {
        float acc = 0.f;
        for (unsigned s = 0; s < kC; ++s) {
            if (s < c_len) {
                const float ret = retain_b[size_t(tok0 + s) * heads + h];
                acc += logf(fmaxf(ret, 1e-30f));
            }
            s_g[s] = acc;
        }
        wy_eL[size_t(ch) * heads + h] = expf(acc);
    }
    if (tid < kM) {
        const unsigned s = tid / kR;
        const unsigned r = tid - s * kR;
        s_beta[tid] = (s < c_len) ? beta_b[(size_t(tok0 + s) * heads + h) * kR + r] : 0.f;
    }
    __syncthreads();
    const float g_end = s_g[kC - 1];
    // FactorDecay: compute expf(s_g[s]) and expf(-s_g[s]) once (32 expf total vs 256+).
    if (tid < kC) {
        s_decay[tid] = expf(s_g[tid]);
        s_inv_decay[tid] = expf(-s_g[tid]);
    }
    __syncthreads();
    const bool bounded_decay = (g_end >= -60.0f && g_end <= 0.0f);
    // Precompute exact 16x16 decay table expf(s_g[r] - s_g[c]) once (zero expf in 48x48 loop!)
    {
        const unsigned rr = tid >> 4;
        const unsigned cc = tid & 15U;
        if (cc > rr) {
            s_exp_d[rr][cc] = 0.f;
        } else if (cc == rr) {
            s_exp_d[rr][cc] = 1.f;
        } else if (bounded_decay && s_g[rr] >= -60.0f && s_g[rr] <= 0.0f &&
                   s_g[cc] >= -60.0f && s_g[cc] <= 0.0f) {
            s_exp_d[rr][cc] = s_decay[rr] * s_inv_decay[cc];
        } else {
            s_exp_d[rr][cc] = expf(s_g[rr] - s_g[cc]);
        }
    }
    __syncthreads();

    const size_t ch_off_WK = (size_t(ch) * heads + h) * size_t(kM * kK);
    const size_t ch_off_U  = (size_t(ch) * heads + h) * size_t(kM * kV);
    const size_t ch_off_Q  = (size_t(ch) * heads + h) * size_t(kC * kK);
    const size_t ch_off_P  = (size_t(ch) * heads + h) * size_t(kC * kM);

    // 2. Load K_tilde, Q, V_tilde and write K_dec, Q_dec (reusing FactorDecay!)
    const float e_end = s_decay[kC - 1];
    for (unsigned idx = tid; idx < kM * kK; idx += 256U) {
        const unsigned i = idx >> 7;
        const unsigned d = idx & 127U;
        const unsigned s = i / kR;
        const unsigned r = i - s * kR;
        float val = 0.f;
        if (s < c_len) {
            val = x_b[size_t(tok0 + s) * heads * kW + h * kW + (r + 1U) * kK + d];
        }
        s_K[i][d] = __float2half_rn(val);
        const float kdec = (s < c_len) ? val * (bounded_decay ? (e_end * s_inv_decay[s]) : expf(g_end - s_g[s])) : 0.f;
        wy_K[ch_off_WK + idx] = __float2half_rn(kdec);
    }
    for (unsigned idx = tid; idx < kC * kK; idx += 256U) {
        const unsigned s = idx >> 7;
        const unsigned d = idx & 127U;
        float val = 0.f;
        if (s < c_len) {
            val = x_b[size_t(tok0 + s) * heads * kW + h * kW + d];
        }
        s_Q[s][d] = __float2half_rn(val);
        const float qdec = (s < c_len) ? val * s_decay[s] : 0.f;
        wy_Q[ch_off_Q + idx] = __float2half_rn(qdec);
    }
    for (unsigned idx = tid; idx < kM * kV; idx += 256U) {
        const unsigned i = idx >> 6;
        const unsigned v = idx & 63U;
        const unsigned s = i / kR;
        const unsigned r = i - s * kR;
        float val = 0.f;
        if (s < c_len) {
            val = x_b[size_t(tok0 + s) * heads * kW + h * kW + (1U + kR) * kK + r * kV + v] * s_beta[i];
        }
        s_V[i][v] = __float2half_rn(val);
    }
    __syncthreads();

    // 3. Compute A[48][48] (strict lower tri of K_tilde * K_tilde^T) and P[16][48] (Q * K_tilde^T)
    for (unsigned tile_idx = wid; tile_idx < 24U; tile_idx += 8U) {
        const bool is_qk = (tile_idx >= 18U);
        const unsigned local = is_qk ? (tile_idx - 18U) : tile_idx;
        const unsigned mr = is_qk ? 0U : (local / 6U);
        const unsigned nc = is_qk ? local : (local % 6U);
        if (!is_qk && mr * 16U + 15U < nc * 8U) continue;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned ks = 0; ks < kK / 16U; ++ks) {
            const unsigned kb = ks * 16U;
            unsigned a0, a1, a2, a3;
            if (is_qk) {
                a0 = load_h2_u32(&s_Q[g][kb + 2U * t]);
                a1 = load_h2_u32(&s_Q[g + 8U][kb + 2U * t]);
                a2 = load_h2_u32(&s_Q[g][kb + 2U * t + 8U]);
                a3 = load_h2_u32(&s_Q[g + 8U][kb + 2U * t + 8U]);
            } else {
                const unsigned rb = mr * 16U;
                a0 = load_h2_u32(&s_K[rb + g][kb + 2U * t]);
                a1 = load_h2_u32(&s_K[rb + g + 8U][kb + 2U * t]);
                a2 = load_h2_u32(&s_K[rb + g][kb + 2U * t + 8U]);
                a3 = load_h2_u32(&s_K[rb + g + 8U][kb + 2U * t + 8U]);
            }
            const unsigned cb = nc * 8U;
            const unsigned b0 = load_h2_u32(&s_K[cb + g][kb + 2U * t]);
            const unsigned b1 = load_h2_u32(&s_K[cb + g][kb + 2U * t + 8U]);
            mma_f16_acc(acc, a0, a1, a2, a3, b0, b1);
        }
        const unsigned r0 = (is_qk ? 0U : mr * 16U) + g;
        const unsigned c0 = nc * 8U + 2U * t;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const unsigned rr = r0 + 8U * (e >> 1);
            const unsigned cc = c0 + (e & 1);
            if (is_qk) {
                float pval = 0.f;
                if (rr < c_len && cc <= rr * kR + (kR - 1U)) {
                    pval = acc[e] * s_exp_d[rr][cc / kR];
                }
                wy_P[ch_off_P + rr * kM + cc] = __float2half_rn(pval);
            } else {
                float aval = 0.f;
                if (cc < rr && rr < m_len) {
                    aval = acc[e] * s_beta[rr] * s_exp_d[rr / kR][cc / kR];
                }
                s_A[rr][cc] = aval;
            }
        }
    }
    for (unsigned idx = tid; idx < kM * kM; idx += 256U) {
        const unsigned rr = idx / kM;
        const unsigned cc = idx % kM;
        if (cc >= rr) s_A[rr][cc] = 0.f;
    }
    __syncthreads();

    // 4. Invert (I + A) -> T in parallel: 0-barrier, 0-spill warp-register __shfl_sync solver!
    // 8 warps own 6 columns each (8 * 6 = 48); each lane holds row `lane` (lo) and `lane + 32` (hi).
    {
        constexpr unsigned Cols = kM / 8U;  // 6
        const unsigned j0 = Cols * wid;
        float lo[Cols], hi[Cols];
#pragma unroll
        for (unsigned c = 0; c < Cols; ++c) {
            lo[c] = (lane == j0 + c) ? 1.f : 0.f;
            hi[c] = (lane + 32U == j0 + c) ? 1.f : 0.f;
        }
#pragma unroll
        for (unsigned p = 0; p < 32U; ++p) {
            if (p < j0) continue;
            const float a_lo = s_A[lane][p];
            const float a_hi = (lane < 16U) ? s_A[lane + 32U][p] : 0.f;
#pragma unroll
            for (unsigned c = 0; c < Cols; ++c) {
                const float xp = __shfl_sync(0xffffffffU, lo[c], int(p));
                lo[c] = fmaf(-a_lo, xp, lo[c]);
                hi[c] = fmaf(-a_hi, xp, hi[c]);
            }
        }
#pragma unroll
        for (unsigned p = 0; p < 15U; ++p) {
            if (p + 32U < j0) continue;
            const float a_hi = (lane < 16U) ? s_A[lane + 32U][p + 32U] : 0.f;
#pragma unroll
            for (unsigned c = 0; c < Cols; ++c) {
                const float xp = __shfl_sync(0xffffffffU, hi[c], int(p));
                hi[c] = fmaf(-a_hi, xp, hi[c]);
            }
        }
#pragma unroll
        for (unsigned c = 0; c < Cols; ++c) {
            s_T[lane][j0 + c] = __float2half_rn(lo[c]);
            if (lane < 16U) s_T[lane + 32U][j0 + c] = __float2half_rn(hi[c]);
        }
    }
    __syncthreads();

    // 5. Scale s_K[i][d] by beta[i] * expf(G_i) in place for W0 = T * diag(beta * exp(G)) * K_tilde
    for (unsigned idx = tid; idx < kM * kK; idx += 256U) {
        const unsigned i = idx >> 7;
        const unsigned d = idx & 127U;
        const float sc = (i < m_len) ? (s_beta[i] * s_decay[i / kR]) : 0.f;
        s_K[i][d] = __float2half_rn(__half2float(s_K[i][d]) * sc);
    }
    __syncthreads();

    // 6. Compute W0[48][128] = s_T[48][48] * s_K[48][128] (48 tiles of 16x8, 6 per warp)
    for (unsigned tile_idx = wid; tile_idx < 48U; tile_idx += 8U) {
        const unsigned mr = tile_idx >> 4;
        const unsigned nc = tile_idx & 15U;
        const unsigned rb = mr * 16U;
        const unsigned cb = nc * 8U;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned ks = 0; ks < 3U; ++ks) {
            const unsigned kb = ks * 16U;
            const unsigned a0 = pack_h2_half(s_T[rb + g][kb + 2U * t],          s_T[rb + g][kb + 2U * t + 1U]);
            const unsigned a1 = pack_h2_half(s_T[rb + g + 8U][kb + 2U * t],     s_T[rb + g + 8U][kb + 2U * t + 1U]);
            const unsigned a2 = pack_h2_half(s_T[rb + g][kb + 2U * t + 8U],     s_T[rb + g][kb + 2U * t + 9U]);
            const unsigned a3 = pack_h2_half(s_T[rb + g + 8U][kb + 2U * t + 8U], s_T[rb + g + 8U][kb + 2U * t + 9U]);
            const unsigned b0 = pack_h2_half(s_K[kb + 2U * t][cb + g],          s_K[kb + 2U * t + 1U][cb + g]);
            const unsigned b1 = pack_h2_half(s_K[kb + 2U * t + 8U][cb + g],     s_K[kb + 2U * t + 9U][cb + g]);
            mma_f16_acc(acc, a0, a1, a2, a3, b0, b1);
        }
        const unsigned r0 = rb + g;
        const unsigned c0 = cb + 2U * t;
        wy_W[ch_off_WK + r0 * kK + c0]             = __float2half_rn(acc[0]);
        wy_W[ch_off_WK + r0 * kK + c0 + 1U]        = __float2half_rn(acc[1]);
        wy_W[ch_off_WK + (r0 + 8U) * kK + c0]      = __float2half_rn(acc[2]);
        wy_W[ch_off_WK + (r0 + 8U) * kK + c0 + 1U] = __float2half_rn(acc[3]);
    }

    // 7. Compute U[48][64] = s_T[48][48] * s_V[48][64] (24 tiles of 16x8, 3 per warp)
    for (unsigned tile_idx = wid; tile_idx < 24U; tile_idx += 8U) {
        const unsigned mr = tile_idx >> 3;
        const unsigned nc = tile_idx & 7U;
        const unsigned rb = mr * 16U;
        const unsigned cb = nc * 8U;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned ks = 0; ks < 3U; ++ks) {
            const unsigned kb = ks * 16U;
            const unsigned a0 = pack_h2_half(s_T[rb + g][kb + 2U * t],          s_T[rb + g][kb + 2U * t + 1U]);
            const unsigned a1 = pack_h2_half(s_T[rb + g + 8U][kb + 2U * t],     s_T[rb + g + 8U][kb + 2U * t + 1U]);
            const unsigned a2 = pack_h2_half(s_T[rb + g][kb + 2U * t + 8U],     s_T[rb + g][kb + 2U * t + 9U]);
            const unsigned a3 = pack_h2_half(s_T[rb + g + 8U][kb + 2U * t + 8U], s_T[rb + g + 8U][kb + 2U * t + 9U]);
            const unsigned b0 = pack_h2_half(s_V[kb + 2U * t][cb + g],          s_V[kb + 2U * t + 1U][cb + g]);
            const unsigned b1 = pack_h2_half(s_V[kb + 2U * t + 8U][cb + g],     s_V[kb + 2U * t + 9U][cb + g]);
            mma_f16_acc(acc, a0, a1, a2, a3, b0, b1);
        }
        const unsigned r0 = rb + g;
        const unsigned c0 = cb + 2U * t;
        wy_U[ch_off_U + r0 * kV + c0]             = __float2half_rn(acc[0]);
        wy_U[ch_off_U + r0 * kV + c0 + 1U]        = __float2half_rn(acc[1]);
        wy_U[ch_off_U + (r0 + 8U) * kV + c0]      = __float2half_rn(acc[2]);
        wy_U[ch_off_U + (r0 + 8U) * kV + c0 + 1U] = __float2half_rn(acc[3]);
    }
}

// Double-buffered cp.async WY Tensor Core scan kernel: grid = (heads, V/16) = 96 CTAs, block = 128.
// Uses dynamic shared memory (2 stages x ~33 KB + reduction buffers = ~82 KB on sm_120a).
struct ScanStage {
    __half s_W[kM][136];
    __half s_K[kM][136];
    __half s_Q[kC][136];
    __half s_P[kC][kM];
    __half s_U[16][kM];
};

template <typename StateT = float>
__global__ void gdp_wy_scan_kernel(StateT *__restrict__ memory,
                                   const __half *__restrict__ wy_W,
                                   const __half *__restrict__ wy_K,
                                   const __half *__restrict__ wy_U,
                                   const __half *__restrict__ wy_Q,
                                   const __half *__restrict__ wy_P,
                                   const float *__restrict__ wy_eL,
                                   const float *__restrict__ gate_b,
                                   float *__restrict__ y_raw_b,
                                   unsigned heads, unsigned n_tok, unsigned num_chunks) {
    extern __shared__ __align__(16) Byte smem_scan_raw[];
    ScanStage *stages = reinterpret_cast<ScanStage *>(smem_scan_raw);
    __half (*s_D)[kM] = reinterpret_cast<__half (*)[kM]>(stages + 2);
    float (*s_red)[16][kM] = reinterpret_cast<float (*)[16][kM]>(s_D + 16);

    const unsigned h = blockIdx.x;
    const unsigned v_base = blockIdx.y * 16U;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3U;
    const unsigned k_off = wid * 32U;
    const float inv_sqrt_k = 1.f / sqrtf(float(kK));

    // Load S_sub[16][32] into exact m16n8 C-fragment layout (4 tiles x 4 floats)
    float s_reg[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const unsigned c0 = k_off + unsigned(nt) * 8U + 2U * t;
        const size_t r0 = size_t(h) * kV + v_base + g;
        s_reg[nt][0] = memory[r0 * kK + c0];
        s_reg[nt][1] = memory[r0 * kK + c0 + 1U];
        s_reg[nt][2] = memory[(r0 + 8U) * kK + c0];
        s_reg[nt][3] = memory[(r0 + 8U) * kK + c0 + 1U];
    }

    auto issue_stage = [&](unsigned st_idx, unsigned ch) {
        ScanStage &st = stages[st_idx];
        const size_t ch_off_WK = (size_t(ch) * heads + h) * size_t(kM * kK);
        const size_t ch_off_Q  = (size_t(ch) * heads + h) * size_t(kC * kK);
        const size_t ch_off_P  = (size_t(ch) * heads + h) * size_t(kC * kM);
        const uint4 *srcW = reinterpret_cast<const uint4 *>(wy_W + ch_off_WK);
        const uint4 *srcK = reinterpret_cast<const uint4 *>(wy_K + ch_off_WK);
        const uint4 *srcQ = reinterpret_cast<const uint4 *>(wy_Q + ch_off_Q);
        const uint4 *srcP = reinterpret_cast<const uint4 *>(wy_P + ch_off_P);
        for (unsigned idx = tid; idx < kM * (kK / 8); idx += 128U) {
            const unsigned r = idx >> 4;
            const unsigned c8 = (idx & 15U) << 3;
            cp_async16_wy(&st.s_W[r][c8], &srcW[idx]);
            cp_async16_wy(&st.s_K[r][c8], &srcK[idx]);
        }
        for (unsigned idx = tid; idx < kC * (kK / 8); idx += 128U) {
            const unsigned r = idx >> 4;
            const unsigned c8 = (idx & 15U) << 3;
            cp_async16_wy(&st.s_Q[r][c8], &srcQ[idx]);
        }
        for (unsigned idx = tid; idx < kC * (kM / 8); idx += 128U) {
            const unsigned r = idx / (kM / 8);
            const unsigned c8 = (idx % (kM / 8)) << 3;
            cp_async16_wy(&st.s_P[r][c8], &srcP[idx]);
        }
        cp_async_commit_wy();
    };

    if (num_chunks > 0U) issue_stage(0U, 0U);

    for (unsigned ch = 0; ch < num_chunks; ++ch) {
        const unsigned cur = ch & 1U;
        if (ch + 1U < num_chunks) {
            issue_stage(cur ^ 1U, ch + 1U);
            cp_async_wait_wy<1>();
        } else {
            cp_async_wait_wy<0>();
        }
        ScanStage &st = stages[cur];
        // Load U slice cooperatively (only 1.5 KB)
        const size_t ch_off_U = (size_t(ch) * heads + h) * size_t(kM * kV);
        for (unsigned idx = tid; idx < 16U * kM; idx += 128U) {
            const unsigned vl = idx / kM;
            const unsigned m = idx % kM;
            st.s_U[vl][m] = __ldg(&wy_U[ch_off_U + m * kV + v_base + vl]);
        }
        __syncthreads();

        // Pack S_sub[16][32] directly into A fragments (zero shuffle!)
        unsigned sa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            sa[ks][0] = pack_h2(s_reg[2 * ks + 0][0], s_reg[2 * ks + 0][1]);
            sa[ks][1] = pack_h2(s_reg[2 * ks + 0][2], s_reg[2 * ks + 0][3]);
            sa[ks][2] = pack_h2(s_reg[2 * ks + 1][0], s_reg[2 * ks + 1][1]);
            sa[ks][3] = pack_h2(s_reg[2 * ks + 1][2], s_reg[2 * ks + 1][3]);
        }

        // X_sub[16][48] = S_sub[16][32] * W_sub[48][32]^T (32-bit packed loads!)
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
            float x_acc[4] = {0.f, 0.f, 0.f, 0.f};
            const unsigned mr = unsigned(nt) * 8U;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const unsigned kb = k_off + unsigned(ks) * 16U;
                const unsigned b0 = load_h2_u32(&st.s_W[mr + g][kb + 2U * t]);
                const unsigned b1 = load_h2_u32(&st.s_W[mr + g][kb + 2U * t + 8U]);
                mma_f16_acc(x_acc, sa[ks][0], sa[ks][1], sa[ks][2], sa[ks][3], b0, b1);
            }
            const unsigned c0 = mr + 2U * t;
            s_red[wid][g][c0]           = x_acc[0];
            s_red[wid][g][c0 + 1U]      = x_acc[1];
            s_red[wid][g + 8U][c0]      = x_acc[2];
            s_red[wid][g + 8U][c0 + 1U] = x_acc[3];
        }

        // Y_sub[16][16] = S_sub[16][32] * Q_sub[16][32]^T
        float y_acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            y_acc[nt][0] = y_acc[nt][1] = y_acc[nt][2] = y_acc[nt][3] = 0.f;
            const unsigned mr = unsigned(nt) * 8U;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const unsigned kb = k_off + unsigned(ks) * 16U;
                const unsigned b0 = load_h2_u32(&st.s_Q[mr + g][kb + 2U * t]);
                const unsigned b1 = load_h2_u32(&st.s_Q[mr + g][kb + 2U * t + 8U]);
                mma_f16_acc(y_acc[nt], sa[ks][0], sa[ks][1], sa[ks][2], sa[ks][3], b0, b1);
            }
        }
        __syncthreads();

        // Reduce X across 4 warps -> s_D = U - X
        for (unsigned idx = tid; idx < 16U * kM; idx += 128U) {
            const unsigned vl = idx / kM;
            const unsigned m = idx % kM;
            const float xsum = s_red[0][vl][m] + s_red[1][vl][m] + s_red[2][vl][m] + s_red[3][vl][m];
            s_D[vl][m] = __float2half_rn(__half2float(st.s_U[vl][m]) - xsum);
        }
        __syncthreads();

        // Write Y_sub into dead s_red[wid][0..15][0..15]
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const unsigned c0 = unsigned(nt) * 8U + 2U * t;
            s_red[wid][g][c0]           = y_acc[nt][0];
            s_red[wid][g][c0 + 1U]      = y_acc[nt][1];
            s_red[wid][g + 8U][c0]      = y_acc[nt][2];
            s_red[wid][g + 8U][c0 + 1U] = y_acc[nt][3];
        }

        // Update state S_sub = eL * S_sub + s_D[16][48] * s_K[48][32] (warp-private!)
        const float eL = wy_eL[size_t(ch) * heads + h];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] *= eL;
            s_reg[nt][1] *= eL;
            s_reg[nt][2] *= eL;
            s_reg[nt][3] *= eL;
        }
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const unsigned kb = unsigned(ks) * 16U;
            const unsigned da0 = load_h2_u32(&s_D[g][kb + 2U * t]);
            const unsigned da1 = load_h2_u32(&s_D[g + 8U][kb + 2U * t]);
            const unsigned da2 = load_h2_u32(&s_D[g][kb + 2U * t + 8U]);
            const unsigned da3 = load_h2_u32(&s_D[g + 8U][kb + 2U * t + 8U]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const unsigned kc = k_off + unsigned(nt) * 8U + g;
                const unsigned b0 = pack_h2_half(st.s_K[kb + 2U * t][kc],      st.s_K[kb + 2U * t + 1U][kc]);
                const unsigned b1 = pack_h2_half(st.s_K[kb + 2U * t + 8U][kc], st.s_K[kb + 2U * t + 9U][kc]);
                mma_f16_acc(s_reg[nt], da0, da1, da2, da3, b0, b1);
            }
        }
        __syncthreads();

        // Finalize Y = Y_prev + D * P^T using mma.sync.aligned.m16n8k16
        if (wid < 2U) {
            const unsigned nt = wid;
            const unsigned c0 = nt * 8U + 2U * t;
            float y_tot[4];
            y_tot[0] = s_red[0][g][c0]           + s_red[1][g][c0]           + s_red[2][g][c0]           + s_red[3][g][c0];
            y_tot[1] = s_red[0][g][c0 + 1U]      + s_red[1][g][c0 + 1U]      + s_red[2][g][c0 + 1U]      + s_red[3][g][c0 + 1U];
            y_tot[2] = s_red[0][g + 8U][c0]      + s_red[1][g + 8U][c0]      + s_red[2][g + 8U][c0]      + s_red[3][g + 8U][c0];
            y_tot[3] = s_red[0][g + 8U][c0 + 1U] + s_red[1][g + 8U][c0 + 1U] + s_red[2][g + 8U][c0 + 1U] + s_red[3][g + 8U][c0 + 1U];
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const unsigned kb = unsigned(ks) * 16U;
                const unsigned da0 = load_h2_u32(&s_D[g][kb + 2U * t]);
                const unsigned da1 = load_h2_u32(&s_D[g + 8U][kb + 2U * t]);
                const unsigned da2 = load_h2_u32(&s_D[g][kb + 2U * t + 8U]);
                const unsigned da3 = load_h2_u32(&s_D[g + 8U][kb + 2U * t + 8U]);
                const unsigned pr = nt * 8U + g;
                const unsigned b0 = load_h2_u32(&st.s_P[pr][kb + 2U * t]);
                const unsigned b1 = load_h2_u32(&st.s_P[pr][kb + 2U * t + 8U]);
                mma_f16_acc(y_tot, da0, da1, da2, da3, b0, b1);
            }
            const unsigned tok0 = ch * kC;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const unsigned vl = g + 8U * (e >> 1);
                const unsigned tc = nt * 8U + 2U * t + (e & 1);
                const unsigned tok = tok0 + tc;
                if (tok < n_tok) {
                    const unsigned v = v_base + vl;
                    const float gv = gate_b[size_t(tok) * heads * kV + h * kV + v];
                    y_raw_b[size_t(tok) * heads * kV + h * kV + v] = y_tot[e] * inv_sqrt_k * (gv / (1.f + __expf(-gv)));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const unsigned c0 = k_off + unsigned(nt) * 8U + 2U * t;
        const size_t r0 = size_t(h) * kV + v_base + g;
        memory[r0 * kK + c0]             = s_reg[nt][0];
        memory[r0 * kK + c0 + 1U]        = s_reg[nt][1];
        memory[(r0 + 8U) * kK + c0]      = s_reg[nt][2];
        memory[(r0 + 8U) * kK + c0 + 1U] = s_reg[nt][3];
    }
}

template <typename StateT = float>
inline void launch_wy_scan(StateT *memory, const __half *wy_W, const __half *wy_K, const __half *wy_U,
                           const __half *wy_Q, const __half *wy_P, const float *wy_eL,
                           const float *gate_b, float *y_raw_b,
                           unsigned heads, unsigned n_tok, unsigned num_chunks, cudaStream_t stream) {
    constexpr size_t SmemBytes = 2ULL * sizeof(ScanStage) + 16ULL * kM * sizeof(__half) + 4ULL * 16ULL * kM * sizeof(float);
    static bool attr_set = false;
    if (!attr_set) {
        gpu::check(cudaFuncSetAttribute(gdp_wy_scan_kernel<StateT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(SmemBytes)));
        attr_set = true;
    }
    gdp_wy_scan_kernel<StateT><<<dim3(heads, 64 / 16), 128, SmemBytes, stream>>>(
        memory, wy_W, wy_K, wy_U, wy_Q, wy_P, wy_eL, gate_b, y_raw_b, heads, n_tok, num_chunks);
}

}  // namespace gdp_wy
#endif  // __HIPCC__

// ---------------------------------------------------------------------------
// 100% GPU-Resident E4M3 Attention Cache (device-pointer d_pos0 graph-safe!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float d_group_scale_128(const float *x, unsigned len, unsigned lane) {
    float peak = 0.f;
    for (unsigned j = lane; j < len; j += 32U) peak = fmaxf(peak, fabsf(x[j]));
    peak = warp_bcast32(warp_max32(peak), 0);
    return (peak == 0.f) ? 1.f : exp2f(ceilf(log2f(fmaxf(peak / 448.f, 0x1p-126f))));
}

__global__ void attn_cache_append_batch_dev_kernel(Byte *__restrict__ kv, float *__restrict__ kv_scales,
                                                   Byte *__restrict__ idx, float *__restrict__ idx_scales,
                                                   const float *__restrict__ k_b, const float *__restrict__ v_b,
                                                   const float *__restrict__ idx_k_b,
                                                   const unsigned *__restrict__ d_pos0, unsigned d, unsigned m) {
    const unsigned tok = blockIdx.x, pos = *d_pos0 + tok;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7, m_groups = (m + 127U) >> 7;
    const float *k = k_b + size_t(tok) * d, *v = v_b + size_t(tok) * d, *ik = idx_k_b + size_t(tok) * m;
    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = d_group_scale_128(k + off, len, lane);
            if (lane == 0) kv_scales[size_t(pos) * 2 * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) kv[size_t(pos) * 2 * d + off + j] = sf::e4m3_encode(k[off + j] / sc);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = d_group_scale_128(v + off, len, lane);
            if (lane == 0) kv_scales[(size_t(pos) * 2 + 1) * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) kv[(size_t(pos) * 2 + 1) * d + off + j] = sf::e4m3_encode(v[off + j] / sc);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, m - off);
            const float sc = d_group_scale_128(ik + off, len, lane);
            if (lane == 0) idx_scales[size_t(pos) * m_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) idx[size_t(pos) * m + off + j] = sf::e4m3_encode(ik[off + j] / sc);
        }
    }
}

// Tiled MQA online-softmax prefill attention (d == 256, kv_heads == 1, attn_heads == 16):
// All 16 heads x BT=4 tokens (64 queries) share the SAME K/V tile loaded cooperatively into smem!
// 64x less global KV memory traffic & 64x fewer E4M3 dequants vs per-head scanning (2x fewer than BT=2).
// Grid: (1, ceil(T / 4)), Block: 512 (16 warps, 1 head per warp, 4 tokens per warp).
__global__ void attn_prefill_dense_mqa_tiled_kernel(const Byte *__restrict__ kv,
                                                    const float *__restrict__ kv_scales,
                                                    const float *__restrict__ q_b,
                                                    float *__restrict__ out_b,
                                                    const unsigned *__restrict__ d_pos0,
                                                    unsigned T, unsigned attn_heads) {
    constexpr unsigned D = 256, D_GROUPS = 2, BK = 16, BT = 4;
    __shared__ float s_k[BK][D];
    __shared__ float s_v[BK][D];

    const unsigned tok0 = blockIdx.y * BT, tid = threadIdx.x;
    const unsigned h = tid >> 5, lane = tid & 31U;
    const unsigned pos0 = *d_pos0;
    const unsigned t_cnt = (tok0 < T) ? min(BT, T - tok0) : 0U;
    if (t_cnt == 0U) return;
    const unsigned n0 = pos0 + tok0 + 1U;
    const unsigned n_max = n0 + (t_cnt - 1U);
    const float inv_sqrt_d = rsqrtf(float(D));

    float qv[BT][8], ov[BT][8]{};
    float m[BT], l[BT];
#pragma unroll
    for (unsigned b = 0; b < BT; ++b) {
        m[b] = -sf::u2f(0x7f800000U);
        l[b] = 0.f;
        const bool valid = (b < t_cnt);
        const float *qb = q_b + size_t(tok0 + (valid ? b : 0U)) * attn_heads * D + h * D;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            qv[b][k] = valid ? qb[lane + k * 32U] : 0.f;
        }
    }

    for (unsigned t0 = 0; t0 < n_max; t0 += BK) {
        const unsigned cnt = min(BK, n_max - t0);
        // 512 threads load & dequantize cnt rows of K and V into shared memory
        for (unsigned idx = tid; idx < cnt * D; idx += 512U) {
            const unsigned r = idx >> 8;
            const unsigned col = idx & 255U;
            const unsigned t = t0 + r;
            const unsigned grp = col >> 7;
            const float k_sc = __ldg(kv_scales + size_t(t) * 2U * D_GROUPS + grp);
            const float v_sc = __ldg(kv_scales + (size_t(t) * 2U + 1U) * D_GROUPS + grp);
            s_k[r][col] = sf::e4m3(__ldg(kv + size_t(t) * 2U * D + col)) * k_sc;
            s_v[r][col] = sf::e4m3(__ldg(kv + (size_t(t) * 2U + 1U) * D + col)) * v_sc;
        }
        __syncthreads();
        const unsigned cnt0 = (t0 < n0) ? min(BK, n0 - t0) : 0U;
        if (cnt0 == BK && t_cnt == BT) {
            // Fast branchless full non-causal tile (~99% of iterations!)
#pragma unroll 4
            for (unsigned r = 0; r < BK; ++r) {
                float dot[BT]{};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float kv_val = s_k[r][lane + k * 32U];
#pragma unroll
                    for (unsigned b = 0; b < BT; ++b) dot[b] = fmaf(qv[b][k], kv_val, dot[b]);
                }
                float a[BT], bsc[BT];
#pragma unroll
                for (unsigned b = 0; b < BT; ++b) {
                    const float sc = warp_allreduce_sum32(dot[b]) * inv_sqrt_d;
                    const float nm = fmaxf(m[b], sc);
                    a[b] = __expf(m[b] - nm);
                    bsc[b] = __expf(sc - nm);
                    l[b] = l[b] * a[b] + bsc[b];
                    m[b] = nm;
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float vv = s_v[r][lane + k * 32U];
#pragma unroll
                    for (unsigned b = 0; b < BT; ++b) ov[b][k] = fmaf(ov[b][k], a[b], bsc[b] * vv);
                }
            }
        } else {
            for (unsigned r = 0; r < cnt; ++r) {
                float dot[BT]{};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float kv_val = s_k[r][lane + k * 32U];
#pragma unroll
                    for (unsigned b = 0; b < BT; ++b) dot[b] = fmaf(qv[b][k], kv_val, dot[b]);
                }
#pragma unroll
                for (unsigned b = 0; b < BT; ++b) {
                    const float sc = warp_allreduce_sum32(dot[b]) * inv_sqrt_d;
                    if (b < t_cnt && (t0 + r) < (n0 + b)) {
                        const float nm = fmaxf(m[b], sc);
                        const float ab = __expf(m[b] - nm), bb = __expf(sc - nm);
#pragma unroll
                        for (int k = 0; k < 8; ++k) ov[b][k] = fmaf(ov[b][k], ab, bb * s_v[r][lane + k * 32U]);
                        l[b] = l[b] * ab + bb;
                        m[b] = nm;
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned b = 0; b < BT; ++b) {
        if (b < t_cnt) {
            float *ob = out_b + size_t(tok0 + b) * attn_heads * D + h * D;
            const float inv_l = 1.f / l[b];
#pragma unroll
            for (int k = 0; k < 8; ++k) ob[lane + k * 32U] = ov[b][k] * inv_l;
        }
    }
}

#ifndef __HIPCC__
// ---------------------------------------------------------------------------
// Blackwell (sm_120a) Tensor Core MQA FlashAttention for D=256, attn_heads=16, kv_heads=1.
// Tricks:
//   - M=16 in mma.sync.aligned.m16n8k16 = ALL 16 attention heads of 1 token!
//     -> ZERO causal masking divergence within a warp!
//   - 8 warps/CTA = BT=8 tokens x 16 heads = 128 queries sharing ONE s_K/s_V tile!
//   - Bc=32 wide online softmax in base-2 (ex2.approx.ftz.f32): 32x fewer O rescales!
//   - ldmatrix.sync.aligned.m8n8.x4(.trans) + conflict-free Stride=264.
// ---------------------------------------------------------------------------
namespace attn_mqa_fa {

__device__ __forceinline__ float ex2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned pack_f16(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ unsigned e4m3x2_to_f16x2_scaled(unsigned short e2, __half2 sc2) {
    unsigned h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
    __half2 res = __hmul2(*reinterpret_cast<const __half2 *>(&h2), sc2);
    return *reinterpret_cast<const unsigned *>(&res);
}

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void *p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldsm_x4_trans(unsigned (&r)[4], const void *p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mma_f16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <unsigned BT = 8, unsigned Bc = 32>
__global__ void __launch_bounds__(BT * 32, 1)
attn_prefill_dense_mqa_fa_sm120_kernel(const Byte *__restrict__ kv,
                                       const float *__restrict__ kv_scales,
                                       const float *__restrict__ q_b,
                                       float *__restrict__ out_b,
                                       const unsigned *__restrict__ d_pos0,
                                       unsigned T, unsigned attn_heads) {
    constexpr unsigned D = 256U;
    constexpr unsigned D_GROUPS = 2U;
    constexpr unsigned Stride = 264U;
    constexpr unsigned Threads = BT * 32U;
    constexpr unsigned KcTiles = Bc / 8U;
    constexpr unsigned KcSub = Bc / 16U;
    constexpr float kScaleLog2 = 0.0625f * 1.44269504089f;

    extern __shared__ __align__(16) __half smem_raw[];
    constexpr size_t StageElems = 2ULL * Bc * Stride;
    auto k_buf = [&](unsigned st) -> __half * { return smem_raw + st * StageElems; };
    auto v_buf = [&](unsigned st) -> __half * { return smem_raw + st * StageElems + size_t(Bc) * Stride; };

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3U;
    const unsigned m = lane >> 3;
    const unsigned r_ld = lane & 7U;

    const unsigned tok0 = blockIdx.y * BT;
    if (tok0 >= T) return;
    const unsigned pos0 = *d_pos0;
    const unsigned tok = tok0 + wid;
    const bool tok_valid = (tok < T);
    const unsigned t_cnt = min(BT, T - tok0);
    const unsigned n_max = pos0 + tok0 + t_cnt;
    const unsigned n_tok = pos0 + tok + 1U;
    const unsigned num_tiles = (n_max + Bc - 1U) / Bc;

    unsigned qa[16][4];
    const float *q_tok = q_b + size_t(tok_valid ? tok : tok0) * attn_heads * D;
    #pragma unroll
    for (unsigned ks = 0; ks < 16U; ++ks) {
        #pragma unroll
        for (unsigned i = 0; i < 4U; ++i) {
            const unsigned head = g + 8U * (i & 1U);
            const unsigned d = 16U * ks + 8U * (i >> 1) + 2U * t;
            const float *xp = q_tok + size_t(head) * D + d;
            qa[ks][i] = tok_valid ? pack_f16(xp[0], xp[1]) : 0U;
        }
    }

    float o[32][4]{};
    float peak[2] = {-1e30f, -1e30f};
    float den[2] = {0.f, 0.f};

    const unsigned k_row_off = (m >> 1) * 8U + r_ld;
    const unsigned k_col_off = (m & 1U) * 8U;
    const unsigned v_row_off = (m & 1U) * 8U + r_ld;
    const unsigned v_col_off = (m >> 1) * 8U;

    auto fill_stage = [&](unsigned st, unsigned t0) {
        const unsigned cnt = min(Bc, n_max - t0);
        __half *ks = k_buf(st);
        __half *vs = v_buf(st);
        for (unsigned idx = tid; idx < Bc * 32U; idx += Threads) {
            const unsigned r = idx >> 5;
            const unsigned chunk = idx & 31U;
            const bool is_v = (chunk >= 16U);
            const unsigned col = (chunk & 15U) * 16U;
            __half *dst = (is_v ? vs : ks) + size_t(r) * Stride + col;
            if (r < cnt) {
                const unsigned kt = t0 + r;
                const unsigned grp = col >> 7;
                const float sc = __ldg(kv_scales + (size_t(kt) * 2U + (is_v ? 1U : 0U)) * D_GROUPS + grp);
                const __half2 sc2 = __float2half2_rn(sc);
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(
                    kv + (size_t(kt) * 2U + (is_v ? 1U : 0U)) * D + col));
                const unsigned short *e2 = reinterpret_cast<const unsigned short *>(&raw);
                unsigned *dh = reinterpret_cast<unsigned *>(dst);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dh[j] = e4m3x2_to_f16x2_scaled(e2[j], sc2);
                }
            } else {
                uint4 z = make_uint4(0U, 0U, 0U, 0U);
                reinterpret_cast<uint4 *>(dst)[0] = z;
                reinterpret_cast<uint4 *>(dst)[1] = z;
            }
        }
    };

    if (num_tiles > 0U) fill_stage(0U, 0U);
    __syncthreads();

    for (unsigned step = 0U; step < num_tiles; ++step) {
        const unsigned t0 = step * Bc;
        const unsigned cur_st = step & 1U;
        const __half *s_K = k_buf(cur_st);
        const __half *s_V = v_buf(cur_st);

        // 1. Dequant next tile into alternate stage buffer? No — interleave after sync using 1 barrier/tile!
        if (tok_valid && t0 < n_tok) {
            float s[KcTiles][4]{};
            #pragma unroll
            for (unsigned ks = 0; ks < 16U; ++ks) {
                #pragma unroll
                for (unsigned sub = 0; sub < KcSub; ++sub) {
                    unsigned b[4];
                    const __half *kp = s_K + size_t(sub * 16U + k_row_off) * Stride + ks * 16U + k_col_off;
                    ldsm_x4(b, kp);
                    mma_f16(s[2U * sub + 0U], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b[0], b[1]);
                    mma_f16(s[2U * sub + 1U], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b[2], b[3]);
                }
            }

            const bool full_valid = (t0 + Bc <= n_tok);
            float n0, n1;
            if (full_valid) {
                float mx0 = s[0][0], mx1 = s[0][2];
                #pragma unroll
                for (unsigned j = 0; j < KcTiles; ++j) {
                    mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
                    mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 2));
                mx0 *= kScaleLog2;
                mx1 *= kScaleLog2;

                n0 = fmaxf(peak[0], mx0);
                n1 = fmaxf(peak[1], mx1);
                const float al0 = ex2_fast(peak[0] - n0);
                const float al1 = ex2_fast(peak[1] - n1);
                peak[0] = n0; peak[1] = n1;
                den[0] *= al0; den[1] *= al1;
                #pragma unroll
                for (unsigned i = 0; i < 32U; ++i) {
                    o[i][0] *= al0; o[i][1] *= al0;
                    o[i][2] *= al1; o[i][3] *= al1;
                }

                float ps0 = 0.f, ps1 = 0.f;
                #pragma unroll
                for (unsigned sub = 0; sub < KcSub; ++sub) {
                    const float p00 = ex2_fast(fmaf(s[2U * sub + 0U][0], kScaleLog2, -n0));
                    const float p01 = ex2_fast(fmaf(s[2U * sub + 0U][1], kScaleLog2, -n0));
                    const float p02 = ex2_fast(fmaf(s[2U * sub + 0U][2], kScaleLog2, -n1));
                    const float p03 = ex2_fast(fmaf(s[2U * sub + 0U][3], kScaleLog2, -n1));
                    const float p10 = ex2_fast(fmaf(s[2U * sub + 1U][0], kScaleLog2, -n0));
                    const float p11 = ex2_fast(fmaf(s[2U * sub + 1U][1], kScaleLog2, -n0));
                    const float p12 = ex2_fast(fmaf(s[2U * sub + 1U][2], kScaleLog2, -n1));
                    const float p13 = ex2_fast(fmaf(s[2U * sub + 1U][3], kScaleLog2, -n1));
                    ps0 += (p00 + p01) + (p10 + p11);
                    ps1 += (p02 + p03) + (p12 + p13);
                    const unsigned pa0 = pack_f16(p00, p01);
                    const unsigned pa1 = pack_f16(p02, p03);
                    const unsigned pa2 = pack_f16(p10, p11);
                    const unsigned pa3 = pack_f16(p12, p13);
                    const __half *vp = s_V + size_t(sub * 16U + v_row_off) * Stride + v_col_off;
                    #pragma unroll
                    for (unsigned i = 0; i < 16U; ++i) {
                        unsigned b[4];
                        ldsm_x4_trans(b, vp + i * 16U);
                        mma_f16(o[2U * i + 0U], pa0, pa1, pa2, pa3, b[0], b[1]);
                        mma_f16(o[2U * i + 1U], pa0, pa1, pa2, pa3, b[2], b[3]);
                    }
                }
                den[0] += ps0;
                den[1] += ps1;
            } else {
                const float ninf = __uint_as_float(0xff800000U);
                float mx0 = ninf, mx1 = ninf;
                #pragma unroll
                for (unsigned j = 0; j < KcTiles; ++j) {
                    const unsigned k0 = t0 + 8U * j + 2U * t;
                    const unsigned k1 = k0 + 1U;
                    const bool v0 = (k0 < n_tok);
                    const bool v1 = (k1 < n_tok);
                    s[j][0] = v0 ? s[j][0] * kScaleLog2 : ninf;
                    s[j][1] = v1 ? s[j][1] * kScaleLog2 : ninf;
                    s[j][2] = v0 ? s[j][2] * kScaleLog2 : ninf;
                    s[j][3] = v1 ? s[j][3] * kScaleLog2 : ninf;
                    mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
                    mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 2));

                n0 = fmaxf(peak[0], mx0);
                n1 = fmaxf(peak[1], mx1);
                const float al0 = ex2_fast(peak[0] - n0);
                const float al1 = ex2_fast(peak[1] - n1);
                peak[0] = n0; peak[1] = n1;
                den[0] *= al0; den[1] *= al1;
                #pragma unroll
                for (unsigned i = 0; i < 32U; ++i) {
                    o[i][0] *= al0; o[i][1] *= al0;
                    o[i][2] *= al1; o[i][3] *= al1;
                }

                float ps0 = 0.f, ps1 = 0.f;
                #pragma unroll
                for (unsigned sub = 0; sub < KcSub; ++sub) {
                    const float p00 = ex2_fast(s[2U * sub + 0U][0] - n0);
                    const float p01 = ex2_fast(s[2U * sub + 0U][1] - n0);
                    const float p02 = ex2_fast(s[2U * sub + 0U][2] - n1);
                    const float p03 = ex2_fast(s[2U * sub + 0U][3] - n1);
                    const float p10 = ex2_fast(s[2U * sub + 1U][0] - n0);
                    const float p11 = ex2_fast(s[2U * sub + 1U][1] - n0);
                    const float p12 = ex2_fast(s[2U * sub + 1U][2] - n1);
                    const float p13 = ex2_fast(s[2U * sub + 1U][3] - n1);
                    ps0 += (p00 + p01) + (p10 + p11);
                    ps1 += (p02 + p03) + (p12 + p13);
                    const unsigned pa0 = pack_f16(p00, p01);
                    const unsigned pa1 = pack_f16(p02, p03);
                    const unsigned pa2 = pack_f16(p10, p11);
                    const unsigned pa3 = pack_f16(p12, p13);
                    const __half *vp = s_V + size_t(sub * 16U + v_row_off) * Stride + v_col_off;
                    #pragma unroll
                    for (unsigned i = 0; i < 16U; ++i) {
                        unsigned b[4];
                        ldsm_x4_trans(b, vp + i * 16U);
                        mma_f16(o[2U * i + 0U], pa0, pa1, pa2, pa3, b[0], b[1]);
                        mma_f16(o[2U * i + 1U], pa0, pa1, pa2, pa3, b[2], b[3]);
                    }
                }
                den[0] += ps0;
                den[1] += ps1;
            }
        }
        if (step + 1U < num_tiles) {
            fill_stage(cur_st ^ 1U, t0 + Bc);
            __syncthreads();
        }
    }

    if (tok_valid) {
        #pragma unroll
        for (unsigned u = 0; u < 2U; ++u) {
            float sum = den[u];
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            const float inv_sum = 1.f / sum;
            const unsigned head = g + 8U * u;
            float *ob = out_b + (size_t(tok) * attn_heads + head) * D;
            #pragma unroll
            for (unsigned i = 0; i < 32U; ++i) {
                const unsigned col = 8U * i + 2U * t;
                ob[col]      = o[i][2U * u + 0U] * inv_sum;
                ob[col + 1U] = o[i][2U * u + 1U] * inv_sum;
            }
        }
    }
}

inline void launch_mqa_fa_sm120(const Byte *kv, const float *kv_scales, const float *q_b, float *out_b,
                                const unsigned *d_pos0, unsigned T, unsigned attn_heads, cudaStream_t stream) {
    constexpr unsigned BT = 8U;
    constexpr unsigned Bc = 32U;
    constexpr unsigned Stride = 264U;
    constexpr size_t SmemBytes = 4ULL * Bc * Stride * sizeof(__half);  // 67,584 B (2-stage double buffer)
    static bool smem_set = false;
    if (!smem_set) {
        gpu::check(cudaFuncSetAttribute(attn_prefill_dense_mqa_fa_sm120_kernel<BT, Bc>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmemBytes)));
        smem_set = true;
    }
    attn_prefill_dense_mqa_fa_sm120_kernel<BT, Bc><<<dim3(1, (T + BT - 1U) / BT), BT * 32U, SmemBytes, stream>>>(
        kv, kv_scales, q_b, out_b, d_pos0, T, attn_heads);
}

}  // namespace attn_mqa_fa
#endif  // __HIPCC__

// Warp-parallel online-softmax attention: 8 warps process 8 KV tokens simultaneously with ZERO
// inner-loop __syncthreads(), then merge (m, l, o) across warps ONCE at the end!
// Specialized fast path for d == 256 (8 floats per lane).
__global__ void attn_prefill_dense_batch_dev_kernel(const Byte *__restrict__ kv, const float *__restrict__ kv_scales,
                                                    const float *__restrict__ q_b, float *__restrict__ out_b,
                                                    const unsigned *__restrict__ d_pos0, unsigned attn_heads,
                                                    unsigned d) {
    const unsigned h = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const unsigned wid = tid >> 5, lane = tid & 31U;
    const unsigned n = *d_pos0 + tok + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;
    const float *q = q_b + size_t(tok) * attn_heads * d + h * d;
    float *out = out_b + size_t(tok) * attn_heads * d + h * d;

    if (d == 256U) {
        strix::attn_core::split_decode::online_e4m3_256<false>(kv, kv_scales, q, out, 0U, n, inv_sqrt_d);
        return;
    }

    // Generic fallback for d != 256
    extern __shared__ float smem[];
    if (tid < d) smem[tid] = q[tid];
    __syncthreads();
    float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f, o_acc = 0.f;
    __shared__ float s_dot[32];
    const float q_j = (tid < d) ? smem[tid] : 0.f;
    for (unsigned t = 0; t < n; ++t) {
        const Byte *k_row = kv + size_t(t) * 2 * d;
        const float *k_sc = kv_scales + size_t(t) * 2 * d_groups;
        const float k_val = (tid < d) ? sf::e4m3(k_row[tid]) * k_sc[tid >> 7] : 0.f;
        const float partial = warp_sum32(q_j * k_val);
        if (lane == 0) s_dot[wid] = partial;
        __syncthreads();
        if (wid == 0) {
            const unsigned n_warps = (blockDim.x + 31U) >> 5;
            float val = (lane < n_warps) ? s_dot[lane] : 0.f;
            val = warp_sum32(val) * inv_sqrt_d;
            if (lane == 0) s_dot[0] = val;
        }
        __syncthreads();
        const float score = s_dot[0];
        if (tid < d) {
            const Byte *v_row = kv + (size_t(t) * 2 + 1) * d;
            const float *v_sc = kv_scales + (size_t(t) * 2 + 1) * d_groups;
            const float v_val = sf::e4m3(v_row[tid]) * v_sc[tid >> 7];
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float beta = expf(score - new_max);
            o_acc = o_acc * alpha + beta * v_val;
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
        }
    }
    if (tid < d) out[tid] = o_acc / l_sum;
}

struct DeviceAttnCache {
    unsigned capacity, d, m, top;
    gpu::Buffer<Byte> kv, index;
    gpu::Buffer<float> kv_scales, index_scales;
    DeviceAttnCache(unsigned cap, unsigned dim, unsigned idx_dim, unsigned top_k)
        : capacity(cap), d(dim), m(idx_dim), top(top_k),
          kv(size_t(cap) * 2 * dim), index(idx_dim ? size_t(cap) * idx_dim : 1),
          kv_scales(size_t(cap) * 2 * ((dim + 127U) >> 7)),
          index_scales(idx_dim ? size_t(cap) * ((idx_dim + 127U) >> 7) : 1) {}
    void step_device(const float *q, const float *k, const float *v, const float *idx_k, float *out,
                     unsigned attn_heads, const unsigned *d_pos, STRIX_GN_API(Stream_t) stream,
                     unsigned idx_m = 0xffffffffU) {
        const unsigned eff_m = (idx_m == 0xffffffffU) ? m : idx_m;
        attn_cache_append_batch_dev_kernel<<<1, 96, 0, stream>>>(kv.p, kv_scales.p, index.p, index_scales.p,
                                                                 k, v, idx_k, d_pos, d, eff_m);
        attn_prefill_dense_batch_dev_kernel<<<dim3(attn_heads, 1), 256, d * sizeof(float), stream>>>(
            kv.p, kv_scales.p, q, out, d_pos, attn_heads, d);
    }
};

#ifndef __HIPCC__
__global__ void attn_cache_append_multislot_verify2_dev_kernel(Byte *__restrict__ kv_all,
                                                               float *__restrict__ kv_scales_all,
                                                               Byte *__restrict__ idx_all,
                                                               float *__restrict__ idx_scales_all,
                                                               const float *__restrict__ k_b,
                                                               const float *__restrict__ v_b,
                                                               const float *__restrict__ idx_k_b,
                                                               const unsigned *__restrict__ d_pos_slots,
                                                               unsigned d, unsigned m,
                                                               size_t kv_stride, size_t kv_sc_stride,
                                                               size_t idx_stride, size_t idx_sc_stride) {
    const unsigned tok = blockIdx.x, slot = tok >> 1U, sub = tok & 1U;
    const unsigned pos = d_pos_slots[slot] + sub;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7, m_groups = (m + 127U) >> 7;
    Byte *kv = kv_all + size_t(slot) * kv_stride;
    float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    Byte *idx = idx_all + size_t(slot) * idx_stride;
    float *idx_scales = idx_scales_all + size_t(slot) * idx_sc_stride;
    const float *k = k_b + size_t(tok) * d, *v = v_b + size_t(tok) * d, *ik = idx_k_b + size_t(tok) * m;
    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = d_group_scale_128(k + off, len, lane);
            if (lane == 0) kv_scales[size_t(pos) * 2 * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) kv[size_t(pos) * 2 * d + off + j] = sf::e4m3_encode(k[off + j] / sc);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = d_group_scale_128(v + off, len, lane);
            if (lane == 0) kv_scales[(size_t(pos) * 2 + 1) * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) kv[(size_t(pos) * 2 + 1) * d + off + j] = sf::e4m3_encode(v[off + j] / sc);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, m - off);
            const float sc = d_group_scale_128(ik + off, len, lane);
            if (lane == 0) idx_scales[size_t(pos) * m_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) idx[size_t(pos) * m + off + j] = sf::e4m3_encode(ik[off + j] / sc);
        }
    }
}

__global__ void attn_decode_mqa_multislot_verify2_dev_kernel(const Byte *__restrict__ kv_all,
                                                             const float *__restrict__ kv_scales_all,
                                                             const float *__restrict__ q_b,
                                                             float *__restrict__ out_b,
                                                             const unsigned *__restrict__ d_pos_slots,
                                                             unsigned attn_heads, unsigned d,
                                                             size_t kv_stride, size_t kv_sc_stride) {
    const unsigned h = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const unsigned slot = tok >> 1U, sub = tok & 1U;
    const unsigned wid = tid >> 5, lane = tid & 31U;
    const unsigned n = d_pos_slots[slot] + sub + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;
    const Byte *kv = kv_all + size_t(slot) * kv_stride;
    const float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    const float *q = q_b + size_t(tok) * attn_heads * d + h * d;
    float *out = out_b + size_t(tok) * attn_heads * d + h * d;

    if (d == 256U) {
        float qv[8], ov[8]{};
#pragma unroll
        for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];
        float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f;
        for (unsigned t = wid; t < n; t += 8U) {
            const Byte *k_row = kv + size_t(t) * 512U;
            const float *k_sc = kv_scales + size_t(t) * 2U * d_groups;
            float dot = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                dot = fmaf(qv[k], sf::e4m3(k_row[col]) * k_sc[col >> 7], dot);
            }
            const float score = warp_bcast32(warp_sum32(dot), 0) * inv_sqrt_d;
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float beta = expf(score - new_max);
            const Byte *v_row = kv + (size_t(t) * 2U + 1U) * 256U;
            const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * d_groups;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                const float v_val = sf::e4m3(v_row[col]) * v_sc[col >> 7];
                ov[k] = ov[k] * alpha + beta * v_val;
            }
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
        }
        __shared__ float s_m[8], s_l[8], s_o[8][256];
        if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
        for (int k = 0; k < 8; ++k) s_o[wid][lane + k * 32U] = ov[k];
        __syncthreads();
        if (wid == 0) {
            float gm = -sf::u2f(0x7f800000U);
            for (int w = 0; w < 8; ++w) if (s_l[w] > 0.f) gm = fmaxf(gm, s_m[w]);
            float gl = 0.f;
            float sc_w[8];
            for (int w = 0; w < 8; ++w) {
                sc_w[w] = (s_l[w] > 0.f) ? expf(s_m[w] - gm) : 0.f;
                gl += s_l[w] * sc_w[w];
            }
            const float inv_l = (gl > 0.f) ? (1.f / gl) : 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                float acc = 0.f;
                for (int w = 0; w < 8; ++w) acc += s_o[w][col] * sc_w[w];
                out[col] = acc * inv_l;
            }
        }
    }
}

__global__ void attn_cache_append_multislot_dev_kernel(Byte *__restrict__ kv_all,
                                                       float *__restrict__ kv_scales_all,
                                                       Byte *__restrict__ idx_all,
                                                       float *__restrict__ idx_scales_all,
                                                       const float *__restrict__ k_b,
                                                       const float *__restrict__ v_b,
                                                       const float *__restrict__ idx_k_b,
                                                       const unsigned *__restrict__ d_pos_slots,
                                                       unsigned d, unsigned m,
                                                       size_t kv_stride, size_t kv_sc_stride,
                                                       size_t idx_stride, size_t idx_sc_stride) {
    const unsigned slot = blockIdx.x, pos = d_pos_slots[slot];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7, m_groups = (m + 127U) >> 7;
    Byte *kv = kv_all + size_t(slot) * kv_stride;
    float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    Byte *idx = idx_all + size_t(slot) * idx_stride;
    float *idx_scales = idx_scales_all + size_t(slot) * idx_sc_stride;
    const float *k = k_b + size_t(slot) * d, *v = v_b + size_t(slot) * d, *ik = idx_k_b + size_t(slot) * m;
    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = d_group_scale_128(k + off, len, lane);
            if (lane == 0) kv_scales[size_t(pos) * 2 * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) kv[size_t(pos) * 2 * d + off + j] = sf::e4m3_encode(k[off + j] / sc);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, d - off);
            const float sc = d_group_scale_128(v + off, len, lane);
            if (lane == 0) kv_scales[(size_t(pos) * 2 + 1) * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) kv[(size_t(pos) * 2 + 1) * d + off + j] = sf::e4m3_encode(v[off + j] / sc);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U, len = min(128U, m - off);
            const float sc = d_group_scale_128(ik + off, len, lane);
            if (lane == 0) idx_scales[size_t(pos) * m_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U) idx[size_t(pos) * m + off + j] = sf::e4m3_encode(ik[off + j] / sc);
        }
    }
}

__global__ void attn_decode_mqa_multislot_dev_kernel(const Byte *__restrict__ kv_all,
                                                     const float *__restrict__ kv_scales_all,
                                                     const float *__restrict__ q_b,
                                                     float *__restrict__ out_b,
                                                     const unsigned *__restrict__ d_pos_slots,
                                                     unsigned attn_heads, unsigned d,
                                                     size_t kv_stride, size_t kv_sc_stride) {
    const unsigned h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    const unsigned wid = tid >> 5, lane = tid & 31U;
    const unsigned n = d_pos_slots[slot] + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;
    const Byte *kv = kv_all + size_t(slot) * kv_stride;
    const float *kv_scales = kv_scales_all + size_t(slot) * kv_sc_stride;
    const float *q = q_b + size_t(slot) * attn_heads * d + h * d;
    float *out = out_b + size_t(slot) * attn_heads * d + h * d;

    if (d == 256U) {
        float qv[8], ov[8]{};
#pragma unroll
        for (int k = 0; k < 8; ++k) qv[k] = q[lane + k * 32U];
        float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f;
        for (unsigned t = wid; t < n; t += 8U) {
            const Byte *k_row = kv + size_t(t) * 512U;
            const float *k_sc = kv_scales + size_t(t) * 2U * d_groups;
            float dot = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                dot = fmaf(qv[k], sf::e4m3(k_row[col]) * k_sc[col >> 7], dot);
            }
            const float score = warp_bcast32(warp_sum32(dot), 0) * inv_sqrt_d;
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float beta = expf(score - new_max);
            const Byte *v_row = kv + (size_t(t) * 2U + 1U) * 256U;
            const float *v_sc = kv_scales + (size_t(t) * 2U + 1U) * d_groups;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned col = lane + k * 32U;
                const float v_val = sf::e4m3(v_row[col]) * v_sc[col >> 7];
                ov[k] = ov[k] * alpha + beta * v_val;
            }
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
        }
        __shared__ float s_m[8], s_l[8], s_o[8][256];
        if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
        for (int k = 0; k < 8; ++k) s_o[wid][lane + k * 32U] = ov[k];
        __syncthreads();
        if (wid == 0) {
            float gm = -sf::u2f(0x7f800000U);
            for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
            float gl = 0.f;
            float go[8]{};
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.f) {
                    const float sc = expf(s_m[w] - gm);
                    gl += s_l[w] * sc;
#pragma unroll
                    for (int k = 0; k < 8; ++k) go[k] = fmaf(s_o[w][lane + k * 32U], sc, go[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) out[lane + k * 32U] = go[k] / gl;
        }
        return;
    }

    extern __shared__ float smem[];
    if (tid < d) smem[tid] = q[tid];
    __syncthreads();
    float m_max = -sf::u2f(0x7f800000U), l_sum = 0.f, o_acc = 0.f;
    __shared__ float s_dot[32];
    const float q_j = (tid < d) ? smem[tid] : 0.f;
    for (unsigned t = 0; t < n; ++t) {
        const Byte *k_row = kv + size_t(t) * 2 * d;
        const float *k_sc = kv_scales + size_t(t) * 2 * d_groups;
        const float k_val = (tid < d) ? sf::e4m3(k_row[tid]) * k_sc[tid >> 7] : 0.f;
        const float partial = warp_sum32(q_j * k_val);
        if (lane == 0) s_dot[wid] = partial;
        __syncthreads();
        if (wid == 0) {
            const unsigned n_warps = (blockDim.x + 31U) >> 5;
            float val = (lane < n_warps) ? s_dot[lane] : 0.f;
            val = warp_sum32(val) * inv_sqrt_d;
            if (lane == 0) s_dot[0] = val;
        }
        __syncthreads();
        const float score = s_dot[0];
        if (tid < d) {
            const Byte *v_row = kv + (size_t(t) * 2 + 1) * d;
            const float *v_sc = kv_scales + (size_t(t) * 2 + 1) * d_groups;
            const float v_val = sf::e4m3(v_row[tid]) * v_sc[tid >> 7];
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float beta = expf(score - new_max);
            o_acc = o_acc * alpha + beta * v_val;
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
        }
    }
    if (tid < d) out[tid] = o_acc / l_sum;
}
#endif

struct MultiSlotAttnCache {
    unsigned capacity, slots, d, m;
    size_t kv_stride, kv_sc_stride, idx_stride, idx_sc_stride;
    gpu::Buffer<Byte> kv, index;
    gpu::Buffer<float> kv_scales, index_scales;
    MultiSlotAttnCache(unsigned cap, unsigned n_slots, unsigned dim, unsigned idx_dim)
        : capacity(cap), slots(n_slots), d(dim), m(idx_dim),
          kv_stride(size_t(cap) * 2U * dim),
          kv_sc_stride(size_t(cap) * 2U * ((dim + 127U) >> 7)),
          idx_stride(idx_dim ? size_t(cap) * idx_dim : 1ULL),
          idx_sc_stride(idx_dim ? size_t(cap) * ((idx_dim + 127U) >> 7) : 1ULL),
          kv(size_t(n_slots) * kv_stride),
          index(idx_dim ? size_t(n_slots) * idx_stride : 1ULL),
          kv_scales(size_t(n_slots) * kv_sc_stride),
          index_scales(idx_dim ? size_t(n_slots) * idx_sc_stride : 1ULL) {}
};

// ---------------------------------------------------------------------------
// Fused BF16 vocab projection + partial/final argmax (single & batched M<=4)
// ---------------------------------------------------------------------------
template <int RPB = 8, int BM = 4>
__global__ void argmax_bf16_batch_partial_kernel(const std::uint16_t *__restrict__ W,
                                                 const float *__restrict__ X,
                                                 float *__restrict__ part_val, unsigned *__restrict__ part_id,
                                                 unsigned *__restrict__ bad_flag, unsigned M, unsigned k,
                                                 unsigned vocab) {
    __shared__ float s_val[BM][RPB];
    __shared__ unsigned s_id[RPB];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    float v[BM];
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) v[m] = -sf::u2f(0x7f800000U);
    if (r < vocab) {
        const std::uint16_t *wrow = W + size_t(r) * k;
        float sum[BM]{};
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        for (unsigned j = lane; j < (k >> 3); j += 32U) {
            const uint4 wv = w4[j];
            const float f0 = bf16_to_f32(std::uint16_t(wv.x)), f1 = bf16_to_f32(std::uint16_t(wv.x >> 16));
            const float f2 = bf16_to_f32(std::uint16_t(wv.y)), f3 = bf16_to_f32(std::uint16_t(wv.y >> 16));
            const float f4 = bf16_to_f32(std::uint16_t(wv.z)), f5 = bf16_to_f32(std::uint16_t(wv.z >> 16));
            const float f6 = bf16_to_f32(std::uint16_t(wv.w)), f7 = bf16_to_f32(std::uint16_t(wv.w >> 16));
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < M) {
                    const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                    const float4 xa = x4[j * 2], xb = x4[j * 2 + 1];
                    float s = sum[m];
                    s = fmaf(f0, xa.x, s); s = fmaf(f1, xa.y, s); s = fmaf(f2, xa.z, s); s = fmaf(f3, xa.w, s);
                    s = fmaf(f4, xb.x, s); s = fmaf(f5, xb.y, s); s = fmaf(f6, xb.z, s); s = fmaf(f7, xb.w, s);
                    sum[m] = s;
                }
            }
        }
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < M) {
                v[m] = warp_sum32(sum[m]);
                if (lane == 0 && !isfinite(v[m])) atomicExch(bad_flag, 1U);
            }
        }
    }
    if (lane == 0) {
        s_id[wid] = r;
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) s_val[m][wid] = v[m];
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const unsigned m = threadIdx.x;
        float bv = -sf::u2f(0x7f800000U);
        unsigned bi = 0;
        for (int i = 0; i < RPB; ++i)
            if (s_id[i] < vocab && (s_val[m][i] > bv || (s_val[m][i] == bv && s_id[i] < bi))) {
                bv = s_val[m][i];
                bi = s_id[i];
            }
        part_val[size_t(m) * gridDim.x + blockIdx.x] = bv;
        part_id[size_t(m) * gridDim.x + blockIdx.x] = bi;
    }
}

#ifdef __HIPCC__
// Fast Wave32 NT SoA IU4 g64 fused vocab projection + partial argmax (BM in {1, 2, 3, 4, 6, 8}).
// Reads 32 int4 weights per uint4 NT load (408 MiB total for 262144 x 3072!).
// Streams one uint32_t (8 nibbles = 2 float4s) at a time for minimal VGPR pressure.
// 100% HIP Graph capturable, zero screening, zero fallback!
template <int RPB = 8, int BM = 1>
__global__ void argmax_iu4_g64_soa_batch_partial_kernel(const std::uint8_t *__restrict__ W,
                                                        const float *__restrict__ X,
                                                        float *__restrict__ part_val,
                                                        unsigned *__restrict__ part_id,
                                                        unsigned *__restrict__ bad_flag,
                                                        unsigned k, unsigned vocab) {
    __shared__ float s_val[BM][RPB];
    __shared__ unsigned s_id[RPB];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    float v[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) v[m] = -sf::u2f(0x7f800000U);
    if (r < vocab) {
        const unsigned n_groups = k >> 6;
        const unsigned n32 = k >> 5;
        const size_t packed_total = size_t(vocab) * (k >> 1U);
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
        const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
        float sum[BM]{};
        auto do_step = [&](unsigned jj) {
            const uint4 wv = load_nt_u4(w4 + jj);
            const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (jj >> 1U)));
            const unsigned xb = jj << 3U;
            float g[BM]{};
            auto acc_word = [&](std::uint32_t word, unsigned xbase) {
                float4 wa, wb;
                decode_i4x8(word, wa, wb);
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k) + xbase;
                    g[m] += dot_f4_f4(wa, __ldg(x4)) + dot_f4_f4(wb, __ldg(x4 + 1U));
                }
            };
            acc_word(wv.x, xb);
            acc_word(wv.y, xb + 2U);
            acc_word(wv.z, xb + 4U);
            acc_word(wv.w, xb + 6U);
#pragma unroll
            for (int m = 0; m < BM; ++m)
                sum[m] = fmaf(d, g[m], sum[m]);
        };
        for (unsigned j = lane; j < n32; j += 32U) do_step(j);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            v[m] = warp_sum32(sum[m]);
            if (lane == 0 && !isfinite(v[m])) atomicExch(bad_flag, 1U);
        }
    }
    if (lane == 0) {
        s_id[wid] = r;
#pragma unroll
        for (int m = 0; m < BM; ++m) s_val[m][wid] = v[m];
    }
    __syncthreads();
    if (threadIdx.x < unsigned(BM)) {
        const unsigned m = threadIdx.x;
        float bv = -sf::u2f(0x7f800000U);
        unsigned bi = 0;
        for (int i = 0; i < RPB; ++i)
            if (s_id[i] < vocab && (s_val[m][i] > bv || (s_val[m][i] == bv && s_id[i] < bi))) {
                bv = s_val[m][i];
                bi = s_id[i];
            }
        part_val[size_t(m) * gridDim.x + blockIdx.x] = bv;
        part_id[size_t(m) * gridDim.x + blockIdx.x] = bi;
    }
}

template <int RPB = 8, int BM = 8>
__global__ void argmax_iu4_g64_soa_batch_q8_1_partial_kernel(const std::uint8_t *__restrict__ W,
                                                             const std::int8_t *__restrict__ QX,
                                                             const float *__restrict__ SX,
                                                             float *__restrict__ part_val,
                                                             unsigned *__restrict__ part_id,
                                                             unsigned *__restrict__ bad_flag,
                                                             unsigned k, unsigned vocab) {
    __shared__ float s_val[BM][RPB];
    __shared__ unsigned s_id[RPB];
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U, r = blockIdx.x * RPB + wid;
    float v[BM];
    if (r < vocab) {
        const unsigned n_groups = k >> 6;
        const unsigned n32 = k >> 5;
        const size_t packed_total = size_t(vocab) * (k >> 1U);
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
        const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
        float sum[BM]{};
        for (unsigned jj = lane; jj < n32; jj += 32U) {
            const uint4 wv = strix::core::act_q8_1::load_nt_u4(w4 + jj);
            const unsigned grp = jj >> 1U;
            const float d_w = strix::core::act_q8_1::f16_bits_to_f32(__ldg(sc + grp));

            std::int32_t wq0, wq1, wq2, wq3, wq4, wq5, wq6, wq7;
            strix::core::act_q8_1::unpack_i4x8_to_i8x4_pair(wv.x, wq0, wq1);
            strix::core::act_q8_1::unpack_i4x8_to_i8x4_pair(wv.y, wq2, wq3);
            strix::core::act_q8_1::unpack_i4x8_to_i8x4_pair(wv.z, wq4, wq5);
            strix::core::act_q8_1::unpack_i4x8_to_i8x4_pair(wv.w, wq6, wq7);

            const unsigned x4_off = jj << 1U;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const uint4 *x4 = reinterpret_cast<const uint4 *>(QX + size_t(m) * k);
                const uint4 x0 = __ldg(x4 + x4_off);
                const uint4 x1 = __ldg(x4 + x4_off + 1U);
                std::int32_t a0 = strix::core::act_q8_1::dot4_i8(wq0, static_cast<std::int32_t>(x0.x), 0);
                std::int32_t a1 = strix::core::act_q8_1::dot4_i8(wq1, static_cast<std::int32_t>(x0.y), 0);
                a0 = strix::core::act_q8_1::dot4_i8(wq2, static_cast<std::int32_t>(x0.z), a0);
                a1 = strix::core::act_q8_1::dot4_i8(wq3, static_cast<std::int32_t>(x0.w), a1);
                a0 = strix::core::act_q8_1::dot4_i8(wq4, static_cast<std::int32_t>(x1.x), a0);
                a1 = strix::core::act_q8_1::dot4_i8(wq5, static_cast<std::int32_t>(x1.y), a1);
                a0 = strix::core::act_q8_1::dot4_i8(wq6, static_cast<std::int32_t>(x1.z), a0);
                a1 = strix::core::act_q8_1::dot4_i8(wq7, static_cast<std::int32_t>(x1.w), a1);
                const float d_x = __ldg(SX + size_t(m) * n_groups + grp);
                sum[m] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sum[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            v[m] = warp_sum32(sum[m]);
            if (lane == 0 && !isfinite(v[m])) atomicExch(bad_flag, 1U);
        }
    } else {
#pragma unroll
        for (int m = 0; m < BM; ++m) v[m] = -sf::u2f(0x7f800000U);
    }
    if (lane == 0) {
        s_id[wid] = r;
#pragma unroll
        for (int m = 0; m < BM; ++m) s_val[m][wid] = v[m];
    }
    __syncthreads();
    if (threadIdx.x < unsigned(BM)) {
        const unsigned m = threadIdx.x;
        float bv = -sf::u2f(0x7f800000U);
        unsigned bi = 0;
        for (int i = 0; i < RPB; ++i)
            if (s_id[i] < vocab && (s_val[m][i] > bv || (s_val[m][i] == bv && s_id[i] < bi))) {
                bv = s_val[m][i];
                bi = s_id[i];
            }
        part_val[size_t(m) * gridDim.x + blockIdx.x] = bv;
        part_id[size_t(m) * gridDim.x + blockIdx.x] = bi;
    }
}
#endif

__global__ void argmax_batch_final_kernel(const float *__restrict__ part_val,
                                          const unsigned *__restrict__ part_id, unsigned n,
                                          unsigned *__restrict__ out_ids, float *__restrict__ out_vals) {
    __shared__ float s_val[8];
    __shared__ unsigned s_id[8];
    const unsigned m = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const float *pv = part_val + size_t(m) * n;
    const unsigned *pi = part_id + size_t(m) * n;
    float bv = -sf::u2f(0x7f800000U);
    unsigned bi = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = pv[i];
        const unsigned id = pi[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
#ifdef __HIPCC__
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_down(bv, d, 32);
        const unsigned oi = __shfl_down(bi, d, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
#else
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffU, bv, d);
        const unsigned oi = __shfl_down_sync(0xffffffffU, bi, d);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
#endif
    if (lane == 0) { s_val[wid] = bv; s_id[wid] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned nw = (blockDim.x + 31U) >> 5;
        float fv = -sf::u2f(0x7f800000U);
        unsigned fi = 0;
        for (unsigned w = 0; w < nw; ++w)
            if (s_val[w] > fv || (s_val[w] == fv && s_id[w] < fi)) { fv = s_val[w]; fi = s_id[w]; }
        out_ids[m] = fi;
        if (out_vals) out_vals[m] = fv;
    }
}

// ---------------------------------------------------------------------------
// EXACT Screened Greedy LM Head (FP32 identity transform — ZERO softcap/BF16 round!)
// Reuses strix::core::screened_head::build_plane + exact Cauchy-Schwarz bounds.
// 100% provably bit-exact with full argmax_bf16_batch_partial_kernel, 100% CUDA Graph safe.
// ---------------------------------------------------------------------------
namespace sh = ::strix::core::screened_head;

__device__ __forceinline__ unsigned sh_order_key(float v) {
    const unsigned bits = __float_as_uint(v);
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}
__device__ __forceinline__ float sh_key_value(unsigned k) {
    return __uint_as_float((k & 0x80000000U) ? (k ^ 0x80000000U) : ~k);
}

struct ExactScreenState {
    float nx;
    unsigned flag;
    unsigned count;
    unsigned lkey;
};
static constexpr unsigned kExactAllRows = 0xffffffffU;

__global__ void exact_sh_prep_kernel(const float *__restrict__ x, unsigned width, sh::Bound bound,
                                     float max_amp, ExactScreenState *__restrict__ state) {
    __shared__ float smem[8];
    const unsigned lane = blockIdx.x;
    const float *xl = x + size_t(lane) * width;
    float s = 0.f;
    for (unsigned k = threadIdx.x; k < width; k += 256U)
        s = __fmaf_rn(xl[k], xl[k], s);
    s = warp_allreduce_sum32(s);
    if ((threadIdx.x & 31U) == 0U) smem[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float t = 0.f;
        for (unsigned w = 0; w < 8U; ++w) t = __fadd_rn(t, smem[w]);
        const float nx = __fsqrt_rn(__fmul_rn(__fadd_rn(t, bound.sum_abs), bound.sum_inflate));
        ExactScreenState &st = state[lane];
        st.nx = nx;
        st.flag = __fmul_rn(nx, max_amp) < sh::kOverflowGuard ? 0U : 1U;
        st.count = 0U;
        st.lkey = 0U;
    }
}

template <unsigned Bits, unsigned Lanes>
__global__ void exact_sh_pass1_kernel(const Byte *__restrict__ data, const float *__restrict__ residual,
                                      const float *__restrict__ amplitude, unsigned rows, unsigned width,
                                      unsigned scales_offset, unsigned row_bytes,
                                      const float *__restrict__ x, unsigned live_lanes, sh::Bound bound,
                                      ExactScreenState *__restrict__ state, float *__restrict__ upper) {
    extern __shared__ float xs[];
    __shared__ float nxs[Lanes];
    bool any = false;
#pragma unroll
    for (unsigned l = 0; l < Lanes; ++l) {
        const bool on = (l < live_lanes) && (state[l].flag == 0U);
        any = any || on;
        if (threadIdx.x == 0U) nxs[l] = on ? state[l].nx : 0.f;
    }
    if (!any) return;
    const unsigned quads = width >> 2;
    for (unsigned i = threadIdx.x; i < Lanes * quads; i += blockDim.x) {
        const unsigned l = i / quads, q = i % quads;
        reinterpret_cast<float4 *>(xs)[i] = (l < live_lanes)
            ? __ldg(reinterpret_cast<const float4 *>(x + size_t(l) * width) + q)
            : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned warps_per_blk = blockDim.x >> 5;
    const unsigned units = width / sh::kUnit;
    float lmax[Lanes];
    unsigned bad = 0U;
#pragma unroll
    for (unsigned l = 0; l < Lanes; ++l) lmax[l] = -sf::u2f(0x7f800000U);

    for (unsigned row = blockIdx.x * warps_per_blk + wid; row < rows; row += gridDim.x * warps_per_blk) {
        const Byte *base = data + size_t(row) * row_bytes;
        const std::uint16_t *scales = reinterpret_cast<const std::uint16_t *>(base + scales_offset);
        float acc[Lanes]{};
        for (unsigned u = lane; u < units; u += 32U) {
            float q[8];
            if constexpr (Bits == 8U) {
                const uint2 word = __ldg(reinterpret_cast<const uint2 *>(base + 8U * u));
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const unsigned w32 = (j < 4U) ? word.x : word.y;
                    q[j] = static_cast<float>(static_cast<int>(static_cast<std::int8_t>((w32 >> (8U * (j & 3U))) & 255U)));
                }
            } else {
                using Word = std::conditional_t<Bits == 2U, std::uint16_t, unsigned>;
                const unsigned word = __ldg(reinterpret_cast<const Word *>(base + sizeof(Word) * u));
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j)
                    q[j] = static_cast<float>(sh::offset_binary_code(word, Bits, j));
            }
            const float s = __uint_as_float(unsigned(__ldg(scales + (u >> 2))) << 16U);
#pragma unroll
            for (unsigned l = 0; l < Lanes; ++l) {
                const float4 x0 = *reinterpret_cast<const float4 *>(xs + l * width + 8U * u);
                const float4 x1 = *reinterpret_cast<const float4 *>(xs + l * width + 8U * u + 4U);
                float inner = 0.f;
                inner = __fmaf_rn(q[0], x0.x, inner); inner = __fmaf_rn(q[1], x0.y, inner);
                inner = __fmaf_rn(q[2], x0.z, inner); inner = __fmaf_rn(q[3], x0.w, inner);
                inner = __fmaf_rn(q[4], x1.x, inner); inner = __fmaf_rn(q[5], x1.y, inner);
                inner = __fmaf_rn(q[6], x1.z, inner); inner = __fmaf_rn(q[7], x1.w, inner);
                acc[l] = __fmaf_rn(s, inner, acc[l]);
            }
        }
        const float slack = __fmul_rn(bound.gamma, __ldg(amplitude + row));
        const float res = __ldg(residual + row);
#pragma unroll
        for (unsigned l = 0; l < Lanes; ++l) {
            const float yhat = warp_allreduce_sum32(acc[l]);
            const float e = __fadd_rn(__fmul_rn(__fmul_rn(nxs[l], __fadd_rn(res, slack)), bound.margin),
                                      bound.abs_slack);
#ifdef __HIPCC__
            const float hi = yhat + e;
            const float lo = yhat - e;
#else
            const float hi = __fadd_ru(yhat, e);
            const float lo = __fadd_rd(yhat, -e);
#endif
            if (l < live_lanes) {
                if (lane == 0U) upper[size_t(l) * rows + row] = hi;
                if (!(isfinite(hi) && isfinite(lo))) bad |= (1U << l);
                else lmax[l] = fmaxf(lmax[l], lo);
            }
        }
    }
    if (lane == 0U) {
        const float none = -sf::u2f(0x7f800000U);
#pragma unroll
        for (unsigned l = 0; l < Lanes; ++l) {
            if (l >= live_lanes) continue;
            if ((bad >> l) & 1U) atomicOr(&state[l].flag, 1U);
            if (lmax[l] > none) atomicMax(&state[l].lkey, sh_order_key(lmax[l]));
        }
    }
}

__global__ void exact_sh_compact_kernel(const float *__restrict__ upper, unsigned rows, unsigned capacity,
                                        ExactScreenState *__restrict__ state, unsigned *__restrict__ ids) {
    const unsigned l = blockIdx.y;
    ExactScreenState &st = state[l];
    if (st.flag != 0U) {
        if (blockIdx.x == 0U && threadIdx.x == 0U) st.count = kExactAllRows;
        return;
    }
    const float thr = sh_key_value(st.lkey);
    const float *ul = upper + size_t(l) * rows;
    unsigned *il = ids + size_t(l) * capacity;
    for (unsigned base = blockIdx.x * blockDim.x; base < rows; base += gridDim.x * blockDim.x) {
        const unsigned i = base + threadIdx.x;
        const bool hit = (i < rows) && (ul[i] >= thr);
#ifdef __HIPCC__
        unsigned long long mask = __ballot(hit);
        if (mask == 0ULL) continue;
        unsigned cnt = __popcll(mask);
        unsigned lane = threadIdx.x & 31U;
        unsigned rank = __popcll(mask & ((1ULL << lane) - 1ULL));
        unsigned dst = 0U;
        if (lane == 0U) dst = atomicAdd(&st.count, cnt);
        dst = __shfl(dst, 0, 32);
#else
        unsigned mask = __ballot_sync(0xffffffffU, hit);
        if (mask == 0U) continue;
        unsigned cnt = __popc(mask);
        unsigned lane = threadIdx.x & 31U;
        unsigned rank = __popc(mask & ((1U << lane) - 1U));
        unsigned dst = 0U;
        if (lane == __ffs(mask) - 1) dst = atomicAdd(&st.count, cnt);
        dst = __shfl_sync(0xffffffffU, dst, __ffs(mask) - 1);
#endif
        if (dst == kExactAllRows || dst + cnt > capacity) {
            if (lane == 0U) st.count = kExactAllRows;
            return;
        }
        if (hit) il[dst + rank] = i;
    }
}

__global__ void exact_sh_pass2_partial_kernel(const std::uint16_t *__restrict__ W,
                                              const float *__restrict__ X,
                                              const ExactScreenState *__restrict__ state,
                                              const unsigned *__restrict__ ids, unsigned capacity,
                                              unsigned k, unsigned vocab,
                                              float *__restrict__ part_val, unsigned *__restrict__ part_id,
                                              unsigned *__restrict__ bad_flag) {
    __shared__ float s_val[8];
    __shared__ unsigned s_id[8];
    const unsigned l = blockIdx.y;
    const unsigned cnt_raw = state[l].count;
    const bool all = (state[l].flag != 0U) || (cnt_raw == kExactAllRows);
    const unsigned total = all ? vocab : min(cnt_raw, capacity);
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    const unsigned warps_per_blk = blockDim.x >> 5;
    const unsigned *il = ids + size_t(l) * capacity;
    const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(l) * k);
    const unsigned k8 = k >> 3;

    float bv = -sf::u2f(0x7f800000U);
    unsigned bi = 0U;
    for (unsigned idx = blockIdx.x * warps_per_blk + wid; idx < total; idx += gridDim.x * warps_per_blk) {
        const unsigned r = all ? idx : il[idx];
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
        float sum = 0.f;
        for (unsigned j = lane; j < k8; j += 32U) {
            const uint4 wv = __ldg(w4 + j);
            const float4 xa = __ldg(x4 + j * 2), xb = __ldg(x4 + j * 2 + 1);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x)), xa.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y)), xa.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z)), xb.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w)), xb.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
        }
        sum = warp_sum32(sum);
        if (lane == 0U) {
            if (!isfinite(sum)) atomicExch(bad_flag, 1U);
            else if (sum > bv || (sum == bv && r < bi)) { bv = sum; bi = r; }
        }
    }
    if (lane == 0U) { s_val[wid] = bv; s_id[wid] = bi; }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float fv = -sf::u2f(0x7f800000U);
        unsigned fi = 0U;
        for (unsigned w = 0; w < warps_per_blk; ++w)
            if (s_val[w] > fv || (s_val[w] == fv && s_id[w] < fi)) { fv = s_val[w]; fi = s_id[w]; }
        part_val[size_t(l) * gridDim.x + blockIdx.x] = fv;
        part_id[size_t(l) * gridDim.x + blockIdx.x] = fi;
    }
}

struct ExactScreenedHead {
    static constexpr unsigned kCapacity = 8192U;
    static constexpr unsigned kMaxLanes = 5U;
    unsigned bits = 0, rows = 0, width = 0, scales_offset = 0, row_bytes = 0;
    unsigned pass1_blocks = 0, compact_blocks = 0, pass2_blocks = 0;
    float max_amp = 0.f;
    sh::Bound bound{};
    std::unique_ptr<gpu::Buffer<Byte>> data;
    std::unique_ptr<gpu::Buffer<float>> residual, amplitude, upper;
    std::unique_ptr<gpu::Buffer<unsigned>> ids;
    std::unique_ptr<gpu::Buffer<ExactScreenState>> state;

    bool init(const std::uint16_t *dev_bf16_w, unsigned vocab, unsigned hidden, unsigned plane_bits,
              STRIX_GN_API(Stream_t) stream) {
        if (plane_bits != 2U && plane_bits != 4U && plane_bits != 8U) return false;
        if (!sh::layout_supported(hidden, plane_bits)) return false;
        std::vector<std::uint16_t> host_w(size_t(vocab) * hidden);
        gpu::check(STRIX_GN_API(MemcpyAsync)(host_w.data(), dev_bf16_w, host_w.size() * sizeof(std::uint16_t),
                                             STRIX_GN_API(MemcpyDeviceToHost), stream));
        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        auto plane = sh::build_plane(host_w, hidden, vocab, plane_bits, 16U);
        if (!plane.usable) return false;
        bits = plane_bits;
        rows = vocab;
        width = hidden;
        scales_offset = unsigned(plane.layout.scales_offset);
        row_bytes = unsigned(plane.layout.row_bytes);
        max_amp = plane.max_amplitude;
        bound = sh::make_bound(hidden);

        data = std::make_unique<gpu::Buffer<Byte>>(plane.data.size());
        gpu::check(STRIX_GN_API(Memcpy)(data->p, plane.data.data(), plane.data.size(),
                                        STRIX_GN_API(MemcpyHostToDevice)));
        residual = std::make_unique<gpu::Buffer<float>>(plane.residual.size());
        residual->put(plane.residual);
        amplitude = std::make_unique<gpu::Buffer<float>>(plane.amplitude.size());
        amplitude->put(plane.amplitude);
        upper = std::make_unique<gpu::Buffer<float>>(size_t(kMaxLanes) * vocab);
        ids = std::make_unique<gpu::Buffer<unsigned>>(size_t(kMaxLanes) * kCapacity);
        state = std::make_unique<gpu::Buffer<ExactScreenState>>(kMaxLanes);

        int dev = 0, sms = 0;
        gpu::check(STRIX_GN_API(GetDevice)(&dev));
#ifdef __HIPCC__
        gpu::check(hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev));
#else
        gpu::check(STRIX_GN_API(DeviceGetAttribute)(&sms, STRIX_GN_API(DevAttrMultiProcessorCount), dev));
#endif
        const unsigned nsm = (sms > 0) ? unsigned(sms) : 128U;
        pass1_blocks = nsm * 8U;
        compact_blocks = nsm * 2U;
        pass2_blocks = nsm * 2U;
        // Fix: for M>1, smem = 4 * width * 4B = 49152B (plus static smem nxs[4] = 49168B!).
        // Request MaxDynamicSharedMemorySize on CUDA/HIP so 4-lane pass1 works cleanly on sm_120a.
        const unsigned smem4 = 4U * width * unsigned(sizeof(float));
#ifndef __HIPCC__
        (void)cudaFuncSetAttribute(exact_sh_pass1_kernel<2U, 4U>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem4));
        (void)cudaFuncSetAttribute(exact_sh_pass1_kernel<4U, 4U>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem4));
        (void)cudaFuncSetAttribute(exact_sh_pass1_kernel<8U, 4U>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem4));
#endif
        std::cout << "Screened LM head: " << bits << "-bit exact FP32-id ("
                  << std::fixed << std::setprecision(2) << (double(plane.bytes()) / double(1ULL << 20))
                  << " MiB, row=" << row_bytes << "B)\n";
        return true;
    }

    void enqueue(const std::uint16_t *dev_bf16_w, const float *x, unsigned M,
                 float *part_val, unsigned *part_id, unsigned *bad_flag,
                 unsigned *out_ids, float *out_vals, STRIX_GN_API(Stream_t) stream) const {
        gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag, 0, sizeof(unsigned), stream));
        exact_sh_prep_kernel<<<M, 256, 0, stream>>>(x, width, bound, max_amp, state->p);
        if (M == 1U) {
            const unsigned smem = width * unsigned(sizeof(float));
            if (bits == 2U)
                exact_sh_pass1_kernel<2U, 1U><<<pass1_blocks, 256, smem, stream>>>(
                    data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                    x, 1U, bound, state->p, upper->p);
            else if (bits == 4U)
                exact_sh_pass1_kernel<4U, 1U><<<pass1_blocks, 256, smem, stream>>>(
                    data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                    x, 1U, bound, state->p, upper->p);
            else
                exact_sh_pass1_kernel<8U, 1U><<<pass1_blocks, 256, smem, stream>>>(
                    data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                    x, 1U, bound, state->p, upper->p);
        } else if (M == 2U) {
            const unsigned smem = 2U * width * unsigned(sizeof(float));
            if (bits == 2U)
                exact_sh_pass1_kernel<2U, 2U><<<pass1_blocks, 256, smem, stream>>>(
                    data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                    x, 2U, bound, state->p, upper->p);
            else if (bits == 4U)
                exact_sh_pass1_kernel<4U, 2U><<<pass1_blocks, 256, smem, stream>>>(
                    data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                    x, 2U, bound, state->p, upper->p);
            else
                exact_sh_pass1_kernel<8U, 2U><<<pass1_blocks, 256, smem, stream>>>(
                    data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                    x, 2U, bound, state->p, upper->p);
        } else {
            const unsigned smem = 3U * width * unsigned(sizeof(float));
            if (M == 3U) {
                if (bits == 2U)
                    exact_sh_pass1_kernel<2U, 3U><<<pass1_blocks, 256, smem, stream>>>(
                        data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                        x, 3U, bound, state->p, upper->p);
                else if (bits == 4U)
                    exact_sh_pass1_kernel<4U, 3U><<<pass1_blocks, 256, smem, stream>>>(
                        data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                        x, 3U, bound, state->p, upper->p);
                else
                    exact_sh_pass1_kernel<8U, 3U><<<pass1_blocks, 256, smem, stream>>>(
                        data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                        x, 3U, bound, state->p, upper->p);
            } else {
                const unsigned smem4 = 4U * width * unsigned(sizeof(float));
                if (bits == 2U)
                    exact_sh_pass1_kernel<2U, 4U><<<pass1_blocks, 256, smem4, stream>>>(
                        data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                        x, M, bound, state->p, upper->p);
                else if (bits == 4U)
                    exact_sh_pass1_kernel<4U, 4U><<<pass1_blocks, 256, smem4, stream>>>(
                        data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                        x, M, bound, state->p, upper->p);
                else
                    exact_sh_pass1_kernel<8U, 4U><<<pass1_blocks, 256, smem4, stream>>>(
                        data->p, residual->p, amplitude->p, rows, width, scales_offset, row_bytes,
                        x, M, bound, state->p, upper->p);
            }
        }
        exact_sh_compact_kernel<<<dim3(compact_blocks, M), 256, 0, stream>>>(
            upper->p, rows, kCapacity, state->p, ids->p);
        exact_sh_pass2_partial_kernel<<<dim3(pass2_blocks, M), 256, 0, stream>>>(
            dev_bf16_w, x, state->p, ids->p, kCapacity, width, rows, part_val, part_id, bad_flag);
        argmax_batch_final_kernel<<<M, 256, 0, stream>>>(part_val, part_id, pass2_blocks, out_ids, out_vals);
    }
};

// ---------------------------------------------------------------------------
// MTP BF16 Drafter (blk.40.*, reuses main token_embd/output)
// ---------------------------------------------------------------------------
struct MtpDrafter {
    GgufSet mtp_set;
    ResidentStore store;
    std::unique_ptr<DeviceAttnCache> attn_cache;
    std::unique_ptr<MultiSlotAttnCache> attn_cache_slots;
    ModelConfig cfg;
    unsigned layer_idx = 40;
    bool loaded = false;
    gpu::Buffer<float> eh_cat, h_buf, x_buf, y_buf, shortcut_buf;
    gpu::Buffer<float> attn_q, attn_k, attn_v, attn_out, idx_k;
    gpu::Buffer<float> moe_z, moe_mixed, moe_up, moe_logits, moe_weights, moe_act, moe_slots;
    gpu::Buffer<float> shexp_act, shexp_out;
    gpu::Buffer<unsigned> moe_ids;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    gpu::Buffer<unsigned> ep_local_ids;
#endif
    unsigned ep_rank = 0U, ep_world = 1U, ep_exp_start = 0U, ep_exp_count = 0U;
    bool tp2_moe = false;
    unsigned local_moe_inter = 4096U;

    MtpDrafter(const ModelConfig &c, unsigned cap, unsigned lidx = 40)
        : cfg(c), layer_idx(lidx),
          eh_cat(size_t(c.hidden) * 2), h_buf(c.hidden), x_buf(c.hidden), y_buf(c.hidden),
          shortcut_buf(c.hidden), attn_q(size_t(c.attn_heads) * c.head_dim), attn_k(c.head_dim),
          attn_v(c.head_dim), attn_out(size_t(c.attn_heads) * c.head_dim), idx_k(c.idx_dim ? c.idx_dim : 1U),
          moe_z(c.latent), moe_mixed(c.latent), moe_up(c.hidden), moe_logits(c.experts),
          moe_weights(c.top_k), moe_act(size_t(c.top_k) * 4096), moe_slots(size_t(c.top_k) * c.latent),
          shexp_act(4096), shexp_out(c.hidden), moe_ids(c.top_k)
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
          , ep_local_ids(c.top_k)
#endif
          , ep_exp_count(c.experts) {
        attn_cache = std::make_unique<DeviceAttnCache>(cap, c.head_dim, c.idx_dim, c.idx_top_k);
    }

    void load(const std::string &path, unsigned rank = 0U, unsigned world = 1U, bool tp_split_moe = false) {
        ep_rank = rank;
        ep_world = world;
        tp2_moe = (tp_split_moe && world == 2U);
        local_moe_inter = tp2_moe ? 2048U : 4096U;
        ep_exp_count = tp2_moe ? cfg.experts : (cfg.experts / world);
        ep_exp_start = tp2_moe ? 0U : (rank * ep_exp_count);
        mtp_set = GgufSet{};
        mtp_set.parse_shard(path, false, true);
        if (!mtp_set.all_intact())
            throw std::runtime_error("MTP GGUF bounds check failed: " + path);
        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        std::vector<const TensorInfo *> keep;
        for (const auto &[name, ti] : mtp_set.tensors)
            if (name.rfind(prefix, 0) == 0)
                keep.push_back(&ti);
        std::sort(keep.begin(), keep.end(),
                  [](const TensorInfo *a, const TensorInfo *b) { return a->abs_offset < b->abs_offset; });
        if (keep.empty()) throw std::runtime_error("MTP missing " + prefix + "*");
        auto ends_with = [](const std::string &s, const char *suf) {
            const size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        std::vector<const TensorInfo *> tp_moe_list;
        if (tp2_moe) {
            std::vector<const TensorInfo *> regular;
            regular.reserve(keep.size());
            for (const auto *ti : keep) {
                const bool is_up = ends_with(ti->name, "ffn_up_exps.weight");
                const bool is_dn = ends_with(ti->name, "ffn_down_exps.weight");
                if ((is_up || is_dn) && ti->type == GgmlType::MXFP4 && ti->dims.size() >= 3 &&
                    ((is_up && (ti->dims[1] % 2U) == 0U) || (is_dn && (ti->dims[0] % 64U) == 0U))) {
                    tp_moe_list.push_back(ti);
                } else {
                    regular.push_back(ti);
                }
            }
            keep.swap(regular);
        }
        std::vector<LoadSlice> slices;
        const std::vector<LoadSlice> *slices_ptr = nullptr;
        if (ep_world > 1U) {
            slices.reserve(keep.size());
            for (const auto *ti : keep) {
                LoadSlice sl{ti->abs_offset, ti->nbytes};
                if ((ends_with(ti->name, "ffn_up_exps.weight") || ends_with(ti->name, "ffn_down_exps.weight")) &&
                    ti->dims.size() >= 3 && (ti->dims[2] % ep_world) == 0) {
                    const size_t n_exp = size_t(ti->dims[2]);
                    const size_t local_exp = n_exp / ep_world;
                    const size_t exp_stride = ti->nbytes / n_exp;
                    sl.abs_offset = ti->abs_offset + std::uint64_t(ep_rank) * std::uint64_t(local_exp) * exp_stride;
                    sl.nbytes = local_exp * exp_stride;
                }
                slices.push_back(sl);
            }
            slices_ptr = &slices;
        }
        size_t uploaded = load_shard_pinned_async(path, keep, [&](const TensorInfo *ti, size_t alloc_bytes) -> Byte * {
            auto buf = std::make_unique<gpu::Buffer<Byte>>(alloc_bytes);
            Byte *p = buf->p;
            store.map.emplace(ti->name, ResidentTensor{ti, ti->type, std::move(buf)});
            return p;
        }, 64ULL << 20, slices_ptr);
        if (!tp_moe_list.empty()) {
            std::ifstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("cannot open MTP for tp_split MoE: " + path);
            STRIX_GN_API(Stream_t) s = nullptr;
            gpu::check(STRIX_GN_API(StreamCreateWithFlags)(&s, STRIX_GN_API(StreamNonBlocking)));
#ifdef __HIPCC__
            Byte *pin_src = nullptr, *pin_dst = nullptr;
            size_t pin_bytes = 4ULL << 20;
            gpu::check(hipHostMalloc(reinterpret_cast<void **>(&pin_src), pin_bytes, 0));
            gpu::check(hipHostMalloc(reinterpret_cast<void **>(&pin_dst), pin_bytes, 0));
            auto free_pins = [&]() { if (pin_src) (void)hipHostFree(pin_src); if (pin_dst) (void)hipHostFree(pin_dst); };
#else
            Byte *pin_src = nullptr, *pin_dst = nullptr;
            size_t pin_bytes = 4ULL << 20;
            gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&pin_src), pin_bytes, 0));
            gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&pin_dst), pin_bytes, 0));
            auto free_pins = [&]() { if (pin_src) (void)cudaFreeHost(pin_src); if (pin_dst) (void)cudaFreeHost(pin_dst); };
#endif
            try {
                for (const auto *ti : tp_moe_list) {
                    const bool is_up = ends_with(ti->name, "ffn_up_exps.weight");
                    const size_t n_exp = size_t(ti->dims[2]);
                    const size_t exp_stride = ti->nbytes / n_exp;
                    const size_t local_exp_bytes = exp_stride / 2U;
                    const size_t alloc_bytes = n_exp * local_exp_bytes;
                    auto buf = std::make_unique<gpu::Buffer<Byte>>(alloc_bytes);
                    Byte *dev_p = buf->p;
                    if (is_up) {
                        const std::uint64_t r_off = std::uint64_t(ep_rank) * std::uint64_t(local_exp_bytes);
                        for (size_t e = 0; e < n_exp; ++e) {
                            f.seekg(std::streamoff(ti->abs_offset + std::uint64_t(e) * exp_stride + r_off), std::ios::beg);
                            if (!f.read(reinterpret_cast<char *>(pin_dst), std::streamsize(local_exp_bytes)))
                                throw std::runtime_error("short read on MTP tp_split " + ti->name);
                            gpu::check(STRIX_GN_API(MemcpyAsync)(dev_p + e * local_exp_bytes, pin_dst,
                                                                 local_exp_bytes, STRIX_GN_API(MemcpyHostToDevice), s));
                            gpu::check(STRIX_GN_API(StreamSynchronize)(s));
                        }
                    } else {
                        const size_t rows = size_t(ti->dims[1]);
                        const size_t row_bytes = exp_stride / rows;
                        const size_t half_rb = row_bytes / 2U;
                        const size_t col_off = size_t(ep_rank) * half_rb;
                        f.seekg(std::streamoff(ti->abs_offset), std::ios::beg);
                        for (size_t e = 0; e < n_exp; ++e) {
                            if (!f.read(reinterpret_cast<char *>(pin_src), std::streamsize(exp_stride)))
                                throw std::runtime_error("short read on MTP tp_split " + ti->name);
                            for (size_t r = 0; r < rows; ++r)
                                std::memcpy(pin_dst + r * half_rb, pin_src + r * row_bytes + col_off, half_rb);
                            gpu::check(STRIX_GN_API(MemcpyAsync)(dev_p + e * local_exp_bytes, pin_dst,
                                                                 local_exp_bytes, STRIX_GN_API(MemcpyHostToDevice), s));
                            gpu::check(STRIX_GN_API(StreamSynchronize)(s));
                        }
                    }
                    auto oi = std::make_unique<TensorInfo>(*ti);
                    if (is_up) oi->dims[1] /= 2U;
                    else oi->dims[0] /= 2U;
                    oi->nbytes = alloc_bytes;
                    ResidentTensor rt;
                    rt.info = oi.get();
                    rt.dtype = ti->type;
                    rt.dev = std::move(buf);
                    rt.owned_info = std::move(oi);
                    store.map.emplace(ti->name, std::move(rt));
                    uploaded += alloc_bytes;
                }
            } catch (...) {
                (void)STRIX_GN_API(StreamSynchronize)(s);
                (void)STRIX_GN_API(StreamDestroy)(s);
                free_pins();
                throw;
            }
            (void)STRIX_GN_API(StreamSynchronize)(s);
            (void)STRIX_GN_API(StreamDestroy)(s);
            free_pins();
        }
        store.total_bytes += uploaded;
        {
            STRIX_GN_API(Stream_t) s = nullptr;
            gpu::check(STRIX_GN_API(StreamCreateWithFlags)(&s, STRIX_GN_API(StreamNonBlocking)));
            store.cast_f32_mat_to_bf16(prefix + "ffn_gate_inp.weight", s);
            gpu::check(STRIX_GN_API(StreamSynchronize)(s));
            (void)STRIX_GN_API(StreamDestroy)(s);
        }
        loaded = true;
        std::cout << "MTP loaded: " << keep.size() << " tensors ("
                  << std::fixed << std::setprecision(2) << (double(uploaded) / double(1ULL << 30))
                  << " GiB" << (ep_world > 1U ? ", EP2-sharded" : "")
                  << ", reusing main token_embd/output)\n";
    }

    void matvec(const std::string &name, const float *x, float *y, unsigned k, unsigned rows, float clamp,
                STRIX_GN_API(Stream_t) stream) const {
        GgmlType t{};
        const void *w = store.mat_ptr(name, t);
        if (t == GgmlType::BF16) {
            const unsigned smem = ((k <= 12288U) && ((k & 7U) == 0U)) ? (k * unsigned(sizeof(float))) : 0U;
            matvec_bf16_kernel<8><<<(rows + 7) / 8, 256, smem, stream>>>(
                static_cast<const std::uint16_t *>(w), x, y, k, rows, clamp);
        }
#ifdef __HIPCC__
        else if (t == GgmlType::Q8_0_SOA)
            matmat_q8_0_soa_hip_kernel<4, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
                static_cast<const std::uint8_t *>(w), x, y, k, rows, clamp);
        else if (t == GgmlType::IU4_G64_SOA)
            matmat_iu4_g64_soa_hip_kernel<4, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
                static_cast<const std::uint8_t *>(w), x, y, k, rows, clamp);
#else
        else if (t == GgmlType::Q8_0_SOA)
            matmat_q8_0_soa_cuda_kernel<4, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
                static_cast<const std::uint8_t *>(w), x, y, k, rows, clamp);
        else if (t == GgmlType::IU4_G64_SOA) {
            static const bool mtp_rpb16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MTP_RPB16") != nullptr);
            const unsigned smem = iu4_h2_smem_bytes(1U, k);
            if (rows > 4096U || (mtp_rpb16 && rows >= 3072U))
                matmat_iu4_g64_soa_cuda_kernel<16, 1><<<(rows + 15) / 16, 512, smem, stream>>>(
                    static_cast<const std::uint8_t *>(w), x, y, k, rows, clamp);
            else
                matmat_iu4_g64_soa_cuda_kernel<8, 1><<<(rows + 7) / 8, 256, smem, stream>>>(
                    static_cast<const std::uint8_t *>(w), x, y, k, rows, clamp);
        }
#endif
        else if (t == GgmlType::F32)
            matvec_f32_kernel<4><<<(rows + 3) / 4, 128, 0, stream>>>(
                static_cast<const float *>(w), x, y, k, rows, clamp);
        else
            throw std::runtime_error("unsupported MTP dtype: " + name);
    }

#ifdef __HIPCC__
    void draft_step_ep2_pre(const float *emb, const float *prev_hidden, const unsigned *d_pos,
                            STRIX_GN_API(Stream_t) stream, bool h_first = false,
                            bool skip_indexer = false) {
#if defined(STRIX_ROW_EP2)
        const std::string p = "blk." + std::to_string(layer_idx) + ".";
        const unsigned H = cfg.hidden;
        mtp_concat_norm_kernel<<<1, 256, 0, stream>>>(emb, prev_hidden, store.f32(p + "nextn.enorm.weight"),
                                                      store.f32(p + "nextn.hnorm.weight"), eh_cat.p, H,
                                                      cfg.rms_eps, h_first);
        matvec(p + "nextn.eh_proj.weight", eh_cat.p, h_buf.p, H * 2, H, -1.f, stream);
        rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, x_buf.p, store.f32(p + "attn_norm.weight"), H,
                                                   cfg.rms_eps);
        matvec(p + "attn_q.weight", x_buf.p, attn_q.p, H, cfg.attn_heads * cfg.head_dim, -1.f, stream);
        matvec(p + "attn_k.weight", x_buf.p, attn_k.p, H, cfg.head_dim, -1.f, stream);
        matvec(p + "attn_v.weight", x_buf.p, attn_v.p, H, cfg.head_dim, -1.f, stream);
        if (!skip_indexer) {
            matvec(p + "indexer.attn_k.weight", x_buf.p, idx_k.p, H, cfg.idx_dim, -1.f, stream);
            layernorm_fast_kernel<<<1, 256, 0, stream>>>(idx_k.p, idx_k.p, store.f32(p + "indexer.k_norm.weight"),
                                                         store.f32(p + "indexer.k_norm.bias"), cfg.idx_dim,
                                                         cfg.ln_eps);
        }
        attn_cache->step_device(attn_q.p, attn_k.p, attn_v.p, idx_k.p, attn_out.p, cfg.attn_heads, d_pos,
                                stream, skip_indexer ? 0U : cfg.idx_dim);
        matvec(p + "attn_output.weight", attn_out.p, y_buf.p, cfg.attn_heads * cfg.head_dim, H, -1.f, stream);
        mtp_add2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(h_buf.p, y_buf.p, nullptr, H);
        rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, shortcut_buf.p,
                                                   store.f32(p + "ffn_pre_exp_norm.weight"), H, cfg.rms_eps,
                                                   x_buf.p, store.f32(p + "ffn_norm.weight"));
        matvec(p + "ffn_gate_inp.weight", shortcut_buf.p, moe_logits.p, H, cfg.experts, -1.f, stream);
        route_fast_batch_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                      cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
        matvec(p + "ffn_latent_down.weight", shortcut_buf.p, moe_z.p, H, cfg.latent, -1.f, stream);

        const auto &up_exps = store.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = store.req(p + "ffn_down_exps.weight");
        if (tp2_moe) {
            const unsigned MINTER = local_moe_inter;
            moe_b17_up_compact_kernel<4><<<dim3((MINTER + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                up_exps.dev->p, moe_ids.p, moe_z.p, moe_act.p, cfg.latent, MINTER, cfg.top_k, cfg.expert_clamp);
            moe_b17_down_compact_kernel<4><<<dim3((cfg.latent + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                dn_exps.dev->p, moe_ids.p, moe_act.p, moe_slots.p, MINTER, cfg.latent);
            moe_combine_partial_batch_kernel<<<1, 256, 0, stream>>>(
                moe_slots.p, nullptr, moe_ids.p, moe_weights.p, moe_mixed.p,
                cfg.latent, cfg.top_k, cfg.expert_scale);
        } else {
            ep_remap_ids_kernel<<<(cfg.top_k + 255) / 256, 256, 0, stream>>>(
                moe_ids.p, ep_local_ids.p, cfg.top_k, ep_exp_start, ep_exp_count);
            moe_b17_up_compact_ep_kernel<4><<<dim3((4096 + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                up_exps.dev->p, ep_local_ids.p, moe_z.p, moe_act.p, cfg.latent, 4096, cfg.top_k, cfg.expert_clamp);
            moe_b17_down_compact_ep_kernel<4><<<dim3((cfg.latent + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                dn_exps.dev->p, ep_local_ids.p, moe_act.p, moe_slots.p, 4096, cfg.latent);
            moe_combine_partial_batch_kernel<<<1, 256, 0, stream>>>(
                moe_slots.p, nullptr, ep_local_ids.p, moe_weights.p, moe_mixed.p,
                cfg.latent, cfg.top_k, cfg.expert_scale);
        }
#else
        (void)emb; (void)prev_hidden; (void)d_pos; (void)stream; (void)h_first; (void)skip_indexer;
#endif
    }

    void draft_step_ep2_post(float *out_hidden, STRIX_GN_API(Stream_t) stream) {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        const std::string p = "blk." + std::to_string(layer_idx) + ".";
        const unsigned H = cfg.hidden;
        rmsnorm_rows_inplace_kernel<<<1, 256, 0, stream>>>(
            moe_mixed.p, store.f32(p + "ffn_routed_norm.weight"), cfg.latent, cfg.rms_eps);
        matvec(p + "ffn_latent_up.weight", moe_mixed.p, moe_up.p, cfg.latent, H, -1.f, stream);
        matvec(p + "ffn_up_shexp.weight", x_buf.p, shexp_act.p, H, 4096, cfg.expert_clamp, stream);
        matvec(p + "ffn_down_shexp.weight", shexp_act.p, shexp_out.p, 4096, H, -1.f, stream);
        mtp_add2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(h_buf.p, moe_up.p, shexp_out.p, H);
        rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, out_hidden,
                                                   store.f32(p + "nextn.shared_head_norm.weight"), H,
                                                   cfg.rms_eps);
#else
        (void)out_hidden; (void)stream;
#endif
    }
#endif

    void draft_step(const float *emb, const float *prev_hidden, const unsigned *d_pos, float *out_hidden,
                    STRIX_GN_API(Stream_t) stream, bool h_first = false,
                    const std::function<void()> &mark_dense = {},
                    const std::function<void()> &mark_moe = {},
                    const std::function<void()> &mark_other = {},
                    bool skip_indexer = false) {
        const std::string p = "blk." + std::to_string(layer_idx) + ".";
        const unsigned H = cfg.hidden;
        mtp_concat_norm_kernel<<<1, 256, 0, stream>>>(emb, prev_hidden, store.f32(p + "nextn.enorm.weight"),
                                                      store.f32(p + "nextn.hnorm.weight"), eh_cat.p, H,
                                                      cfg.rms_eps, h_first);
        if (mark_other) mark_other();
        matvec(p + "nextn.eh_proj.weight", eh_cat.p, h_buf.p, H * 2, H, -1.f, stream);
        if (mark_dense) mark_dense();
        rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, x_buf.p, store.f32(p + "attn_norm.weight"), H,
                                                   cfg.rms_eps);
        if (mark_other) mark_other();
#ifndef __HIPCC__
        {
            static const bool no_mtp_fuse = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_MTP_FUSE") != nullptr);
            static const bool mtp_rpb16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MTP_RPB16") != nullptr);
            const unsigned rq = cfg.attn_heads * cfg.head_dim, rk = cfg.head_dim, rv = cfg.head_dim;
            const unsigned ri = skip_indexer ? 0U : cfg.idx_dim;
            const unsigned tot_r = rq + rk + rv + ri;
            const auto &tq = store.req(p + "attn_q.weight");
            if (!no_mtp_fuse && tq.dtype == GgmlType::IU4_G64_SOA) {
                const unsigned h2_smem = iu4_h2_smem_bytes(1U, H);
                if (mtp_rpb16)
                    matmat_soa_attn4_cuda_kernel<true, 16, 1><<<(tot_r + 15) / 16, 512, h2_smem, stream>>>(
                        tq.dev->p, attn_q.p, rq,
                        store.req(p + "attn_k.weight").dev->p, attn_k.p, rk,
                        store.req(p + "attn_v.weight").dev->p, attn_v.p, rv,
                        store.req(p + "indexer.attn_k.weight").dev->p, idx_k.p, ri,
                        x_buf.p, H);
                else
                    matmat_soa_attn4_cuda_kernel<true, 8, 1><<<(tot_r + 7) / 8, 256, h2_smem, stream>>>(
                        tq.dev->p, attn_q.p, rq,
                        store.req(p + "attn_k.weight").dev->p, attn_k.p, rk,
                        store.req(p + "attn_v.weight").dev->p, attn_v.p, rv,
                        store.req(p + "indexer.attn_k.weight").dev->p, idx_k.p, ri,
                        x_buf.p, H);
            } else if (!no_mtp_fuse && tq.dtype == GgmlType::Q8_0_SOA) {
                matmat_soa_attn4_cuda_kernel<false, 4, 1><<<(tot_r + 3) / 4, 128, 0, stream>>>(
                    tq.dev->p, attn_q.p, rq,
                    store.req(p + "attn_k.weight").dev->p, attn_k.p, rk,
                    store.req(p + "attn_v.weight").dev->p, attn_v.p, rv,
                    store.req(p + "indexer.attn_k.weight").dev->p, idx_k.p, ri,
                    x_buf.p, H);
            } else if (!no_mtp_fuse && tq.dtype == GgmlType::BF16) {
                matvec_bf16_attn4_kernel<8><<<(tot_r + 7) / 8, 256, H * sizeof(float), stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tq.dev->p), attn_q.p, rq,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_k.weight").dev->p), attn_k.p, rk,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_v.weight").dev->p), attn_v.p, rv,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "indexer.attn_k.weight").dev->p), idx_k.p, ri,
                    x_buf.p, H);
            } else {
                matvec(p + "attn_q.weight", x_buf.p, attn_q.p, H, rq, -1.f, stream);
                matvec(p + "attn_k.weight", x_buf.p, attn_k.p, H, rk, -1.f, stream);
                matvec(p + "attn_v.weight", x_buf.p, attn_v.p, H, rv, -1.f, stream);
                if (!skip_indexer)
                    matvec(p + "indexer.attn_k.weight", x_buf.p, idx_k.p, H, cfg.idx_dim, -1.f, stream);
            }
        }
#else
        matvec(p + "attn_q.weight", x_buf.p, attn_q.p, H, cfg.attn_heads * cfg.head_dim, -1.f, stream);
        matvec(p + "attn_k.weight", x_buf.p, attn_k.p, H, cfg.head_dim, -1.f, stream);
        matvec(p + "attn_v.weight", x_buf.p, attn_v.p, H, cfg.head_dim, -1.f, stream);
        if (!skip_indexer)
            matvec(p + "indexer.attn_k.weight", x_buf.p, idx_k.p, H, cfg.idx_dim, -1.f, stream);
#endif
        if (mark_dense) mark_dense();
        if (!skip_indexer)
            layernorm_fast_kernel<<<1, 256, 0, stream>>>(idx_k.p, idx_k.p, store.f32(p + "indexer.k_norm.weight"),
                                                         store.f32(p + "indexer.k_norm.bias"), cfg.idx_dim,
                                                         cfg.ln_eps);
        attn_cache->step_device(attn_q.p, attn_k.p, attn_v.p, idx_k.p, attn_out.p, cfg.attn_heads, d_pos,
                                stream, skip_indexer ? 0U : cfg.idx_dim);
        if (mark_other) mark_other();
        matvec(p + "attn_output.weight", attn_out.p, y_buf.p, cfg.attn_heads * cfg.head_dim, H, -1.f, stream);
        if (mark_dense) mark_dense();
        mtp_add2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(h_buf.p, y_buf.p, nullptr, H);

        rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, shortcut_buf.p,
                                                   store.f32(p + "ffn_pre_exp_norm.weight"), H, cfg.rms_eps,
                                                   x_buf.p, store.f32(p + "ffn_norm.weight"));
        if (mark_other) mark_other();
#ifndef __HIPCC__
        {
            static const bool no_mtp_fuse = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_MTP_FUSE") != nullptr);
            const auto &tg = store.req(p + "ffn_gate_inp.weight");
            if (!no_mtp_fuse && tg.dtype == GgmlType::IU4_G64_SOA) {
                const unsigned h2_smem = iu4_h2_smem_bytes(1U, H);
                matmat_soa_pair_cuda_kernel<true, 8, 1><<<(cfg.experts + cfg.latent + 7) / 8, 256, h2_smem, stream>>>(
                    tg.dev->p, moe_logits.p, cfg.experts,
                    store.req(p + "ffn_latent_down.weight").dev->p, moe_z.p, cfg.latent,
                    shortcut_buf.p, H);
                if (mark_dense) mark_dense();
                route_fast_batch_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                              cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
                if (mark_other) mark_other();
            } else if (!no_mtp_fuse && tg.dtype == GgmlType::Q8_0_SOA) {
                matmat_soa_pair_cuda_kernel<false, 4, 1><<<(cfg.experts + cfg.latent + 3) / 4, 128, 0, stream>>>(
                    tg.dev->p, moe_logits.p, cfg.experts,
                    store.req(p + "ffn_latent_down.weight").dev->p, moe_z.p, cfg.latent,
                    shortcut_buf.p, H);
                if (mark_dense) mark_dense();
                route_fast_batch_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                              cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
                if (mark_other) mark_other();
            } else if (!no_mtp_fuse && tg.dtype == GgmlType::BF16) {
                matvec_bf16_pair_kernel<8><<<(cfg.experts + cfg.latent + 7) / 8, 256, H * sizeof(float), stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tg.dev->p), moe_logits.p, cfg.experts,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ffn_latent_down.weight").dev->p),
                    moe_z.p, cfg.latent, shortcut_buf.p, H);
                if (mark_dense) mark_dense();
                route_fast_batch_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                              cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
                if (mark_other) mark_other();
            } else {
                matvec(p + "ffn_gate_inp.weight", shortcut_buf.p, moe_logits.p, H, cfg.experts, -1.f, stream);
                if (mark_dense) mark_dense();
                route_fast_batch_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                              cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
                if (mark_other) mark_other();
                matvec(p + "ffn_latent_down.weight", shortcut_buf.p, moe_z.p, H, cfg.latent, -1.f, stream);
                if (mark_dense) mark_dense();
            }
        }
#else
        matvec(p + "ffn_gate_inp.weight", shortcut_buf.p, moe_logits.p, H, cfg.experts, -1.f, stream);
        if (mark_dense) mark_dense();
        route_fast_batch_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                      cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
        if (mark_other) mark_other();
        matvec(p + "ffn_latent_down.weight", shortcut_buf.p, moe_z.p, H, cfg.latent, -1.f, stream);
        if (mark_dense) mark_dense();
#endif

        const auto &up_exps = store.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = store.req(p + "ffn_down_exps.weight");
#ifdef __HIPCC__
        if (up_exps.dtype == GgmlType::MXFP4_SOA) {
            moe_mxfp4_soa_up_compact_kernel<4><<<dim3((4096 + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                up_exps.dev->p, moe_ids.p, moe_z.p, moe_act.p, cfg.experts, cfg.latent, 4096, cfg.top_k, cfg.expert_clamp);
        } else {
            moe_b17_up_compact_kernel<4><<<dim3((4096 + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                up_exps.dev->p, moe_ids.p, moe_z.p, moe_act.p, cfg.latent, 4096, cfg.top_k, cfg.expert_clamp);
        }
        if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
            moe_mxfp4_soa_down_compact_kernel<4><<<dim3((cfg.latent + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                dn_exps.dev->p, moe_ids.p, moe_act.p, moe_slots.p, cfg.experts, 4096, cfg.latent);
        } else {
            moe_b17_down_compact_kernel<4><<<dim3((cfg.latent + 3) / 4, cfg.top_k), 128, 0, stream>>>(
                dn_exps.dev->p, moe_ids.p, moe_act.p, moe_slots.p, 4096, cfg.latent);
        }
#else
        if (up_exps.dtype == GgmlType::MXFP4_SOA && cfg.latent == 768U) {
            moe_mxfp4_soa_up_sub4_ih2_kernel<64><<<dim3((4096 + 63) / 64, cfg.top_k), 256, 0, stream>>>(
                up_exps.dev->p, moe_ids.p, moe_z.p, moe_act.p, cfg.experts, cfg.latent, 4096, cfg.expert_clamp, 0U);
        } else if (cfg.latent == 768U) {
            moe_b17_up_sub4_ih2_kernel<64><<<dim3((4096 + 63) / 64, cfg.top_k), 256, 0, stream>>>(
                up_exps.dev->p, moe_ids.p, moe_z.p, moe_act.p, cfg.latent, 4096, cfg.expert_clamp, 0U);
        } else {
            moe_b17_up_fast_kernel<8><<<dim3((4096 + 7) / 8, cfg.top_k), 256, 0, stream>>>(
                up_exps.dev->p, moe_ids.p, moe_z.p, moe_act.p, cfg.latent, 4096, cfg.expert_clamp, 0U);
        }
        if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
            moe_mxfp4_soa_down_sub16_ih2_kernel<16><<<dim3((cfg.latent + 15) / 16, cfg.top_k), 256, 0, stream>>>(
                dn_exps.dev->p, moe_ids.p, moe_act.p, moe_slots.p, cfg.experts, 4096, cfg.latent);
        } else {
            moe_b17_down_sub16_ih2_kernel<16><<<dim3((cfg.latent + 15) / 16, cfg.top_k), 256, 0, stream>>>(
                dn_exps.dev->p, moe_ids.p, moe_act.p, moe_slots.p, 4096, cfg.latent);
        }
#endif
        if (mark_moe) mark_moe();
        moe_combine_rmsnorm_kernel<<<1, 256, 0, stream>>>(moe_slots.p, moe_weights.p,
                                                          store.f32(p + "ffn_routed_norm.weight"), moe_mixed.p,
                                                          cfg.latent, cfg.top_k, cfg.expert_scale, cfg.rms_eps);
        if (mark_other) mark_other();
        matvec(p + "ffn_latent_up.weight", moe_mixed.p, moe_up.p, cfg.latent, H, -1.f, stream);
        matvec(p + "ffn_up_shexp.weight", x_buf.p, shexp_act.p, H, 4096, cfg.expert_clamp, stream);
        matvec(p + "ffn_down_shexp.weight", shexp_act.p, shexp_out.p, 4096, H, -1.f, stream);
        if (mark_dense) mark_dense();
        mtp_add2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(h_buf.p, moe_up.p, shexp_out.p, H);
        rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, out_hidden,
                                                   store.f32(p + "nextn.shared_head_norm.weight"), H,
                                                   cfg.rms_eps);
        if (mark_other) mark_other();
    }
};

// ---------------------------------------------------------------------------
// EP2 transport hook interface (supplied by run.cu to reuse PartialLink /
// dist::open_pair / GpuDirectExchange without circular header inclusion).
// ---------------------------------------------------------------------------
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
// Match src/dist_communicator.cpp mixed-layout 65536:host rule: smaller payloads use usb4-host.
inline constexpr std::size_t kDirectMinBytes = 65536U;

namespace wire = strix::pair::int8_g256_wire;
namespace join = strix::hip::core::nano_mapped_join;
using EpPolicy = std::array<std::uint32_t, 11>;

struct Ep2Hooks {
    std::function<void(const EpPolicy&)> agree;
    std::function<void(std::span<const unsigned>, float *, std::size_t)> exchange_sum_f32;
    std::function<void(std::span<const unsigned>, const std::uint16_t *, std::uint16_t *, std::size_t)> exchange_raw_u16;
    std::function<void(unsigned *, float *, unsigned)> exchange_argmax;
    // Single-stream split exchange handle (owned by run.cu via strix::dist::SplitAllReduce).
    struct SplitExchange {
        std::function<bool()> has_more;
        std::function<bool()> is_done;
        std::function<bool()> advance;
        std::function<void()> finish;
        explicit operator bool() const noexcept { return bool(finish); }
    };
    // Returns true if GPU-direct handled the exchange on `stream`.
    std::function<bool(hipStream_t, const std::byte *, std::byte *, std::size_t, unsigned, std::size_t, bool)> direct_exchange;
    std::function<SplitExchange(hipStream_t, const std::byte *, std::byte *, std::size_t, unsigned, std::size_t)> direct_split_start;
    std::function<std::size_t(std::size_t)> split_first_chunk_bytes;
    std::function<void(hipStream_t)> direct_quiesce;
    // Raw host transport hooks for pair wavefront prefill (LinkMux / window_ring).
    std::function<void(std::span<const std::byte>)> host_send;
    std::function<void(std::span<std::byte>)> host_receive;
    std::function<void(const std::string &)> host_abort;
    std::function<void(std::ostream &)> print_stats;
    bool has_direct = false;
    explicit operator bool() const noexcept { return bool(exchange_sum_f32); }
};
using Ep2Factory = std::function<Ep2Hooks(unsigned rank, unsigned world, const std::string &peer,
                                          unsigned timeout_s, std::size_t width)>;
#endif

inline bool wmma_decode_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_NANO_WMMA_DECODE", false);
    return enabled;
}

inline bool bf16_band128_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_NANO_BF16_BAND128", false);
    return enabled;
}

inline bool &t8_q8_1_turbo_default() {
    static bool enabled = false;
    return enabled;
}

inline bool &t16_fp8_turbo_default() {
    static bool enabled = false;
    return enabled;
}

inline bool t16_fp8_enabled() {
    static const int env_override = []() {
        const char *v = strix::envcfg::lookup_unrecorded("STRIX_NANO_T16_FP8");
        return v == nullptr ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (env_override >= 0) return env_override != 0;
#ifndef __HIPCC__
    return t16_fp8_turbo_default();
#else
    return false;
#endif
}

inline bool t8_q8_1_enabled() {
    static const int env_override = []() {
        const char *v = strix::envcfg::lookup_unrecorded("STRIX_NANO_T8_Q8_1");
        return v == nullptr ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (env_override >= 0) return env_override != 0;
#ifdef __HIPCC__
    return t8_q8_1_turbo_default();
#else
    return false;
#endif
}

inline bool &moe_q8_1_turbo_default() {
    static bool enabled = false;
    return enabled;
}

#ifdef __HIPCC__
inline bool masked_t16_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_NANO_MASKED_T16", false);
    return enabled;
}

inline unsigned masked_width(unsigned rows) {
    if (rows < 5U || rows == 8U || rows >= 16U || !masked_t16_enabled()) return 0U;
    return rows < 8U ? 8U : 16U;
}

inline bool multi_q8_1_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_NANO_MULTI_Q8_1", false);
    return enabled;
}
#endif

inline bool moe_q8_1_enabled() {
    static const int env_override = []() {
        const char *v = strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_Q8_1");
        return v == nullptr ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (env_override >= 0) return env_override != 0;
#ifdef __HIPCC__
    return moe_q8_1_turbo_default();
#else
    return false;
#endif
}

inline bool dense_iu4a4_enabled() {
    static const bool enabled = []() -> bool {
        const char *raw = strix::envcfg::text("STRIX_NANO_DENSE_IU4A4");
        if (raw == nullptr || raw[0] == '\0') {
            strix::envcfg::record("STRIX_NANO_DENSE_IU4A4", raw, "0");
            return false;
        }
        bool on = false;
        if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "on") == 0) {
            on = true;
        } else if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0) {
            on = false;
        } else {
            throw std::invalid_argument(std::string("STRIX_NANO_DENSE_IU4A4=") + raw + ": expected 0|1|false|true|off|on");
        }
        strix::envcfg::record("STRIX_NANO_DENSE_IU4A4", raw, on ? "1" : "0");
        return on;
    }();
    return enabled;
}

// ---------------------------------------------------------------------------
// Unified Resident Nano Runner (Blackwell BF16 TC MoE + reg GDP + MTP Graphs)
// ---------------------------------------------------------------------------
struct NanoRunner {
    ModelConfig cfg;
    ResidentStore store;
    struct EmbedOverride {
        unsigned prompt_pos = 0U;
        unsigned count = 0U;
        const std::uint16_t *d_bf16_rows = nullptr;  // device pointer to [count][hidden] BF16 rows
    };
    std::vector<EmbedOverride> embed_overrides;
    bool override_active = false;
    unsigned active_override_pos0 = 0U;
    unsigned capacity = 4096;
    unsigned prefill_chunk = 2048;
    bool use_graph = true;
    bool profile_prefill = false;
    bool profile_decode = false;
    bool split_kv_enabled = false;
    unsigned ep_rank = 0U;
    unsigned ep_world = 1U;
    unsigned ep_exp_start = 0U;
    unsigned ep_exp_count = 0U;
    unsigned ep_vocab_start = 0U;
    unsigned ep_vocab_count = 0U;
    unsigned ep_argmax_blocks = 0U;
    bool tp2_shexp = false;
    bool tp2_dense = false;
    bool tp2_gdp = false;
    bool tp2_attn = false;
    bool tp2_moe = false;
    bool window_ring_mode = false;
    unsigned local_gdp_heads = 24U;
    unsigned local_attn_heads = 16U;
    unsigned local_dinter = 12288U;
    unsigned local_shexp_inter = 4096U;
    unsigned local_moe_inter = 4096U;
#ifndef __HIPCC__
    struct RotLutLayer {
        std::unique_ptr<gpu::Buffer<std::uint8_t>> up_dev;
        std::unique_ptr<gpu::Buffer<std::uint8_t>> dn_dev;
        std::size_t up_stride = 0U;
        std::size_t dn_stride = 0U;
        bool ready = false;
    };
    struct RotLutLinearEpilogue {
        static constexpr unsigned kMatrices = 1U;
        __device__ __forceinline__ static float value(float a, float) { return a; }
    };
    std::vector<RotLutLayer> rot_lut_layers;
    bool rot_lut_loaded = false;

    void load_rot_lut_dir(const std::string &dir) {
        if (dir.empty()) return;
        namespace fs = std::filesystem;
        rot_lut_layers.clear();
        rot_lut_layers.resize(cfg.n_layers);
        unsigned loaded = 0U;
        for (unsigned l = 0U; l < cfg.n_layers; ++l) {
            char fname[32];
            std::snprintf(fname, sizeof(fname), "moe-%02u.rotlut", l);
            const fs::path p = fs::path(dir) / fname;
            if (!fs::exists(p)) continue;
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("rot-lut: cannot open " + p.string());
            const auto file_bytes = static_cast<std::size_t>(f.tellg());
            if (file_bytes < 64U) throw std::runtime_error("rot-lut: truncated header in " + p.string());
            f.seekg(0);
            std::uint8_t hdr[64]{};
            f.read(reinterpret_cast<char *>(hdr), 64);
            if (std::memcmp(hdr, "NCRTLT01", 8) != 0)
                throw std::runtime_error("rot-lut: bad magic (expected NCRTLT01) in " + p.string());
            std::uint64_t up_bytes = 0U, dn_bytes = 0U;
            std::memcpy(&up_bytes, hdr + 16, 8);
            std::memcpy(&dn_bytes, hdr + 24, 8);
            if (64U + up_bytes + dn_bytes > file_bytes || cfg.experts == 0U || up_bytes == 0U || dn_bytes == 0U)
                throw std::runtime_error("rot-lut: invalid section sizes in " + p.string());
            auto &slot = rot_lut_layers[l];
            slot.up_stride = static_cast<std::size_t>(up_bytes / cfg.experts);
            slot.dn_stride = static_cast<std::size_t>(dn_bytes / cfg.experts);
            std::vector<std::uint8_t> buf(static_cast<std::size_t>(up_bytes));
            f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(up_bytes));
            slot.up_dev = std::make_unique<gpu::Buffer<std::uint8_t>>(buf.size());
            gpu::check(cudaMemcpy(slot.up_dev->p, buf.data(), buf.size(), cudaMemcpyHostToDevice));
            buf.resize(static_cast<std::size_t>(dn_bytes));
            f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(dn_bytes));
            slot.dn_dev = std::make_unique<gpu::Buffer<std::uint8_t>>(buf.size());
            gpu::check(cudaMemcpy(slot.dn_dev->p, buf.data(), buf.size(), cudaMemcpyHostToDevice));
            slot.ready = true;
            ++loaded;
        }
        rot_lut_loaded = (loaded > 0U);
        std::cout << "[rot-lut] loaded " << loaded << "/" << cfg.n_layers << " layers from " << dir << "\n";
    }
#endif
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    Ep2Hooks ep_hooks;
    strix::hip::core::nano_mapped_join::PinnedHostBuffer<unsigned> ep_h_ids;
    strix::hip::core::nano_mapped_join::PinnedHostBuffer<float> ep_h_vals;
    strix::hip::core::nano_mapped_join::PinnedHostBuffer<float> ep_h_mixed;
    strix::hip::core::nano_mapped_join::PinnedHostBuffer<std::uint16_t> ep_h_tx_u16, ep_h_rx_u16;
    join::StreamJoin ep_mapped_join;
    wire::WireFormat decode_wire = wire::WireFormat::fp32;

    void agree_ep_policy(unsigned draft, std::string_view tier, unsigned batch) {
        const auto requested = wire::decode_compact_wire_mode(wire::WireFormat::bf16);
        const bool mapped = join::mapped_decode_join_enabled() && !window_ring_mode;
        decode_wire = mapped ? requested : wire::WireFormat::fp32;
        const unsigned layout = unsigned(tp2_shexp) | (unsigned(tp2_dense) << 1U) |
            (unsigned(tp2_gdp) << 2U) | (unsigned(tp2_attn) << 3U) | (unsigned(tp2_moe) << 4U) |
            (unsigned(window_ring_mode) << 5U);
        const unsigned overlap = unsigned(pf_mixer_overlap_enabled()) | (unsigned(pf_ffn_overlap_enabled()) << 1U);
        ep_hooks.agree({0x45503201U, ep_rank, layout, wire::encode_decode_compact_wire(decode_wire),
                        unsigned(ep_hooks.has_direct), overlap, prefill_chunk, draft, batch,
                        tier == "exact" ? 0U : (tier == "fast" ? 1U : 2U),
                        unsigned(draft_shortlist_enabled) | (unsigned(draft_shortlist_replicated) << 1U)});
        if (tier == "exact" && decode_wire == wire::WireFormat::int8_g256)
            throw std::invalid_argument("INT8 decode wire requires fast or turbo");
        std::cout << "EP2 decode wire=" << wire::wire_format_name(decode_wire)
                  << " direct_decode=" << (direct_decode() ? "on" : "off")
                  << " shared_inter=" << local_shexp_inter << "\n";
    }

    bool direct_decode() const {
        return decode_wire == wire::WireFormat::int8_g256 && ep_hooks.has_direct;
    }
    static constexpr unsigned kEpMaxGraphT = 4U;
    struct EpExchangePt {
        float *d_mixed = nullptr;
        unsigned *d_ids = nullptr;
        size_t n_floats = 0;
        size_t n_ids = 0;
        float *d_mixed2 = nullptr;
        size_t n_floats2 = 0;
        unsigned tag = 0U;
        DecodeGraph post_graph;
        EpExchangePt(float *m, unsigned *id, size_t nf, size_t ni,
                     float *m2 = nullptr, size_t nf2 = 0, unsigned tg = 0U)
            : d_mixed(m), d_ids(id), n_floats(nf), n_ids(ni),
              d_mixed2(m2), n_floats2(nf2), tag(tg) {}
    };
    struct EpFwdGraphSeq {
        DecodeGraph pre_graph;
        std::vector<std::unique_ptr<EpExchangePt>> exchanges;
        const unsigned *d_pos0 = nullptr;
        bool captured = false;
        bool capturing = false;
        DecodeGraph *cur_graph = nullptr;
        void reset() {
            pre_graph.reset();
            exchanges.clear();
            d_pos0 = nullptr;
            captured = false;
            capturing = false;
            cur_graph = nullptr;
        }
    };
    EpFwdGraphSeq ep_fwd_graphs[kEpMaxGraphT + 1][2];
    EpFwdGraphSeq *ep_active_seq = nullptr;
    struct EpMtpGraphPair {
        DecodeGraph pre_graph;
        DecodeGraph post_graph;
        bool captured = false;
        void reset() { pre_graph.reset(); post_graph.reset(); captured = false; }
    };
    EpMtpGraphPair ep_mtp_graphs[5];
#endif

    // Buffer counts are physical float words throughout copies, snapshots and cohort
    // storage. Only recurrence kernels address logical StateT elements.
    struct GdpStorage {
        gpu::Buffer<float> memory, history;
        explicit GdpStorage(unsigned heads)
            : memory(size_t(heads) * 128 * 64 * gdp_mem_elem_bytes() / sizeof(float)),
              history(size_t(heads) * gpu::Recurrent<128, 64, 3, 4>::W * 4) {
            memory.zero();
            history.zero();
        }
    };
    std::map<unsigned, std::unique_ptr<GdpStorage>> gdp_state;
    std::map<unsigned, std::unique_ptr<gpu::Buffer<float>>> gdp_log_a;
    std::map<unsigned, std::unique_ptr<DeviceAttnCache>> attn_cache;
    unsigned concurrency = 1U;
    std::map<unsigned, std::unique_ptr<gpu::Buffer<float>>> gdp_mem_slots;
    std::map<unsigned, std::unique_ptr<gpu::Buffer<float>>> gdp_hist_slots;
    std::map<unsigned, std::unique_ptr<gpu::Buffer<float>>> gdp_mem_snap_slots;
    std::map<unsigned, std::unique_ptr<gpu::Buffer<float>>> gdp_hist_snap_slots;
    std::map<unsigned, std::unique_ptr<MultiSlotAttnCache>> attn_cache_slots;
    std::unique_ptr<gpu::Buffer<unsigned>> d_pos_slots;
    DecodeGraph multislot_decode_graph;
    std::unique_ptr<gpu::Buffer<unsigned>> d_mtp_pos_slots;
    std::unique_ptr<gpu::Buffer<unsigned>> d_slot_tok_ids;
    std::unique_ptr<gpu::Buffer<unsigned>> d_slot_draft_ids;
    std::unique_ptr<gpu::Buffer<unsigned>> d_slot_accept;
    std::unique_ptr<gpu::Buffer<float>> mtp_prev_h_slots;
    std::unique_ptr<gpu::Buffer<float>> mtp_emb_slots;
    std::unique_ptr<gpu::Buffer<float>> mtp_eh_cat_slots;
    std::unique_ptr<gpu::Buffer<float>> mtp_h_out_slots;
    DecodeGraph multislot_mtp_graph;
    struct GdpSnap {
        std::unique_ptr<gpu::Buffer<float>> mem, hist;
        unsigned stride_mem = 0, stride_hist = 0, cap = 0;
    };
    std::map<unsigned, GdpSnap> gdp_snaps;

    STRIX_GN_API(Stream_t) stream = nullptr;
    CublasCtx cublas;
    DecodeGraph decode_graph;
    DecodeGraph mtp_graphs[6]; // indexed by K in 1..5
    std::unique_ptr<MtpDrafter> mtp_drafter;
#ifdef __HIPCC__
    struct NanoScreenedHead {
        using Plan = core::screened_head_plan::ResidentPlan;
        using PlaneView = core::screened_head_plan::PlaneView;
        using HeadSpec = core::screened_head_plan::HeadSpec;
        static constexpr unsigned kCapacity = core::screened_head_plan::kCapacity;
        std::unique_ptr<gpu::Buffer<std::uint8_t>> data, scratch;
        std::unique_ptr<gpu::Buffer<float>> residual, amplitude;
        std::unique_ptr<gpu::Buffer<float>> sh4_upper, sh4_value;
        std::unique_ptr<gpu::Buffer<unsigned>> sh4_ids, sh4_fallback;
        std::unique_ptr<gpu::Buffer<strix::hip::core::screen_head_4bit::State>> sh4_state;
        strix::hip::core::screen_head_4bit::PlaneView sh4_view{};
        strix::hip::core::screen_head_4bit::Bound sh4_bound{};
        PlaneView view{};
        core::screened_head::Bound bound{};
        HeadSpec head{};
        size_t total_bytes = 0, shared_limit = 0;
        unsigned max_lanes = 0;
        bool is_4bit = false;
        bool ok = false;

        NanoScreenedHead(const void *dev_w, GgmlType w_type, unsigned rows, unsigned width, unsigned bits,
                         unsigned lanes, hipStream_t stream) {
            if (bits == 4U) {
                namespace sh4 = strix::hip::core::screen_head_4bit;
                if (!sh4::width_supported(width) || rows == 0U) return;
                sh4::Plane plane;
                if (w_type == GgmlType::Q8_0) {
                    const std::size_t q8_rb = std::size_t(width / 32U) * 34U;
                    const auto *dev_q8 = reinterpret_cast<const std::uint8_t *>(dev_w);
                    std::vector<std::uint8_t> host(std::size_t(rows) * q8_rb);
                    gpu::check(hipMemcpyAsync(host.data(), dev_q8, host.size(), hipMemcpyDeviceToHost, stream));
                    gpu::check(hipStreamSynchronize(stream));
                    plane = sh4::build_plane_from_q8_0(host.data(), q8_rb, rows, width);
                    head = HeadSpec{nullptr, rows, width, 0.0F, {}, dev_q8, q8_rb};
                } else if (w_type == GgmlType::BF16) {
                    const auto *dev_bf16 = reinterpret_cast<const std::uint16_t *>(dev_w);
                    std::vector<std::uint16_t> host(std::size_t(rows) * width);
                    gpu::check(hipMemcpyAsync(host.data(), dev_bf16, host.size() * sizeof(std::uint16_t),
                                              hipMemcpyDeviceToHost, stream));
                    gpu::check(hipStreamSynchronize(stream));
                    plane = sh4::build_plane_from_bf16(host.data(), rows, width);
                    head = HeadSpec{dev_bf16, rows, width, 0.0F};
                } else {
                    return;
                }
                if (!plane.usable) return;
                data = std::make_unique<gpu::Buffer<std::uint8_t>>(plane.data.size());
                data->put(plane.data);
                residual = std::make_unique<gpu::Buffer<float>>(plane.residual.size());
                residual->put(plane.residual);
                amplitude = std::make_unique<gpu::Buffer<float>>(plane.amplitude.size());
                amplitude->put(plane.amplitude);
                sh4_upper = std::make_unique<gpu::Buffer<float>>(std::size_t(rows));
                sh4_value = std::make_unique<gpu::Buffer<float>>(1U);
                sh4_ids = std::make_unique<gpu::Buffer<unsigned>>(std::size_t(kCapacity));
                sh4_fallback = std::make_unique<gpu::Buffer<unsigned>>(1U);
                sh4_state = std::make_unique<gpu::Buffer<sh4::State>>(1U);
                sh4_view = plane.view(data->p, residual->p, amplitude->p);
                sh4_bound = sh4::make_bound(width);
                total_bytes = plane.bytes() + std::size_t(rows) * sizeof(float)
                    + std::size_t(kCapacity) * sizeof(unsigned) + sizeof(sh4::State);
                max_lanes = lanes;
                is_4bit = true;
                ok = true;
                return;
            }
            if (w_type == GgmlType::Q8_0) {
                const std::size_t q8_rb = std::size_t(width / 32U) * 34U;
                const auto *dev_q8 = reinterpret_cast<const std::uint8_t *>(dev_w);
                if (!core::screened_head_plan::head_shape_supported(dev_q8, rows, width, bits)) return;
                std::vector<std::uint8_t> host(std::size_t(rows) * q8_rb);
                gpu::check(hipMemcpyAsync(host.data(), dev_q8, host.size(), hipMemcpyDeviceToHost, stream));
                gpu::check(hipStreamSynchronize(stream));
                const auto plan = core::screened_head_plan::plan_resident_q8(host.data(), q8_rb, rows, width, bits);
                host.clear(); host.shrink_to_fit();
                if (!plan.usable) return;
                data = std::make_unique<gpu::Buffer<std::uint8_t>>(plan.plane.data.size());
                data->put(plan.plane.data);
                residual = std::make_unique<gpu::Buffer<float>>(plan.plane.residual.size());
                residual->put(plan.plane.residual);
                amplitude = std::make_unique<gpu::Buffer<float>>(plan.plane.amplitude.size());
                amplitude->put(plan.plane.amplitude);
                const size_t scratch_b = (lanes == 1U)
                    ? plan.layout.bytes
                    : core::screened_head_plan::lanes_layout(rows, kCapacity, lanes).bytes;
                scratch = std::make_unique<gpu::Buffer<std::uint8_t>>(scratch_b);
                int dev = 0;
                gpu::check(hipGetDevice(&dev));
                shared_limit = core::hip_screened_head::shared_limit(dev);
                view = core::screened_head_plan::make_view(
                    plan, data->p, residual->p, amplitude->p, rows, width, plan.plane.layout.bits);
                bound = plan.bound;
                head = HeadSpec{nullptr, rows, width, 0.0F, {}, dev_q8, q8_rb};
                total_bytes = plan.plane.bytes() + scratch_b;
                max_lanes = lanes;
                ok = true;
                return;
            }
            const auto *dev_bf16 = reinterpret_cast<const std::uint16_t *>(dev_w);
            if (!core::screened_head_plan::head_shape_supported(dev_bf16, rows, width, bits)) return;
            std::vector<std::uint16_t> host(size_t(rows) * width);
            gpu::check(hipMemcpyAsync(host.data(), dev_bf16, host.size() * sizeof(std::uint16_t),
                                      hipMemcpyDeviceToHost, stream));
            gpu::check(hipStreamSynchronize(stream));
            const auto plan = core::screened_head_plan::plan_resident(host, rows, width, bits);
            host.clear(); host.shrink_to_fit();
            if (!plan.usable) return;
            data = std::make_unique<gpu::Buffer<std::uint8_t>>(plan.plane.data.size());
            data->put(plan.plane.data);
            residual = std::make_unique<gpu::Buffer<float>>(plan.plane.residual.size());
            residual->put(plan.plane.residual);
            amplitude = std::make_unique<gpu::Buffer<float>>(plan.plane.amplitude.size());
            amplitude->put(plan.plane.amplitude);
            const size_t scratch_b = (lanes == 1U)
                ? plan.layout.bytes
                : core::screened_head_plan::lanes_layout(rows, kCapacity, lanes).bytes;
            scratch = std::make_unique<gpu::Buffer<std::uint8_t>>(scratch_b);
            int dev = 0;
            gpu::check(hipGetDevice(&dev));
            shared_limit = core::hip_screened_head::shared_limit(dev);
            view = core::screened_head_plan::make_view(
                plan, data->p, residual->p, amplitude->p, rows, width, plan.plane.layout.bits);
            bound = plan.bound;
            head = HeadSpec{dev_bf16, rows, width, 0.0F};
            total_bytes = plan.plane.bytes() + scratch_b;
            max_lanes = lanes;
            ok = true;
        }
        bool usable() const noexcept { return ok; }
        size_t device_bytes() const noexcept { return total_bytes; }
        hipError_t enqueue(const float *x, HipGreedyRowsReply *reply, hipStream_t s) const {
            if (is_4bit) {
                namespace sh4 = strix::hip::core::screen_head_4bit;
                const hipError_t err = sh4::enqueue_screen_4bit_pass1_and_compact(
                    sh4_view, sh4_bound, x, sh4_state->p, sh4_upper->p, sh4_ids->p, kCapacity, s);
                if (err != hipSuccess) return err;
                return sh4::enqueue_screen_4bit_pass2_argmax(
                    sh4_state->p, sh4_ids->p, head.rows, head.width,
                    head.q8_data, head.q8_row_bytes, head.weights, x,
                    &reply->token, sh4_value->p, &reply->status, sh4_fallback->p, s);
            }
            return core::hip_screened_head::enqueue_screened_greedy(
                view, bound, head, x, scratch->p, kCapacity, reply, s);
        }
        hipError_t enqueue_lanes(const float *x, unsigned lanes, unsigned x_stride,
                                 HipGreedyRowsReply *replies, hipStream_t s) const {
            if (is_4bit) {
                for (unsigned i = 0U; i < lanes; ++i) {
                    const hipError_t err = enqueue(x + std::size_t(i) * x_stride, replies + i, s);
                    if (err != hipSuccess) return err;
                }
                return hipSuccess;
            }
            const unsigned per = core::screened_head_plan::pass1_lanes(head.width, lanes, shared_limit);
            const core::screened_head_plan::Launch launch{
                view, bound, head, x, scratch->p, kCapacity, lanes, x_stride, {}, per == 0U ? 1U : per};
            return core::hip_screened_head::enqueue_screened_greedy_lanes(launch, replies, s);
        }
    };
    std::unique_ptr<NanoScreenedHead> screened_head;
    std::unique_ptr<gpu::Buffer<HipGreedyRowsReply>> d_screen_replies;
    std::unique_ptr<gpu::Buffer<Byte>> draft_head_iu4;
    bool use_iu4_head = false;
    unsigned screen_bits = 0;
    void init_screened_head(unsigned bits) {
        screen_bits = bits;
        if (bits == 0) return;
        const auto &out_w = store.req("output.weight");
        if (out_w.dtype == GgmlType::IU4_G64_SOA) {
            use_iu4_head = true;
            std::cout << "LM head: IU4_G64_SOA direct Wave32 NT argmax ("
                      << std::fixed << std::setprecision(1)
                      << (double(out_w.dev->n) / double(1ULL << 20))
                      << " MiB UMA, single-pass, graph-safe)\n";
            return;
        }
        if (ep_world > 1U && !window_ring_mode) {
            std::cout << "LM head: TP2 " << (out_w.dtype == GgmlType::BF16 ? "BF16" : "raw")
                      << " argmax over " << ep_vocab_count << " local rows ("
                      << std::fixed << std::setprecision(1)
                      << (double(out_w.dev->n) / double(1ULL << 20)) << " MiB/rank)\n";
            return;
        }
        if (out_w.dtype != GgmlType::BF16 && out_w.dtype != GgmlType::Q8_0) return;
        const unsigned screen_lanes = std::max(4U, concurrency);
        screened_head = std::make_unique<NanoScreenedHead>(
            out_w.dev->p, out_w.dtype, cfg.vocab, cfg.hidden, bits, screen_lanes, stream);
        if (!screened_head->usable()) {
            std::cerr << "WARNING: hip_screened_head(" << bits << "-bit) unavailable; falling back to full head (BF16 only)\n";
            screened_head.reset();
            screen_bits = 0;
            return;
        }
        d_screen_replies = std::make_unique<gpu::Buffer<HipGreedyRowsReply>>(screen_lanes);
        std::cout << "Screened LM head: " << bits << "-bit exact identity over "
                  << (out_w.dtype == GgmlType::Q8_0 ? "Q8_0" : "BF16") << " ("
                  << std::fixed << std::setprecision(1)
                  << (double(screened_head->device_bytes()) / double(1ULL << 20)) << " MiB UMA)\n";
    }
#else
    std::unique_ptr<ExactScreenedHead> screened_head;
    std::unique_ptr<gpu::Buffer<Byte>> draft_head_iu4;
    std::unique_ptr<gpu::Buffer<float>> pf_y_cat;
    std::unique_ptr<gpu::Buffer<unsigned long long>> d_w2_stats;
#endif
    std::unique_ptr<gpu::Buffer<Byte>> draft_head_shortlist_iu4;
    std::unique_ptr<gpu::Buffer<std::uint32_t>> draft_shortlist_to_vocab;
    unsigned draft_shortlist_k = 0;
    unsigned draft_shortlist_blocks = 0;
    bool draft_shortlist_enabled = false;
    bool draft_shortlist_replicated = false;
    bool skip_indexer = false;

    struct PrefillProfile {
        double hc_ms = 0, gdp_proj_ms = 0, gdp_pack_ms = 0, gdp_conv_ms = 0, gdp_recur_ms = 0, gdp_out_ms = 0;
        double gdp_wy_prep_ms = 0, gdp_wy_scan_ms = 0;
        double gdp_q_ms = 0, gdp_k_ms = 0, gdp_v_ms = 0, gdp_beta_ms = 0, gdp_alpha_ms = 0, gdp_gate_ms = 0;
        double attn_proj_ms = 0, attn_kv_ms = 0, attn_dense_ms = 0, attn_out_ms = 0;
        double dense_ffn_ms = 0, moe_route_ms = 0, moe_deq_ms = 0, moe_gemm_ms = 0, moe_comb_ms = 0, moe_shexp_ms = 0;
        double moe_gate_gemm_ms = 0, moe_topk_ms = 0, moe_lat_down_ms = 0;
        double moe_group_ms = 0, moe_clamp_cast_ms = 0, moe_comb_kern_ms = 0;
        double head_ms = 0;
        void print() const {
            double tot = hc_ms + gdp_proj_ms + gdp_pack_ms + gdp_conv_ms + gdp_recur_ms + gdp_out_ms +
                         attn_proj_ms + attn_kv_ms + attn_dense_ms + attn_out_ms + dense_ffn_ms +
                         moe_route_ms + moe_deq_ms + moe_gemm_ms + moe_comb_ms + moe_shexp_ms + head_ms;
            auto row = [&](const char *k, double ms) {
                std::cout << "  [prof] " << std::left << std::setw(18) << k << std::right << std::setw(9)
                          << std::fixed << std::setprecision(2) << ms << " ms (" << std::setw(5)
                          << (tot > 0 ? 100.0 * ms / tot : 0.0) << "%)\n";
            };
            std::cout << "Prefill Profile (CUDA events):\n";
            row("embed_hc", hc_ms); row("gdp_proj", gdp_proj_ms);
            row("  gdp_q", gdp_q_ms); row("  gdp_k", gdp_k_ms); row("  gdp_v", gdp_v_ms);
            row("  gdp_beta", gdp_beta_ms); row("  gdp_alpha", gdp_alpha_ms); row("  gdp_gate", gdp_gate_ms);
            row("gdp_pack", gdp_pack_ms);
            row("gdp_conv_norm", gdp_conv_ms); row("gdp_state_reg", gdp_recur_ms);
            if (gdp_wy_prep_ms > 0 || gdp_wy_scan_ms > 0) {
                row("  gdp_wy_prep", gdp_wy_prep_ms);
                row("  gdp_wy_scan", gdp_wy_scan_ms);
            }
            row("gdp_out", gdp_out_ms);
            row("attn_proj", attn_proj_ms); row("attn_kv_append", attn_kv_ms); row("attn_dense", attn_dense_ms);
            row("attn_out", attn_out_ms); row("dense_ffn", dense_ffn_ms); row("moe_route", moe_route_ms);
            row("  moe_gate_gemm", moe_gate_gemm_ms); row("  moe_topk", moe_topk_ms); row("  moe_lat_down", moe_lat_down_ms);
            row("moe_b17_dequant", moe_deq_ms); row("moe_bf16_tc", moe_gemm_ms); row("moe_combine", moe_comb_ms);
            row("  moe_group", moe_group_ms); row("  moe_clamp_cast", moe_clamp_cast_ms); row("  moe_comb_kern", moe_comb_kern_ms);
            row("moe_lat_shexp", moe_shexp_ms); row("head_norm", head_ms); row("TOTAL", tot);
        }
    } pf_prof;

    struct DecodeProfile {
        unsigned steps = 0;
        double embed_ms = 0, hc_read_ms = 0, hc_write_ms = 0;
        double gdp_proj_ms = 0, gdp_pack_conv_ms = 0, gdp_state_ms = 0, gdp_out_proj_ms = 0;
        double attn_proj_ms = 0, attn_kv_ms = 0, attn_decode_ms = 0, attn_out_proj_ms = 0;
        double dense_ffn_ms = 0;
        double moe_gate_ms = 0, moe_topk_ms = 0, moe_lat_dn_ms = 0;
        double moe_b17_up_ms = 0, moe_b17_dn_ms = 0, moe_comb_ms = 0;
        double moe_lat_up_ms = 0, moe_shexp_ms = 0;
        double head_norm_ms = 0, output_head_ms = 0;
        double draft_dense_ms = 0, draft_moe_ms = 0, draft_other_ms = 0, draft_head_ms = 0;
        double graphed_round_ms = 0;
        unsigned graphed_rounds = 0;

        size_t gdp_proj_bytes = 0, gdp_state_bytes = 0, gdp_out_bytes = 0;
        size_t attn_proj_bytes = 0, attn_decode_bytes = 0, attn_out_bytes = 0;
        size_t dense_ffn_bytes = 0;
        size_t moe_gate_bytes = 0, moe_lat_dn_bytes = 0;
        size_t moe_b17_up_bytes = 0, moe_b17_dn_bytes = 0;
        size_t moe_lat_up_bytes = 0, moe_shexp_bytes = 0;
        size_t output_head_bytes = 0;

        double total_ms() const {
            return embed_ms + hc_read_ms + hc_write_ms +
                   gdp_proj_ms + gdp_pack_conv_ms + gdp_state_ms + gdp_out_proj_ms +
                   attn_proj_ms + attn_kv_ms + attn_decode_ms + attn_out_proj_ms +
                   dense_ffn_ms +
                   moe_gate_ms + moe_topk_ms + moe_lat_dn_ms +
                   moe_b17_up_ms + moe_b17_dn_ms + moe_comb_ms +
                   moe_lat_up_ms + moe_shexp_ms +
                   head_norm_ms + output_head_ms +
                   draft_dense_ms + draft_moe_ms + draft_other_ms + draft_head_ms;
        }
        void print() const {
            const double inv_s = steps ? (1.0 / double(steps)) : 1.0;
            const double tot_ms = total_ms() * inv_s;
            size_t tot_bytes = gdp_proj_bytes + gdp_state_bytes + gdp_out_bytes +
                               attn_proj_bytes + attn_decode_bytes + attn_out_bytes +
                               dense_ffn_bytes + moe_gate_bytes + moe_lat_dn_bytes +
                               moe_b17_up_bytes + moe_b17_dn_bytes +
                               moe_lat_up_bytes + moe_shexp_bytes + output_head_bytes;
            const double tot_gb = double(tot_bytes) * inv_s / 1e9;
            std::cout << "\nDecode Profile (CUDA events, avg over " << steps << " tokens, peak BW = 1792 GB/s):\n";
            std::cout << "  " << std::left << std::setw(20) << "Stage"
                      << std::right << std::setw(9) << "ms/tok"
                      << std::setw(9) << "MB/tok"
                      << std::setw(9) << "GB/s"
                      << std::setw(8) << "%1792"
                      << std::setw(8) << "%time" << "\n";
            auto row = [&](const char *k, double ms_sum, size_t b_sum) {
                const double ms = ms_sum * inv_s;
                const double mb = double(b_sum) * inv_s / 1e6;
                const double gbs = (ms > 0 && b_sum > 0) ? (mb / ms) : 0.0; // MB/ms == GB/s
                const double pct_bw = (gbs > 0) ? (100.0 * gbs / 1792.0) : 0.0;
                const double pct_t = (tot_ms > 0) ? (100.0 * ms / tot_ms) : 0.0;
                std::cout << "  " << std::left << std::setw(20) << k
                          << std::right << std::fixed
                          << std::setw(9) << std::setprecision(4) << ms
                          << std::setw(9) << std::setprecision(2) << mb
                          << std::setw(9) << std::setprecision(1) << gbs
                          << std::setw(7) << std::setprecision(1) << pct_bw << "%"
                          << std::setw(7) << std::setprecision(1) << pct_t << "%\n";
            };
            row("embed", embed_ms, 0);
            row("hc_read_norm", hc_read_ms, 0);
            row("hc_write_add", hc_write_ms, 0);
            row("gdp_proj (BF16)", gdp_proj_ms, gdp_proj_bytes);
            row("gdp_pack_conv_norm", gdp_pack_conv_ms, 0);
            row("gdp_state_recur", gdp_state_ms, gdp_state_bytes);
            row("gdp_out_proj (BF16)", gdp_out_proj_ms, gdp_out_bytes);
            row("attn_proj (BF16)", attn_proj_ms, attn_proj_bytes);
            row("attn_kv_append", attn_kv_ms, 0);
            row("attn_decode", attn_decode_ms, attn_decode_bytes);
            row("attn_out_proj(BF16)", attn_out_proj_ms, attn_out_bytes);
            row("dense_ffn (BF16)", dense_ffn_ms, dense_ffn_bytes);
            row("moe_gate_inp (BF16)", moe_gate_ms, moe_gate_bytes);
            row("moe_topk_route", moe_topk_ms, 0);
            row("moe_lat_down (BF16)", moe_lat_dn_ms, moe_lat_dn_bytes);
            row("moe_b17_up (MXFP4)", moe_b17_up_ms, moe_b17_up_bytes);
            row("moe_b17_dn (MXFP4)", moe_b17_dn_ms, moe_b17_dn_bytes);
            row("moe_combine_norm", moe_comb_ms, 0);
            row("moe_lat_up (BF16)", moe_lat_up_ms, moe_lat_up_bytes);
            row("moe_shexp (BF16)", moe_shexp_ms, moe_shexp_bytes);
            row("head_norm", head_norm_ms, 0);
            row("output_head (BF16)", output_head_ms, output_head_bytes);
            if (draft_dense_ms + draft_moe_ms + draft_other_ms + draft_head_ms > 0) {
                row("draft_dense", draft_dense_ms, 0);
                row("draft_moe_b17", draft_moe_ms, 0);
                row("draft_other", draft_other_ms, 0);
                row("draft_head", draft_head_ms, 0);
            }
            std::cout << "  " << std::string(63, '-') << "\n";
            const double tot_gbs = (tot_ms > 0) ? (tot_gb * 1000.0 / tot_ms) : 0.0;
            std::cout << "  " << std::left << std::setw(20) << "TOTAL_OPS"
                      << std::right << std::fixed
                      << std::setw(9) << std::setprecision(4) << tot_ms
                      << std::setw(9) << std::setprecision(2) << (tot_gb * 1000.0)
                      << std::setw(9) << std::setprecision(1) << tot_gbs
                      << std::setw(7) << std::setprecision(1) << (100.0 * tot_gbs / 1792.0) << "%"
                      << std::setw(7) << "100.0" << "%\n";
            std::cout << "  Implied tok/s (ops): " << std::setprecision(2) << (1000.0 / std::max(tot_ms, 1e-9)) << "\n";
            if (graphed_rounds > 0) {
                std::cout << "  Graphed round avg (" << graphed_rounds << " rnds): "
                          << std::setprecision(4) << (graphed_round_ms / double(graphed_rounds)) << " ms\n";
            }
        }
    } dec_prof;

    bool dec_prof_active = false;
    static constexpr int kMaxProfEvents = 1024;
    STRIX_GN_API(Event_t) pe0{}, pe1{};
    STRIX_GN_API(Event_t) dev_ev[kMaxProfEvents]{};
    double *dev_ev_target[kMaxProfEvents]{};
    int dev_ev_count = 0;
    bool dev_ev_init = false;
    void ensure_dev_events() {
        if (dev_ev_init) return;
        for (int i = 0; i < kMaxProfEvents; ++i)
            gpu::check(STRIX_GN_API(EventCreate)(&dev_ev[i]));
        dev_ev_init = true;
    }
    void prof_begin_decode_step() {
        ensure_dev_events();
        dev_ev_count = 0;
        dec_prof_active = true;
        gpu::check(STRIX_GN_API(EventRecord)(dev_ev[dev_ev_count++], stream));
    }
    void prof_end_decode_step() {
        dec_prof_active = false;
        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        for (int i = 1; i < dev_ev_count; ++i) {
            float ms = 0.f;
            gpu::check(STRIX_GN_API(EventElapsedTime)(&ms, dev_ev[i - 1], dev_ev[i]));
            if (dev_ev_target[i]) *dev_ev_target[i] += double(ms);
        }
        dev_ev_count = 0;
        dec_prof.steps++;
    }
    void prof_start() {
        if (profile_prefill) gpu::check(STRIX_GN_API(EventRecord)(pe0, stream));
    }
    void prof_dec_mark(double *bucket) {
        if (dec_prof_active && dev_ev_count < kMaxProfEvents) {
            dev_ev_target[dev_ev_count] = bucket;
            gpu::check(STRIX_GN_API(EventRecord)(dev_ev[dev_ev_count++], stream));
        }
    }
    double prof_mark() {
        if (!profile_prefill) return 0.0;
        gpu::check(STRIX_GN_API(EventRecord)(pe1, stream));
        gpu::check(STRIX_GN_API(EventSynchronize)(pe1));
        float ms = 0.f;
        gpu::check(STRIX_GN_API(EventElapsedTime)(&ms, pe0, pe1));
        gpu::check(STRIX_GN_API(EventRecord)(pe0, stream));
        return double(ms);
    }
    size_t mat_bytes_of(const std::string &name) const {
        auto it = store.map.find(name);
        return (it != store.map.end() && it->second.dev) ? it->second.dev->n : 0;
    }

    // Batched prefill & MTP verify scratch
    static constexpr unsigned kMoeGroup = 64;
    struct PrefillScratch {
        unsigned cap = 0;
        std::unique_ptr<gpu::Buffer<float>> lanes, x, y, shortcut, h_all, h_raw_all;
        std::unique_ptr<gpu::Buffer<std::uint16_t>> x_bf16, w_bf16_tmp, moe_w_bf16, moe_z_bf16, moe_act_bf16;
        std::unique_ptr<gpu::Buffer<float>> gdp_q, gdp_k, gdp_v, gdp_qkv, gdp_taps, gdp_beta, gdp_beta_hr,
            gdp_decay, gdp_gate, gdp_xconv, gdp_yraw, gdp_out, gdp_hist_tmp;
#ifndef __HIPCC__
        unsigned gdp_wy_chunks = 0;
        std::unique_ptr<gpu::Buffer<__half>> gdp_wy_W, gdp_wy_K, gdp_wy_U, gdp_wy_Q, gdp_wy_P;
        std::unique_ptr<gpu::Buffer<float>> gdp_wy_eL;
#else
        unsigned hip_wy_chunks = 0;
        std::unique_ptr<gpu::Buffer<_Float16>> hip_wy_q_dec, hip_wy_k_end, hip_wy_w_mat, hip_wy_a_mat, hip_wy_p_mat;
        std::unique_ptr<gpu::Buffer<float>> hip_wy_gamma_end;
        std::unique_ptr<gpu::Buffer<_Float16>> hip_x16_tmp;
        std::unique_ptr<gpu::Buffer<_Float16>> hip_x16_act;
        std::unique_ptr<gpu::Buffer<Byte>> hip_a4_codes;
        std::unique_ptr<gpu::Buffer<std::uint32_t>> hip_a4_u;
        std::unique_ptr<gpu::Buffer<float>> hip_a4_base;
        strix::core::iu4a4_dense::ActCacheKey hip_a4_cache{};
#endif
        std::unique_ptr<gpu::Buffer<float>> dense_act;
        std::unique_ptr<gpu::Buffer<float>> attn_q, attn_k, attn_v, attn_out, idx_k;
        std::unique_ptr<gpu::Buffer<float>> attn_splitkv_m, attn_splitkv_l, attn_splitkv_o;
        unsigned attn_splitkv_cap_t = 0;
        std::unique_ptr<gpu::Buffer<float>> moe_z, moe_mixed, moe_up, moe_logits, moe_weights, moe_act, moe_slots;
        std::unique_ptr<gpu::Buffer<float>> shexp_act, shexp_out;
        std::unique_ptr<gpu::Buffer<unsigned>> d_tok_ids, moe_ids, counts, offsets, cursors,
            sorted_orig_slot, sorted_tok, orig_to_sorted, d_group_eids,
            d_uniq_eid, d_uniq_count;
        std::unique_ptr<gpu::Buffer<std::uint64_t>> d_uniq_mask;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        std::unique_ptr<gpu::Buffer<unsigned>> ep_local_ids;
        std::unique_ptr<gpu::Buffer<float>> ep_tx_i8, ep_rx_i8;
#endif
    } pf;

#ifdef __HIPCC__
    unsigned masked_decode_bm = 0U;

    std::pair<std::int8_t *, float *> q8_scratch(unsigned bm, unsigned k) {
        const size_t bytes = size_t(bm) * k;
        const size_t need = bytes + (bytes / 64U) * sizeof(float);
        if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need)
            pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(need / sizeof(_Float16));
        auto *q = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
        return {q, reinterpret_cast<float *>(q + bytes)};
    }

    bool use_multi_q8_1(unsigned T) const {
        return (T == 8U || T == 16U || masked_decode_bm) && cfg.hidden % 64U == 0U && multi_q8_1_enabled();
    }

    template <int N>
    void project_multi_q8_1(unsigned T, const float *x,
                            const strix::core::act_q8_1::MultiOutput<N> &outputs) {
        namespace act = strix::core::act_q8_1;
        auto [q, scales] = q8_scratch(masked_decode_bm ? masked_decode_bm : T, cfg.hidden);
        if (masked_decode_bm == 16U)
            act::dispatch_matmat_iu4_g64_soa_q8_1_multi_masked(outputs, x, q, scales, cfg.hidden, T, stream);
        else if (masked_decode_bm == 8U) {
            bool reuse = false;
            for (const auto &mat : outputs.mats) {
                if (!mat.active_rows()) continue;
                act::dispatch_matmat_iu4_g64_soa_q8_1_t8_masked(
                    mat.W, x, mat.Y, q, scales, cfg.hidden, mat.rows, mat.clamp, T, stream, reuse);
                reuse = true;
            }
        } else if (T == 8U)
            act::dispatch_matmat_iu4_g64_soa_q8_1_multi<8>(outputs, x, q, scales, cfg.hidden, stream);
        else
            act::dispatch_matmat_iu4_g64_soa_q8_1_multi<16>(outputs, x, q, scales, cfg.hidden, stream);
    }
#endif

    // Single-token decode & MTP scratch
    gpu::Buffer<float> x_buf, mtp_emb_buf, mtp_prev_h, mtp_h_out;
    unsigned argmax_blocks = 0;
    unsigned soa_argmax_blocks = 0;
    unsigned argmax_batch_cap = 16U;
#ifndef __HIPCC__
    gpu::Buffer<float> d_argmax_tail;
#endif
    gpu::Buffer<float> d_batch_part_val, d_batch_best_val;
    gpu::Buffer<unsigned> d_token_id, d_pos, d_mtp_pos[6], d_batch_part_id, d_batch_best_id, d_draft_ids, bad_flag;

    NanoRunner(const ModelConfig &c, unsigned cap, bool graph = true, unsigned max_batch = 16U)
        : cfg(c), capacity(cap), use_graph(graph),
          x_buf(c.hidden), mtp_emb_buf(c.hidden), mtp_prev_h(c.hidden), mtp_h_out(c.hidden),
          argmax_blocks((c.vocab + 7U) / 8U),
          soa_argmax_blocks(std::min<unsigned>((c.vocab + 7U) / 8U, 752U)),
          argmax_batch_cap(std::max(16U, max_batch)),
#ifndef __HIPCC__
          d_argmax_tail(size_t(8) * c.hidden),
#endif
          d_batch_part_val(size_t(argmax_batch_cap) * ((c.vocab + 7U) / 8U)), d_batch_best_val(argmax_batch_cap),
          d_token_id(1), d_pos(1),
          d_mtp_pos{gpu::Buffer<unsigned>(1), gpu::Buffer<unsigned>(1), gpu::Buffer<unsigned>(1),
                    gpu::Buffer<unsigned>(1), gpu::Buffer<unsigned>(1), gpu::Buffer<unsigned>(1)},
          d_batch_part_id(size_t(argmax_batch_cap) * ((c.vocab + 7U) / 8U)), d_batch_best_id(argmax_batch_cap), d_draft_ids(16), bad_flag(1) {
        gpu::check(STRIX_GN_API(StreamCreateWithFlags)(&stream, STRIX_GN_API(StreamNonBlocking)));
        gpu::check(STRIX_GN_API(EventCreate)(&pe0));
        gpu::check(STRIX_GN_API(EventCreate)(&pe1));
    }

    ~NanoRunner() {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        // Callback storage and the link must outlive queued work, including on unwind.
        if (stream && ep_mapped_join.capacity()) {
            if (std::uncaught_exceptions() && ep_hooks.host_abort) {
                try { ep_hooks.host_abort("EP2 stream failed"); } catch (...) {}
            }
            (void)hipStreamSynchronize(stream);
        }
#endif
        decode_graph.reset();
        multislot_decode_graph.reset();
        multislot_mtp_graph.reset();
        for (auto &g : mtp_graphs) g.reset();
        if (dev_ev_init)
            for (int i = 0; i < kMaxProfEvents; ++i)
                if (dev_ev[i]) (void)STRIX_GN_API(EventDestroy)(dev_ev[i]);
        (void)STRIX_GN_API(EventDestroy)(pe0);
        (void)STRIX_GN_API(EventDestroy)(pe1);
        if (stream) (void)STRIX_GN_API(StreamDestroy)(stream);
    }

    void shard_dense_tp2() {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (ep_world != 2U || window_ring_mode) return;
        const bool any_tp2 = tp2_shexp || tp2_dense || tp2_gdp || tp2_attn;
        if (!any_tp2) return;
        const unsigned r = ep_rank;
        const size_t gh = cfg.gdp_heads, lgh = local_gdp_heads, gh0 = size_t(r) * lgh;
        const size_t ah = cfg.attn_heads, lah = local_attn_heads, ah0 = size_t(r) * lah;
        const size_t ld0 = size_t(r) * local_dinter;
        const size_t ls0 = size_t(r) * local_shexp_inter;
        unsigned n_dense = 0, n_shexp = 0, n_gdp = 0, n_attn = 0;
        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (tp2_dense && store.map.count(p + "ffn_up.weight")) {
                store.tp2_slice_bf16_rows(p + "ffn_up.weight", ld0, local_dinter, stream);
                store.tp2_slice_bf16_cols(p + "ffn_down.weight", ld0, local_dinter, stream);
                ++n_dense;
            }
            if (tp2_shexp && store.map.count(p + "ffn_up_shexp.weight")) {
                store.tp2_slice_bf16_rows(p + "ffn_up_shexp.weight", ls0, local_shexp_inter, stream);
                store.tp2_slice_bf16_cols(p + "ffn_down_shexp.weight", ls0, local_shexp_inter, stream);
                ++n_shexp;
            }
            if (tp2_gdp && store.map.count(p + "ssm_a.weight")) {
                store.tp2_slice_bf16_rows(p + "attn_q.weight", gh0 * 128U, lgh * 128U, stream);
                store.tp2_slice_bf16_r_heads(p + "attn_k.weight", 3U, gh, gh0, lgh, 128U, stream);
                store.tp2_slice_bf16_r_heads(p + "attn_v.weight", 3U, gh, gh0, lgh, 64U, stream);
                store.tp2_slice_bf16_r_heads(p + "ssm_beta.weight", 3U, gh, gh0, lgh, 1U, stream);
                store.tp2_slice_bf16_rows(p + "ssm_alpha.weight", gh0, lgh, stream);
                store.tp2_slice_bf16_rows(p + "attn_gate.weight", gh0 * 64U, lgh * 64U, stream);
                store.tp2_slice_bf16_cols(p + "attn_output.weight", gh0 * 64U, lgh * 64U, stream);
                store.tp2_slice_f32_1d(p + "ssm_a.weight", gh0, lgh, stream);
                store.tp2_slice_f32_1d(p + "ssm_dt.bias", gh0, lgh, stream);
                store.tp2_slice_f32_1d(p + "ssm_norm.weight", gh0 * 64U, lgh * 64U, stream);
                store.tp2_slice_gdp_conv1d(p + "ssm_conv1d.weight", gh, gh0, lgh, stream);
                ++n_gdp;
            }
            if (tp2_attn && store.map.count(p + "indexer.attn_k.weight")) {
                store.tp2_slice_bf16_rows(p + "attn_q.weight", ah0 * cfg.head_dim, lah * cfg.head_dim, stream);
                store.tp2_slice_bf16_cols(p + "attn_output.weight", ah0 * cfg.head_dim, lah * cfg.head_dim, stream);
                ++n_attn;
            }
        }
        gpu::check(hipStreamSynchronize(stream));
        std::cout << "TP2 dense shard (rank " << r << "): dense=" << n_dense
                  << " (inter=" << local_dinter << ")"
                  << " shexp=" << n_shexp << " (inter=" << local_shexp_inter << ")"
                  << " gdp=" << n_gdp << " (heads=" << local_gdp_heads << ")"
                  << " attn=" << n_attn << " (heads=" << local_attn_heads << ")\n";
#endif
    }

    void init_layers(const GgufSet &set) {
        if (ep_world == 2U && !window_ring_mode) shard_dense_tp2();
        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            if (store.map.count(p + "ffn_gate_inp.weight"))
                store.cast_f32_mat_to_bf16(p + "ffn_gate_inp.weight", stream);
            if (set.find(p + "ssm_a.weight") && store.map.count(p + "ssm_a.weight")) {
                gdp_state.emplace(l, std::make_unique<GdpStorage>(local_gdp_heads));
                std::vector<float> a(local_gdp_heads);
                gpu::check(STRIX_GN_API(Memcpy)(a.data(), store.req(p + "ssm_a.weight").dev->p,
                                                a.size() * sizeof(float), STRIX_GN_API(MemcpyDeviceToHost)));
                for (float &v : a) v = std::log(std::max(-v, 1e-12f));
                auto buf = std::make_unique<gpu::Buffer<float>>(local_gdp_heads);
                buf->put(a);
                gdp_log_a.emplace(l, std::move(buf));
            }
            if (set.find(p + "indexer.attn_k.weight") && store.map.count(p + "indexer.attn_k.weight")) {
                const unsigned idx_d = skip_indexer ? 0U : cfg.idx_dim;
                attn_cache.emplace(l, std::make_unique<DeviceAttnCache>(capacity, cfg.head_dim, idx_d,
                                                                        cfg.idx_top_k));
            }
        }
    }

    void ensure_prefill_scratch(unsigned max_t) {
        if (pf.cap >= max_t) return;
        pf.cap = max_t;
        const size_t H = cfg.hidden, L = cfg.hc_count, T = max_t;
        pf.lanes = std::make_unique<gpu::Buffer<float>>(T * L * H);
        pf.x = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.y = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.shortcut = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.h_all = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.h_raw_all = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.x_bf16 = std::make_unique<gpu::Buffer<std::uint16_t>>(T * std::max<size_t>(local_dinter, H));
        pf.gdp_q = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 128);
        pf.gdp_k = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 384);
        pf.gdp_v = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 192);
        pf.gdp_qkv = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 704);
        pf.gdp_taps = std::make_unique<gpu::Buffer<float>>(size_t(local_gdp_heads) * 704 * 4);
        pf.gdp_beta = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 3);
        pf.gdp_beta_hr = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 3);
        pf.gdp_decay = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads);
        pf.gdp_gate = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 64);
        pf.gdp_xconv = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 704);
        pf.gdp_yraw = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 64);
        pf.gdp_out = std::make_unique<gpu::Buffer<float>>(T * local_gdp_heads * 64);
        pf.gdp_hist_tmp = std::make_unique<gpu::Buffer<float>>(size_t(local_gdp_heads) * 704 * 4);
        pf.dense_act = std::make_unique<gpu::Buffer<float>>(T * local_dinter);
        pf.attn_q = std::make_unique<gpu::Buffer<float>>(T * local_attn_heads * cfg.head_dim);
        pf.attn_k = std::make_unique<gpu::Buffer<float>>(T * cfg.head_dim);
        pf.attn_v = std::make_unique<gpu::Buffer<float>>(T * cfg.head_dim);
        pf.attn_out = std::make_unique<gpu::Buffer<float>>(T * local_attn_heads * cfg.head_dim);
        pf.idx_k = std::make_unique<gpu::Buffer<float>>(T * cfg.idx_dim);
#ifdef __HIPCC__
        if (wmma_decode_enabled()) {
            const size_t max_k = std::max<size_t>({
                H,
                size_t(local_dinter),
                size_t(local_shexp_inter),
                size_t(cfg.latent),
                size_t(local_gdp_heads) * 64U,
                size_t(local_attn_heads) * cfg.head_dim,
            });
            const size_t x16_need = std::max(T * H, size_t(std::min<unsigned>(max_t, 15U)) * max_k);
            if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < x16_need)
                pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x16_need);
        }
        if (dense_iu4a4_enabled() && max_t >= 16U) {
            namespace iu4d = strix::core::iu4a4_dense;
            const size_t max_k = std::max<size_t>({
                H,
                size_t(local_dinter),
                size_t(local_shexp_inter),
                size_t(cfg.latent),
                size_t(local_gdp_heads) * 64U,
                size_t(local_attn_heads) * cfg.head_dim,
            });
            const unsigned max_k_u = (unsigned(max_k) + 127U) & ~127U;
            const size_t cb = iu4d::act_code_bytes(max_t, max_k_u);
            const size_t ub = iu4d::act_u_bytes(max_t, max_k_u) / sizeof(std::uint32_t);
            const size_t bb = iu4d::act_base_bytes(max_t) / sizeof(float);
            if (!pf.hip_a4_codes || pf.hip_a4_codes->n < cb)
                pf.hip_a4_codes = std::make_unique<gpu::Buffer<Byte>>(cb);
            if (!pf.hip_a4_u || pf.hip_a4_u->n < ub)
                pf.hip_a4_u = std::make_unique<gpu::Buffer<std::uint32_t>>(ub);
            if (!pf.hip_a4_base || pf.hip_a4_base->n < bb)
                pf.hip_a4_base = std::make_unique<gpu::Buffer<float>>(bb);
            pf.hip_a4_cache.invalidate();
        }
        if (split_kv_enabled && cfg.head_dim == strix::hip::core::attn_splitkv::kHeadDim) {
            const unsigned t_sk = std::min<unsigned>(max_t, 64U);
            const size_t n_ml = size_t(t_sk) * local_attn_heads * strix::hip::core::attn_splitkv::kDefaultSplits;
            pf.attn_splitkv_m = std::make_unique<gpu::Buffer<float>>(n_ml);
            pf.attn_splitkv_l = std::make_unique<gpu::Buffer<float>>(n_ml);
            pf.attn_splitkv_o = std::make_unique<gpu::Buffer<float>>(
                n_ml * strix::hip::core::attn_splitkv::kHeadDim);
            pf.attn_splitkv_cap_t = t_sk;
        }
#endif
#ifndef __HIPCC__
        if (split_kv_enabled && cfg.head_dim == strix::cuda::core::attn_splitkv::kHeadDim) {
            const unsigned t_sk = std::min<unsigned>(max_t, 64U);
            const size_t n_ml = size_t(t_sk) * local_attn_heads * strix::cuda::core::attn_splitkv::kMaxSplits;
            pf.attn_splitkv_m = std::make_unique<gpu::Buffer<float>>(n_ml);
            pf.attn_splitkv_l = std::make_unique<gpu::Buffer<float>>(n_ml);
            pf.attn_splitkv_o = std::make_unique<gpu::Buffer<float>>(
                n_ml * strix::cuda::core::attn_splitkv::kHeadDim);
            pf.attn_splitkv_cap_t = t_sk;
        }
#endif
        pf.moe_z = std::make_unique<gpu::Buffer<float>>(T * cfg.latent);
        pf.moe_mixed = std::make_unique<gpu::Buffer<float>>(T * cfg.latent);
        pf.moe_up = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.moe_logits = std::make_unique<gpu::Buffer<float>>(T * cfg.experts);
        pf.moe_weights = std::make_unique<gpu::Buffer<float>>(T * cfg.top_k);
        pf.moe_act = std::make_unique<gpu::Buffer<float>>(T * cfg.top_k * 4096);
        pf.moe_slots = std::make_unique<gpu::Buffer<float>>(T * cfg.top_k * cfg.latent);
        pf.shexp_act = std::make_unique<gpu::Buffer<float>>(T * local_shexp_inter);
        pf.shexp_out = std::make_unique<gpu::Buffer<float>>(T * H);
        pf.d_tok_ids = std::make_unique<gpu::Buffer<unsigned>>(T);
        pf.moe_ids = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
        pf.counts = std::make_unique<gpu::Buffer<unsigned>>(cfg.experts);
        pf.offsets = std::make_unique<gpu::Buffer<unsigned>>(cfg.experts + 1);
        pf.cursors = std::make_unique<gpu::Buffer<unsigned>>(cfg.experts);
        pf.sorted_orig_slot = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
        pf.sorted_tok = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
        pf.orig_to_sorted = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
        pf.d_group_eids = std::make_unique<gpu::Buffer<unsigned>>(kMoeGroup);
        pf.d_uniq_eid = std::make_unique<gpu::Buffer<unsigned>>(640);
        pf.d_uniq_mask = std::make_unique<gpu::Buffer<std::uint64_t>>(640U * 10U);
        pf.d_uniq_count = std::make_unique<gpu::Buffer<unsigned>>(1);
#ifndef __HIPCC__
        if (env_w2_sparsity_stats_enabled() && !d_w2_stats) {
            d_w2_stats = std::make_unique<gpu::Buffer<unsigned long long>>(16);
            gpu::check(STRIX_GN_API(MemsetAsync)(d_w2_stats->p, 0, 16 * sizeof(unsigned long long), stream));
        }
#endif
        if (max_t > 8) {
            pf.moe_w_bf16 = std::make_unique<gpu::Buffer<std::uint16_t>>(size_t(kMoeGroup) * 4096 * cfg.latent);
            pf.moe_z_bf16 = std::make_unique<gpu::Buffer<std::uint16_t>>(T * cfg.top_k * cfg.latent);
            pf.moe_act_bf16 = std::make_unique<gpu::Buffer<std::uint16_t>>(T * cfg.top_k * 4096);
        }
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (ep_world > 1U && !window_ring_mode) {
            pf.ep_local_ids = std::make_unique<gpu::Buffer<unsigned>>(T * cfg.top_k);
            const size_t max_dec_w = tp2_shexp ? size_t(cfg.latent + cfg.hidden)
                                   : ((tp2_dense || tp2_gdp || tp2_attn) ? size_t(cfg.hidden) : size_t(cfg.latent));
            const size_t max_dec_elems = T * max_dec_w;
            if (max_dec_elems > std::numeric_limits<unsigned>::max())
                throw std::length_error("EP2 scratch exceeds wire index range");
            if (max_t > 8 || direct_decode()) {
                const unsigned max_n_ep = unsigned(max_dec_elems);
                const unsigned wire_f32 = dist::int8_g256_floats(max_n_ep);
                pf.ep_tx_i8 = std::make_unique<gpu::Buffer<float>>(wire_f32);
                pf.ep_rx_i8 = std::make_unique<gpu::Buffer<float>>(wire_f32);
                const size_t wire_u16 = size_t(wire_f32) * 2U;
                ep_h_tx_u16.resize(wire_u16);
                ep_h_rx_u16.resize(wire_u16);
            }
            const size_t route_count = T * cfg.top_k;
            ep_h_ids.resize(std::max<size_t>(route_count, argmax_batch_cap));
            ep_h_vals.resize(argmax_batch_cap);
            ep_h_mixed.resize(max_dec_elems);
            if (!direct_decode() && decode_wire != wire::WireFormat::fp32) {
                ep_mapped_join.prepare(max_dec_elems, route_count, ep_hooks.exchange_raw_u16, ep_hooks.host_abort);
            }
        }
#endif
    }

    void ensure_gdp_snaps(unsigned max_snaps) {
        if (!gdp_snaps.empty() && gdp_snaps.begin()->second.cap >= max_snaps) return;
        gdp_snaps.clear();
        for (const auto &[l, st] : gdp_state) {
            GdpSnap sn;
            sn.stride_mem = unsigned(st->memory.n);
            sn.stride_hist = unsigned(st->history.n);
            sn.cap = max_snaps;
            sn.mem = std::make_unique<gpu::Buffer<float>>(size_t(max_snaps) * sn.stride_mem);
            sn.hist = std::make_unique<gpu::Buffer<float>>(size_t(max_snaps) * sn.stride_hist);
            gdp_snaps.emplace(l, std::move(sn));
        }
    }

    void init_multislot(unsigned C, bool with_mtp = false) {
        concurrency = C;
        if (C <= 1U) return;
        const unsigned max_m = with_mtp ? (C * 2U) : C;
        if (max_m > argmax_batch_cap) {
            throw std::invalid_argument("init_multislot: batch width " + std::to_string(max_m) +
                                        " exceeds argmax_batch_cap=" + std::to_string(argmax_batch_cap));
        }
        // Fail cleanly with an explicit VRAM estimate before allocating per-slot state for large C * ctx.
        {
            const unsigned idx_dim = skip_indexer ? 0U : cfg.idx_dim;
            const size_t attn_bytes_per_layer =
                size_t(C) * size_t(capacity) *
                (size_t(2U) * cfg.head_dim +
                 size_t(2U) * ((cfg.head_dim + 127U) >> 7) * sizeof(float) +
                 size_t(idx_dim) +
                 (idx_dim ? size_t((idx_dim + 127U) >> 7) * sizeof(float) : 0ULL));
            size_t need_bytes = size_t(C) * sizeof(unsigned);
            for (const auto &[l, st] : gdp_state) {
                (void)l;
                need_bytes += size_t(C) * (st->memory.n + st->history.n) * sizeof(float) * (with_mtp ? 2U : 1U);
            }
            need_bytes += attn_cache.size() * attn_bytes_per_layer;
            if (with_mtp && mtp_drafter) {
                need_bytes += attn_bytes_per_layer;
                need_bytes += size_t(C) * (5ULL * cfg.hidden * sizeof(float) + 4ULL * sizeof(unsigned));
            }
            static constexpr size_t kVramSafetyMargin = 1ULL << 30; // 1 GiB headroom
            size_t free_b = 0, total_b = 0;
            gpu::check(STRIX_GN_API(MemGetInfo)(&free_b, &total_b));
            if (need_bytes > free_b || (free_b - need_bytes) < kVramSafetyMargin) {
                throw std::runtime_error(
                    "insufficient VRAM for --concurrency " + std::to_string(C) +
                    " with --ctx " + std::to_string(capacity) +
                    ": need ~" + std::to_string(double(need_bytes) / double(1ULL << 30)) +
                    " GiB (+1.0 GiB margin), free " + std::to_string(double(free_b) / double(1ULL << 30)) +
                    " GiB (reduce --concurrency or --ctx)");
            }
        }
        d_pos_slots = std::make_unique<gpu::Buffer<unsigned>>(C);
        gdp_mem_slots.clear();
        gdp_hist_slots.clear();
        gdp_mem_snap_slots.clear();
        gdp_hist_snap_slots.clear();
        for (const auto &[l, st] : gdp_state) {
            auto mem_b = std::make_unique<gpu::Buffer<float>>(size_t(C) * st->memory.n);
            auto hist_b = std::make_unique<gpu::Buffer<float>>(size_t(C) * st->history.n);
            gpu::check(STRIX_GN_API(MemsetAsync)(mem_b->p, 0, mem_b->n * sizeof(float), stream));
            gpu::check(STRIX_GN_API(MemsetAsync)(hist_b->p, 0, hist_b->n * sizeof(float), stream));
            gdp_mem_slots.emplace(l, std::move(mem_b));
            gdp_hist_slots.emplace(l, std::move(hist_b));
            if (with_mtp) {
                auto mem_s = std::make_unique<gpu::Buffer<float>>(size_t(C) * st->memory.n);
                auto hist_s = std::make_unique<gpu::Buffer<float>>(size_t(C) * st->history.n);
                gpu::check(STRIX_GN_API(MemsetAsync)(mem_s->p, 0, mem_s->n * sizeof(float), stream));
                gpu::check(STRIX_GN_API(MemsetAsync)(hist_s->p, 0, hist_s->n * sizeof(float), stream));
                gdp_mem_snap_slots.emplace(l, std::move(mem_s));
                gdp_hist_snap_slots.emplace(l, std::move(hist_s));
            }
        }
        attn_cache_slots.clear();
        for (const auto &[l, ac] : attn_cache) {
            attn_cache_slots.emplace(
                l, std::make_unique<MultiSlotAttnCache>(capacity, C, cfg.head_dim, skip_indexer ? 0U : cfg.idx_dim));
        }
        if (with_mtp && mtp_drafter) {
            d_mtp_pos_slots = std::make_unique<gpu::Buffer<unsigned>>(C);
            d_slot_tok_ids = std::make_unique<gpu::Buffer<unsigned>>(C);
            d_slot_draft_ids = std::make_unique<gpu::Buffer<unsigned>>(C);
            d_slot_accept = std::make_unique<gpu::Buffer<unsigned>>(C);
            mtp_prev_h_slots = std::make_unique<gpu::Buffer<float>>(size_t(C) * cfg.hidden);
            mtp_emb_slots = std::make_unique<gpu::Buffer<float>>(size_t(C) * cfg.hidden);
            mtp_eh_cat_slots = std::make_unique<gpu::Buffer<float>>(size_t(C) * cfg.hidden * 2U);
            mtp_h_out_slots = std::make_unique<gpu::Buffer<float>>(size_t(C) * cfg.hidden);
            mtp_drafter->attn_cache_slots = std::make_unique<MultiSlotAttnCache>(
                capacity, C, cfg.head_dim, skip_indexer ? 0U : cfg.idx_dim);
        }
        ensure_prefill_scratch(std::max(prefill_chunk, max_m));
#ifdef __HIPCC__
        // Pre-allocate hip_x16_tmp / hip_x16_act for multislot batch width max_m so
        // multislot_decode_graph capture for C > 8 cannot trigger lazy allocations.
        {
            const size_t max_k = std::max<size_t>({
                size_t(cfg.hidden),
                size_t(local_dinter),
                size_t(local_shexp_inter),
                size_t(cfg.latent),
                size_t(local_gdp_heads) * 64U,
                size_t(local_attn_heads) * cfg.head_dim,
            });
            const size_t q8_t16_bytes =
                size_t(16U) * max_k + size_t(16U) * ((max_k + 63U) >> 6) * sizeof(float);
            const unsigned moe_tc = std::min(max_m, 64U);
            const size_t moe_slots = size_t(moe_tc) * std::max<unsigned>(cfg.top_k, 1U);
            const size_t max_moe_inter = std::max<size_t>(local_moe_inter, 4096U);
            const size_t moe_q8_bytes = std::max(
                size_t(moe_tc) * cfg.latent + size_t(moe_tc) * ((cfg.latent + 63U) >> 6) * sizeof(float),
                moe_slots * max_moe_inter + moe_slots * ((max_moe_inter + 63U) >> 6) * sizeof(float));
            const size_t mtp_moe_q8_bytes =
                (with_mtp && mtp_drafter)
                    ? std::max(size_t(C) * cfg.latent + size_t(C) * ((cfg.latent + 63U) >> 6) * sizeof(float),
                               size_t(C) * std::max<unsigned>(cfg.top_k, 1U) * 4096U +
                                   size_t(C) * std::max<unsigned>(cfg.top_k, 1U) * (4096U >> 6) * sizeof(float))
                    : 0ULL;
            const size_t q8_need_elems =
                (std::max({q8_t16_bytes, moe_q8_bytes, mtp_moe_q8_bytes}) + sizeof(_Float16) - 1U) /
                sizeof(_Float16);
            const size_t x16_need = std::max(size_t(max_m) * max_k, q8_need_elems);
            if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < x16_need)
                pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x16_need);
            const size_t x16_act_need = size_t(max_m) * std::max<size_t>(local_dinter, local_shexp_inter);
            if (x16_act_need > 0U && (!pf.hip_x16_act || pf.hip_x16_act->n < x16_act_need))
                pf.hip_x16_act = std::make_unique<gpu::Buffer<_Float16>>(x16_act_need);
        }
#endif
    }

    void copy_single_state_to_slot(unsigned slot) {
        for (const auto &[l, st] : gdp_state) {
            auto &ms = *gdp_mem_slots.at(l);
            auto &hs = *gdp_hist_slots.at(l);
            gpu::check(STRIX_GN_API(MemcpyAsync)(ms.p + size_t(slot) * st->memory.n, st->memory.p,
                                                 st->memory.n * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(hs.p + size_t(slot) * st->history.n, st->history.p,
                                                 st->history.n * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
        }
        for (const auto &[l, ac] : attn_cache) {
            auto &as = *attn_cache_slots.at(l);
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv.p + size_t(slot) * as.kv_stride, ac->kv.p,
                                                 as.kv_stride * sizeof(Byte), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv_scales.p + size_t(slot) * as.kv_sc_stride, ac->kv_scales.p,
                                                 as.kv_sc_stride * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            if (as.m > 0U) {
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index.p + size_t(slot) * as.idx_stride, ac->index.p,
                                                     as.idx_stride * sizeof(Byte), STRIX_GN_API(MemcpyDeviceToDevice), stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index_scales.p + size_t(slot) * as.idx_sc_stride, ac->index_scales.p,
                                                     as.idx_sc_stride * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            }
        }
        if (mtp_drafter && mtp_drafter->attn_cache_slots && mtp_drafter->attn_cache) {
            auto &ac = *mtp_drafter->attn_cache;
            auto &as = *mtp_drafter->attn_cache_slots;
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv.p + size_t(slot) * as.kv_stride, ac.kv.p,
                                                 as.kv_stride * sizeof(Byte), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv_scales.p + size_t(slot) * as.kv_sc_stride, ac.kv_scales.p,
                                                 as.kv_sc_stride * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            if (as.m > 0U) {
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index.p + size_t(slot) * as.idx_stride, ac.index.p,
                                                     as.idx_stride * sizeof(Byte), STRIX_GN_API(MemcpyDeviceToDevice), stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index_scales.p + size_t(slot) * as.idx_sc_stride, ac.index_scales.p,
                                                     as.idx_sc_stride * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
            }
        }
        if (mtp_prev_h_slots) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(mtp_prev_h_slots->p + size_t(slot) * cfg.hidden, mtp_prev_h.p,
                                                 cfg.hidden * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), stream));
        }
    }

    void copy_slot_to_slot(unsigned dst, unsigned src) {
        if (dst == src) return;
        for (const auto &[l, st] : gdp_state) {
            auto &ms = *gdp_mem_slots.at(l);
            auto &hs = *gdp_hist_slots.at(l);
            gpu::check(STRIX_GN_API(MemcpyAsync)(ms.p + size_t(dst) * st->memory.n,
                                                 ms.p + size_t(src) * st->memory.n,
                                                 st->memory.n * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(hs.p + size_t(dst) * st->history.n,
                                                 hs.p + size_t(src) * st->history.n,
                                                 st->history.n * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
        }
        for (const auto &[l, ac] : attn_cache) {
            (void)ac;
            auto &as = *attn_cache_slots.at(l);
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv.p + size_t(dst) * as.kv_stride,
                                                 as.kv.p + size_t(src) * as.kv_stride,
                                                 as.kv_stride * sizeof(Byte),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv_scales.p + size_t(dst) * as.kv_sc_stride,
                                                 as.kv_scales.p + size_t(src) * as.kv_sc_stride,
                                                 as.kv_sc_stride * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
            if (as.m > 0U) {
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index.p + size_t(dst) * as.idx_stride,
                                                     as.index.p + size_t(src) * as.idx_stride,
                                                     as.idx_stride * sizeof(Byte),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index_scales.p + size_t(dst) * as.idx_sc_stride,
                                                     as.index_scales.p + size_t(src) * as.idx_sc_stride,
                                                     as.idx_sc_stride * sizeof(float),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
            }
        }
        if (mtp_drafter && mtp_drafter->attn_cache_slots) {
            auto &as = *mtp_drafter->attn_cache_slots;
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv.p + size_t(dst) * as.kv_stride,
                                                 as.kv.p + size_t(src) * as.kv_stride,
                                                 as.kv_stride * sizeof(Byte),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(as.kv_scales.p + size_t(dst) * as.kv_sc_stride,
                                                 as.kv_scales.p + size_t(src) * as.kv_sc_stride,
                                                 as.kv_sc_stride * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
            if (as.m > 0U) {
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index.p + size_t(dst) * as.idx_stride,
                                                     as.index.p + size_t(src) * as.idx_stride,
                                                     as.idx_stride * sizeof(Byte),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(as.index_scales.p + size_t(dst) * as.idx_sc_stride,
                                                     as.index_scales.p + size_t(src) * as.idx_sc_stride,
                                                     as.idx_sc_stride * sizeof(float),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
            }
        }
        if (mtp_prev_h_slots) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(mtp_prev_h_slots->p + size_t(dst) * cfg.hidden,
                                                 mtp_prev_h_slots->p + size_t(src) * cfg.hidden,
                                                 cfg.hidden * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
        }
    }

    void reset_single_gdp() {
        for (auto &[l, st] : gdp_state) {
            gpu::check(STRIX_GN_API(MemsetAsync)(st->memory.p, 0, st->memory.n * sizeof(float), stream));
            gpu::check(STRIX_GN_API(MemsetAsync)(st->history.p, 0, st->history.n * sizeof(float), stream));
        }
    }

    bool capture_expert_stats = false;
    std::vector<std::pair<unsigned, std::vector<unsigned>>> expert_stats_layers;
    void reset_expert_stats() {
        expert_stats_layers.clear();
        expert_stats_layers.reserve(cfg.n_layers);
    }
    void record_expert_ids(unsigned layer, unsigned total_slots) {
        if (!capture_expert_stats || total_slots == 0U) return;
        expert_stats_layers.emplace_back(layer, std::vector<unsigned>(total_slots));
        gpu::check(STRIX_GN_API(MemcpyAsync)(expert_stats_layers.back().second.data(),
                                             pf.moe_ids->p,
                                             size_t(total_slots) * sizeof(unsigned),
                                             STRIX_GN_API(MemcpyDeviceToHost), stream));
    }
    struct ExpertStatsSummary {
        unsigned layers = 0;
        unsigned min_uniq = 0;
        unsigned max_uniq = 0;
        double mean_uniq = 0.0;
        unsigned total_pairs = 0;
    };
    ExpertStatsSummary summarize_expert_stats() const {
        ExpertStatsSummary s{};
        if (expert_stats_layers.empty()) return s;
        s.layers = unsigned(expert_stats_layers.size());
        s.min_uniq = cfg.experts + 1U;
        unsigned long long sum_uniq = 0ULL;
        std::vector<unsigned> seen(cfg.experts, 0U);
        unsigned epoch = 0U;
        for (const auto &entry : expert_stats_layers) {
            ++epoch;
            unsigned uniq = 0U;
            for (unsigned eid : entry.second) {
                if (eid < cfg.experts && seen[eid] != epoch) {
                    seen[eid] = epoch;
                    ++uniq;
                }
            }
            s.total_pairs += unsigned(entry.second.size());
            if (uniq < s.min_uniq) s.min_uniq = uniq;
            if (uniq > s.max_uniq) s.max_uniq = uniq;
            sum_uniq += uniq;
        }
        s.mean_uniq = double(sum_uniq) / double(s.layers);
        return s;
    }

#ifndef __HIPCC__
    void preconfigure_cuda_dyn_smem() {
        ensure_cuda_dyn_smem(matmat_iu4_g64_soa_cuda_kernel<16, 2>, 52224U);
        ensure_cuda_dyn_smem(matmat_iu4_g64_soa_cuda_kernel<16, 4>, 52224U);
        ensure_cuda_dyn_smem(matmat_soa_gdp6_cuda_kernel<true, 16, 4>, 52224U);
        ensure_cuda_dyn_smem(matmat_soa_attn4_cuda_kernel<true, 16, 4>, 52224U);
        ensure_cuda_dyn_smem(matmat_soa_pair_cuda_kernel<true, 4, 4>, 52224U);
        ensure_cuda_dyn_smem(matmat_soa_pair_cuda_kernel<true, 8, 4>, 52224U);
        ensure_cuda_dyn_smem(argmax_soa_batch_partial_cuda_kernel<true, 8, 8>, 52224U);
        ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel<32, 8>, 69632U);
        ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel<64, 8>, 69632U);
        ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup128_ih2_skip_kernel<64, 8>, 69632U);
        ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup256_ih2_kernel<64, 8>, 69632U);
        ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup256_ih2_kernel<64, 8, 6>, 69632U);
        ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup256_ih2_kernel<64, 8, 10>, 69632U);
    }
#endif

    void restore_gdp_slot_snaps(unsigned C, const unsigned *d_accept) {
        for (const auto &[l, st] : gdp_state) {
            const size_t mn = st->memory.n, hn = st->history.n;
            const unsigned mb = unsigned(std::min<size_t>(((mn >> 2U) + 255U) / 256U, 64U));
            const unsigned hb = unsigned(std::min<size_t>(((hn >> 2U) + 255U) / 256U, 16U));
#ifdef __HIPCC__
            strix::hip::core::nano_slot::gdp_restore_slot_snap_kernel<<<dim3(mb, C), 256, 0, stream>>>(
                gdp_mem_slots.at(l)->p, gdp_mem_snap_slots.at(l)->p, d_accept, mn);
            strix::hip::core::nano_slot::gdp_restore_slot_snap_kernel<<<dim3(hb, C), 256, 0, stream>>>(
                gdp_hist_slots.at(l)->p, gdp_hist_snap_slots.at(l)->p, d_accept, hn);
#else
            gdp_restore_slot_snap_kernel<<<dim3(mb, C), 256, 0, stream>>>(
                gdp_mem_slots.at(l)->p, gdp_mem_snap_slots.at(l)->p, d_accept, mn);
            gdp_restore_slot_snap_kernel<<<dim3(hb, C), 256, 0, stream>>>(
                gdp_hist_slots.at(l)->p, gdp_hist_snap_slots.at(l)->p, d_accept, hn);
#endif
        }
    }

    DecodeGraph snap_graphs[5];
    void restore_gdp_snap(unsigned snap_idx) {
        auto run_copies = [&]() {
            for (auto &[l, st] : gdp_state) {
                const auto &sn = gdp_snaps.at(l);
                gpu::check(STRIX_GN_API(MemcpyAsync)(st->memory.p, sn.mem->p + size_t(snap_idx) * sn.stride_mem,
                                                     size_t(sn.stride_mem) * sizeof(float),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(st->history.p, sn.hist->p + size_t(snap_idx) * sn.stride_hist,
                                                     size_t(sn.stride_hist) * sizeof(float),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
            }
        };
        if (use_graph && snap_idx < 5U) snap_graphs[snap_idx].launch(stream, run_copies);
        else run_copies();
    }

#ifdef __HIPCC__
    struct A4ReuseScope {
        strix::core::iu4a4_dense::ActCacheKey &key;
        bool active;
        A4ReuseScope(strix::core::iu4a4_dense::ActCacheKey &k, bool enable) : key(k), active(enable) {
            key.invalidate();
        }
        ~A4ReuseScope() { key.invalidate(); }
    };
#endif

    void launch_matmat(const std::string &name, const float *X, float *Y, unsigned T, unsigned k,
                       unsigned rows, float clamp = -1.f, bool reuse_x_bf16 = false,
                       bool reuse_x_a4 = false, bool reuse_x_q8 = false) {
        launch_matmat_from(store, name, X, Y, T, k, rows, clamp, reuse_x_bf16, reuse_x_a4, reuse_x_q8);
    }

#if defined(STRIX_NANO_HAS_BLAS) && !defined(__HIPCC__)
    std::unordered_map<unsigned, std::unique_ptr<strix::cuda::core::nvfp4::sm120::FourLtFp8Soa>> fp8_soa_cache;
    struct Fp8Padding {
        std::unique_ptr<gpu::Buffer<float>> x, y;
        const float *source = nullptr;
        size_t capacity = 0;
        unsigned live = 0, stride = 0;

        void reserve(unsigned width, unsigned k, unsigned rows, cudaStream_t stream) {
            if (capacity < size_t(width) * k) {
                // End every live input at the same boundary. Its zero tail is never overwritten.
                capacity = size_t(width) * k;
                const size_t tail = size_t(15) * k;
                x = std::make_unique<gpu::Buffer<float>>(capacity + tail);
                gpu::check(cudaMemsetAsync(x->p + capacity, 0, tail * sizeof(float), stream));
                source = nullptr;
            }
            if (!y || y->n < size_t(width) * rows)
                y = std::make_unique<gpu::Buffer<float>>(size_t(width) * rows);
        }
    };
    // Keep captured addresses stable across different graph widths.
    std::unordered_map<unsigned, Fp8Padding> fp8_padding;
    static unsigned fp8_width(unsigned T) { return (T + 15U) & ~15U; }

    bool use_fp8_dense() const {
        static const bool force_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
        return !force_bf16;
    }
    strix::cuda::core::nvfp4::sm120::FourLtFp8Soa *get_fp8_soa(unsigned T) {
        if (T == 0U || (T % 16U) != 0U) return nullptr;
        const unsigned max_k = std::max<unsigned>(12288U, cfg.hidden);
        static const bool fp8_fa = (strix::envcfg::lookup_unrecorded("STRIX_NANO_FP8_FAST_ACCUM") != nullptr);
        auto &slot = fp8_soa_cache[T];
        if (!slot || slot->max_k_dim() < max_k) {
            slot = std::make_unique<strix::cuda::core::nvfp4::sm120::FourLtFp8Soa>(
                T, max_k, 48ULL << 20, /*fast_accum=*/fp8_fa, /*autotune=*/true);
        }
        return slot.get();
    }
    void warmup_fp8_dense(unsigned T, const ResidentStore *target = nullptr) {
        if (!use_fp8_dense() || T <= 8U) return;
        auto *fp8 = get_fp8_soa(fp8_width(T));
        if (!fp8) return;
        const ResidentStore &st = target ? *target : store;
        unsigned max_rows = 0;
        for (const auto &kv : st.map) {
            const auto &rt = kv.second;
            if (rt.dtype != GgmlType::IU4_G64_SOA && rt.dtype != GgmlType::Q8_0_SOA) continue;
            if (kv.first == "output.weight") continue;
            if (!rt.info || rt.info->dims.size() < 2U) continue;
            const unsigned k = unsigned(rt.info->dims[0]);
            const unsigned n = unsigned(rt.info->dims[1]);
            if ((n % 128U) != 0U || (k % 256U) != 0U) continue;
            if (k > fp8->max_k_dim()) continue;
            max_rows = std::max(max_rows, n);
            const auto *bytes = static_cast<const std::uint8_t *>(rt.dev->p);
            const size_t need = size_t(n) * k;
            if (rt.dtype == GgmlType::IU4_G64_SOA) {
                fp8->warmup_iu4(bytes, reinterpret_cast<const __half *>(bytes + need / 2U), n, k, stream);
            } else {
                fp8->warmup_q8(bytes, reinterpret_cast<const __half *>(bytes + need), n, k, stream);
            }
        }
        if (max_rows && T != fp8_width(T))
            fp8_padding[fp8_width(T)].reserve(fp8_width(T), fp8->max_k_dim(), max_rows, stream);
    }
    void stage_weight_bf16_cuda(const ResidentTensor &rt, unsigned rows, unsigned k, std::uint16_t *dst) const {
        const size_t need = size_t(rows) * k;
        if (rt.dtype == GgmlType::BF16) {
            gpu::check(cudaMemcpyAsync(dst, rt.dev->p, need * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice, stream));
        } else if (rt.dtype == GgmlType::IU4_G64_SOA) {
            const size_t n_groups = need / 64U;
            const auto *bytes = static_cast<const std::uint8_t *>(rt.dev->p);
            dequant_iu4_g64_soa_to_bf16_cuda_kernel<<<unsigned((n_groups + 31U) / 32U), 256, 0, stream>>>(
                bytes, reinterpret_cast<const std::uint16_t *>(bytes + need / 2U), dst, n_groups);
        } else if (rt.dtype == GgmlType::Q8_0_SOA) {
            const size_t n_blocks = need / 32U;
            const auto *bytes = static_cast<const std::uint8_t *>(rt.dev->p);
            ::strix::cuda::core::dense::dequant_q8_0_soa_to_bf16_cuda_kernel<<<unsigned((n_blocks + 63U) / 64U), 256, 0, stream>>>(
                reinterpret_cast<const std::int8_t *>(bytes),
                reinterpret_cast<const std::uint16_t *>(bytes + need), dst, n_blocks);
        }
    }
#endif

    void launch_matmat_from(const ResidentStore &st, const std::string &name, const float *X, float *Y,
                            unsigned T, unsigned k, unsigned rows, float clamp = -1.f,
                            bool reuse_x_bf16 = false, bool reuse_x_a4 = false,
                            bool reuse_x_q8 = false) {
        GgmlType type{};
        const void *w = st.mat_ptr(name, type);
#ifdef __HIPCC__
        if (masked_decode_bm && type == GgmlType::IU4_G64_SOA && k % 64U == 0U) {
            namespace act = strix::core::act_q8_1;
            auto [q, scales] = q8_scratch(masked_decode_bm, k);
            const auto *weights = static_cast<const std::uint8_t *>(w);
            if (masked_decode_bm == 16U)
                act::dispatch_matmat_iu4_g64_soa_q8_1_t16_masked(
                    weights, X, Y, q, scales, k, rows, clamp, T, stream);
            else
                act::dispatch_matmat_iu4_g64_soa_q8_1_t8_masked(
                    weights, X, Y, q, scales, k, rows, clamp, T, stream);
            return;
        }
        // F1: Opt-in in-LDS W4A16 WMMA decode for IU4_G64_SOA when BM in [6..15] (e.g. C=8, T=9..15).
        // Avoids the scalar FP32 fallback that reloads X for every weight word (~133 GB cache traffic at C=8).
        if (wmma_decode_enabled() && type == GgmlType::IU4_G64_SOA &&
            flash_w4a16::use_wmma_decode(T) && T < 16U &&
            (k % 128U) == 0U && (rows % 16U) == 0U &&
            pf.hip_x16_tmp && pf.hip_x16_tmp->n >= size_t(T) * k) {
            const auto *bytes = static_cast<const std::uint8_t *>(w);
            flash_w4a16::RmIu4View v{
                bytes,
                reinterpret_cast<const std::uint16_t *>(bytes + (size_t(rows) * k) / 2U),
                X, Y, k, rows, rows, T, rows, 0U, 0U};
            flash_w4a16::enqueue_rm_iu4_decode_wmma(v, pf.hip_x16_tmp->p, stream, clamp);
            return;
        }
#endif
#ifdef STRIX_NANO_HAS_BLAS
#ifndef __HIPCC__
        const bool t16_fp8 = t16_fp8_enabled();
#endif
        if (T > 8
#ifndef __HIPCC__
            && !(T == 16U && (type == GgmlType::IU4_G64_SOA || type == GgmlType::Q8_0_SOA) && !t16_fp8)
#endif
        ) {
#ifdef __HIPCC__
            static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
            static const bool use_dense_a4w4 = dense_iu4a4_enabled();
            if (use_dense_a4w4 && T >= 16U) {
                auto it_a4 = st.a4_map.find(name);
                if (it_a4 != st.a4_map.end()) {
                    namespace iu4d = strix::core::iu4a4_dense;
                    const auto &aw = it_a4->second;
                    const size_t cb = iu4d::act_code_bytes(T, k);
                    const size_t ub = iu4d::act_u_bytes(T, k) / sizeof(std::uint32_t);
                    const size_t bb = iu4d::act_base_bytes(T) / sizeof(float);
                    if (!pf.hip_a4_codes || pf.hip_a4_codes->n < cb)
                        pf.hip_a4_codes = std::make_unique<gpu::Buffer<Byte>>(cb);
                    if (!pf.hip_a4_u || pf.hip_a4_u->n < ub)
                        pf.hip_a4_u = std::make_unique<gpu::Buffer<std::uint32_t>>(ub);
                    if (!pf.hip_a4_base || pf.hip_a4_base->n < bb)
                        pf.hip_a4_base = std::make_unique<gpu::Buffer<float>>(bb);
                    const iu4d::Act act{pf.hip_a4_codes->p, pf.hip_a4_u->p, pf.hip_a4_base->p, T, k};
                    if (!(reuse_x_a4 && pf.hip_a4_cache.matches(X, T, k))) {
                        iu4d::quantise_x(X, k, act, stream);
                        if (reuse_x_a4) pf.hip_a4_cache.set(X, T, k);
                        else pf.hip_a4_cache.invalidate();
                    }
                    const iu4d::Weights iw{aw.codes->p, aw.steps->p, aw.in, aw.n};
                    if (clamp >= 0.0f) {
                        iu4d::matmul_prequantized(iw, act, iu4d::OutCols{Y, rows, rows / 16U}, stream,
                                                  flash_w4a16::ClampRelu2Store{Y, rows, 0U, rows, clamp});
                    } else {
                        iu4d::matmul_prequantized(iw, act, iu4d::OutCols{Y, rows, rows / 16U}, stream,
                                                  iu4d::StagedRawStore{});
                    }
                    return;
                }
            }
            if (!force_dense_bf16 && type == GgmlType::IU4_G64_SOA && T >= 16U && (k % 128U) == 0U && rows >= 16U) {
                const size_t x_need = size_t(T) * k;
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < x_need)
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x_need);
                if (!reuse_x_bf16) {
                    flash_w4a16::enqueue_f32_to_x16(X, pf.hip_x16_tmp->p, T, k, stream);
                }
                const auto *bytes = static_cast<const std::uint8_t *>(w);
                flash_w4a16::RmIu4View v{
                    bytes,
                    reinterpret_cast<const std::uint16_t *>(bytes + (size_t(rows) * k) / 2U),
                    nullptr, Y, k, rows, rows, T, rows, 0U, 0U};
                flash_w4a16::enqueue_rm_iu4_x16(v, pf.hip_x16_tmp->p, stream, clamp);
                return;
            }
#endif
            if (type == GgmlType::Q8_0_SOA || type == GgmlType::IU4_G64_SOA) {
#ifndef __HIPCC__
                if (use_fp8_dense() && T > 8U && (rows % 128U) == 0U && (k % 256U) == 0U) {
                    const unsigned width = fp8_width(T);
                    if (auto *fp8 = get_fp8_soa(width); fp8 && k <= fp8->max_k_dim()) {
                        const float *input = X;
                        float *output = Y;
                        bool reuse = reuse_x_bf16;
                        if (width != T) {
                            auto &pad = fp8_padding[width];
                            pad.reserve(width, k, rows, stream);
                            const size_t live = size_t(T) * k;
                            float *staged = pad.x->p + (pad.capacity - live);
                            reuse = reuse && pad.source == X && pad.live == T && pad.stride == k;
                            if (!reuse) {
                                gpu::check(cudaMemcpyAsync(staged, X, live * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                                pad.source = X;
                                pad.live = T;
                                pad.stride = k;
                            }
                            input = staged;
                            output = pad.y->p;
                        }
                        const auto *bytes = static_cast<const std::uint8_t *>(w);
                        const size_t need = size_t(rows) * k;
                        bool ok = false;
                        if (type == GgmlType::IU4_G64_SOA) {
                            ok = fp8->project_iu4(
                                bytes, reinterpret_cast<const __half *>(bytes + need / 2U),
                                input, output, rows, k, width, stream, reuse);
                        } else {
                            ok = fp8->project_q8(
                                bytes, reinterpret_cast<const __half *>(bytes + need),
                                input, output, rows, k, width, stream, reuse);
                        }
                        if (ok) {
                            if (width != T)
                                gpu::check(cudaMemcpyAsync(Y, output, size_t(T) * rows * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                            if (clamp >= 0.f) {
                                const size_t n = size_t(T) * rows;
                                apply_sq_clamp_inplace_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                                    Y, n, clamp);
                            }
                            return;
                        }
                    }
                }
#endif
                const size_t need = size_t(rows) * k;
                if (!pf.w_bf16_tmp || pf.w_bf16_tmp->n < need)
                    pf.w_bf16_tmp = std::make_unique<gpu::Buffer<std::uint16_t>>(need);
                if (type == GgmlType::Q8_0_SOA) {
                    const size_t n_blocks = need / 32U;
                    const auto *bytes = static_cast<const std::uint8_t *>(w);
#ifdef __HIPCC__
                    ::strix::hip::core::dequant_q8_0_soa_to_bf16_kernel<<<unsigned((n_blocks + 255U) / 256U), 256, 0, stream>>>(
                        reinterpret_cast<const std::int8_t *>(bytes),
                        reinterpret_cast<const std::uint16_t *>(bytes + need),
                        pf.w_bf16_tmp->p, n_blocks);
#else
                    ::strix::cuda::core::dense::dequant_q8_0_soa_to_bf16_cuda_kernel<<<unsigned((n_blocks + 63U) / 64U), 256, 0, stream>>>(
                        reinterpret_cast<const std::int8_t *>(bytes),
                        reinterpret_cast<const std::uint16_t *>(bytes + need),
                        pf.w_bf16_tmp->p, n_blocks);
#endif
                } else {
                    const size_t n_groups = need / 64U;
                    const auto *bytes = static_cast<const std::uint8_t *>(w);
#ifdef __HIPCC__
                    dequant_iu4_g64_soa_to_bf16_kernel<<<unsigned((n_groups + 31U) / 32U), 256, 0, stream>>>(
                        bytes, reinterpret_cast<const std::uint16_t *>(bytes + need / 2U),
                        pf.w_bf16_tmp->p, n_groups);
#else
                    dequant_iu4_g64_soa_to_bf16_cuda_kernel<<<unsigned((n_groups + 31U) / 32U), 256, 0, stream>>>(
                        bytes, reinterpret_cast<const std::uint16_t *>(bytes + need / 2U),
                        pf.w_bf16_tmp->p, n_groups);
#endif
                }
                if (!reuse_x_bf16) {
                    const size_t n = size_t(T) * k;
                    f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        X, pf.x_bf16->p, n);
                }
                cublas.gemm_bf16_f32(pf.w_bf16_tmp->p, pf.x_bf16->p, Y, T, k, rows, stream);
                if (clamp >= 0.f) {
                    const size_t n = size_t(T) * rows;
                    apply_sq_clamp_inplace_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        Y, n, clamp);
                }
                return;
            }
            if (type == GgmlType::BF16) {
                if (!reuse_x_bf16) {
                    const size_t n = size_t(T) * k;
                    f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        X, pf.x_bf16->p, n);
                }
                cublas.gemm_bf16_f32(w, pf.x_bf16->p, Y, T, k, rows, stream);
                if (clamp >= 0.f) {
                    const size_t n = size_t(T) * rows;
                    apply_sq_clamp_inplace_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        Y, n, clamp);
                }
                return;
            } else if (type == GgmlType::F32) {
                cublas.gemm_f32(w, X, Y, T, k, rows, stream);
                if (clamp >= 0.f) {
                    const size_t n = size_t(T) * rows;
                    apply_sq_clamp_inplace_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        Y, n, clamp);
                }
                return;
            }
        }
#else
        (void)reuse_x_bf16;
#endif
#ifdef __HIPCC__
        if (type == GgmlType::Q8_0_SOA) {
            dispatch_matmat_q8_0_soa_hip(
                static_cast<const std::uint8_t *>(w), X, Y, T, k, rows, clamp, stream);
            return;
        }
        if (type == GgmlType::IU4_G64_SOA) {
            const bool use_t8_q8_1 = t8_q8_1_enabled();
            if (use_t8_q8_1 && T >= 16U && (T & 15U) == 0U && (k & 63U) == 0U) {
                const size_t q_bytes = size_t(16U) * k;
                const size_t s_elems = size_t(16U) * (k >> 6);
                const size_t need_bytes = q_bytes + s_elems * sizeof(float);
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need_bytes) {
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>((need_bytes + 1U) / 2U);
                }
                auto *q_buf = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
                auto *s_buf = reinterpret_cast<float *>(q_buf + q_bytes);
                for (unsigned off = 0U; off < T; off += 16U) {
                    strix::core::act_q8_1::dispatch_matmat_iu4_g64_soa_q8_1_t16(
                        static_cast<const std::uint8_t *>(w),
                        X + size_t(off) * k,
                        Y + size_t(off) * rows,
                        q_buf, s_buf, k, rows, clamp, stream,
                        reuse_x_q8 && T == 16U);
                }
                return;
            }
            if (use_t8_q8_1 && T >= 8U && (T & 7U) == 0U && (k & 63U) == 0U) {
                const size_t q_bytes = size_t(8U) * k;
                const size_t s_elems = size_t(8U) * (k >> 6);
                const size_t need_bytes = q_bytes + s_elems * sizeof(float);
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need_bytes) {
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>((need_bytes + 1U) / 2U);
                }
                auto *q_buf = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
                auto *s_buf = reinterpret_cast<float *>(q_buf + q_bytes);
                for (unsigned off = 0U; off < T; off += 8U) {
                    strix::core::act_q8_1::dispatch_matmat_iu4_g64_soa_q8_1_t8(
                        static_cast<const std::uint8_t *>(w),
                        X + size_t(off) * k,
                        Y + size_t(off) * rows,
                        q_buf, s_buf, k, rows, clamp, stream,
                        reuse_x_q8 && T == 8U);
                }
                return;
            }
            dispatch_matmat_iu4_g64_soa_hip(
                static_cast<const std::uint8_t *>(w), X, Y, T, k, rows, clamp, stream);
            return;
        }
        if (type == GgmlType::BF16_BAND128) {
            namespace dl = strix::core::dense_linear;
            namespace wd = strix::core::weight_decode;
            namespace band = strix::weight::bf16_band;
            const dl::View view{static_cast<const std::uint8_t *>(w), k, rows, band::row_bytes(k)};
            if (T <= 4U) {
                gpu::check(dl::enqueue_tight_rows<wd::Format::bf16_band128>(view, X, Y, T, stream));
            } else {
                // kLongDecode<bf16_band128> selects the spill-free 4-row internal group and 2 outputs/wave tile
                // for Rows=8/16 (dense_linear.hpp:224-230,819-820), so enqueue_tight_row_chunks handles T=5..15
                // in one launch (bucket 8 for 5..8, bucket 16 for 9..15) and T>=16 in 16-row chunks (4x fewer
                // weight reads than 4-row chunks).
                gpu::check(dl::enqueue_tight_row_chunks<wd::Format::bf16_band128>(view, X, Y, T, stream));
            }
            if (clamp >= 0.f) {
                const size_t n = size_t(T) * rows;
                apply_sq_clamp_inplace_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                    Y, n, clamp);
            }
            return;
        }
#else
        if (type == GgmlType::Q8_0_SOA) {
            if (T == 1)
                matmat_q8_0_soa_cuda_kernel<4, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
            else if (T == 2)
                matmat_q8_0_soa_cuda_kernel<4, 2><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
            else if (T == 3)
                matmat_q8_0_soa_cuda_kernel<4, 3><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
            else if (T == 4)
                matmat_q8_0_soa_cuda_kernel<4, 4><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
            else if (T == 8) {
                matmat_q8_0_soa_cuda_kernel<4, 8><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
            } else if (T == 16) {
                matmat_q8_0_soa_cuda_kernel<4, 8><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                matmat_q8_0_soa_cuda_kernel<4, 8><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint8_t *>(w), X + size_t(8) * k, Y + size_t(8) * rows, k, rows, clamp);
            }
            else
                for (unsigned t = 0; t < T; ++t)
                    matmat_q8_0_soa_cuda_kernel<4, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
                        static_cast<const std::uint8_t *>(w), X + size_t(t) * k, Y + size_t(t) * rows, k, rows, clamp);
            return;
        }
        if (type == GgmlType::IU4_G64_SOA) {
            auto smem_for = [&](unsigned bm) {
                return iu4_h2_smem_bytes(bm, k);
            };
            if (T == 1 && rows <= 4096U) {
                matmat_iu4_g64_soa_cuda_kernel<4, 1><<<(rows + 3) / 4, 128, smem_for(1), stream>>>(
                    static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
            } else {
                if (T == 1)
                    matmat_iu4_g64_soa_cuda_kernel<16, 1><<<(rows + 15) / 16, 512, smem_for(1), stream>>>(
                        static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                else if (T == 2)
                    matmat_iu4_g64_soa_cuda_kernel<16, 2><<<(rows + 15) / 16, 512, smem_for(2), stream>>>(
                        static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                else if (T == 3)
                    matmat_iu4_g64_soa_cuda_kernel<16, 3><<<(rows + 15) / 16, 512, smem_for(3), stream>>>(
                        static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                else if (T == 4) {
                    const unsigned s4 = smem_for(4);
                    if (s4 > 0U) {
                        ensure_cuda_dyn_smem(matmat_iu4_g64_soa_cuda_kernel<16, 4>, s4);
                        matmat_iu4_g64_soa_cuda_kernel<16, 4><<<(rows + 15) / 16, 512, s4, stream>>>(
                            static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                    } else {
                        const unsigned s2 = smem_for(2);
                        ensure_cuda_dyn_smem(matmat_iu4_g64_soa_cuda_kernel<16, 2>, s2);
                        matmat_iu4_g64_soa_cuda_kernel<16, 2><<<(rows + 15) / 16, 512, s2, stream>>>(
                            static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                        matmat_iu4_g64_soa_cuda_kernel<16, 2><<<(rows + 15) / 16, 512, s2, stream>>>(
                            static_cast<const std::uint8_t *>(w), X + size_t(2) * k, Y + size_t(2) * rows, k, rows, clamp);
                    }
                } else if (T == 8) {
                    if ((k & 31U) == 0U) {
                        constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                        if (rows >= 1536U)
                            matmat_iu4_g64_soa_ktiled_cuda_kernel<16, 8, 64><<<(rows + 15) / 16, 512, s8k, stream>>>(
                                static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                        else
                            matmat_iu4_g64_soa_ktiled_cuda_kernel<8, 8, 64><<<(rows + 7) / 8, 256, s8k, stream>>>(
                                static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                    } else {
                        const unsigned s4 = smem_for(4);
                        if (s4 > 0U) {
                            ensure_cuda_dyn_smem(matmat_iu4_g64_soa_cuda_kernel<16, 4>, s4);
                            matmat_iu4_g64_soa_cuda_kernel<16, 4><<<(rows + 15) / 16, 512, s4, stream>>>(
                                static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                            matmat_iu4_g64_soa_cuda_kernel<16, 4><<<(rows + 15) / 16, 512, s4, stream>>>(
                                static_cast<const std::uint8_t *>(w), X + size_t(4) * k, Y + size_t(4) * rows, k, rows, clamp);
                        } else {
                            const unsigned s2 = smem_for(2);
                            ensure_cuda_dyn_smem(matmat_iu4_g64_soa_cuda_kernel<16, 2>, s2);
                            for (unsigned t = 0; t < 8U; t += 2U) {
                                matmat_iu4_g64_soa_cuda_kernel<16, 2><<<(rows + 15) / 16, 512, s2, stream>>>(
                                    static_cast<const std::uint8_t *>(w), X + size_t(t) * k, Y + size_t(t) * rows, k, rows, clamp);
                            }
                        }
                    }
                } else if (T == 16 && (k & 31U) == 0U) {
                    constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                    if (rows >= 1536U) {
                        matmat_iu4_g64_soa_ktiled_cuda_kernel<16, 8, 64><<<(rows + 15) / 16, 512, s8k, stream>>>(
                            static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                        matmat_iu4_g64_soa_ktiled_cuda_kernel<16, 8, 64><<<(rows + 15) / 16, 512, s8k, stream>>>(
                            static_cast<const std::uint8_t *>(w), X + size_t(8) * k, Y + size_t(8) * rows, k, rows, clamp);
                    } else {
                        matmat_iu4_g64_soa_ktiled_cuda_kernel<8, 8, 64><<<(rows + 7) / 8, 256, s8k, stream>>>(
                            static_cast<const std::uint8_t *>(w), X, Y, k, rows, clamp);
                        matmat_iu4_g64_soa_ktiled_cuda_kernel<8, 8, 64><<<(rows + 7) / 8, 256, s8k, stream>>>(
                            static_cast<const std::uint8_t *>(w), X + size_t(8) * k, Y + size_t(8) * rows, k, rows, clamp);
                    }
                } else {
                    const unsigned s1 = smem_for(1);
                    for (unsigned t = 0; t < T; ++t)
                        matmat_iu4_g64_soa_cuda_kernel<8, 1><<<(rows + 7) / 8, 256, s1, stream>>>(
                            static_cast<const std::uint8_t *>(w), X + size_t(t) * k, Y + size_t(t) * rows, k, rows, clamp);
                }
            }
            return;
        }
#endif
        if (type == GgmlType::BF16) {
            if (T == 1) {
                const unsigned smem = ((k <= 12288U) && ((k & 7U) == 0U)) ? (k * unsigned(sizeof(float))) : 0U;
                matvec_bf16_kernel<8><<<(rows + 7) / 8, 256, smem, stream>>>(
                    static_cast<const std::uint16_t *>(w), X, Y, k, rows, clamp);
            }
#ifdef __HIPCC__
            else if (T == 2)
                matmat_bf16_exact_hip_kernel<4, 2><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint16_t *>(w), X, Y, k, rows, clamp);
            else if (T == 3)
                matmat_bf16_exact_hip_kernel<4, 3><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint16_t *>(w), X, Y, k, rows, clamp);
            else if (T == 4)
                matmat_bf16_exact_hip_kernel<4, 4><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const std::uint16_t *>(w), X, Y, k, rows, clamp);
#endif
            else
                matmat_bf16_small_kernel<8, 4><<<dim3((rows + 7) / 8, (T + 3) / 4), 256, 0, stream>>>(
                    static_cast<const std::uint16_t *>(w), X, Y, T, k, rows, clamp);
        } else if (type == GgmlType::F32) {
            if (T == 1)
                matvec_f32_kernel<4><<<(rows + 3) / 4, 128, 0, stream>>>(
                    static_cast<const float *>(w), X, Y, k, rows, clamp);
            else
                matmat_f32_small_kernel<4, 4><<<dim3((rows + 3) / 4, (T + 3) / 4), 128, 0, stream>>>(
                    static_cast<const float *>(w), X, Y, T, k, rows, clamp);
        } else {
            throw std::runtime_error("unsupported matmat dtype: " + name);
        }
    }

#ifdef __HIPCC__
    static bool hc_f16_out_enabled() {
        static const bool enabled = [] {
            const char *v = strix::envcfg::lookup_unrecorded("STRIX_NANO_HC_F16_OUT");
            if (v == nullptr || v[0] == '\0') return true;
            if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) return true;
            if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) return false;
            throw std::invalid_argument(std::string("STRIX_NANO_HC_F16_OUT=") + v + ": expected 0|1|false|true|off|on");
        }();
        return enabled;
    }
#endif

#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    bool can_mixer_overlap_layer(unsigned l, unsigned T) const {
#ifdef STRIX_NANO_HAS_BLAS
        static const bool no_hc_fuse = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_HC_FUSE") != nullptr);
        if (!pf_mixer_overlap_enabled()) return false;
        if (no_hc_fuse) return false;
        if (T <= 8U || ep_world <= 1U || !ep_hooks.has_direct || !ep_hooks.direct_split_start) return false;
        if (((T * cfg.hidden) % 256U) != 0U) return false;
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool has_dense = (store.map.count(p + "ffn_up.weight") != 0);
        if (has_dense) return false;
        const bool has_moe = (store.map.count(p + "ffn_up_exps.weight") != 0);
        if (!has_moe) return false;
        const bool is_gdp_l = (gdp_state.count(l) != 0);
        const bool is_attn_l = !is_gdp_l && (attn_cache.count(l) != 0);
        return (is_gdp_l && tp2_gdp) || (is_attn_l && tp2_attn);
#else
        (void)l; (void)T;
        return false;
#endif
    }

    bool can_ffn_overlap_layer(unsigned l, unsigned T) const {
#ifdef STRIX_NANO_HAS_BLAS
        if (!pf_ffn_overlap_enabled()) return false;
        if (!tp2_shexp) return false;
        if (T <= 8U || ep_world <= 1U || !ep_hooks.has_direct || !ep_hooks.direct_split_start) return false;
        if (((T * cfg.hidden) % 256U) != 0U || ((T * cfg.latent) % 256U) != 0U) return false;
        const std::string p = "blk." + std::to_string(l) + ".";
        return store.map.count(p + "ffn_up_exps.weight") != 0;
#else
        (void)l; (void)T;
        return false;
#endif
    }

    std::size_t next_ep_bytes(unsigned l, unsigned T, int phase) const {
        if (T <= 8U || ep_world <= 1U || !ep_hooks.has_direct) return 0U;
        const std::size_t bytes_h = std::size_t(dist::int8_g256_floats(T * cfg.hidden)) * sizeof(float);
        const std::size_t bytes_moe = tp2_shexp
            ? std::size_t(dist::int8_g256_floats(T * (cfg.latent + cfg.hidden))) * sizeof(float)
            : std::size_t(dist::int8_g256_floats(T * cfg.latent)) * sizeof(float);
        auto clamp_direct = [](std::size_t b) -> std::size_t { return b >= kDirectMinBytes ? b : 0U; };
        auto moe_first_bytes = [&](unsigned ml) -> std::size_t {
            if (can_ffn_overlap_layer(ml, T)) {
                return clamp_direct(ep_hooks.split_first_chunk_bytes ? ep_hooks.split_first_chunk_bytes(bytes_h) : bytes_h);
            }
            return clamp_direct(bytes_moe);
        };
        if (phase == 0) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (tp2_dense && store.map.count(p + "ffn_up.weight")) return clamp_direct(bytes_h);
            if (store.map.count(p + "ffn_up_exps.weight")) return moe_first_bytes(l);
        }
        for (unsigned nl = l + 1U; nl < cfg.n_layers; ++nl) {
            const std::string np = "blk." + std::to_string(nl) + ".";
            if ((tp2_gdp && gdp_state.count(nl)) || (tp2_attn && attn_cache.count(nl))) {
                if (can_mixer_overlap_layer(nl, T) && ep_hooks.split_first_chunk_bytes)
                    return clamp_direct(ep_hooks.split_first_chunk_bytes(bytes_h));
                return clamp_direct(bytes_h);
            }
            if (tp2_dense && store.map.count(np + "ffn_up.weight")) return clamp_direct(bytes_h);
            if (store.map.count(np + "ffn_up_exps.weight")) return moe_first_bytes(nl);
        }
        return 0U;
    }

    void ep2_exchange_i8_prefill(float *d_buf, unsigned n_ep, unsigned layer_tag, std::size_t next_payload_bytes,
                                 float *d_buf2 = nullptr, unsigned n_ep2 = 0U) {
        if ((n_ep % 256U) != 0U || (n_ep2 % 256U) != 0U)
            throw std::runtime_error("EP2 INT8_G256 requires n_ep % 256 == 0");
        const unsigned g1 = n_ep / 256U;
        const unsigned g2 = n_ep2 / 256U;
        const unsigned gtot = g1 + g2;
        const unsigned w1 = dist::int8_g256_floats(n_ep);
        const std::size_t wire_f32 = dist::int8_g256_floats(n_ep + n_ep2);
        const std::size_t wire_bytes = wire_f32 * sizeof(float);
        dist::pack_int8_g256<<<g1, 64, 0, stream>>>(d_buf, pf.ep_tx_i8->p, g1);
        if (d_buf2 && g2 > 0U) {
            dist::pack_int8_g256<<<g2, 64, 0, stream>>>(d_buf2, pf.ep_tx_i8->p + w1, g2);
        }
        if (ep_hooks.direct_exchange &&
            ep_hooks.direct_exchange(stream,
                                     reinterpret_cast<const std::byte *>(pf.ep_tx_i8->p),
                                     reinterpret_cast<std::byte *>(pf.ep_rx_i8->p),
                                     wire_bytes, layer_tag, next_payload_bytes, false)) {
            // Completed via USB4 GPU-direct rings.
        } else {
            const std::size_t wire_u16 = wire_bytes / sizeof(std::uint16_t);
            const unsigned tag = layer_tag;
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_tx_u16.data(), pf.ep_tx_i8->p, wire_bytes,
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            ep_mapped_join.check();
            ep_hooks.exchange_raw_u16(std::span<const unsigned>(&tag, 1),
                                      ep_h_tx_u16.data(), ep_h_rx_u16.data(), wire_u16);
            gpu::check(STRIX_GN_API(MemcpyAsync)(pf.ep_rx_i8->p, ep_h_rx_u16.data(), wire_bytes,
                                                 STRIX_GN_API(MemcpyHostToDevice), stream));
        }
        dist::sum_mapped_int8_g256<<<g1, 64, 0, stream>>>(pf.ep_tx_i8->p, pf.ep_rx_i8->p, d_buf, g1);
        if (d_buf2 && g2 > 0U) {
            dist::sum_mapped_int8_g256<<<g2, 64, 0, stream>>>(
                pf.ep_tx_i8->p + w1, pf.ep_rx_i8->p + w1, d_buf2, g2);
        }
        (void)gtot;
    }

    static bool pf_mixer_overlap_enabled() {
        static const bool enabled =
            strix::hip::core::nano_mapped_join::parse_strict_env_flag("STRIX_NANO_PF_MIXER_OVERLAP", true);
        return enabled;
    }

    // Split FFN exchange is opt-in and only applies to sharded shared experts.
    static bool pf_ffn_overlap_enabled() noexcept {
        static const bool enabled = [] {
            const char *v = strix::envcfg::lookup_unrecorded("STRIX_NANO_PF_FFN_OVERLAP");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        return enabled;
    }

    Ep2Hooks::SplitExchange ep2_start_i8_prefill_split(float *d_buf, unsigned n_ep, unsigned layer_tag,
                                                       std::size_t next_payload_bytes) {
        if ((n_ep % 256U) != 0U)
            throw std::runtime_error("EP2 INT8_G256 requires n_ep % 256 == 0");
        if (!ep_hooks.direct_split_start) return {};
        const unsigned g1 = n_ep / 256U;
        const std::size_t wire_bytes = std::size_t(dist::int8_g256_floats(n_ep)) * sizeof(float);
        dist::pack_int8_g256<<<g1, 64, 0, stream>>>(d_buf, pf.ep_tx_i8->p, g1);
        return ep_hooks.direct_split_start(stream,
                                           reinterpret_cast<const std::byte *>(pf.ep_tx_i8->p),
                                           reinterpret_cast<std::byte *>(pf.ep_rx_i8->p),
                                           wire_bytes, layer_tag, next_payload_bytes);
    }

    void ep2_finish_i8_prefill_sum(float *d_buf, unsigned n_ep) {
        const unsigned g1 = n_ep / 256U;
        dist::sum_mapped_int8_g256<<<g1, 64, 0, stream>>>(pf.ep_tx_i8->p, pf.ep_rx_i8->p, d_buf, g1);
    }

    static constexpr unsigned kDraftJoin = 0xFFFFFFFFU;

    void ep2_do_decode_join(float *d_buf, size_t n_floats, const unsigned *d_ids, size_t n_ids,
                            unsigned tag, float *d_buf2, size_t n_floats2) {
        const size_t total_n = n_floats + n_floats2;
        if (n_floats > ep_h_mixed.size() || n_floats2 > ep_h_mixed.size() - n_floats ||
            n_ids > ep_h_ids.size() || (n_floats2 && !d_buf2) || (n_ids && !d_ids))
            throw std::length_error("EP2 decode join exceeds scratch or lacks operands");
        // Preserve the drafter's FP32 reference unless compact INT8 was requested.
        const auto fmt = (tag == kDraftJoin && decode_wire != wire::WireFormat::int8_g256)
            ? wire::WireFormat::fp32 : wire::resolve_decode_wire(decode_wire, total_n, cfg.latent);
        if (fmt != wire::WireFormat::fp32) {
            const bool i8 = fmt == wire::WireFormat::int8_g256;
            if (i8 && !join::can_use_int8_g256_pair(d_buf, n_floats, d_buf2, n_floats2))
                throw std::invalid_argument("unaligned EP2 INT8 operands");
            const size_t bytes = wire::wire_payload_bytes(fmt, total_n);
            const bool direct = direct_decode();
            if (direct && !i8) throw std::invalid_argument("unaligned direct decode wire");
            auto* tx = direct ? reinterpret_cast<std::uint16_t*>(pf.ep_tx_i8->p) : ep_mapped_join.tx_gpu();
            auto* rx = direct ? reinterpret_cast<std::uint16_t*>(pf.ep_rx_i8->p) : ep_mapped_join.rx_gpu();
            if (i8) join::launch_pack_int8_g256_pair(stream, d_buf, n_floats, d_buf2, n_floats2, tx);
            else join::launch_pack_bf16_pair(stream, d_buf, n_floats, d_buf2, n_floats2, tx);
            if (direct) {
                if (!ep_hooks.direct_exchange(stream, reinterpret_cast<const std::byte*>(tx),
                                              reinterpret_cast<std::byte*>(rx), bytes, tag, 0U, true))
                    throw std::runtime_error("negotiated EP2 direct decode unavailable");
            } else {
                gpu::check(ep_mapped_join.submit(stream, tag, d_ids, n_ids, bytes / sizeof(*tx)));
            }
            if (i8) join::launch_sum_int8_g256_pair(stream, tx, rx, d_buf, n_floats, d_buf2, n_floats2);
            else join::launch_sum_bf16_pair(stream, tx, rx, d_buf, n_floats, d_buf2, n_floats2);
            return;
        }
        gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_mixed.data(), d_buf, n_floats * sizeof(float),
                                             STRIX_GN_API(MemcpyDeviceToHost), stream));
        if (d_buf2 && n_floats2 > 0U) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_mixed.data() + n_floats, d_buf2, n_floats2 * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
        }
        if (d_ids && n_ids > 0U) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_ids.data(), d_ids, n_ids * sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
        }
        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        ep_mapped_join.check();
        if (d_ids && n_ids > 0U) {
            ep_hooks.exchange_sum_f32(std::span<const unsigned>(ep_h_ids.data(), n_ids),
                                      ep_h_mixed.data(), total_n);
        } else {
            ep_hooks.exchange_sum_f32(std::span<const unsigned>(&tag, 1),
                                      ep_h_mixed.data(), total_n);
        }
        gpu::check(STRIX_GN_API(MemcpyAsync)(d_buf, ep_h_mixed.data(), n_floats * sizeof(float),
                                             STRIX_GN_API(MemcpyHostToDevice), stream));
        if (d_buf2 && n_floats2 > 0U) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(d_buf2, ep_h_mixed.data() + n_floats, n_floats2 * sizeof(float),
                                                 STRIX_GN_API(MemcpyHostToDevice), stream));
        }
    }

    void ep2_exchange_decode(float *d_buf, size_t n_floats, const unsigned *d_ids, size_t n_ids,
                                 unsigned tag, float *d_buf2 = nullptr, size_t n_floats2 = 0U) {
        if (ep_active_seq && ep_active_seq->capturing) {
            DecodeGraph *g = ep_active_seq->cur_graph;
            gpu::check(hipStreamEndCapture(stream, &g->graph));
            gpu::check(hipGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0));
            g->captured = true;
            gpu::check(hipGraphLaunch(g->exec, stream));
            ep_active_seq->exchanges.push_back(
                std::make_unique<EpExchangePt>(d_buf, const_cast<unsigned *>(d_ids), n_floats, n_ids,
                                               d_buf2, n_floats2, tag));
        }
        ep2_do_decode_join(d_buf, n_floats, d_ids, n_ids, tag, d_buf2, n_floats2);
        if (ep_active_seq && ep_active_seq->capturing) {
            ep_active_seq->cur_graph = &ep_active_seq->exchanges.back()->post_graph;
            gpu::check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        }
    }
#endif

    void gdp_block_batch(unsigned l, unsigned T, bool save_snaps, bool skip_hc_read = false,
                         const float *next_hc_read_w = nullptr, const float *next_norm_w = nullptr,
                         float *next_x_dst = nullptr, bool multislot = false, bool multislot_verify2 = false,
                         bool defer_ep_and_hc = false, bool local_full_width = false) {
        const std::string p = "blk." + std::to_string(l) + ".";
        prof_start();
        if (!skip_hc_read) {
            hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_read.weight"), store.f32(p + "attn_norm.weight"), pf.x->p,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
            pf_prof.hc_ms += prof_mark();
            prof_dec_mark(&dec_prof.hc_read_ms);
        }

        auto &st = *gdp_state.at(l);
        const unsigned GH = local_gdp_heads;
        const GgmlType gdp_dt = store.req(p + "attn_q.weight").dtype;
        const bool gdp_all_same =
            store.req(p + "attn_k.weight").dtype == gdp_dt &&
            store.req(p + "attn_v.weight").dtype == gdp_dt &&
            store.req(p + "ssm_beta.weight").dtype == gdp_dt &&
            store.req(p + "ssm_alpha.weight").dtype == gdp_dt &&
            store.req(p + "attn_gate.weight").dtype == gdp_dt;
        const bool gdp_bf16 = gdp_all_same && (gdp_dt == GgmlType::BF16);
        const bool gdp_iu4 = gdp_all_same && (gdp_dt == GgmlType::IU4_G64_SOA);
        if (T == 1 && !save_snaps) {
            const unsigned rq = GH * 128, rk = GH * 384, rv = GH * 192;
            const unsigned rb = GH * 3, ra = GH, rg = GH * 64;
            const unsigned tot_r = rq + rk + rv + rb + ra + rg;
            const auto &tq = store.req(p + "attn_q.weight");
        if (gdp_bf16) {
                matvec_bf16_gdp6_kernel<8><<<(tot_r + 7) / 8, 256, cfg.hidden * sizeof(float), stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tq.dev->p), pf.gdp_q->p, rq,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_k.weight").dev->p), pf.gdp_k->p, rk,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_v.weight").dev->p), pf.gdp_v->p, rv,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ssm_beta.weight").dev->p), pf.gdp_beta->p, rb,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ssm_alpha.weight").dev->p), pf.gdp_decay->p, ra,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_gate.weight").dev->p), pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
            } else if (gdp_iu4) {
#ifdef __HIPCC__
                matmat_iu4_g64_soa_gdp6_hip_kernel<8, 1><<<(tot_r + 7) / 8, 256, 0, stream>>>(
                    tq.dev->p, pf.gdp_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                    store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                    store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                    store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
#else
                const unsigned h2_smem = iu4_h2_smem_bytes(1U, cfg.hidden);
                matmat_soa_gdp6_cuda_kernel<true, 16, 1><<<(tot_r + 15) / 16, 512, h2_smem, stream>>>(
                    tq.dev->p, pf.gdp_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                    store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                    store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                    store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
#endif
            }
#ifndef __HIPCC__
            else if (gdp_all_same && gdp_dt == GgmlType::Q8_0_SOA) {
                matmat_soa_gdp6_cuda_kernel<false, 4, 1><<<(tot_r + 3) / 4, 128, 0, stream>>>(
                    tq.dev->p, pf.gdp_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                    store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                    store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                    store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
            }
#endif
            else {
                launch_matmat(p + "attn_q.weight", pf.x->p, pf.gdp_q->p, 1, cfg.hidden, GH * 128);
                launch_matmat(p + "attn_k.weight", pf.x->p, pf.gdp_k->p, 1, cfg.hidden, GH * 384);
                launch_matmat(p + "attn_v.weight", pf.x->p, pf.gdp_v->p, 1, cfg.hidden, GH * 192);
                launch_matmat(p + "ssm_beta.weight", pf.x->p, pf.gdp_beta->p, 1, cfg.hidden, GH * 3);
                launch_matmat(p + "ssm_alpha.weight", pf.x->p, pf.gdp_decay->p, 1, cfg.hidden, GH);
                launch_matmat(p + "attn_gate.weight", pf.x->p, pf.gdp_gate->p, 1, cfg.hidden, GH * 64);
            }
            prof_dec_mark(&dec_prof.gdp_proj_ms);
            if (dec_prof_active) {
                dec_prof.gdp_proj_bytes += mat_bytes_of(p + "attn_q.weight") + mat_bytes_of(p + "attn_k.weight") +
                                           mat_bytes_of(p + "attn_v.weight") + mat_bytes_of(p + "ssm_beta.weight") +
                                           mat_bytes_of(p + "ssm_alpha.weight") + mat_bytes_of(p + "attn_gate.weight");
            }
            // Fused pack + conv1d+SiLU + Q/K L2 norm + gates (1 launch instead of 4!)
            gdp_pack_conv_l2_gates_decode_kernel<128, 64, 3, 4><<<GH, 256, 0, stream>>>(
                pf.gdp_q->p, pf.gdp_k->p, pf.gdp_v->p, store.f32(p + "ssm_conv1d.weight"),
                pf.gdp_beta->p, pf.gdp_decay->p, gdp_log_a.at(l)->p, store.f32(p + "ssm_dt.bias"),
                st.history.p, pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                GH, 1e-6f, -20.f);
            prof_dec_mark(&dec_prof.gdp_pack_conv_ms);

            dispatch_gdp_state([&](auto *tag) {
                using StateT = std::remove_pointer_t<decltype(tag)>;
                gdp_state_recur_reg_kernel<128, 64, 3, 8><<<dim3(GH, 64 / 8), 256, 0, stream>>>(
                    reinterpret_cast<StateT *>(st.memory.p), pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                    pf.gdp_gate->p, pf.gdp_yraw->p, GH, 1, static_cast<StateT *>(nullptr), 0);
            });
            gdp_out_rmsnorm_batch_kernel<64><<<dim3(GH, 1), 64, 0, stream>>>(
                pf.gdp_yraw->p, store.f32(p + "ssm_norm.weight"), pf.gdp_out->p, GH, cfg.rms_eps);
            prof_dec_mark(&dec_prof.gdp_state_ms);
            if (dec_prof_active)
                dec_prof.gdp_state_bytes += size_t(GH) * 64 * 128 * gdp_mem_elem_bytes() * 2;

            launch_matmat(p + "attn_output.weight", pf.gdp_out->p, pf.y->p, 1, GH * 64, cfg.hidden);
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
            if (tp2_gdp) {
                ep2_exchange_decode(pf.y->p, size_t(cfg.hidden), nullptr, 0U, (l << 4U) | 1U);
            }
#endif
            prof_dec_mark(&dec_prof.gdp_out_proj_ms);
            if (dec_prof_active) dec_prof.gdp_out_bytes += mat_bytes_of(p + "attn_output.weight");
            if (next_hc_read_w && next_norm_w && next_x_dst) {
                hc_write_add_read_rmsnorm_batch_kernel<<<1, 256, 0, stream>>>(
                    pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                    pf.y->p, next_hc_read_w, next_norm_w, next_x_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps);
            } else
            hc_write_add_batch_kernel<<<dim3(hc_write_blocks(cfg.hidden, cfg.hc_count), 1), 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"), pf.y->p,
                nullptr, cfg.hidden, cfg.hc_count);
            prof_dec_mark(&dec_prof.hc_write_ms);
            return;
        }

        bool hip_did_fused_gdp6 = false;
        if ((gdp_bf16
#ifndef __HIPCC__
             || (gdp_all_same && (gdp_dt == GgmlType::IU4_G64_SOA || gdp_dt == GgmlType::Q8_0_SOA))
#endif
             ) && ((T >= 2 && T <= 4)
#ifndef __HIPCC__
                   || T == 8
#endif
                   )) {
            const unsigned rq = GH * 128, rk = GH * 384, rv = GH * 192;
            const unsigned rb = GH * 3, ra = GH, rg = GH * 64;
            const unsigned tot_r = rq + rk + rv + rb + ra + rg;
            const auto &tq = store.req(p + "attn_q.weight");
#ifndef __HIPCC__
            if (tq.dtype == GgmlType::IU4_G64_SOA || tq.dtype == GgmlType::Q8_0_SOA) {
                const bool is_iu4 = (tq.dtype == GgmlType::IU4_G64_SOA);
                auto launch = [&](auto iu4_tag, auto bm_tag) {
                    const unsigned h2_smem = decltype(iu4_tag)::value ? iu4_h2_smem_bytes(T, cfg.hidden) : 0U;
                    constexpr int kRpb = decltype(iu4_tag)::value ? 16 : 8;
                    if constexpr (decltype(iu4_tag)::value)
                        ensure_cuda_dyn_smem(matmat_soa_gdp6_cuda_kernel<true, kRpb, decltype(bm_tag)::value>, h2_smem);
                    matmat_soa_gdp6_cuda_kernel<decltype(iu4_tag)::value, kRpb, decltype(bm_tag)::value><<<(tot_r + kRpb - 1) / kRpb, kRpb * 32, h2_smem, stream>>>(
                        tq.dev->p, pf.gdp_q->p, rq,
                        store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                        store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                        store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                        store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                        store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                        pf.x->p, cfg.hidden);
                };
                if (is_iu4) {
                    if (T == 2) launch(std::true_type{}, std::integral_constant<int, 2>{});
                    else if (T == 3) launch(std::true_type{}, std::integral_constant<int, 3>{});
                    else if (T == 4) launch(std::true_type{}, std::integral_constant<int, 4>{});
                    else {
                        constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                        matmat_soa_gdp6_iu4_ktiled_cuda_kernel<16, 8, 64><<<(tot_r + 15) / 16, 512, s8k, stream>>>(
                            tq.dev->p, pf.gdp_q->p, rq,
                            store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                            store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                            store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                            store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                            store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                            pf.x->p, cfg.hidden);
                    }
                } else {
                    if (T == 2) launch(std::false_type{}, std::integral_constant<int, 2>{});
                    else if (T == 3) launch(std::false_type{}, std::integral_constant<int, 3>{});
                    else if (T == 4) launch(std::false_type{}, std::integral_constant<int, 4>{});
                    else launch(std::false_type{}, std::integral_constant<int, 8>{});
                }
            } else
#endif
            if (T > 4U) {
                matmat_bf16_gdp6_small_kernel<8, 8><<<(tot_r + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tq.dev->p), pf.gdp_q->p, rq,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_k.weight").dev->p), pf.gdp_k->p, rk,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_v.weight").dev->p), pf.gdp_v->p, rv,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ssm_beta.weight").dev->p), pf.gdp_beta->p, rb,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ssm_alpha.weight").dev->p), pf.gdp_decay->p, ra,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_gate.weight").dev->p), pf.gdp_gate->p, rg,
                    pf.x->p, T, cfg.hidden);
            } else {
                matmat_bf16_gdp6_small_kernel<8, 4><<<(tot_r + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tq.dev->p), pf.gdp_q->p, rq,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_k.weight").dev->p), pf.gdp_k->p, rk,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_v.weight").dev->p), pf.gdp_v->p, rv,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ssm_beta.weight").dev->p), pf.gdp_beta->p, rb,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ssm_alpha.weight").dev->p), pf.gdp_decay->p, ra,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_gate.weight").dev->p), pf.gdp_gate->p, rg,
                    pf.x->p, T, cfg.hidden);
            }
        } else if (gdp_iu4 && T >= 2 && T <= 4) {
#ifdef __HIPCC__
            const unsigned rq = GH * 128, rk = GH * 384, rv = GH * 192;
            const unsigned rb = GH * 3, ra = GH, rg = GH * 64;
            const unsigned tot_r = rq + rk + rv + rb + ra + rg;
            if (T == 2) {
                matmat_iu4_g64_soa_gdp6_hip_kernel<8, 2><<<(tot_r + 7) / 8, 256, 0, stream>>>(
                    store.req(p + "attn_q.weight").dev->p, pf.gdp_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                    store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                    store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                    store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
            } else if (T == 3) {
                matmat_iu4_g64_soa_gdp6_hip_kernel<8, 3><<<(tot_r + 7) / 8, 256, 0, stream>>>(
                    store.req(p + "attn_q.weight").dev->p, pf.gdp_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                    store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                    store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                    store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
            } else {
                matmat_iu4_g64_soa_gdp6_hip_kernel<8, 4><<<(tot_r + 7) / 8, 256, 0, stream>>>(
                    store.req(p + "attn_q.weight").dev->p, pf.gdp_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, rv,
                    store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, rb,
                    store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, ra,
                    store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, rg,
                    pf.x->p, cfg.hidden);
            }
#endif
        } else {
#ifdef __HIPCC__
            static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
            static const bool use_dense_a4w4 = dense_iu4a4_enabled();
            const bool hip_fused_gdp6 = (!multislot && !force_dense_bf16 && !use_dense_a4w4 && gdp_iu4 && T >= 16U && (GH == 24U || GH == 12U) && (cfg.hidden % 128U) == 0U);
            if (gdp_iu4 && use_multi_q8_1(T)) {
                // Projection only. Leave hip_did_fused_gdp6 false for GDP packing.
                project_multi_q8_1<6>(T, pf.x->p, {{
                    {store.req(p + "attn_q.weight").dev->p, pf.gdp_q->p, GH * 128U},
                    {store.req(p + "attn_k.weight").dev->p, pf.gdp_k->p, GH * 384U},
                    {store.req(p + "attn_v.weight").dev->p, pf.gdp_v->p, GH * 192U},
                    {store.req(p + "ssm_beta.weight").dev->p, pf.gdp_beta->p, GH * 3U},
                    {store.req(p + "ssm_alpha.weight").dev->p, pf.gdp_decay->p, GH},
                    {store.req(p + "attn_gate.weight").dev->p, pf.gdp_gate->p, GH * 64U},
                }});
            } else if (hip_fused_gdp6) {
                const size_t n = size_t(T) * cfg.hidden;
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < n)
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(n);
                flash_w4a16::enqueue_f32_to_x16(pf.x->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
                const char *names[6] = {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                        "ssm_beta.weight", "ssm_alpha.weight", "attn_gate.weight"};
                const unsigned outs[6] = {GH * 128U, GH * 384U, GH * 192U,
                                          GH * 3U, GH, GH * 64U};
                flash_w4a16::Gdp6View gv{};
                gv.in = cfg.hidden; gv.rows = T; gv.tile0 = 0U;
                gv.qkv = pf.gdp_qkv->p; gv.beta = pf.gdp_beta_hr->p;
                gv.decay = pf.gdp_decay->p; gv.gate = pf.gdp_gate->p;
                for (int i = 0; i < 6; ++i) {
                    const auto *bytes = static_cast<const std::uint8_t *>(store.req(p + names[i]).dev->p);
                    gv.w[i] = bytes;
                    gv.s[i] = reinterpret_cast<const std::uint16_t *>(bytes + (size_t(outs[i]) * cfg.hidden) / 2U);
                }
                nano_hip_pf::enqueue_nano_gdp6_iu4_x16(gv, pf.hip_x16_tmp->p, stream, GH);
                pf_prof.gdp_proj_ms += prof_mark();
                nano_hip_pf::pack_gdp_taps_only_kernel<<<GH, 256, 0, stream>>>(
                    store.f32(p + "ssm_conv1d.weight"), pf.gdp_taps->p, GH);
                pf_prof.gdp_pack_ms += prof_mark();
                hip_did_fused_gdp6 = true;
            } else {
#endif
            bool x_cast = false;
#ifdef STRIX_NANO_HAS_BLAS
            if (T > 8) {
#ifdef __HIPCC__
                const size_t n = size_t(T) * cfg.hidden;
                static const bool use_dense_a4w4 = dense_iu4a4_enabled();
                if (!use_dense_a4w4) {
                    if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < n)
                        pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(n);
                    flash_w4a16::enqueue_f32_to_x16(pf.x->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
                }
                static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
                auto needs_bf16_gdp = [&](const char *suffix, unsigned rows) {
                    if (force_dense_bf16 || T < 16U || (cfg.hidden % 128U) != 0U || rows < 16U) return true;
                    GgmlType dt{};
                    store.mat_ptr(p + suffix, dt);
                    return dt != GgmlType::IU4_G64_SOA;
                };
                if (needs_bf16_gdp("attn_q.weight", GH * 128U) ||
                    needs_bf16_gdp("attn_k.weight", GH * 384U) ||
                    needs_bf16_gdp("attn_v.weight", GH * 192U) ||
                    needs_bf16_gdp("ssm_beta.weight", GH * 3U) ||
                    needs_bf16_gdp("ssm_alpha.weight", GH) ||
                    needs_bf16_gdp("attn_gate.weight", GH * 64U)) {
                    f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        pf.x->p, pf.x_bf16->p, n);
                }
                x_cast = !use_dense_a4w4;
#else
                const auto dt_q = store.req(p + "attn_q.weight").dtype;
                const bool fp8_active = use_fp8_dense() && T > 8U &&
                                        (dt_q == GgmlType::IU4_G64_SOA || dt_q == GgmlType::Q8_0_SOA);
                if (!fp8_active) {
                    const size_t n_b = size_t(T) * cfg.hidden;
                    f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n_b + 255) / 256, 65535)), 256, 0, stream>>>(
                        pf.x->p, pf.x_bf16->p, n_b);
                }
                x_cast = true;
#endif
            }
#endif
#ifdef __HIPCC__
            A4ReuseScope a4_gdp_scope(pf.hip_a4_cache, dense_iu4a4_enabled() && T >= 16U);
            const bool a4_gdp_reuse = a4_gdp_scope.active;
#else
            const bool a4_gdp_reuse = false;
#endif
            launch_matmat(p + "attn_q.weight", pf.x->p, pf.gdp_q->p, T, cfg.hidden, GH * 128, -1.f, false, a4_gdp_reuse);
            double mq = prof_mark(); pf_prof.gdp_q_ms += mq;
            launch_matmat(p + "attn_k.weight", pf.x->p, pf.gdp_k->p, T, cfg.hidden, GH * 384, -1.f, x_cast, a4_gdp_reuse, true);
            double mk = prof_mark(); pf_prof.gdp_k_ms += mk;
            launch_matmat(p + "attn_v.weight", pf.x->p, pf.gdp_v->p, T, cfg.hidden, GH * 192, -1.f, x_cast, a4_gdp_reuse, true);
            double mv = prof_mark(); pf_prof.gdp_v_ms += mv;
            launch_matmat(p + "ssm_beta.weight", pf.x->p, pf.gdp_beta->p, T, cfg.hidden, GH * 3, -1.f,
#ifndef __HIPCC__
                          false,
#else
                          x_cast,
#endif
                          a4_gdp_reuse, true);
            double mb = prof_mark(); pf_prof.gdp_beta_ms += mb;
            launch_matmat(p + "ssm_alpha.weight", pf.x->p, pf.gdp_decay->p, T, cfg.hidden, GH, -1.f, x_cast, a4_gdp_reuse, true);
            double ma = prof_mark(); pf_prof.gdp_alpha_ms += ma;
            launch_matmat(p + "attn_gate.weight", pf.x->p, pf.gdp_gate->p, T, cfg.hidden, GH * 64, -1.f, x_cast, a4_gdp_reuse, true);
            double mg = prof_mark(); pf_prof.gdp_gate_ms += mg;
            pf_prof.gdp_proj_ms = pf_prof.gdp_q_ms + pf_prof.gdp_k_ms + pf_prof.gdp_v_ms +
                                  pf_prof.gdp_beta_ms + pf_prof.gdp_alpha_ms + pf_prof.gdp_gate_ms;
#ifdef __HIPCC__
            }
#endif
        }
        bool cuda_did_fused_gdp_pf = false;
#ifndef __HIPCC__
        static const bool gdp_fuse_pf = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_GDP_FUSE_PF") == nullptr);
        if (!multislot && !hip_did_fused_gdp6 && gdp_fuse_pf && !save_snaps && T > 8U) {
            constexpr unsigned kBT = 16U;
            gdp_pack_conv_l2_gates_prefill_kernel<128, 64, 3, 4, kBT>
                <<<dim3(cfg.gdp_heads, (T + kBT - 1U) / kBT), 256, 0, stream>>>(
                    pf.gdp_q->p, pf.gdp_k->p, pf.gdp_v->p, store.f32(p + "ssm_conv1d.weight"),
                    pf.gdp_beta->p, pf.gdp_decay->p, gdp_log_a.at(l)->p, store.f32(p + "ssm_dt.bias"),
                    st.history.p, pf.gdp_hist_tmp->p, pf.gdp_xconv->p, pf.gdp_beta_hr->p,
                    cfg.gdp_heads, T, 1e-6f, -20.f);
            gpu::check(STRIX_GN_API(MemcpyAsync)(st.history.p, pf.gdp_hist_tmp->p,
                                                 size_t(cfg.gdp_heads) * 704 * 4 * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), stream));
            double mpf = prof_mark(); pf_prof.gdp_pack_ms += mpf;
            cuda_did_fused_gdp_pf = true;
        }
#endif
        if (!hip_did_fused_gdp6 && !cuda_did_fused_gdp_pf) {
            pack_gdp_qkv_batch_kernel<<<dim3(GH, T), 256, 0, stream>>>(
                pf.gdp_q->p, pf.gdp_k->p, pf.gdp_v->p, store.f32(p + "ssm_conv1d.weight"), pf.gdp_beta->p,
                pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_beta_hr->p, GH);
            double mpk = prof_mark(); pf_prof.gdp_pack_ms += mpk;
        }

        float *sm = nullptr, *sh = nullptr;
        unsigned ssm = 0, ssh = 0;
        if (save_snaps) {
            auto &sn = gdp_snaps.at(l);
            sm = sn.mem->p; sh = sn.hist->p; ssm = sn.stride_mem; ssh = sn.stride_hist;
        }
#ifdef __HIPCC__
        static const bool hip_gdp_serial = (strix::envcfg::lookup_unrecorded("STRIX_NANO_GDP_SERIAL") != nullptr);
        const bool hip_use_wy = (!multislot && !save_snaps && T >= 16U && !hip_gdp_serial);
        if (hip_use_wy) {
            static const bool hip_wy_mall_chunk =
                strix::envcfg::flag("STRIX_NANO_WY_MALL_CHUNK", false);
            // Sub-chunk WY prep->scan to keep workspace inside the 32 MiB MALL on gfx1151
            // (~27.9 MB for H=24 at 512 tokens vs ~223 MB at T=4096). 512 % 16 == 0 preserves
            // exact 16-token inner chunk boundaries; memory & history thread bit-exact across calls.
            constexpr unsigned kWyMallSubTok = 512U;
            const unsigned wy_sub_tok = hip_wy_mall_chunk ? kWyMallSubTok : T;
            const unsigned ws_chunks = (std::min(T, wy_sub_tok) + 15U) / 16U;
            if (pf.hip_wy_chunks < ws_chunks) {
                pf.hip_wy_chunks = ws_chunks;
                pf.hip_wy_q_dec = std::make_unique<gpu::Buffer<_Float16>>(flash_wy_fa::wy_q_dec_elems(GH, ws_chunks));
                pf.hip_wy_k_end = std::make_unique<gpu::Buffer<_Float16>>(flash_wy_fa::wy_k_end_elems(GH, ws_chunks));
                pf.hip_wy_w_mat = std::make_unique<gpu::Buffer<_Float16>>(flash_wy_fa::wy_w_elems(GH, ws_chunks));
                pf.hip_wy_a_mat = std::make_unique<gpu::Buffer<_Float16>>(flash_wy_fa::wy_a_elems(GH, ws_chunks));
                pf.hip_wy_p_mat = std::make_unique<gpu::Buffer<_Float16>>(flash_wy_fa::wy_p_elems(GH, ws_chunks));
                pf.hip_wy_gamma_end = std::make_unique<gpu::Buffer<float>>(flash_wy_fa::wy_g_elems(GH, ws_chunks));
            }
            flash_wy_fa::GdpWyWorkspace ws{
                pf.hip_wy_q_dec->p, pf.hip_wy_k_end->p, pf.hip_wy_w_mat->p,
                pf.hip_wy_a_mat->p, pf.hip_wy_p_mat->p, pf.hip_wy_gamma_end->p, pf.hip_wy_chunks};
            double wy_p_ms = 0.0, wy_s_ms = 0.0;
            for (unsigned t0 = 0; t0 < T; t0 += wy_sub_tok) {
                const unsigned sub_t = std::min(wy_sub_tok, T - t0);
                const unsigned sub_chunks = (sub_t + 15U) / 16U;
                const std::size_t qkv_off = std::size_t(t0) * GH * 704U;
                const std::size_t beta_off = std::size_t(t0) * GH * 3U;
                const std::size_t decay_off = std::size_t(t0) * GH;
                const std::size_t gv_off = std::size_t(t0) * GH * 64U;
                flash_wy_fa::gdp_wy_prep_kernel<<<dim3(GH, sub_chunks), 256, 0, stream>>>(
                    st.history.p, pf.gdp_qkv->p + qkv_off, pf.gdp_taps->p,
                    pf.gdp_beta_hr->p + beta_off, pf.gdp_decay->p + decay_off,
                    gdp_log_a.at(l)->p, store.f32(p + "ssm_dt.bias"), sub_t, -20.f, 1e-6f, ws);
                wy_p_ms += prof_mark();
                dispatch_gdp_state([&](auto *tag) {
                    using StateT = std::remove_pointer_t<decltype(tag)>;
                    flash_wy_fa::gdp_wy_scan_kernel<<<GH, 256, 0, stream>>>(
                        reinterpret_cast<StateT *>(st.memory.p), st.history.p, pf.gdp_qkv->p + qkv_off, pf.gdp_gate->p + gv_off,
                        store.f32(p + "ssm_norm.weight"), pf.gdp_out->p + gv_off, sub_t, sub_chunks, cfg.rms_eps, ws);
                });
                wy_s_ms += prof_mark();
            }
            pf_prof.gdp_wy_prep_ms += wy_p_ms;
            pf_prof.gdp_wy_scan_ms += wy_s_ms;
            pf_prof.gdp_recur_ms += (wy_p_ms + wy_s_ms);
        } else {
#endif
        if (!cuda_did_fused_gdp_pf) {
#ifndef __HIPCC__
            if (multislot_verify2) {
                gdp_conv_silu_multislot_verify2_kernel<128, 64, 3, 4>
                    <<<dim3(cfg.gdp_heads, (704 + 127) / 128, T >> 1U), 128, 0, stream>>>(
                        gdp_hist_slots.at(l)->p, gdp_hist_snap_slots.at(l)->p,
                        pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_xconv->p,
                        cfg.gdp_heads, st.history.n);
            } else if (multislot) {
                gdp_conv_silu_multislot_kernel<128, 64, 3, 4>
                    <<<dim3(GH, (704 + 127) / 128, T), 128, 0, stream>>>(
                        gdp_hist_slots.at(l)->p, pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_xconv->p,
                        GH, st.history.n);
            } else
#else
            if (multislot_verify2) {
                strix::hip::core::nano_slot::gdp_conv_silu_multislot_verify2_kernel<128, 64, 3, 4>
                    <<<dim3(GH, (704 + 127) / 128, T >> 1U), 128, 0, stream>>>(
                        gdp_hist_slots.at(l)->p, gdp_hist_snap_slots.at(l)->p,
                        pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_xconv->p,
                        GH, st.history.n);
            } else if (multislot) {
                strix::hip::core::nano_slot::gdp_conv_silu_multislot_kernel<128, 64, 3, 4>
                    <<<dim3(GH, (704 + 127) / 128, T), 128, 0, stream>>>(
                        gdp_hist_slots.at(l)->p, pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_xconv->p,
                        GH, st.history.n);
            } else
#endif
            if (!save_snaps && T > 8) {
                gdp_conv_silu_parallel_kernel<128, 64, 3, 4><<<dim3(GH, (704 + 255) / 256, T), 256, 0, stream>>>(
                    st.history.p, pf.gdp_hist_tmp->p, pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_xconv->p, GH, T);
                gpu::check(STRIX_GN_API(MemcpyAsync)(st.history.p, pf.gdp_hist_tmp->p,
                                                     size_t(GH) * 704 * 4 * sizeof(float),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), stream));
            } else {
                gdp_conv_silu_batch_kernel<128, 64, 3, 4><<<dim3(GH, (704 + 127) / 128), 128, 0, stream>>>(
                    st.history.p, pf.gdp_qkv->p, pf.gdp_taps->p, pf.gdp_xconv->p, GH, T, sh, ssh);
            }
            gdp_qk_l2norm_batch_kernel<128, 64, 3><<<dim3(GH, T), 128, 0, stream>>>(
                pf.gdp_xconv->p, GH, 1e-6f);
            gdp_precompute_gates_kernel<3><<<dim3(GH, (T + 255) / 256), 256, 0, stream>>>(
                pf.gdp_decay->p, pf.gdp_beta_hr->p, gdp_log_a.at(l)->p, store.f32(p + "ssm_dt.bias"),
                GH, T, -20.f);
            double mc = prof_mark(); pf_prof.gdp_conv_ms += mc;
        }

#ifndef __HIPCC__
        static const bool gdp_serial = (strix::envcfg::lookup_unrecorded("STRIX_NANO_GDP_SERIAL") != nullptr);
        const bool use_wy = (!multislot && !save_snaps && T >= 16U && !gdp_serial);
        if (use_wy) {
            const unsigned num_chunks = (T + unsigned(gdp_wy::kC) - 1U) / unsigned(gdp_wy::kC);
            if (pf.gdp_wy_chunks < num_chunks) {
                pf.gdp_wy_chunks = num_chunks;
                const size_t nch = size_t(num_chunks) * GH;
                pf.gdp_wy_W = std::make_unique<gpu::Buffer<__half>>(nch * size_t(gdp_wy::kM * gdp_wy::kK));
                pf.gdp_wy_K = std::make_unique<gpu::Buffer<__half>>(nch * size_t(gdp_wy::kM * gdp_wy::kK));
                pf.gdp_wy_U = std::make_unique<gpu::Buffer<__half>>(nch * size_t(gdp_wy::kM * gdp_wy::kV));
                pf.gdp_wy_Q = std::make_unique<gpu::Buffer<__half>>(nch * size_t(gdp_wy::kC * gdp_wy::kK));
                pf.gdp_wy_P = std::make_unique<gpu::Buffer<__half>>(nch * size_t(gdp_wy::kC * gdp_wy::kM));
                pf.gdp_wy_eL = std::make_unique<gpu::Buffer<float>>(nch);
            }
            gdp_wy::gdp_wy_prep_kernel<<<dim3(GH, num_chunks), 256, 0, stream>>>(
                pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                pf.gdp_wy_W->p, pf.gdp_wy_K->p, pf.gdp_wy_U->p, pf.gdp_wy_Q->p, pf.gdp_wy_P->p, pf.gdp_wy_eL->p,
                GH, T, num_chunks);
            gpu::check(STRIX_GN_API(GetLastError)());
            double wy_p_ms = prof_mark(); pf_prof.gdp_wy_prep_ms += wy_p_ms;
            dispatch_gdp_state([&](auto *tag) {
                using StateT = std::remove_pointer_t<decltype(tag)>;
                gdp_wy::launch_wy_scan(
                    reinterpret_cast<StateT *>(st.memory.p), pf.gdp_wy_W->p, pf.gdp_wy_K->p, pf.gdp_wy_U->p, pf.gdp_wy_Q->p, pf.gdp_wy_P->p,
                    pf.gdp_wy_eL->p, pf.gdp_gate->p, pf.gdp_yraw->p, GH, T, num_chunks, stream);
            });
            gpu::check(STRIX_GN_API(GetLastError)());
            double wy_s_ms = prof_mark(); pf_prof.gdp_wy_scan_ms += wy_s_ms;
            pf_prof.gdp_recur_ms += (wy_p_ms + wy_s_ms);
        } else
#endif
        {
        dispatch_gdp_state([&](auto *tag) {
            using StateT = std::remove_pointer_t<decltype(tag)>;
#ifndef __HIPCC__
            if (multislot_verify2) {
                gdp_state_recur_multislot_verify2_reg_kernel<128, 64, 3, 8>
                    <<<dim3(cfg.gdp_heads, 64 / 8, T >> 1U), 256, 0, stream>>>(
                        reinterpret_cast<StateT *>(gdp_mem_slots.at(l)->p), reinterpret_cast<StateT *>(gdp_mem_snap_slots.at(l)->p),
                        pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                        pf.gdp_gate->p, pf.gdp_yraw->p, cfg.gdp_heads, st.memory.n * sizeof(float) / sizeof(StateT));
            } else if (multislot) {
                gdp_state_recur_multislot_reg_kernel<128, 64, 3, 8>
                    <<<dim3(GH, 64 / 8, T), 256, 0, stream>>>(
                        reinterpret_cast<StateT *>(gdp_mem_slots.at(l)->p), pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                        pf.gdp_gate->p, pf.gdp_yraw->p, GH, st.memory.n * sizeof(float) / sizeof(StateT));
            } else
#else
            if (multislot_verify2) {
                strix::hip::core::nano_slot::gdp_state_recur_multislot_verify2_reg_kernel<128, 64, 3, 8>
                    <<<dim3(GH, 64 / 8, T >> 1U), 256, 0, stream>>>(
                        reinterpret_cast<StateT *>(gdp_mem_slots.at(l)->p), reinterpret_cast<StateT *>(gdp_mem_snap_slots.at(l)->p),
                        pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                        pf.gdp_gate->p, pf.gdp_yraw->p, GH, st.memory.n * sizeof(float) / sizeof(StateT));
            } else if (multislot) {
                strix::hip::core::nano_slot::gdp_state_recur_multislot_reg_kernel<128, 64, 3, 8>
                    <<<dim3(GH, 64 / 8, T), 256, 0, stream>>>(
                        reinterpret_cast<StateT *>(gdp_mem_slots.at(l)->p), pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                        pf.gdp_gate->p, pf.gdp_yraw->p, GH, st.memory.n * sizeof(float) / sizeof(StateT));
            } else
#endif
            gdp_state_recur_reg_kernel<128, 64, 3, 8><<<dim3(GH, 64 / 8), 256, 0, stream>>>(
                reinterpret_cast<StateT *>(st.memory.p), pf.gdp_xconv->p, pf.gdp_beta_hr->p, pf.gdp_decay->p,
                pf.gdp_gate->p, pf.gdp_yraw->p, GH, T, reinterpret_cast<StateT *>(sm), unsigned(ssm * sizeof(float) / sizeof(StateT)));
        });
        }
        gdp_out_rmsnorm_batch_kernel<64><<<dim3(GH, T), 64, 0, stream>>>(
            pf.gdp_yraw->p, store.f32(p + "ssm_norm.weight"), pf.gdp_out->p, GH, cfg.rms_eps);
#ifndef __HIPCC__
        if (use_wy) pf_prof.gdp_recur_ms += prof_mark();
        else
#endif
        pf_prof.gdp_recur_ms += prof_mark();
#ifdef __HIPCC__
        }
#endif

        launch_matmat(p + "attn_output.weight", pf.gdp_out->p, pf.y->p, T, GH * 64, cfg.hidden);
        if (defer_ep_and_hc) return;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (!local_full_width && tp2_gdp) {
            if (T > 8U) {
                ep2_exchange_i8_prefill(pf.y->p, T * cfg.hidden, (l << 4U) | 1U, next_ep_bytes(l, T, 0));
            } else {
                ep2_exchange_decode(pf.y->p, size_t(T) * cfg.hidden, nullptr, 0U, (l << 4U) | 1U);
            }
        }
#else
        (void)local_full_width;
#endif
        if (next_hc_read_w && next_norm_w && next_x_dst) {
#ifdef __HIPCC__
            _Float16 *fp16_dst = nullptr;
            const auto up_it = store.map.find(p + "ffn_up.weight");
            const auto dn_it = store.map.find(p + "ffn_down.weight");
            if (hc_f16_out_enabled() && T >= 16U && next_x_dst == pf.x->p && (cfg.hidden & 63U) == 0U &&
                up_it != store.map.end() && up_it->second.dtype == GgmlType::IU4_G64_SOA &&
                dn_it != store.map.end() && dn_it->second.dtype == GgmlType::IU4_G64_SOA &&
                pf.hip_x16_tmp && pf.hip_x16_tmp->n >= size_t(T) * cfg.hidden) {
                fp16_dst = pf.hip_x16_tmp->p;
            }
            hc_write_add_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                pf.y->p, next_hc_read_w, next_norm_w, next_x_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps, fp16_dst);
#else
            hc_write_add_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                pf.y->p, next_hc_read_w, next_norm_w, next_x_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps);
#endif
        } else
        hc_write_add_batch_kernel<<<dim3(hc_write_blocks(cfg.hidden, cfg.hc_count), T), 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"), pf.y->p,
            nullptr, cfg.hidden, cfg.hc_count);
        pf_prof.gdp_out_ms += prof_mark();
    }

    void attn_block_batch(unsigned l, unsigned T, const unsigned *d_pos0, bool skip_hc_read = false,
                          const float *next_hc_read_w = nullptr, const float *next_norm_w = nullptr,
                          float *next_x_dst = nullptr, bool multislot = false, bool multislot_verify2 = false,
                          bool defer_ep_and_hc = false, bool local_full_width = false) {
        const std::string p = "blk." + std::to_string(l) + ".";
        prof_start();
        if (!skip_hc_read) {
            hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_read.weight"), store.f32(p + "attn_norm.weight"), pf.x->p,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
            pf_prof.hc_ms += prof_mark();
            prof_dec_mark(&dec_prof.hc_read_ms);
        }

        const unsigned AH = local_attn_heads;
        const auto attn_dt = store.req(p + "attn_q.weight").dtype;
        const bool attn_all_same =
            store.req(p + "attn_k.weight").dtype == attn_dt &&
            store.req(p + "attn_v.weight").dtype == attn_dt &&
            (skip_indexer || store.req(p + "indexer.attn_k.weight").dtype == attn_dt);
        const bool attn_bf16 = attn_all_same && ((attn_dt == GgmlType::BF16)
#ifndef __HIPCC__
            || (attn_dt == GgmlType::IU4_G64_SOA) || (attn_dt == GgmlType::Q8_0_SOA)
#else
            || (attn_dt == GgmlType::IU4_G64_SOA)
#endif
            );
        if (attn_bf16 && T == 1) {
            const unsigned ri = skip_indexer ? 0U : cfg.idx_dim;
            const unsigned rq = AH * cfg.head_dim, rk = cfg.head_dim, rv = cfg.head_dim;
            const auto &tq = store.req(p + "attn_q.weight");
#ifndef __HIPCC__
            if (tq.dtype == GgmlType::IU4_G64_SOA) {
                const unsigned h2_smem = iu4_h2_smem_bytes(1U, cfg.hidden);
                matmat_soa_attn4_cuda_kernel<true, 8, 1><<<(rq + rk + rv + ri + 7) / 8, 256, h2_smem, stream>>>(
                    tq.dev->p, pf.attn_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                    store.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                    pf.x->p, cfg.hidden);
            } else if (tq.dtype == GgmlType::Q8_0_SOA) {
                matmat_soa_attn4_cuda_kernel<false, 4, 1><<<(rq + rk + rv + ri + 3) / 4, 128, 0, stream>>>(
                    tq.dev->p, pf.attn_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                    store.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                    pf.x->p, cfg.hidden);
            } else
#else
            if (tq.dtype == GgmlType::IU4_G64_SOA) {
                matmat_iu4_g64_soa_attn4_hip_kernel<8, 1><<<(rq + rk + rv + ri + 7) / 8, 256, 0, stream>>>(
                    tq.dev->p, pf.attn_q->p, rq,
                    store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                    store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                    store.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                    pf.x->p, cfg.hidden);
            } else
#endif
            matvec_bf16_attn4_kernel<8><<<(rq + rk + rv + ri + 7) / 8, 256, cfg.hidden * sizeof(float), stream>>>(
                reinterpret_cast<const std::uint16_t *>(tq.dev->p), pf.attn_q->p, rq,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_k.weight").dev->p), pf.attn_k->p, rk,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_v.weight").dev->p), pf.attn_v->p, rv,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "indexer.attn_k.weight").dev->p), pf.idx_k->p, ri,
                pf.x->p, cfg.hidden);
#ifdef __HIPCC__
        } else if (attn_all_same && attn_dt == GgmlType::IU4_G64_SOA && use_multi_q8_1(T)) {
            project_multi_q8_1<4>(T, pf.x->p, {{
                {store.req(p + "attn_q.weight").dev->p, pf.attn_q->p, AH * cfg.head_dim},
                {store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, cfg.head_dim},
                {store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, cfg.head_dim},
                {skip_indexer ? nullptr : store.req(p + "indexer.attn_k.weight").dev->p,
                 skip_indexer ? nullptr : pf.idx_k->p, skip_indexer ? 0U : cfg.idx_dim},
            }});
#endif
        } else if (attn_bf16 && ((T >= 2 && T <= 4)
#ifndef __HIPCC__
                                 || T == 8
#endif
                                 )) {
            const unsigned ri = skip_indexer ? 0U : cfg.idx_dim;
            const unsigned rq = AH * cfg.head_dim, rk = cfg.head_dim, rv = cfg.head_dim;
            const auto &tq = store.req(p + "attn_q.weight");
#ifndef __HIPCC__
            if (tq.dtype == GgmlType::IU4_G64_SOA || tq.dtype == GgmlType::Q8_0_SOA) {
                const bool is_iu4 = (tq.dtype == GgmlType::IU4_G64_SOA);
                auto launch = [&](auto iu4_tag, auto bm_tag) {
                    const unsigned h2_smem = decltype(iu4_tag)::value ? iu4_h2_smem_bytes(T, cfg.hidden) : 0U;
                    constexpr int kRpb = decltype(iu4_tag)::value ? 16 : 8;
                    if constexpr (decltype(iu4_tag)::value)
                        ensure_cuda_dyn_smem(matmat_soa_attn4_cuda_kernel<true, kRpb, decltype(bm_tag)::value>, h2_smem);
                    matmat_soa_attn4_cuda_kernel<decltype(iu4_tag)::value, kRpb, decltype(bm_tag)::value><<<(rq + rk + rv + ri + kRpb - 1) / kRpb, kRpb * 32, h2_smem, stream>>>(
                        tq.dev->p, pf.attn_q->p, rq,
                        store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                        store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                        store.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                        pf.x->p, cfg.hidden);
                };
                if (is_iu4) {
                    if (T == 2) launch(std::true_type{}, std::integral_constant<int, 2>{});
                    else if (T == 3) launch(std::true_type{}, std::integral_constant<int, 3>{});
                    else if (T == 4) launch(std::true_type{}, std::integral_constant<int, 4>{});
                    else {
                        constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                        matmat_soa_attn4_iu4_ktiled_cuda_kernel<16, 8, 64><<<(rq + rk + rv + ri + 15) / 16, 512, s8k, stream>>>(
                            tq.dev->p, pf.attn_q->p, rq,
                            store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                            store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                            store.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                            pf.x->p, cfg.hidden);
                    }
                } else {
                    if (T == 2) launch(std::false_type{}, std::integral_constant<int, 2>{});
                    else if (T == 3) launch(std::false_type{}, std::integral_constant<int, 3>{});
                    else if (T == 4) launch(std::false_type{}, std::integral_constant<int, 4>{});
                    else launch(std::false_type{}, std::integral_constant<int, 8>{});
                }
            } else
#else
            if (tq.dtype == GgmlType::IU4_G64_SOA) {
                auto launch = [&](auto bm_tag) {
                    matmat_iu4_g64_soa_attn4_hip_kernel<8, decltype(bm_tag)::value><<<(rq + rk + rv + ri + 7) / 8, 256, 0, stream>>>(
                        tq.dev->p, pf.attn_q->p, rq,
                        store.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                        store.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                        store.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                        pf.x->p, cfg.hidden);
                };
                if (T == 2) launch(std::integral_constant<int, 2>{});
                else if (T == 3) launch(std::integral_constant<int, 3>{});
                else launch(std::integral_constant<int, 4>{});
            } else
#endif
            matmat_bf16_attn4_small_kernel<8, 4><<<(rq + rk + rv + ri + 7) / 8, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(tq.dev->p), pf.attn_q->p, rq,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_k.weight").dev->p), pf.attn_k->p, rk,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "attn_v.weight").dev->p), pf.attn_v->p, rv,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "indexer.attn_k.weight").dev->p), pf.idx_k->p, ri,
                pf.x->p, T, cfg.hidden);
        } else {
            bool x_cast = false;
#ifdef STRIX_NANO_HAS_BLAS
            if (T > 8) {
#ifdef __HIPCC__
                const size_t n = size_t(T) * cfg.hidden;
                static const bool use_dense_a4w4 = dense_iu4a4_enabled();
                if (!use_dense_a4w4) {
                    if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < n)
                        pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(n);
                    flash_w4a16::enqueue_f32_to_x16(pf.x->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
                }
                static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
                auto needs_bf16_attn = [&](const char *suffix, unsigned rows) {
                    if (force_dense_bf16 || T < 16U || (cfg.hidden % 128U) != 0U || rows < 16U) return true;
                    GgmlType dt{};
                    store.mat_ptr(p + suffix, dt);
                    return dt != GgmlType::IU4_G64_SOA;
                };
                if (needs_bf16_attn("attn_q.weight", AH * cfg.head_dim) ||
                    needs_bf16_attn("attn_k.weight", cfg.head_dim) ||
                    needs_bf16_attn("attn_v.weight", cfg.head_dim) ||
                    (!skip_indexer && needs_bf16_attn("indexer.attn_k.weight", cfg.idx_dim))) {
                    f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                        pf.x->p, pf.x_bf16->p, n);
                }
                x_cast = !use_dense_a4w4;
#else
                const size_t n_b = size_t(T) * cfg.hidden;
                f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n_b + 255) / 256, 65535)), 256, 0, stream>>>(
                    pf.x->p, pf.x_bf16->p, n_b);
                x_cast = true;
#endif
            }
#endif
#ifdef __HIPCC__
            A4ReuseScope a4_attn_scope(pf.hip_a4_cache, dense_iu4a4_enabled() && T >= 16U);
            const bool a4_attn_reuse = a4_attn_scope.active;
#else
            const bool a4_attn_reuse = false;
#endif
            launch_matmat(p + "attn_q.weight", pf.x->p, pf.attn_q->p, T, cfg.hidden, AH * cfg.head_dim, -1.f, x_cast, a4_attn_reuse);
            launch_matmat(p + "attn_k.weight", pf.x->p, pf.attn_k->p, T, cfg.hidden, cfg.head_dim, -1.f, x_cast, a4_attn_reuse, true);
            launch_matmat(p + "attn_v.weight", pf.x->p, pf.attn_v->p, T, cfg.hidden, cfg.head_dim, -1.f, x_cast, a4_attn_reuse, true);
            if (!skip_indexer)
                launch_matmat(p + "indexer.attn_k.weight", pf.x->p, pf.idx_k->p, T, cfg.hidden, cfg.idx_dim, -1.f, x_cast, a4_attn_reuse, true);
        }
        if (!skip_indexer)
            layernorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.idx_k->p, pf.idx_k->p, store.f32(p + "indexer.k_norm.weight"),
                store.f32(p + "indexer.k_norm.bias"), cfg.idx_dim, cfg.ln_eps);
        pf_prof.attn_proj_ms += prof_mark();
        prof_dec_mark(&dec_prof.attn_proj_ms);
        if (dec_prof_active) {
            dec_prof.attn_proj_bytes += mat_bytes_of(p + "attn_q.weight") + mat_bytes_of(p + "attn_k.weight") +
                                        mat_bytes_of(p + "attn_v.weight") +
                                        (skip_indexer ? 0ULL : mat_bytes_of(p + "indexer.attn_k.weight"));
        }

#ifdef __HIPCC__
        if (multislot_verify2) {
            auto &as = *attn_cache_slots.at(l);
            strix::hip::core::nano_slot::attn_cache_append_multislot_verify2_dev_kernel<<<T, 96, 0, stream>>>(
                as.kv.p, as.kv_scales.p, as.index.p, as.index_scales.p,
                pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_pos0, as.d,
                skip_indexer ? 0U : as.m,
                as.kv_stride, as.kv_sc_stride, as.idx_stride, as.idx_sc_stride);
            pf_prof.attn_kv_ms += prof_mark();
            prof_dec_mark(&dec_prof.attn_kv_ms);
            if (split_kv_enabled && as.d == strix::hip::core::attn_splitkv::kHeadDim &&
                T <= pf.attn_splitkv_cap_t && pf.attn_splitkv_m && pf.attn_splitkv_l && pf.attn_splitkv_o) {
                strix::hip::core::attn_splitkv::launch_splitkv_multislot_d256<true>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p,
                    pf.attn_splitkv_m->p, pf.attn_splitkv_l->p, pf.attn_splitkv_o->p,
                    d_pos0, AH, T, strix::hip::core::attn_splitkv::kDefaultSplits,
                    as.kv_stride, as.kv_sc_stride, stream);
            } else {
                strix::hip::core::nano_slot::attn_decode_mqa_multislot_verify2_dev_kernel<<<dim3(AH, T), 256, as.d * sizeof(float), stream>>>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, AH, as.d,
                    as.kv_stride, as.kv_sc_stride);
            }
        } else if (multislot) {
            auto &as = *attn_cache_slots.at(l);
            strix::hip::core::nano_slot::attn_cache_append_multislot_dev_kernel<<<T, 96, 0, stream>>>(
                as.kv.p, as.kv_scales.p, as.index.p, as.index_scales.p,
                pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_pos0, as.d,
                skip_indexer ? 0U : as.m,
                as.kv_stride, as.kv_sc_stride, as.idx_stride, as.idx_sc_stride);
            pf_prof.attn_kv_ms += prof_mark();
            prof_dec_mark(&dec_prof.attn_kv_ms);
            if (split_kv_enabled && as.d == strix::hip::core::attn_splitkv::kHeadDim &&
                T <= pf.attn_splitkv_cap_t && pf.attn_splitkv_m && pf.attn_splitkv_l && pf.attn_splitkv_o) {
                strix::hip::core::attn_splitkv::launch_splitkv_multislot_d256<false>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p,
                    pf.attn_splitkv_m->p, pf.attn_splitkv_l->p, pf.attn_splitkv_o->p,
                    d_pos0, AH, T, strix::hip::core::attn_splitkv::kDefaultSplits,
                    as.kv_stride, as.kv_sc_stride, stream);
            } else {
                strix::hip::core::nano_slot::attn_decode_mqa_multislot_dev_kernel<<<dim3(AH, T), 256, as.d * sizeof(float), stream>>>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, AH, as.d,
                    as.kv_stride, as.kv_sc_stride);
            }
        } else {
#else
        if (multislot_verify2) {
            auto &as = *attn_cache_slots.at(l);
            attn_cache_append_multislot_verify2_dev_kernel<<<T, 96, 0, stream>>>(
                as.kv.p, as.kv_scales.p, as.index.p, as.index_scales.p,
                pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_pos0, as.d,
                skip_indexer ? 0U : as.m,
                as.kv_stride, as.kv_sc_stride, as.idx_stride, as.idx_sc_stride);
            pf_prof.attn_kv_ms += prof_mark();
            prof_dec_mark(&dec_prof.attn_kv_ms);
            if (split_kv_enabled && as.d == strix::cuda::core::attn_splitkv::kHeadDim &&
                T <= pf.attn_splitkv_cap_t && pf.attn_splitkv_m && pf.attn_splitkv_l && pf.attn_splitkv_o) {
                strix::cuda::core::attn_splitkv::launch_splitkv_multislot_d256<true>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p,
                    pf.attn_splitkv_m->p, pf.attn_splitkv_l->p, pf.attn_splitkv_o->p,
                    d_pos0, cfg.attn_heads, T, strix::cuda::core::attn_splitkv::kDefaultSplits,
                    as.kv_stride, as.kv_sc_stride, stream);
            } else {
                attn_decode_mqa_multislot_verify2_dev_kernel<<<dim3(cfg.attn_heads, T), 256, as.d * sizeof(float), stream>>>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, cfg.attn_heads, as.d,
                    as.kv_stride, as.kv_sc_stride);
            }
        } else if (multislot) {
            auto &as = *attn_cache_slots.at(l);
            attn_cache_append_multislot_dev_kernel<<<T, 96, 0, stream>>>(
                as.kv.p, as.kv_scales.p, as.index.p, as.index_scales.p,
                pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_pos0, as.d,
                skip_indexer ? 0U : as.m,
                as.kv_stride, as.kv_sc_stride, as.idx_stride, as.idx_sc_stride);
            pf_prof.attn_kv_ms += prof_mark();
            prof_dec_mark(&dec_prof.attn_kv_ms);
            if (split_kv_enabled && as.d == strix::cuda::core::attn_splitkv::kHeadDim &&
                T <= pf.attn_splitkv_cap_t && pf.attn_splitkv_m && pf.attn_splitkv_l && pf.attn_splitkv_o) {
                strix::cuda::core::attn_splitkv::launch_splitkv_multislot_d256<false>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p,
                    pf.attn_splitkv_m->p, pf.attn_splitkv_l->p, pf.attn_splitkv_o->p,
                    d_pos0, cfg.attn_heads, T, strix::cuda::core::attn_splitkv::kDefaultSplits,
                    as.kv_stride, as.kv_sc_stride, stream);
            } else {
                attn_decode_mqa_multislot_dev_kernel<<<dim3(cfg.attn_heads, T), 256, as.d * sizeof(float), stream>>>(
                    as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, cfg.attn_heads, as.d,
                    as.kv_stride, as.kv_sc_stride);
            }
        } else {
#endif
        auto &ac = *attn_cache.at(l);
        attn_cache_append_batch_dev_kernel<<<T, 96, 0, stream>>>(
            ac.kv.p, ac.kv_scales.p, ac.index.p, ac.index_scales.p, pf.attn_k->p, pf.attn_v->p, pf.idx_k->p,
            d_pos0, ac.d, skip_indexer ? 0U : ac.m);
        pf_prof.attn_kv_ms += prof_mark();
        prof_dec_mark(&dec_prof.attn_kv_ms);
        if (!multislot && ac.d == 256U && (AH == 16U || AH == 8U) && T >= 16U) {
#ifndef __HIPCC__
            static const bool cuda_attn_scalar = (strix::envcfg::lookup_unrecorded("STRIX_NANO_ATTN_SCALAR") != nullptr);
            if (!cuda_attn_scalar) {
                attn_mqa_fa::launch_mqa_fa_sm120(
                    ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, T, AH, stream);
            } else
#else
            static const bool hip_attn_scalar = (strix::envcfg::lookup_unrecorded("STRIX_NANO_ATTN_SCALAR") != nullptr);
            if (!hip_attn_scalar) {
                if (AH == 8U) {
                    nano_hip_pf::dsa_mqa_wmma_fa_dpos_kernel<8, 256, 16, 16>
                        <<<dim3((T + 15U) / 16U, 1U), 256, 0, stream>>>(
                            ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, T);
                } else {
                    nano_hip_pf::dsa_mqa_wmma_fa_dpos_kernel<16, 256, 16, 16>
                        <<<dim3((T + 15U) / 16U, AH / 8U), 256, 0, stream>>>(
                            ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, T);
                }
            } else
#endif
            attn_prefill_dense_mqa_tiled_kernel<<<dim3(1, (T + 3U) / 4U), 512, 0, stream>>>(
                ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, T, AH);
            gpu::check(STRIX_GN_API(GetLastError)());
        } else {
#ifdef __HIPCC__
            if (!multislot && split_kv_enabled && ac.d == strix::hip::core::attn_splitkv::kHeadDim &&
                T <= pf.attn_splitkv_cap_t && pf.attn_splitkv_m && pf.attn_splitkv_l && pf.attn_splitkv_o) {
                strix::hip::core::attn_splitkv::launch_splitkv_d256(
                    ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p,
                    pf.attn_splitkv_m->p, pf.attn_splitkv_l->p, pf.attn_splitkv_o->p,
                    d_pos0, AH, T, strix::hip::core::attn_splitkv::kDefaultSplits, stream);
            } else
#else
            if (!multislot && split_kv_enabled && ac.d == strix::cuda::core::attn_splitkv::kHeadDim &&
                T <= pf.attn_splitkv_cap_t && pf.attn_splitkv_m && pf.attn_splitkv_l && pf.attn_splitkv_o) {
                strix::cuda::core::attn_splitkv::launch_splitkv_d256(
                    ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p,
                    pf.attn_splitkv_m->p, pf.attn_splitkv_l->p, pf.attn_splitkv_o->p,
                    d_pos0, AH, T, strix::cuda::core::attn_splitkv::kDefaultSplits, stream);
            } else
#endif
            attn_prefill_dense_batch_dev_kernel<<<dim3(AH, T), 256, ac.d * sizeof(float), stream>>>(
                ac.kv.p, ac.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_pos0, AH, ac.d);
        }
        }
        pf_prof.attn_dense_ms += prof_mark();
        prof_dec_mark(&dec_prof.attn_decode_ms);

        launch_matmat(p + "attn_output.weight", pf.attn_out->p, pf.y->p, T, AH * cfg.head_dim, cfg.hidden);
        if (defer_ep_and_hc) return;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (!local_full_width && tp2_attn) {
            if (T > 8U) {
                ep2_exchange_i8_prefill(pf.y->p, T * cfg.hidden, (l << 4U) | 2U, next_ep_bytes(l, T, 0));
            } else {
                ep2_exchange_decode(pf.y->p, size_t(T) * cfg.hidden, nullptr, 0U, (l << 4U) | 2U);
            }
        }
#else
        (void)local_full_width;
#endif
        prof_dec_mark(&dec_prof.attn_out_proj_ms);
        if (dec_prof_active) dec_prof.attn_out_bytes += mat_bytes_of(p + "attn_output.weight");
        if (next_hc_read_w && next_norm_w && next_x_dst) {
#ifdef __HIPCC__
            _Float16 *fp16_dst = nullptr;
            const auto up_it = store.map.find(p + "ffn_up.weight");
            const auto dn_it = store.map.find(p + "ffn_down.weight");
            if (hc_f16_out_enabled() && T >= 16U && next_x_dst == pf.x->p && (cfg.hidden & 63U) == 0U &&
                up_it != store.map.end() && up_it->second.dtype == GgmlType::IU4_G64_SOA &&
                dn_it != store.map.end() && dn_it->second.dtype == GgmlType::IU4_G64_SOA &&
                pf.hip_x16_tmp && pf.hip_x16_tmp->n >= size_t(T) * cfg.hidden) {
                fp16_dst = pf.hip_x16_tmp->p;
            }
            hc_write_add_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                pf.y->p, next_hc_read_w, next_norm_w, next_x_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps, fp16_dst);
#else
            hc_write_add_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                pf.y->p, next_hc_read_w, next_norm_w, next_x_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps);
#endif
        } else
        hc_write_add_batch_kernel<<<dim3(hc_write_blocks(cfg.hidden, cfg.hc_count), T), 256, 0, stream>>>(
            pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"), pf.y->p,
            nullptr, cfg.hidden, cfg.hc_count);
        pf_prof.attn_out_ms += prof_mark();
        prof_dec_mark(&dec_prof.hc_write_ms);
    }

    void dense_ffn_batch(unsigned l, unsigned T, bool skip_hc_read = false,
                         const float *next_wr0 = nullptr, const float *next_gn0 = nullptr, float *next_dst0 = nullptr,
                         const float *next_wr1 = nullptr, const float *next_gn1 = nullptr, float *next_dst1 = nullptr,
                         bool local_full_width = false) {
        const std::string p = "blk." + std::to_string(l) + ".";
        prof_start();
        if (!skip_hc_read) {
            hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_ffn_read.weight"), store.f32(p + "ffn_norm.weight"), pf.x->p,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
            prof_dec_mark(&dec_prof.hc_read_ms);
        }
#ifdef __HIPCC__
        static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
        static const bool use_dense_a4w4 = dense_iu4a4_enabled();
        const auto &up_t = store.req(p + "ffn_up.weight");
        const auto &dn_t = store.req(p + "ffn_down.weight");
        const unsigned DINTER = local_dinter;
        if (!force_dense_bf16 && !use_dense_a4w4 && T >= 8U && (cfg.hidden % 128U) == 0U &&
            !masked_decode_bm && !(t8_q8_1_enabled() && T == 8U) &&
            (DINTER % 128U) == 0U &&
            up_t.dtype == GgmlType::IU4_G64_SOA && dn_t.dtype == GgmlType::IU4_G64_SOA) {
            const size_t x_need = size_t(T) * cfg.hidden;
            const size_t h_need = size_t(T) * DINTER;
            const bool x16_existed = (pf.hip_x16_tmp && pf.hip_x16_tmp->n >= x_need);
            if (!x16_existed)
                pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x_need);
            if (!pf.hip_x16_act || pf.hip_x16_act->n < h_need)
                pf.hip_x16_act = std::make_unique<gpu::Buffer<_Float16>>(h_need);
            const bool have_x16 = T >= 16U && hc_f16_out_enabled() && x16_existed && skip_hc_read &&
                                  (cfg.hidden & 63U) == 0U &&
                                  (gdp_state.count(l) != 0 || attn_cache.count(l) != 0);
            if (!have_x16) {
                flash_w4a16::enqueue_f32_to_x16(pf.x->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
            }
            const auto *up_b = static_cast<const std::uint8_t *>(up_t.dev->p);
            flash_w4a16::RmIu4View v_up{
                up_b, reinterpret_cast<const std::uint16_t *>(up_b + (size_t(DINTER) * cfg.hidden) / 2U),
                nullptr, nullptr, cfg.hidden, DINTER, DINTER, T, DINTER, 0U, 0U};
            flash_w4a16::enqueue_rm_iu4_x16_clamp_to_x16(
                v_up, pf.hip_x16_tmp->p, pf.hip_x16_act->p, stream, cfg.expert_clamp);
            const auto *dn_b = static_cast<const std::uint8_t *>(dn_t.dev->p);
            flash_w4a16::RmIu4View v_dn{
                dn_b, reinterpret_cast<const std::uint16_t *>(dn_b + (size_t(cfg.hidden) * DINTER) / 2U),
                nullptr, pf.y->p, DINTER, cfg.hidden, cfg.hidden, T, cfg.hidden, 0U, 0U};
            flash_w4a16::enqueue_rm_iu4_x16(v_dn, pf.hip_x16_act->p, stream, -1.0f);
        } else
#endif
        {
            launch_matmat(p + "ffn_up.weight", pf.x->p, pf.dense_act->p, T, cfg.hidden, local_dinter, cfg.expert_clamp);
            launch_matmat(p + "ffn_down.weight", pf.dense_act->p, pf.y->p, T, local_dinter, cfg.hidden);
        }
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (!local_full_width && tp2_dense) {
            if (T > 8U) {
                ep2_exchange_i8_prefill(pf.y->p, T * cfg.hidden, (l << 4U) | 3U, next_ep_bytes(l, T, 1));
            } else {
                ep2_exchange_decode(pf.y->p, size_t(T) * cfg.hidden, nullptr, 0U, (l << 4U) | 3U);
            }
        }
#else
        (void)local_full_width;
#endif
        prof_dec_mark(&dec_prof.dense_ffn_ms);
        if (dec_prof_active)
            dec_prof.dense_ffn_bytes += mat_bytes_of(p + "ffn_up.weight") + mat_bytes_of(p + "ffn_down.weight");
        if (next_wr0 && next_gn0 && next_dst0) {
            hc_write_add_read_rmsnorm_pair_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_ffn_mix.weight"), store.f32(p + "hc_ffn_write.weight"),
                pf.y->p, nullptr, next_wr0, next_gn0, next_dst0, next_wr1, next_gn1, next_dst1,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
        } else {
            hc_write_add_batch_kernel<<<dim3(hc_write_blocks(cfg.hidden, cfg.hc_count), T), 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_ffn_mix.weight"), store.f32(p + "hc_ffn_write.weight"), pf.y->p,
                nullptr, cfg.hidden, cfg.hc_count);
        }
        pf_prof.dense_ffn_ms += prof_mark();
        prof_dec_mark(&dec_prof.hc_write_ms);
    }

    void moe_ffn_batch(unsigned l, unsigned T, bool skip_hc_read = false,
                       const float *next_wr0 = nullptr, const float *next_gn0 = nullptr, float *next_dst0 = nullptr,
                       const float *next_wr1 = nullptr, const float *next_gn1 = nullptr, float *next_dst1 = nullptr
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
                       , Ep2Hooks::SplitExchange *mixer_split = nullptr,
                       const std::function<void()> *finish_mixer_cb = nullptr,
                       bool local_full_width = false,
                       bool multislot = false
#else
                       , bool local_full_width = false,
                       bool multislot = false
#endif
                       ) {
        const std::string p = "blk." + std::to_string(l) + ".";
        prof_start();
        if (!skip_hc_read) {
            hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_ffn_read.weight"), store.f32(p + "ffn_norm.weight"), pf.x->p,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
            pf_prof.hc_ms += prof_mark();
            prof_dec_mark(&dec_prof.hc_read_ms);
        }

        const auto moe_pair_dt = store.req(p + "ffn_gate_inp.weight").dtype;
        const bool moe_pair_same =
            store.req(p + "ffn_latent_down.weight").dtype == moe_pair_dt;
        const bool moe_pair_bf16 = moe_pair_same && ((moe_pair_dt == GgmlType::BF16)
#ifndef __HIPCC__
            || (moe_pair_dt == GgmlType::IU4_G64_SOA) || (moe_pair_dt == GgmlType::Q8_0_SOA)
#else
            || (moe_pair_dt == GgmlType::IU4_G64_SOA)
#endif
            );
        if (moe_pair_bf16 && T == 1) {
            // Fused gate_inp + latent_down (1 launch instead of 2!)
            const auto &tg = store.req(p + "ffn_gate_inp.weight");
#ifndef __HIPCC__
            if (tg.dtype == GgmlType::IU4_G64_SOA) {
                const unsigned h2_smem = iu4_h2_smem_bytes(1U, cfg.hidden);
                matmat_soa_pair_cuda_kernel<true, 8, 1><<<(cfg.experts + cfg.latent + 7) / 8, 256, h2_smem, stream>>>(
                    tg.dev->p, pf.moe_logits->p, cfg.experts,
                    store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent,
                    pf.shortcut->p, cfg.hidden);
            } else if (tg.dtype == GgmlType::Q8_0_SOA) {
                matmat_soa_pair_cuda_kernel<false, 4, 1><<<(cfg.experts + cfg.latent + 3) / 4, 128, 0, stream>>>(
                    tg.dev->p, pf.moe_logits->p, cfg.experts,
                    store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent,
                    pf.shortcut->p, cfg.hidden);
            } else
#else
            if (tg.dtype == GgmlType::IU4_G64_SOA) {
                matmat_iu4_g64_soa_pair_hip_kernel<8, 1><<<(cfg.experts + cfg.latent + 7) / 8, 256, 0, stream>>>(
                    tg.dev->p, pf.moe_logits->p, cfg.experts,
                    store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent,
                    pf.shortcut->p, cfg.hidden);
            } else
#endif
            matvec_bf16_pair_kernel<8><<<(cfg.experts + cfg.latent + 7) / 8, 256, cfg.hidden * sizeof(float), stream>>>(
                reinterpret_cast<const std::uint16_t *>(tg.dev->p),
                pf.moe_logits->p, cfg.experts,
                reinterpret_cast<const std::uint16_t *>(store.req(p + "ffn_latent_down.weight").dev->p),
                pf.moe_z->p, cfg.latent, pf.shortcut->p, cfg.hidden);
            prof_dec_mark(&dec_prof.moe_gate_ms);
            if (dec_prof_active) {
                dec_prof.moe_gate_bytes += mat_bytes_of(p + "ffn_gate_inp.weight");
                dec_prof.moe_lat_dn_bytes += mat_bytes_of(p + "ffn_latent_down.weight");
            }
            route_fast_batch_kernel<<<1, 32, 0, stream>>>(
                pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, pf.moe_ids->p,
                pf.moe_weights->p);
            prof_dec_mark(&dec_prof.moe_topk_ms);
#ifdef __HIPCC__
        } else if (moe_pair_same && moe_pair_dt == GgmlType::IU4_G64_SOA && use_multi_q8_1(T)) {
            project_multi_q8_1<2>(T, pf.shortcut->p, {{
                {store.req(p + "ffn_gate_inp.weight").dev->p, pf.moe_logits->p, cfg.experts},
                {store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent},
            }});
            prof_dec_mark(&dec_prof.moe_gate_ms);
            route_fast_batch_kernel<<<T, 32, 0, stream>>>(
                pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, pf.moe_ids->p,
                pf.moe_weights->p);
            prof_dec_mark(&dec_prof.moe_topk_ms);
#endif
        } else if (((T >= 2 && T <= 4) || T == 8) && (moe_pair_bf16 ||
#ifndef __HIPCC__
                   (moe_pair_same &&
                    (store.req(p + "ffn_gate_inp.weight").dtype == GgmlType::IU4_G64_SOA ||
                     store.req(p + "ffn_gate_inp.weight").dtype == GgmlType::Q8_0_SOA)) ||
#endif
                   false)) {
            const auto &tg = store.req(p + "ffn_gate_inp.weight");
#ifndef __HIPCC__
            if (tg.dtype == GgmlType::IU4_G64_SOA || tg.dtype == GgmlType::Q8_0_SOA) {
                const bool is_iu4 = (tg.dtype == GgmlType::IU4_G64_SOA);
                auto launch = [&](auto iu4_tag, auto bm_tag) {
                    // Use kRpb=4 for T=2 as well so rows_tot=1280 launches 320 CTAs
                    // instead of 160 CTAs (which left ~15% of 188 SMs idle).
                    constexpr int kRpb = 4;
                    const unsigned rows_tot = cfg.experts + cfg.latent;
                    const unsigned h2_smem = decltype(iu4_tag)::value ? iu4_h2_smem_bytes(T, cfg.hidden) : 0U;
                    if constexpr (decltype(iu4_tag)::value)
                        ensure_cuda_dyn_smem(matmat_soa_pair_cuda_kernel<true, kRpb, decltype(bm_tag)::value>, h2_smem);
                    matmat_soa_pair_cuda_kernel<decltype(iu4_tag)::value, kRpb, decltype(bm_tag)::value><<<(rows_tot + kRpb - 1U) / kRpb, 32U * kRpb, h2_smem, stream>>>(
                        tg.dev->p, pf.moe_logits->p, cfg.experts,
                        store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent,
                        pf.shortcut->p, cfg.hidden);
                };
                if (is_iu4) {
                    if (T == 2) launch(std::true_type{}, std::integral_constant<int, 2>{});
                    else if (T == 3) launch(std::true_type{}, std::integral_constant<int, 3>{});
                    else if (T == 4) launch(std::true_type{}, std::integral_constant<int, 4>{});
                    else {
                        constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                        matmat_soa_pair_iu4_ktiled_cuda_kernel<8, 8, 64><<<(cfg.experts + cfg.latent + 7) / 8, 256, s8k, stream>>>(
                            tg.dev->p, pf.moe_logits->p, cfg.experts,
                            store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent,
                            pf.shortcut->p, cfg.hidden);
                    }
                } else {
                    if (T == 2) launch(std::false_type{}, std::integral_constant<int, 2>{});
                    else if (T == 3) launch(std::false_type{}, std::integral_constant<int, 3>{});
                    else if (T == 4) launch(std::false_type{}, std::integral_constant<int, 4>{});
                    else launch(std::false_type{}, std::integral_constant<int, 8>{});
                }
            } else
#else
            if (tg.dtype == GgmlType::IU4_G64_SOA) {
                auto launch = [&](auto bm_tag) {
                    matmat_iu4_g64_soa_pair_hip_kernel<8, decltype(bm_tag)::value><<<(cfg.experts + cfg.latent + 7) / 8, 256, 0, stream>>>(
                        tg.dev->p, pf.moe_logits->p, cfg.experts,
                        store.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, cfg.latent,
                        pf.shortcut->p, cfg.hidden);
                };
                if (T == 2) launch(std::integral_constant<int, 2>{});
                else if (T == 3) launch(std::integral_constant<int, 3>{});
                else if (T == 4) launch(std::integral_constant<int, 4>{});
                else launch(std::integral_constant<int, 8>{});
            } else
#endif
            if (T > 4U) {
                matmat_bf16_pair_small_kernel<8, 8><<<(cfg.experts + cfg.latent + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tg.dev->p),
                    pf.moe_logits->p, cfg.experts,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ffn_latent_down.weight").dev->p),
                    pf.moe_z->p, cfg.latent, pf.shortcut->p, T, cfg.hidden);
            } else {
                matmat_bf16_pair_small_kernel<8, 4><<<(cfg.experts + cfg.latent + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const std::uint16_t *>(tg.dev->p),
                    pf.moe_logits->p, cfg.experts,
                    reinterpret_cast<const std::uint16_t *>(store.req(p + "ffn_latent_down.weight").dev->p),
                    pf.moe_z->p, cfg.latent, pf.shortcut->p, T, cfg.hidden);
            }
            prof_dec_mark(&dec_prof.moe_gate_ms);
#ifndef __HIPCC__
            if (cfg.experts <= 512U && T * cfg.top_k <= 64U) {
                route_dedup_fast_batch_kernel<<<1, 32U * T, 0, stream>>>(
                    pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, T,
                    pf.moe_ids->p, pf.moe_weights->p,
                    pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
            } else if (cfg.experts <= 512U && T == 8U && T * cfg.top_k <= 128U) {
                route_dedup_fast_batch128_kernel<<<1, 32U * 8U, 0, stream>>>(
                    pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, T,
                    pf.moe_ids->p, pf.moe_weights->p,
                    pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
            } else
#endif
            route_fast_batch_kernel<<<T, 32, 0, stream>>>(
                pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, pf.moe_ids->p,
                pf.moe_weights->p);
            prof_dec_mark(&dec_prof.moe_topk_ms);
        } else {
            bool sc_cast = false;
#ifdef STRIX_NANO_HAS_BLAS
            if (T > 8) {
#ifdef __HIPCC__
                const size_t n = size_t(T) * cfg.hidden;
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < n)
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(n);
                flash_w4a16::enqueue_f32_to_x16(pf.shortcut->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
                static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
                auto needs_bf16_moe = [&](const char *suffix, unsigned rows) {
                    if (force_dense_bf16 || T < 16U || (cfg.hidden % 128U) != 0U || rows < 16U) return true;
                    GgmlType dt{};
                    store.mat_ptr(p + suffix, dt);
                    return dt != GgmlType::IU4_G64_SOA;
                };
                if (needs_bf16_moe("ffn_gate_inp.weight", cfg.experts) ||
                    needs_bf16_moe("ffn_latent_down.weight", cfg.latent)) {
                    f32_to_bf16_kernel<<<unsigned(std::min<size_t>(((n >> 2) + 255) / 256 + 1, 65535)), 256, 0, stream>>>(
                        pf.shortcut->p, pf.x_bf16->p, n);
                }
#else
                const size_t n_b = size_t(T) * cfg.hidden;
                f32_to_bf16_kernel<<<unsigned(std::min<size_t>(((n_b >> 2) + 255) / 256 + 1, 65535)), 256, 0, stream>>>(
                    pf.shortcut->p, pf.x_bf16->p, n_b);
#endif
                sc_cast = true;
            }
#endif
#if defined(STRIX_NANO_HAS_BLAS) && !defined(__HIPCC__)
            static const bool pf_pair = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_PF_PAIR") == nullptr);
            const bool pair_fp8 = use_fp8_dense() && T > 8U &&
                                  (moe_pair_dt == GgmlType::IU4_G64_SOA || moe_pair_dt == GgmlType::Q8_0_SOA);
            if (!pair_fp8 && pf_pair && T > 8 && (moe_pair_dt == GgmlType::IU4_G64_SOA || moe_pair_dt == GgmlType::Q8_0_SOA || moe_pair_dt == GgmlType::BF16)) {
                const unsigned r0 = cfg.experts, r1 = cfg.latent, tot_r = r0 + r1;
                const size_t w_need = size_t(tot_r) * cfg.hidden;
                const size_t y_need = size_t(T) * tot_r;
                if (!pf.w_bf16_tmp || pf.w_bf16_tmp->n < w_need)
                    pf.w_bf16_tmp = std::make_unique<gpu::Buffer<std::uint16_t>>(w_need);
                if (!pf_y_cat || pf_y_cat->n < y_need)
                    pf_y_cat = std::make_unique<gpu::Buffer<float>>(y_need);
                stage_weight_bf16_cuda(store.req(p + "ffn_gate_inp.weight"), r0, cfg.hidden, pf.w_bf16_tmp->p);
                stage_weight_bf16_cuda(store.req(p + "ffn_latent_down.weight"), r1, cfg.hidden, pf.w_bf16_tmp->p + size_t(r0) * cfg.hidden);
                cublas.gemm_bf16_f32(pf.w_bf16_tmp->p, pf.x_bf16->p, pf_y_cat->p, T, cfg.hidden, tot_r, stream);
                split_pair_rows_kernel<<<T, 256, 0, stream>>>(pf_y_cat->p, pf.moe_logits->p, r0, pf.moe_z->p, r1);
                pf_prof.moe_gate_gemm_ms += prof_mark();
                route_fast_batch_kernel<<<T, 32, 0, stream>>>(
                    pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, pf.moe_ids->p,
                    pf.moe_weights->p);
                pf_prof.moe_topk_ms += prof_mark();
                pf_prof.moe_route_ms = pf_prof.moe_gate_gemm_ms + pf_prof.moe_topk_ms + pf_prof.moe_lat_down_ms;
            } else
#endif
            {
#ifdef __HIPCC__
            A4ReuseScope a4_moe_scope(pf.hip_a4_cache, dense_iu4a4_enabled() && T >= 16U);
            const bool a4_moe_reuse = a4_moe_scope.active;
#else
            const bool a4_moe_reuse = false;
#endif
#ifndef __HIPCC__
            const bool sc_reuse = pair_fp8 ? true : sc_cast;
            launch_matmat(p + "ffn_gate_inp.weight", pf.shortcut->p, pf.moe_logits->p, T, cfg.hidden, cfg.experts, -1.f, false, a4_moe_reuse);
#else
            const bool sc_reuse = sc_cast;
            launch_matmat(p + "ffn_gate_inp.weight", pf.shortcut->p, pf.moe_logits->p, T, cfg.hidden, cfg.experts, -1.f, sc_cast, a4_moe_reuse);
#endif
            pf_prof.moe_gate_gemm_ms += prof_mark();
            route_fast_batch_kernel<<<T, 32, 0, stream>>>(
                pf.moe_logits->p, store.f32(p + "exp_probs_b.bias"), cfg.experts, cfg.top_k, pf.moe_ids->p,
                pf.moe_weights->p);
            pf_prof.moe_topk_ms += prof_mark();
            launch_matmat(p + "ffn_latent_down.weight", pf.shortcut->p, pf.moe_z->p, T, cfg.hidden, cfg.latent, -1.f, sc_reuse, a4_moe_reuse, true);
            pf_prof.moe_lat_down_ms += prof_mark();
            pf_prof.moe_route_ms = pf_prof.moe_gate_gemm_ms + pf_prof.moe_topk_ms + pf_prof.moe_lat_down_ms;
            }
        }

        if (capture_expert_stats) record_expert_ids(l, T * cfg.top_k);

        const auto &up_exps = store.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = store.req(p + "ffn_down_exps.weight");
        constexpr unsigned INTER = 4096;
        bool shexp_done_pre_ep = false;
        bool shexp_async_on_moe0 = false;
#if defined(STRIX_NANO_HAS_BLAS) && !defined(__HIPCC__)
        if (T <= 8U && !shexp_done_pre_ep) {
            const auto &su_t = store.req(p + "ffn_up_shexp.weight");
            const auto &sd_t = store.req(p + "ffn_down_shexp.weight");
            const bool shexp_custom =
                (su_t.dtype == GgmlType::IU4_G64_SOA || su_t.dtype == GgmlType::Q8_0_SOA) &&
                (sd_t.dtype == GgmlType::IU4_G64_SOA || sd_t.dtype == GgmlType::Q8_0_SOA);
            if (shexp_custom) {
                gpu::check(cudaEventRecord(cublas.moe_fork_ev, stream));
                gpu::check(cudaStreamWaitEvent(cublas.moe_streams[0], cublas.moe_fork_ev, 0));
                const cudaStream_t saved_s = stream;
                stream = cublas.moe_streams[0];
                launch_matmat(p + "ffn_up_shexp.weight", pf.x->p, pf.shexp_act->p, T, cfg.hidden, local_shexp_inter, cfg.expert_clamp);
                launch_matmat(p + "ffn_down_shexp.weight", pf.shexp_act->p, pf.shexp_out->p, T, local_shexp_inter, cfg.hidden);
                stream = saved_s;
                shexp_async_on_moe0 = true;
            }
        }
#endif
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        auto run_shexp_local = [&]() {
            static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
            static const bool use_dense_a4w4 = dense_iu4a4_enabled();
            const auto &su_t = store.req(p + "ffn_up_shexp.weight");
            const auto &sd_t = store.req(p + "ffn_down_shexp.weight");
            const unsigned SINTER = local_shexp_inter;
            if (!force_dense_bf16 && !use_dense_a4w4 && T >= 8U && (cfg.hidden % 128U) == 0U &&
                (SINTER % 128U) == 0U &&
                su_t.dtype == GgmlType::IU4_G64_SOA && sd_t.dtype == GgmlType::IU4_G64_SOA) {
                const size_t x_need = size_t(T) * cfg.hidden;
                const size_t h_need = size_t(T) * SINTER;
                const bool x16_existed = (pf.hip_x16_tmp && pf.hip_x16_tmp->n >= x_need);
                if (!x16_existed)
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x_need);
                if (!pf.hip_x16_act || pf.hip_x16_act->n < h_need)
                    pf.hip_x16_act = std::make_unique<gpu::Buffer<_Float16>>(h_need);
                const bool have_x16 = hc_f16_out_enabled() && x16_existed && (mixer_split && *mixer_split) &&
                                      T >= 16U && (cfg.hidden & 63U) == 0U;
                if (!have_x16) {
                    flash_w4a16::enqueue_f32_to_x16(pf.x->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
                }
                const auto *su_b = static_cast<const std::uint8_t *>(su_t.dev->p);
                flash_w4a16::RmIu4View v_su{
                    su_b, reinterpret_cast<const std::uint16_t *>(su_b + (size_t(SINTER) * cfg.hidden) / 2U),
                    nullptr, nullptr, cfg.hidden, SINTER, SINTER, T, SINTER, 0U, 0U};
                flash_w4a16::enqueue_rm_iu4_x16_clamp_to_x16(
                    v_su, pf.hip_x16_tmp->p, pf.hip_x16_act->p, stream, cfg.expert_clamp);
                const auto *sd_b = static_cast<const std::uint8_t *>(sd_t.dev->p);
                flash_w4a16::RmIu4View v_sd{
                    sd_b, reinterpret_cast<const std::uint16_t *>(sd_b + (size_t(cfg.hidden) * SINTER) / 2U),
                    nullptr, pf.shexp_out->p, SINTER, cfg.hidden, cfg.hidden, T, cfg.hidden, 0U, 0U};
                flash_w4a16::enqueue_rm_iu4_x16(v_sd, pf.hip_x16_act->p, stream, -1.0f);
            } else {
                launch_matmat(p + "ffn_up_shexp.weight", pf.x->p, pf.shexp_act->p, T, cfg.hidden, SINTER, cfg.expert_clamp);
                launch_matmat(p + "ffn_down_shexp.weight", pf.shexp_act->p, pf.shexp_out->p, T, SINTER, cfg.hidden);
            }
        };
#endif

#ifdef __HIPCC__
        const bool hip_ms_moe_q8_1 = multislot && T > 8U && cfg.top_k <= 16U &&
                                        (cfg.latent & 63U) == 0U && moe_q8_1_enabled();
#endif
#ifdef STRIX_NANO_HAS_BLAS
#ifndef __HIPCC__
        const bool hip_ms_moe_q8_1 = false;
#endif
        const bool cuda_ms_dedup256 =
#ifndef __HIPCC__
            (multislot && T > 8U && cfg.top_k <= 16U && cfg.experts <= 512U &&
             store.req(p + "ffn_up_exps.weight").dtype == GgmlType::MXFP4_SOA &&
             store.req(p + "ffn_down_exps.weight").dtype == GgmlType::MXFP4_SOA &&
             cfg.latent == 768U);
#else
            false;
#endif
        if (T > 8 && !hip_ms_moe_q8_1 && !cuda_ms_dedup256) {
            const unsigned total_slots = T * cfg.top_k;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
            if (!local_full_width && ep_world > 1U) {
                static const bool force_bf16_moe_ep = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BF16") != nullptr);
                if (force_bf16_moe_ep)
                    throw std::runtime_error("STRIX_NANO_MOE_BF16 is not supported with --ep2-world 2");
                if (tp2_moe) {
                    gpu::check(STRIX_GN_API(MemsetAsync)(pf.counts->p, 0, cfg.experts * sizeof(unsigned), stream));
                    moe_group_count_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.moe_ids->p, total_slots, pf.counts->p);
                    moe_group_scan_kernel<<<1, 512, 0, stream>>>(
                        pf.counts->p, pf.offsets->p, pf.cursors->p, cfg.experts);
                    moe_group_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.moe_ids->p, total_slots, pf.cursors->p, pf.sorted_orig_slot->p, pf.sorted_tok->p, cfg.top_k);
                    invert_perm_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.sorted_orig_slot->p, pf.orig_to_sorted->p, total_slots);
                } else {
                    ep_remap_ids_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.moe_ids->p, pf.ep_local_ids->p, total_slots, ep_exp_start, ep_exp_count);
                    gpu::check(STRIX_GN_API(MemsetAsync)(pf.counts->p, 0, ep_exp_count * sizeof(unsigned), stream));
                    gpu::check(STRIX_GN_API(MemsetAsync)(pf.orig_to_sorted->p, 0xFF, total_slots * sizeof(unsigned), stream));
                    gpu::check(STRIX_GN_API(MemsetAsync)(pf.sorted_tok->p, 0, total_slots * sizeof(unsigned), stream));
                    moe_group_count_ep_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.ep_local_ids->p, total_slots, pf.counts->p);
                    moe_group_scan_kernel<<<1, 512, 0, stream>>>(
                        pf.counts->p, pf.offsets->p, pf.cursors->p, ep_exp_count);
                    moe_group_scatter_ep_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.ep_local_ids->p, total_slots, pf.cursors->p, pf.sorted_orig_slot->p,
                        pf.sorted_tok->p, pf.orig_to_sorted->p, cfg.top_k);
                }
                const unsigned moe_exp_n = tp2_moe ? cfg.experts : ep_exp_count;
                const unsigned moe_inter_n = tp2_moe ? local_moe_inter : INTER;
                const bool use_ffn_overlap = can_ffn_overlap_layer(l, T);
                if (use_ffn_overlap) {
                    // Stage A (STRIX_NANO_PF_FFN_OVERLAP=1):
                    // 1) UP runs under mixer_split.
                    // 2) Finish mixer_split and its HC write/read so pf.x is ready.
                    // 3) Run shared expert locally.
                    // 4) Start shared-expert-only all-reduce; run DOWN + combine under it.
                    // 5) Finish shared-expert all-reduce, then run small latent-only all-reduce.
                    prof_start();
                    nano_hip_pf::launch_moe_b17_w4a16_wmma_up(
                        up_exps.dev->p, pf.offsets->p, pf.sorted_tok->p,
                        pf.moe_z->p, pf.moe_z_bf16->p, pf.moe_act_bf16->p,
                        moe_exp_n, total_slots, cfg.latent, moe_inter_n, cfg.expert_clamp, stream);
                    if (mixer_split && *mixer_split) {
                        while (mixer_split->has_more()) (void)mixer_split->advance();
                        mixer_split->finish();
                        if (finish_mixer_cb && *finish_mixer_cb) (*finish_mixer_cb)();
                    }
                    run_shexp_local();
                    shexp_done_pre_ep = true;
                    const unsigned n_ep_h = T * cfg.hidden;
                    const unsigned n_ep_lat = T * cfg.latent;
                    const std::size_t bytes_lat = std::size_t(dist::int8_g256_floats(n_ep_lat)) * sizeof(float);
                    const unsigned shexp_tag = (l << 4U) | 5U;
                    const unsigned lat_tag = (l << 4U) | 4U;
                    Ep2Hooks::SplitExchange shexp_split =
                        ep2_start_i8_prefill_split(pf.shexp_out->p, n_ep_h, shexp_tag, bytes_lat);
                    if (!shexp_split) {
                        ep2_exchange_i8_prefill(pf.shexp_out->p, n_ep_h, shexp_tag, bytes_lat);
                    }
                    nano_hip_pf::launch_moe_b17_w4a16_wmma_down(
                        dn_exps.dev->p, pf.offsets->p, pf.moe_act_bf16->p, pf.moe_slots->p,
                        moe_exp_n, total_slots, cfg.latent, moe_inter_n, stream);
                    if (shexp_split && shexp_split.has_more()) (void)shexp_split.advance();
                    pf_prof.moe_gemm_ms += prof_mark();
                    moe_combine_partial_batch_kernel<<<T, 256, 0, stream>>>(
                        pf.moe_slots->p, pf.orig_to_sorted->p, nullptr, pf.moe_weights->p,
                        pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale);
                    if (shexp_split) {
                        while (shexp_split.has_more()) (void)shexp_split.advance();
                        shexp_split.finish();
                        ep2_finish_i8_prefill_sum(pf.shexp_out->p, n_ep_h);
                    }
                    ep2_exchange_i8_prefill(pf.moe_mixed->p, n_ep_lat, lat_tag, next_ep_bytes(l, T, 2));
                } else {
                    prof_start();
                    if (mixer_split && *mixer_split) {
                        nano_hip_pf::launch_moe_b17_w4a16_wmma_up(
                            up_exps.dev->p, pf.offsets->p, pf.sorted_tok->p,
                            pf.moe_z->p, pf.moe_z_bf16->p, pf.moe_act_bf16->p,
                            moe_exp_n, total_slots, cfg.latent, moe_inter_n, cfg.expert_clamp, stream);
                        if (mixer_split->has_more()) (void)mixer_split->advance();
                        nano_hip_pf::launch_moe_b17_w4a16_wmma_down(
                            dn_exps.dev->p, pf.offsets->p, pf.moe_act_bf16->p, pf.moe_slots->p,
                            moe_exp_n, total_slots, cfg.latent, moe_inter_n, stream);
                    } else {
                        nano_hip_pf::launch_moe_b17_w4a16_wmma(
                            up_exps.dev->p, dn_exps.dev->p, pf.offsets->p, pf.sorted_tok->p,
                            pf.moe_z->p, pf.moe_z_bf16->p, pf.moe_act_bf16->p, pf.moe_slots->p,
                            moe_exp_n, total_slots, cfg.latent, moe_inter_n, cfg.expert_clamp, stream);
                    }
                    pf_prof.moe_gemm_ms += prof_mark();
                    moe_combine_partial_batch_kernel<<<T, 256, 0, stream>>>(
                        pf.moe_slots->p, pf.orig_to_sorted->p, nullptr, pf.moe_weights->p,
                        pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale);

                    // Complete overlapped mixer exchange and its hc write/read BEFORE
                    // either run_shexp_local() reads pf.x or the FFN join packs ep_tx_i8.
                    if (mixer_split && *mixer_split) {
                        while (mixer_split->has_more()) (void)mixer_split->advance();
                        mixer_split->finish();
                        if (finish_mixer_cb && *finish_mixer_cb) (*finish_mixer_cb)();
                    }

                    const unsigned n_ep = T * cfg.latent;
                    const std::size_t next_bytes = next_ep_bytes(l, T, 2);
                    if (tp2_shexp) {
                        run_shexp_local();
                        shexp_done_pre_ep = true;
                        ep2_exchange_i8_prefill(pf.moe_mixed->p, n_ep, (l << 4U) | 4U, next_bytes,
                                                pf.shexp_out->p, T * cfg.hidden);
                    } else {
                        if ((n_ep % 256U) != 0U)
                            throw std::runtime_error("EP2 INT8_G256 requires (T * latent) % 256 == 0");
                        const unsigned ep_groups = n_ep / 256U;
                        const std::size_t wire_f32 = dist::int8_g256_floats(n_ep);
                        const std::size_t wire_bytes = wire_f32 * sizeof(float);
                        dist::pack_int8_g256<<<ep_groups, 64, 0, stream>>>(
                            pf.moe_mixed->p, pf.ep_tx_i8->p, ep_groups);
                        if (ep_hooks.direct_exchange &&
                            ep_hooks.direct_exchange(stream,
                                                     reinterpret_cast<const std::byte *>(pf.ep_tx_i8->p),
                                                     reinterpret_cast<std::byte *>(pf.ep_rx_i8->p),
                                                     wire_bytes, l, next_bytes, false)) {
                            // Completed via USB4 GPU-direct rings.
                        } else {
                            const std::size_t wire_u16 = wire_bytes / sizeof(std::uint16_t);
                            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_tx_u16.data(), pf.ep_tx_i8->p, wire_bytes,
                                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
                            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_ids.data(), pf.moe_ids->p,
                                                                 size_t(total_slots) * sizeof(unsigned),
                                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
                            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
                            ep_mapped_join.check();
                            ep_hooks.exchange_raw_u16(std::span<const unsigned>(ep_h_ids.data(), total_slots),
                                                      ep_h_tx_u16.data(), ep_h_rx_u16.data(), wire_u16);
                            gpu::check(STRIX_GN_API(MemcpyAsync)(pf.ep_rx_i8->p, ep_h_rx_u16.data(), wire_bytes,
                                                                 STRIX_GN_API(MemcpyHostToDevice), stream));
                        }
                        dist::sum_mapped_int8_g256<<<ep_groups, 64, 0, stream>>>(
                            pf.ep_tx_i8->p, pf.ep_rx_i8->p, pf.moe_mixed->p, ep_groups);
                    }
                }
                rmsnorm_rows_inplace_kernel<<<T, 256, 0, stream>>>(
                    pf.moe_mixed->p, store.f32(p + "ffn_routed_norm.weight"), cfg.latent, cfg.rms_eps);
                const double ck_ms = prof_mark();
                pf_prof.moe_comb_kern_ms += ck_ms;
                pf_prof.moe_comb_ms += ck_ms;
            } else
#endif
            {
            gpu::check(STRIX_GN_API(MemsetAsync)(pf.counts->p, 0, cfg.experts * sizeof(unsigned), stream));
            moe_group_count_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(pf.moe_ids->p, total_slots,
                                                                                  pf.counts->p);
            moe_group_scan_kernel<<<1, 512, 0, stream>>>(pf.counts->p, pf.offsets->p, pf.cursors->p,
                                                         cfg.experts);
            moe_group_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                pf.moe_ids->p, total_slots, pf.cursors->p, pf.sorted_orig_slot->p, pf.sorted_tok->p, cfg.top_k);
            invert_perm_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                pf.sorted_orig_slot->p, pf.orig_to_sorted->p, total_slots);

#ifndef __HIPCC__
            static const bool force_bf16_moe = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BF16") != nullptr);
            static const unsigned moe_tile_m = []() -> unsigned {
                const char *e = strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_TILE_M");
                if (e && std::atoi(e) == 64) return 64U;
                return 32U;
            }();
            const unsigned max_tiles32 = cfg.experts + ((total_slots + 31U) >> 5);
            if (!force_bf16_moe && (cfg.latent % 128U) == 0U && (INTER % 128U) == 0U && max_tiles32 <= 65535U) {
                // Zero extra VRAM: reuse pf.moe_act_bf16 (T * top_k * 4096 * 2 bytes)
                // Layout (all 16B aligned): [z_codes][z_scales][act_codes][act_scales]
                auto align16 = [](size_t x) { return (x + 15U) & ~size_t(15U); };
                Byte *base = reinterpret_cast<Byte *>(pf.moe_act_bf16->p);
                size_t off = 0;
                Byte *z_codes = base + off; off += align16(size_t(T) * cfg.latent);
                Byte *z_scales = base + off; off += align16(size_t(T) * (cfg.latent >> 5));
                Byte *act_codes = base + off; off += align16(size_t(total_slots) * INTER);
                Byte *act_scales = base + off;

                prof_start();
                pack_rows_e4m3_cuda_kernel<<<T, 128, 0, stream>>>(
                    pf.moe_z->p, z_codes, z_scales, T, cfg.latent);
                pf_prof.moe_deq_ms += prof_mark();

                if (up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA && moe_tile_m == 64U) {
                    const unsigned max_tiles64 = cfg.experts + ((total_slots + 63U) >> 6);
                    moe_mxfp4_soa_up_mxf8f6f4_kernel<8U><<<dim3(INTER / 128U, max_tiles64), 128, 0, stream>>>(
                        up_exps.dev->p, pf.offsets->p, pf.sorted_tok->p, z_codes, z_scales,
                        act_codes, act_scales, cfg.experts, cfg.latent, INTER, cfg.expert_clamp);
                    moe_mxfp4_soa_down_mxf8f6f4_kernel<8U><<<dim3(cfg.latent / 128U, max_tiles64), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.offsets->p, act_codes, act_scales,
                        pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                } else {
                    if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                        moe_mxfp4_soa_up_mxf8f6f4_kernel<4U><<<dim3(INTER / 128U, max_tiles32), 128, 0, stream>>>(
                            up_exps.dev->p, pf.offsets->p, pf.sorted_tok->p, z_codes, z_scales,
                            act_codes, act_scales, cfg.experts, cfg.latent, INTER, cfg.expert_clamp);
                    } else {
                        moe_b17_up_mxf8f6f4_kernel<<<dim3(INTER / 128U, max_tiles32), 128, 0, stream>>>(
                            up_exps.dev->p, pf.offsets->p, pf.sorted_tok->p, z_codes, z_scales,
                            act_codes, act_scales, cfg.experts, cfg.latent, INTER, cfg.expert_clamp);
                    }
                    if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                        moe_mxfp4_soa_down_mxf8f6f4_kernel<4U><<<dim3(cfg.latent / 128U, max_tiles32), 128, 0, stream>>>(
                            dn_exps.dev->p, pf.offsets->p, act_codes, act_scales,
                            pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                    } else {
                        moe_b17_down_mxf8f6f4_kernel<<<dim3(cfg.latent / 128U, max_tiles32), 128, 0, stream>>>(
                            dn_exps.dev->p, pf.offsets->p, act_codes, act_scales,
                            pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                    }
                }
                pf_prof.moe_gemm_ms += prof_mark();

                moe_combine_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                    pf.moe_slots->p, pf.orig_to_sorted->p, pf.moe_weights->p, store.f32(p + "ffn_routed_norm.weight"),
                    pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale, cfg.rms_eps);
                const double ck_ms = prof_mark();
                pf_prof.moe_comb_kern_ms += ck_ms;
                pf_prof.moe_comb_ms += ck_ms;
            } else
#endif
#ifdef __HIPCC__
            static const bool force_bf16_moe = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BF16") != nullptr);
            if (!force_bf16_moe && (cfg.latent % 64U) == 0U && (INTER % 64U) == 0U) {
                prof_start();
                if (up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA) {
                    nano_hip_pf::launch_moe_mxfp4_soa_w4a16_wmma(
                        up_exps.dev->p, dn_exps.dev->p, pf.offsets->p, pf.sorted_tok->p,
                        pf.moe_z->p, pf.moe_z_bf16->p, pf.moe_act_bf16->p, pf.moe_slots->p,
                        cfg.experts, total_slots, cfg.latent, INTER, cfg.expert_clamp, stream);
                } else {
                    nano_hip_pf::launch_moe_b17_w4a16_wmma(
                        up_exps.dev->p, dn_exps.dev->p, pf.offsets->p, pf.sorted_tok->p,
                        pf.moe_z->p, pf.moe_z_bf16->p, pf.moe_act_bf16->p, pf.moe_slots->p,
                        cfg.experts, total_slots, cfg.latent, INTER, cfg.expert_clamp, stream);
                }
                pf_prof.moe_gemm_ms += prof_mark();
                moe_combine_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                    pf.moe_slots->p, pf.orig_to_sorted->p, pf.moe_weights->p, store.f32(p + "ffn_routed_norm.weight"),
                    pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale, cfg.rms_eps);
                const double ck_ms = prof_mark();
                pf_prof.moe_comb_kern_ms += ck_ms;
                pf_prof.moe_comb_ms += ck_ms;
            } else
#endif
            {
            gather_f32_to_bf16_kernel<<<dim3((cfg.latent + 255) / 256, total_slots), 256, 0, stream>>>(
                pf.moe_z->p, pf.sorted_tok->p, pf.moe_z_bf16->p, total_slots, cfg.latent);

            std::vector<unsigned> h_offsets(cfg.experts + 1);
            gpu::check(STRIX_GN_API(MemcpyAsync)(h_offsets.data(), pf.offsets->p,
                                                 (cfg.experts + 1) * sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            std::vector<unsigned> active_eids;
            active_eids.reserve(cfg.experts);
            for (unsigned e = 0; e < cfg.experts; ++e)
                if (h_offsets[e + 1] > h_offsets[e]) active_eids.push_back(e);

            // UP projection: active-expert grouped bit-exact b17 -> BF16 dequant + 4-stream BF16 TC GEMM
            const unsigned up_blocks_per_exp = INTER * (cfg.latent >> 5);
            const size_t up_elems_per_exp = size_t(INTER) * cfg.latent;
            for (size_t g0 = 0; g0 < active_eids.size(); g0 += kMoeGroup) {
                const unsigned gcnt = unsigned(std::min<size_t>(kMoeGroup, active_eids.size() - g0));
                prof_start();
                gpu::check(STRIX_GN_API(MemcpyAsync)(pf.d_group_eids->p, active_eids.data() + g0,
                                                     gcnt * sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), stream));
#ifndef __HIPCC__
                if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                    dequant_mxfp4_soa_group_to_bf16_kernel<<<dim3((up_blocks_per_exp + 7) / 8, gcnt), 256, 0, stream>>>(
                        up_exps.dev->p, pf.d_group_eids->p, pf.moe_w_bf16->p, cfg.experts, INTER, cfg.latent);
                } else
#endif
                dequant_b17_group_to_bf16_kernel<<<dim3((up_blocks_per_exp + 7) / 8, gcnt), 256, 0, stream>>>(
                    up_exps.dev->p, pf.d_group_eids->p, pf.moe_w_bf16->p, INTER, cfg.latent);
                pf_prof.moe_deq_ms += prof_mark();
                cublas.moe_fork(stream);
                for (unsigned gi = 0; gi < gcnt; ++gi) {
                    const unsigned eid = active_eids[g0 + gi];
                    const unsigned start = h_offsets[eid], cnt = h_offsets[eid + 1] - start;
#if defined(__HIPCC__) && defined(STRIX_NANO_USE_HIPBLAS)
                    cublas.gemm_bf16_bf16_on_moe(
                        int(gi & (CublasCtx::kMoeStreams - 1)),
                        pf.moe_w_bf16->p + size_t(gi) * up_elems_per_exp,
                        pf.moe_z_bf16->p + size_t(start) * cfg.latent,
                        pf.moe_act_bf16->p + size_t(start) * INTER, cnt, cfg.latent, INTER);
#else
                    cublas.gemm_bf16_f32_on_moe(
                        int(gi & (CublasCtx::kMoeStreams - 1)),
                        pf.moe_w_bf16->p + size_t(gi) * up_elems_per_exp,
                        pf.moe_z_bf16->p + size_t(start) * cfg.latent,
                        pf.moe_act->p + size_t(start) * INTER, cnt, cfg.latent, INTER);
#endif
                }
                cublas.moe_join(stream);
                pf_prof.moe_gemm_ms += prof_mark();
            }
            const size_t act_n = size_t(total_slots) * INTER;
#if defined(__HIPCC__) && defined(STRIX_NANO_USE_HIPBLAS)
            apply_sq_clamp_bf16_inplace_kernel<<<unsigned(std::min<size_t>(((act_n >> 2) + 255) / 256 + 1, 65535)), 256, 0, stream>>>(
                pf.moe_act_bf16->p, act_n, cfg.expert_clamp);
#else
            apply_sq_clamp_f32_to_bf16_kernel<<<unsigned(std::min<size_t>(((act_n >> 2) + 255) / 256 + 1, 65535)), 256, 0, stream>>>(
                pf.moe_act->p, pf.moe_act_bf16->p, act_n, cfg.expert_clamp);
#endif
            const double cc_ms = prof_mark();
            pf_prof.moe_clamp_cast_ms += cc_ms;
            pf_prof.moe_comb_ms += cc_ms;

            // DOWN projection: active-expert grouped bit-exact b17 -> BF16 dequant + 4-stream BF16 TC GEMM
            const unsigned dn_blocks_per_exp = cfg.latent * (INTER >> 5);
            const size_t dn_elems_per_exp = size_t(cfg.latent) * INTER;
            for (size_t g0 = 0; g0 < active_eids.size(); g0 += kMoeGroup) {
                const unsigned gcnt = unsigned(std::min<size_t>(kMoeGroup, active_eids.size() - g0));
                prof_start();
                gpu::check(STRIX_GN_API(MemcpyAsync)(pf.d_group_eids->p, active_eids.data() + g0,
                                                     gcnt * sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), stream));
#ifndef __HIPCC__
                if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                    dequant_mxfp4_soa_group_to_bf16_kernel<<<dim3((dn_blocks_per_exp + 7) / 8, gcnt), 256, 0, stream>>>(
                        dn_exps.dev->p, pf.d_group_eids->p, pf.moe_w_bf16->p, cfg.experts, cfg.latent, INTER);
                } else
#endif
                dequant_b17_group_to_bf16_kernel<<<dim3((dn_blocks_per_exp + 7) / 8, gcnt), 256, 0, stream>>>(
                    dn_exps.dev->p, pf.d_group_eids->p, pf.moe_w_bf16->p, cfg.latent, INTER);
                pf_prof.moe_deq_ms += prof_mark();
                cublas.moe_fork(stream);
                for (unsigned gi = 0; gi < gcnt; ++gi) {
                    const unsigned eid = active_eids[g0 + gi];
                    const unsigned start = h_offsets[eid], cnt = h_offsets[eid + 1] - start;
                    cublas.gemm_bf16_f32_on_moe(
                        int(gi & (CublasCtx::kMoeStreams - 1)),
                        pf.moe_w_bf16->p + size_t(gi) * dn_elems_per_exp,
                        pf.moe_act_bf16->p + size_t(start) * INTER,
                        pf.moe_slots->p + size_t(start) * cfg.latent, cnt, INTER, cfg.latent);
                }
                cublas.moe_join(stream);
                pf_prof.moe_gemm_ms += prof_mark();
            }
            moe_combine_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.moe_slots->p, pf.orig_to_sorted->p, pf.moe_weights->p, store.f32(p + "ffn_routed_norm.weight"),
                pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale, cfg.rms_eps);
            const double ck_ms = prof_mark();
            pf_prof.moe_comb_kern_ms += ck_ms;
            pf_prof.moe_comb_ms += ck_ms;
            }
            }
        } else
#endif
        {
            const unsigned total_slots = T * cfg.top_k;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
            if (!local_full_width && ep_world > 1U) {
                const unsigned MINTER = tp2_moe ? local_moe_inter : INTER;
                const unsigned *ids_ptr = tp2_moe ? pf.moe_ids->p : pf.ep_local_ids->p;
                if (!tp2_moe) {
                    ep_remap_ids_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                        pf.moe_ids->p, pf.ep_local_ids->p, total_slots, ep_exp_start, ep_exp_count);
                }
                if (T >= 2 && T <= 4 && total_slots <= 64U) {
                    moe_dedup_slots_ep_kernel<<<1, 64, 0, stream>>>(
                        ids_ptr, total_slots, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
                    moe_b17_up_compact_dedup_kernel<4, 4><<<dim3((MINTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_z->p, pf.moe_act->p, cfg.latent, MINTER, cfg.top_k, cfg.expert_clamp);
                    moe_b17_down_compact_dedup_kernel<4, 4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, MINTER, cfg.latent);
                } else if (tp2_moe) {
                    moe_b17_up_compact_kernel<4><<<dim3((MINTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.latent, MINTER, cfg.top_k,
                        cfg.expert_clamp);
                    moe_b17_down_compact_kernel<4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, MINTER, cfg.latent);
                } else {
                    moe_b17_up_compact_ep_kernel<4><<<dim3((MINTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.ep_local_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.latent, MINTER, cfg.top_k,
                        cfg.expert_clamp);
                    moe_b17_down_compact_ep_kernel<4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.ep_local_ids->p, pf.moe_act->p, pf.moe_slots->p, MINTER, cfg.latent);
                }
                moe_combine_partial_batch_kernel<<<T, 256, 0, stream>>>(
                    pf.moe_slots->p, nullptr, ids_ptr, pf.moe_weights->p,
                    pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale);
                const size_t n_ep = size_t(T) * cfg.latent;
                if (tp2_shexp) {
                    run_shexp_local();
                    shexp_done_pre_ep = true;
                    ep2_exchange_decode(pf.moe_mixed->p, n_ep, pf.moe_ids->p, total_slots,
                                            (l << 4U) | 4U, pf.shexp_out->p, size_t(T) * cfg.hidden);
                } else {
                    ep2_exchange_decode(pf.moe_mixed->p, n_ep, pf.moe_ids->p, total_slots,
                                            (l << 4U) | 4U);
                }
                rmsnorm_rows_inplace_kernel<<<T, 256, 0, stream>>>(
                    pf.moe_mixed->p, store.f32(p + "ffn_routed_norm.weight"), cfg.latent, cfg.rms_eps);
                prof_dec_mark(&dec_prof.moe_comb_ms);
            } else
#endif
            {
#ifdef __HIPCC__
            if (T >= 2 && T <= 4 && total_slots <= 64U) {
                moe_dedup_slots_kernel<<<1, 64, 0, stream>>>(
                    pf.moe_ids->p, total_slots, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
                if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                    moe_mxfp4_soa_up_compact_dedup_kernel<4, 4><<<dim3((INTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_z->p, pf.moe_act->p, cfg.experts, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                } else {
                    moe_b17_up_compact_dedup_kernel<4, 4><<<dim3((INTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_z->p, pf.moe_act->p, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                }
                if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                    moe_mxfp4_soa_down_compact_dedup_kernel<4, 4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                } else {
                    moe_b17_down_compact_dedup_kernel<4, 4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, INTER, cfg.latent);
                }
            } else if ((multislot && T >= 2U && T <= 8U && total_slots <= 128U) ||
                       hip_ms_moe_q8_1) {
                const bool use_moe_q8_1 = moe_q8_1_enabled();
                if (use_moe_q8_1 &&
                    (cfg.latent & 63U) == 0U && (INTER & 63U) == 0U) {
                    namespace q8 = strix::moe_core::q8_1;
                    const bool full_batch = T <= 64U && total_slots <= 640U;
                    const unsigned capacity = full_batch ? T : 16U;
                    const unsigned max_slots = capacity * cfg.top_k;
                    const size_t qz_bytes = size_t(capacity) * cfg.latent;
                    const size_t sz_bytes = size_t(capacity) * (cfg.latent >> 6) * sizeof(float);
                    const size_t qact_bytes = size_t(max_slots) * INTER;
                    const size_t sact_bytes = size_t(max_slots) * (INTER >> 6) * sizeof(float);
                    const size_t need_bytes = std::max(qz_bytes + sz_bytes, qact_bytes + sact_bytes);
                    if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need_bytes) {
                        pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>((need_bytes + 1U) / 2U);
                    }
                    auto *q_buf = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
                    auto *sz_buf = reinterpret_cast<float *>(q_buf + qz_bytes);
                    auto *sact_buf = reinterpret_cast<float *>(q_buf + qact_bytes);
                    auto launch = [&](auto words, unsigned off, unsigned tc) {
                        constexpr int MW = decltype(words)::value;
                        const unsigned slot_count = tc * cfg.top_k;
                        const unsigned dedup_grid_y = std::min(slot_count, 16U);
                        const unsigned *ids_p = pf.moe_ids->p + size_t(off) * cfg.top_k;
                        const float *z_p = pf.moe_z->p + size_t(off) * cfg.latent;
                        float *act_p = pf.moe_act->p + size_t(off) * cfg.top_k * INTER;
                        float *slots_p = pf.moe_slots->p + size_t(off) * cfg.top_k * cfg.latent;
                        // Select the mask producer and all consumers together, before chunking.
                        const bool narrow = T <= 8U && total_slots <= 128U;
                        if (narrow) {
                            strix::hip::core::nano_slot::moe_dedup_slots128_kernel<<<1, 128, 0, stream>>>(
                                ids_p, slot_count, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
                        } else {
                            q8::launch_moe_dedup_slots256_q8_1<MW>(
                                ids_p, slot_count, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p, stream);
                        }
                        q8::launch_quantize_moe_act_q8_1_g64(
                            z_p, q_buf, sz_buf, tc, cfg.latent, stream);
                        if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                            const auto project = narrow
                                ? q8::launch_moe_mxfp4_soa_up_dedup128_q8_1<16, 8>
                                : q8::launch_moe_mxfp4_soa_up_dedup256_q8_1_nolocal<8, 8, MW>;
                            project(
                                up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                                q_buf, sz_buf, act_p, cfg.experts, cfg.latent, INTER, cfg.top_k,
                                cfg.expert_clamp, dedup_grid_y, stream);
                        } else {
                            const auto project = narrow
                                ? q8::launch_moe_b17_up_dedup128_q8_1<16, 8>
                                : q8::launch_moe_b17_up_dedup256_q8_1_nolocal<8, 8, MW>;
                            project(
                                up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                                q_buf, sz_buf, act_p, cfg.latent, INTER, cfg.top_k,
                                cfg.expert_clamp, dedup_grid_y, stream, cfg.experts);
                        }
                        q8::launch_quantize_moe_act_q8_1_g64(
                            act_p, q_buf, sact_buf, slot_count, INTER, stream);
                        if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                            const auto project = narrow
                                ? q8::launch_moe_mxfp4_soa_down_dedup128_q8_1<16, 8>
                                : q8::launch_moe_mxfp4_soa_down_dedup256_q8_1_nolocal<8, 8, MW>;
                            project(
                                dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                                q_buf, sact_buf, slots_p, cfg.experts, INTER, cfg.latent,
                                dedup_grid_y, stream);
                        } else {
                            const auto project = narrow
                                ? q8::launch_moe_b17_down_dedup128_q8_1<16, 8>
                                : q8::launch_moe_b17_down_dedup256_q8_1_nolocal<8, 8, MW>;
                            project(
                                dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                                q_buf, sact_buf, slots_p, INTER, cfg.latent,
                                dedup_grid_y, stream, cfg.experts);
                        }
                    };
                    if (full_batch) {
                        if (total_slots <= 256U) launch(std::integral_constant<int, 4>{}, 0U, T);
                        else if (total_slots <= 384U) launch(std::integral_constant<int, 6>{}, 0U, T);
                        else launch(std::integral_constant<int, 10>{}, 0U, T);
                    } else {
                        for (unsigned off = 0U; off < T; off += 16U)
                            launch(std::integral_constant<int, 4>{}, off, std::min(16U, T - off));
                    }
                } else {
                    const unsigned dedup_grid_y = (total_slots < 16U) ? total_slots : 16U;
                    strix::hip::core::nano_slot::moe_dedup_slots128_kernel<<<1, 128, 0, stream>>>(
                        pf.moe_ids->p, total_slots, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
                    if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                        strix::hip::core::nano_slot::moe_mxfp4_soa_up_compact_dedup128_kernel<16, 8><<<dim3((INTER + 15) / 16, dedup_grid_y), 512, 0, stream>>>(
                            up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                            pf.moe_z->p, pf.moe_act->p, cfg.experts, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                    } else {
                        strix::hip::core::nano_slot::moe_b17_up_compact_dedup128_kernel<16, 8><<<dim3((INTER + 15) / 16, dedup_grid_y), 512, 0, stream>>>(
                            up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                            pf.moe_z->p, pf.moe_act->p, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                    }
                    if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                        strix::hip::core::nano_slot::moe_mxfp4_soa_down_compact_dedup128_kernel<16, 8><<<dim3((cfg.latent + 15) / 16, dedup_grid_y), 512, 0, stream>>>(
                            dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                            pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                    } else {
                        strix::hip::core::nano_slot::moe_b17_down_compact_dedup128_kernel<16, 8><<<dim3((cfg.latent + 15) / 16, dedup_grid_y), 512, 0, stream>>>(
                            dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                            pf.moe_act->p, pf.moe_slots->p, INTER, cfg.latent);
                    }
                }
            } else {
                if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                    moe_mxfp4_soa_up_compact_kernel<4><<<dim3((INTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.experts, cfg.latent, INTER, cfg.top_k,
                        cfg.expert_clamp);
                } else {
                    moe_b17_up_compact_kernel<4><<<dim3((INTER + 3) / 4, total_slots), 128, 0, stream>>>(
                        up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.latent, INTER, cfg.top_k,
                        cfg.expert_clamp);
                }
                if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                    moe_mxfp4_soa_down_compact_kernel<4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                } else {
                    moe_b17_down_compact_kernel<4><<<dim3((cfg.latent + 3) / 4, total_slots), 128, 0, stream>>>(
                        dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, INTER, cfg.latent);
                }
            }
#else
            const bool use_dedup = (T >= 2 && T <= 4 && total_slots <= 64U && cfg.experts <= 512U &&
                                    up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA &&
                                    cfg.latent == 768U && INTER == 4096U &&
                                    (moe_pair_bf16 ||
                                     store.req(p + "ffn_gate_inp.weight").dtype == GgmlType::IU4_G64_SOA ||
                                     store.req(p + "ffn_gate_inp.weight").dtype == GgmlType::Q8_0_SOA));
            const bool use_dedup128 = (T == 8U && total_slots <= 128U && cfg.experts <= 512U &&
                                       up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA &&
                                       cfg.latent == 768U && INTER == 4096U &&
                                       (moe_pair_bf16 ||
                                        store.req(p + "ffn_gate_inp.weight").dtype == GgmlType::IU4_G64_SOA ||
                                        store.req(p + "ffn_gate_inp.weight").dtype == GgmlType::Q8_0_SOA));
            const bool use_dedup256 = (T > 8U && cfg.top_k <= 16U && cfg.experts <= 512U &&
                                       up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA &&
                                       cfg.latent == 768U && INTER == 4096U);
            if (rot_lut_loaded && T <= 4U && l < rot_lut_layers.size() && rot_lut_layers[l].ready) {
                namespace hrl = strix::cuda::core::hybrid_rot_lut;
                const auto &rl = rot_lut_layers[l];
                hrl::DecodeDp4aArgs<hrl::DirectSlot> up_args{};
                up_args.arenas[0] = {rl.up_dev->p, rl.up_stride};
                up_args.lookup = hrl::DirectSlot{cfg.experts};
                up_args.fp32_x = pf.moe_z->p;
                up_args.experts = pf.moe_ids->p;
                up_args.out = pf.moe_act->p;
                up_args.out_rows = INTER;
                up_args.cols = cfg.latent;
                up_args.lane_shift = 2U;
                up_args.n_tokens = T;
                gpu::check(hrl::launch_decode_dp4a<275U, RotLutLinearEpilogue, hrl::DirectSlot, 4U, true>(
                    up_args, total_slots, stream));
                prof_dec_mark(&dec_prof.moe_b17_up_ms);
                hrl::DecodeDp4aArgs<hrl::DirectSlot> dn_args{};
                dn_args.arenas[0] = {rl.dn_dev->p, rl.dn_stride};
                dn_args.lookup = hrl::DirectSlot{cfg.experts};
                dn_args.fp32_x = pf.moe_act->p;
                dn_args.experts = pf.moe_ids->p;
                dn_args.out = pf.moe_slots->p;
                dn_args.out_rows = cfg.latent;
                dn_args.cols = INTER;
                dn_args.lane_shift = 2U;
                dn_args.n_tokens = T;
                gpu::check(hrl::launch_decode_dp4a<275U, RotLutLinearEpilogue, hrl::DirectSlot, 4U, true>(
                    dn_args, total_slots, stream));
                prof_dec_mark(&dec_prof.moe_b17_dn_ms);
            } else if (use_dedup) {
                moe_mxfp4_soa_up_sub4_dedup_ih2_kernel<64, 4><<<dim3((INTER + 63) / 64, total_slots), 256, 0, stream>>>(
                    up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                    pf.moe_z->p, pf.moe_act->p, cfg.experts, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                prof_dec_mark(&dec_prof.moe_b17_up_ms);
                moe_mxfp4_soa_down_sub16_dedup_ih2_kernel<16, 4><<<dim3((cfg.latent + 15) / 16, total_slots), 256, 0, stream>>>(
                    dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                    pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                prof_dec_mark(&dec_prof.moe_b17_dn_ms);
            } else if (use_dedup128) {
                moe_mxfp4_soa_up_sub4_dedup128_ih2_kernel<64, 8><<<dim3((INTER + 63) / 64, total_slots), 256, 0, stream>>>(
                    up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                    pf.moe_z->p, pf.moe_act->p, cfg.experts, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                prof_dec_mark(&dec_prof.moe_b17_up_ms);
                if (env_w2_sparsity_stats_enabled() && d_w2_stats) {
                    moe_w2_sparsity_stats_kernel<<<total_slots, 256, 0, stream>>>(
                        pf.moe_act->p, INTER, d_w2_stats->p);
                    moe_w2_dedup128_sparsity_stats_kernel<<<total_slots, 256, 0, stream>>>(
                        pf.d_uniq_mask->p, pf.d_uniq_count->p, pf.moe_act->p, INTER, d_w2_stats->p);
                }
                const unsigned dn_smem = 8U * 128U * 17U * unsigned(sizeof(__half2));
                if (env_w2_skip_zero_enabled()) {
                    ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup128_ih2_skip_kernel<64, 8>, dn_smem);
                    moe_mxfp4_soa_down_sub16_dedup128_ih2_skip_kernel<64, 8><<<dim3((cfg.latent + 63) / 64, total_slots), 1024, dn_smem, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                } else {
                    ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel<64, 8>, dn_smem);
                    moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel<64, 8><<<dim3((cfg.latent + 63) / 64, total_slots), 1024, dn_smem, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                }
                prof_dec_mark(&dec_prof.moe_b17_dn_ms);
            } else if (use_dedup256) {
                const unsigned dn_smem = 8U * 128U * 17U * unsigned(sizeof(__half2));
                const auto launch = [&](auto width, unsigned off, unsigned tc) {
                    constexpr int words = decltype(width)::value;
                    ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup256_ih2_kernel<64, 8, words>, dn_smem);
                    const unsigned cs = tc * cfg.top_k;
                    moe_build_uniq_kernel<words><<<1, 256, 0, stream>>>(
                        pf.moe_ids->p + size_t(off) * cfg.top_k, cs,
                        pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
                    moe_mxfp4_soa_up_sub4_dedup256_ih2_kernel<64, 8, words><<<dim3((INTER + 63) / 64, cs), 256, 0, stream>>>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_z->p + size_t(off) * cfg.latent, pf.moe_act->p + size_t(off) * cfg.top_k * INTER,
                        cfg.experts, cfg.latent, INTER, cfg.top_k, cfg.expert_clamp);
                    prof_dec_mark(&dec_prof.moe_b17_up_ms);
                    moe_mxfp4_soa_down_sub16_dedup256_ih2_kernel<64, 8, words><<<dim3((cfg.latent + 63) / 64, cs), 1024, dn_smem, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p + size_t(off) * cfg.top_k * INTER, pf.moe_slots->p + size_t(off) * cfg.top_k * cfg.latent,
                        cfg.experts, INTER, cfg.latent);
                    prof_dec_mark(&dec_prof.moe_b17_dn_ms);
                };
                if (cfg.top_k <= 10U && total_slots <= 640U) {
                    if (total_slots <= 256U) launch(std::integral_constant<int, 4>{}, 0U, T);
                    else if (total_slots <= 384U) launch(std::integral_constant<int, 6>{}, 0U, T);
                    else launch(std::integral_constant<int, 10>{}, 0U, T);
                } else {
                    for (unsigned off = 0U; off < T; off += 16U)
                        launch(std::integral_constant<int, 4>{}, off, std::min(16U, T - off));
                }
            } else {
                if (up_exps.dtype == GgmlType::MXFP4_SOA && cfg.latent == 768U) {
                    moe_mxfp4_soa_up_sub4_ih2_kernel<64><<<dim3((INTER + 63) / 64, total_slots), 256, 0, stream>>>(
                        up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.experts, cfg.latent, INTER,
                        cfg.expert_clamp, (T > 1) ? cfg.top_k : 0U);
                } else if (cfg.latent == 768U) {
                    moe_b17_up_sub4_ih2_kernel<64><<<dim3((INTER + 63) / 64, total_slots), 256, 0, stream>>>(
                        up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.latent, INTER, cfg.expert_clamp,
                        (T > 1) ? cfg.top_k : 0U);
                } else {
                    moe_b17_up_fast_kernel<8><<<dim3((INTER + 7) / 8, total_slots), 256, 0, stream>>>(
                        up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, cfg.latent, INTER, cfg.expert_clamp,
                        (T > 1) ? cfg.top_k : 0U);
                }
                prof_dec_mark(&dec_prof.moe_b17_up_ms);
                if (dn_exps.dtype == GgmlType::MXFP4_SOA && INTER == 4096U) {
                    if (env_w2_sparsity_stats_enabled() && d_w2_stats) {
                        moe_w2_sparsity_stats_kernel<<<total_slots, 256, 0, stream>>>(
                            pf.moe_act->p, INTER, d_w2_stats->p);
                    }
                    if (env_w2_skip_zero_enabled()) {
                        moe_mxfp4_soa_down_sub16_ih2_skip_kernel<16><<<dim3((cfg.latent + 15) / 16, total_slots), 256, 0, stream>>>(
                            dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                    } else {
                        moe_mxfp4_soa_down_sub16_ih2_kernel<16><<<dim3((cfg.latent + 15) / 16, total_slots), 256, 0, stream>>>(
                            dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, cfg.experts, INTER, cfg.latent);
                    }
                } else if (INTER == 4096U) {
                    moe_b17_down_sub16_ih2_kernel<16><<<dim3((cfg.latent + 15) / 16, total_slots), 256, 0, stream>>>(
                        dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, INTER, cfg.latent);
                } else {
                    moe_b17_down_fast_kernel<8><<<dim3((cfg.latent + 7) / 8, total_slots), 256, 0, stream>>>(
                        dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, INTER, cfg.latent);
                }
                prof_dec_mark(&dec_prof.moe_b17_dn_ms);
            }
#endif
            moe_combine_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.moe_slots->p, nullptr, pf.moe_weights->p, store.f32(p + "ffn_routed_norm.weight"),
                pf.moe_mixed->p, cfg.latent, cfg.top_k, cfg.expert_scale, cfg.rms_eps);
            prof_dec_mark(&dec_prof.moe_comb_ms);
            }
            if (dec_prof_active) {
                dec_prof.moe_b17_up_bytes += size_t(total_slots) * INTER * (cfg.latent >> 5) * 17U;
                dec_prof.moe_b17_dn_bytes += size_t(total_slots) * cfg.latent * (INTER >> 5) * 17U;
            }
        }

        prof_start();
        launch_matmat(p + "ffn_latent_up.weight", pf.moe_mixed->p, pf.moe_up->p, T, cfg.latent, cfg.hidden);
        prof_dec_mark(&dec_prof.moe_lat_up_ms);
        if (shexp_async_on_moe0) {
#if defined(STRIX_NANO_HAS_BLAS) && !defined(__HIPCC__)
            gpu::check(cudaEventRecord(cublas.moe_join_ev[0], cublas.moe_streams[0]));
            gpu::check(cudaStreamWaitEvent(stream, cublas.moe_join_ev[0], 0));
#endif
        } else if (!shexp_done_pre_ep) {
#ifdef __HIPCC__
        static const bool force_dense_bf16 = (strix::envcfg::lookup_unrecorded("STRIX_NANO_DENSE_BF16") != nullptr);
        static const bool use_dense_a4w4 = dense_iu4a4_enabled();
        const bool use_t8_q8_1 = t8_q8_1_enabled();
        const auto &su_t = store.req(p + "ffn_up_shexp.weight");
        const auto &sd_t = store.req(p + "ffn_down_shexp.weight");
        const unsigned SINTER = local_shexp_inter;
        if (!masked_decode_bm && !force_dense_bf16 && !use_dense_a4w4 && !(use_t8_q8_1 && T >= 8U && (T & 7U) == 0U) &&
            T >= 8U && (cfg.hidden % 128U) == 0U &&
            (SINTER % 128U) == 0U &&
            su_t.dtype == GgmlType::IU4_G64_SOA && sd_t.dtype == GgmlType::IU4_G64_SOA) {
            const size_t x_need = size_t(T) * cfg.hidden;
            const size_t h_need = size_t(T) * SINTER;
            if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < x_need)
                pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x_need);
            if (!pf.hip_x16_act || pf.hip_x16_act->n < h_need)
                pf.hip_x16_act = std::make_unique<gpu::Buffer<_Float16>>(h_need);
            flash_w4a16::enqueue_f32_to_x16(pf.x->p, pf.hip_x16_tmp->p, T, cfg.hidden, stream);
            const auto *su_b = static_cast<const std::uint8_t *>(su_t.dev->p);
            flash_w4a16::RmIu4View v_su{
                su_b, reinterpret_cast<const std::uint16_t *>(su_b + (size_t(SINTER) * cfg.hidden) / 2U),
                nullptr, nullptr, cfg.hidden, SINTER, SINTER, T, SINTER, 0U, 0U};
            flash_w4a16::enqueue_rm_iu4_x16_clamp_to_x16(
                v_su, pf.hip_x16_tmp->p, pf.hip_x16_act->p, stream, cfg.expert_clamp);
            const auto *sd_b = static_cast<const std::uint8_t *>(sd_t.dev->p);
            flash_w4a16::RmIu4View v_sd{
                sd_b, reinterpret_cast<const std::uint16_t *>(sd_b + (size_t(cfg.hidden) * SINTER) / 2U),
                nullptr, pf.shexp_out->p, SINTER, cfg.hidden, cfg.hidden, T, cfg.hidden, 0U, 0U};
            flash_w4a16::enqueue_rm_iu4_x16(v_sd, pf.hip_x16_act->p, stream, -1.0f);
        } else
#endif
        {
            launch_matmat(p + "ffn_up_shexp.weight", pf.x->p, pf.shexp_act->p, T, cfg.hidden, local_shexp_inter, cfg.expert_clamp);
            launch_matmat(p + "ffn_down_shexp.weight", pf.shexp_act->p, pf.shexp_out->p, T, local_shexp_inter, cfg.hidden);
        }
        }
        prof_dec_mark(&dec_prof.moe_shexp_ms);
        if (next_wr0 && next_gn0 && next_dst0) {
            hc_write_add_read_rmsnorm_pair_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_ffn_mix.weight"), store.f32(p + "hc_ffn_write.weight"),
                pf.moe_up->p, pf.shexp_out->p, next_wr0, next_gn0, next_dst0, next_wr1, next_gn1, next_dst1,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
        } else {
            hc_write_add_batch_kernel<<<dim3(hc_write_blocks(cfg.hidden, cfg.hc_count), T), 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_ffn_mix.weight"), store.f32(p + "hc_ffn_write.weight"),
                pf.moe_up->p, pf.shexp_out->p, cfg.hidden, cfg.hc_count);
        }
        pf_prof.moe_shexp_ms += prof_mark();
        prof_dec_mark(&dec_prof.hc_write_ms);
        if (dec_prof_active) {
            dec_prof.moe_lat_up_bytes += mat_bytes_of(p + "ffn_latent_up.weight");
            dec_prof.moe_shexp_bytes += mat_bytes_of(p + "ffn_up_shexp.weight") + mat_bytes_of(p + "ffn_down_shexp.weight");
        }
    }

    // Batched KV-only warmup for MTP drafter (blk.40 has NO recurrent GDP state, only attn_cache).
    // Replaces T-1 serial single-token draft_step calls with 1 batched projection.
    // Reuses pf.lanes (eh_cat + h_buf), pf.x, pf.x_bf16, pf.attn_k, pf.attn_v, pf.idx_k (zero extra VRAM).
    void warm_mtp_kv_batch(unsigned t_warm, const unsigned *d_tok_ids_next, const float *h_src,
                           const unsigned *d_pos0, bool h_first) {
        if (t_warm == 0 || !mtp_drafter) return;
        const std::string p = "blk." + std::to_string(mtp_drafter->layer_idx) + ".";
        const unsigned H = cfg.hidden;
        const auto *emb_p = reinterpret_cast<const std::uint16_t *>(store.req("token_embd.weight").dev->p);
        float *eh_cat = pf.lanes->p;
        float *h_buf = pf.lanes->p + size_t(t_warm) * (2U * H);
        mtp_concat_norm_batch_kernel<<<t_warm, 256, 0, stream>>>(
            emb_p, d_tok_ids_next, h_src,
            mtp_drafter->store.f32(p + "nextn.enorm.weight"),
            mtp_drafter->store.f32(p + "nextn.hnorm.weight"),
            eh_cat, H, cfg.rms_eps, h_first);
        launch_matmat_from(mtp_drafter->store, p + "nextn.eh_proj.weight", eh_cat, h_buf, t_warm, H * 2U, H);
        rmsnorm_batch_kernel<<<t_warm, 256, 0, stream>>>(
            h_buf, pf.x->p, mtp_drafter->store.f32(p + "attn_norm.weight"), H, cfg.rms_eps);
        bool x_cast = false;
#ifdef STRIX_NANO_HAS_BLAS
        if (t_warm > 8U) {
            const size_t n = size_t(t_warm) * H;
            f32_to_bf16_kernel<<<unsigned(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, stream>>>(
                pf.x->p, pf.x_bf16->p, n);
            x_cast = true;
        }
#endif
#ifdef __HIPCC__
        A4ReuseScope a4_mtp_scope(pf.hip_a4_cache, dense_iu4a4_enabled() && t_warm >= 16U);
        const bool a4_mtp_reuse = a4_mtp_scope.active;
#else
        const bool a4_mtp_reuse = false;
#endif
        launch_matmat_from(mtp_drafter->store, p + "attn_k.weight", pf.x->p, pf.attn_k->p, t_warm, H, cfg.head_dim, -1.f, false, a4_mtp_reuse);
        launch_matmat_from(mtp_drafter->store, p + "attn_v.weight", pf.x->p, pf.attn_v->p, t_warm, H, cfg.head_dim, -1.f, x_cast, a4_mtp_reuse, true);
        if (!skip_indexer) {
            launch_matmat_from(mtp_drafter->store, p + "indexer.attn_k.weight", pf.x->p, pf.idx_k->p, t_warm, H, cfg.idx_dim, -1.f, x_cast, a4_mtp_reuse, true);
            layernorm_batch_kernel<<<t_warm, 256, 0, stream>>>(
                pf.idx_k->p, pf.idx_k->p,
                mtp_drafter->store.f32(p + "indexer.k_norm.weight"),
                mtp_drafter->store.f32(p + "indexer.k_norm.bias"),
                cfg.idx_dim, cfg.ln_eps);
        }
        auto &ac = *mtp_drafter->attn_cache;
        attn_cache_append_batch_dev_kernel<<<t_warm, 96, 0, stream>>>(
            ac.kv.p, ac.kv_scales.p, ac.index.p, ac.index_scales.p,
            pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_pos0, ac.d,
            skip_indexer ? 0U : ac.m);
    }

    // Graph-safe batched forward using device pointer d_pos0 and token IDs already in pf.d_tok_ids->p.
    void forward_batch_device(unsigned T, const unsigned *d_pos0, bool save_gdp_snaps) {
        forward_batch_device_impl(T, d_pos0, save_gdp_snaps, false, false);
    }

    void forward_multislot_device(unsigned C, const unsigned *d_pos_per_slot) {
#ifdef __HIPCC__
        struct ResetWidth {
            unsigned &bm;
            ~ResetWidth() { bm = 0U; }
        } reset{masked_decode_bm};
        masked_decode_bm = t8_q8_1_enabled() ? masked_width(C) : 0U;
#endif
        forward_batch_device_impl(C, d_pos_per_slot, false, true, false);
    }
    void forward_multislot_verify2_device(unsigned C, const unsigned *d_pos_per_slot) {
        forward_batch_device_impl(C * 2U, d_pos_per_slot, false, true, true);
    }

    void embed_batch_device(unsigned T) {
        const auto &emb = store.req("token_embd.weight");
        embed_replicate_batch_kernel<<<T, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(emb.dev->p), pf.d_tok_ids->p, pf.lanes->p, T, cfg.hidden,
            cfg.hc_count);
        if (override_active && !embed_overrides.empty()) {
            const unsigned chunk_start = active_override_pos0;
            const unsigned chunk_end = chunk_start + T;
            for (const auto &ov : embed_overrides) {
                const unsigned ov_start = ov.prompt_pos;
                const unsigned ov_end = ov.prompt_pos + ov.count;
                const unsigned lo = std::max(ov_start, chunk_start);
                const unsigned hi = std::min(ov_end, chunk_end);
                if (lo >= hi || !ov.d_bf16_rows) continue;
                const unsigned local_pos = lo - chunk_start;
                const unsigned src_row = lo - ov_start;
                const unsigned n_rows = hi - lo;
                embed_replicate_batch_kernel<<<n_rows, 256, 0, stream>>>(
                    ov.d_bf16_rows + size_t(src_row) * cfg.hidden,
                    nullptr, pf.lanes->p, n_rows, cfg.hidden, cfg.hc_count, local_pos);
            }
        }
        prof_dec_mark(&dec_prof.embed_ms);
    }

    void head_norm_batch_device(unsigned T) {
        prof_start();
        if (mtp_drafter) {
            hc_read_batch_kernel<<<dim3((cfg.hidden + 255) / 256, T), 256, 0, stream>>>(
                pf.lanes->p, store.f32("hc_head_read.weight"), pf.h_raw_all->p, cfg.hidden, cfg.hc_count);
        }
        hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
            pf.lanes->p, store.f32("hc_head_read.weight"), store.f32("output_norm.weight"), pf.h_all->p,
            cfg.hidden, cfg.hc_count, cfg.rms_eps);
        gpu::check(STRIX_GN_API(MemcpyAsync)(x_buf.p, pf.h_all->p + size_t(T - 1) * cfg.hidden,
                                             cfg.hidden * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice),
                                             stream));
        pf_prof.head_ms += prof_mark();
        prof_dec_mark(&dec_prof.head_norm_ms);
    }

    // Resident per-layer forward step factored out of forward_batch_device_impl's layer loop.
    // Preserves exact fused cross-layer HC reads via skip_next_layer_hc and exact bits when
    // STRIX_NANO_PF_WINDOW_RING is off.
    void forward_layer_batch_device(unsigned l, unsigned T, const unsigned *d_pos0, bool save_gdp_snaps,
                                    bool multislot, bool multislot_verify2, bool &skip_next_layer_hc,
                                    bool local_full_width = false) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool has_moe = store.map.count(p + "ffn_up_exps.weight") != 0;
        const bool has_dense_ffn = store.map.count(p + "ffn_up.weight") != 0;
        const bool has_ffn = has_dense_ffn || has_moe;
        bool skip_attn_hc = false;
        bool skip_ffn_hc = false;
        static const bool no_hc_fuse = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_HC_FUSE") != nullptr);
        const bool has_attn_or_gdp = (gdp_state.count(l) != 0) || (attn_cache.count(l) != 0);
        if (skip_next_layer_hc) {
            skip_attn_hc = true;
            skip_next_layer_hc = false;
        } else if (!no_hc_fuse && has_moe && has_attn_or_gdp && store.map.count(p + "hc_moe_read.weight")) {
            hc_read_rmsnorm_pair_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p,
                store.f32(p + "hc_moe_read.weight"), store.f32(p + "ffn_pre_exp_norm.weight"), pf.shortcut->p,
                store.f32(p + "hc_attn_read.weight"), store.f32(p + "attn_norm.weight"), pf.x->p,
                cfg.hidden, cfg.hc_count, cfg.rms_eps);
            prof_dec_mark(&dec_prof.hc_read_ms);
            skip_attn_hc = true;
        } else if (has_moe && store.map.count(p + "hc_moe_read.weight")) {
            hc_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                pf.lanes->p, store.f32(p + "hc_moe_read.weight"), store.f32(p + "ffn_pre_exp_norm.weight"),
                pf.shortcut->p, cfg.hidden, cfg.hc_count, cfg.rms_eps);
            prof_dec_mark(&dec_prof.hc_read_ms);
        }
        const bool fuse_wr_rd = !no_hc_fuse && has_ffn && has_attn_or_gdp;
        const float *next_wr = fuse_wr_rd ? store.f32(p + "hc_ffn_read.weight") : nullptr;
        const float *next_gn = fuse_wr_rd ? store.f32(p + "ffn_norm.weight") : nullptr;
        float *next_dst = fuse_wr_rd ? pf.x->p : nullptr;
        if (fuse_wr_rd) skip_ffn_hc = true;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        const bool is_gdp_l = (gdp_state.count(l) != 0);
        const bool can_mixer_overlap = !local_full_width && can_mixer_overlap_layer(l, T) && has_moe && !has_dense_ffn && fuse_wr_rd;
        Ep2Hooks::SplitExchange mixer_split;
        std::function<void()> finish_mixer_cb;
        if (can_mixer_overlap) {
            static const bool force_bf16_moe_ep = (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_BF16") != nullptr);
            if (force_bf16_moe_ep)
                throw std::runtime_error("STRIX_NANO_MOE_BF16 is not supported with --ep2-world 2");
            if (is_gdp_l)
                gdp_block_batch(l, T, save_gdp_snaps, skip_attn_hc, next_wr, next_gn, next_dst, multislot, multislot_verify2, true);
            else
                attn_block_batch(l, T, d_pos0, skip_attn_hc, next_wr, next_gn, next_dst, multislot, multislot_verify2, true);
            // Pre-size hip_x16_tmp before first split.start() so routed MoE cannot reallocate mid-flight.
            const size_t x16_need = size_t(T) * cfg.hidden;
            if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n < x16_need)
                pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>(x16_need);
            const unsigned n_ep_mix = T * cfg.hidden;
            const unsigned mix_tag = (l << 4U) | (is_gdp_l ? 1U : 2U);
            mixer_split = ep2_start_i8_prefill_split(pf.y->p, n_ep_mix, mix_tag, next_ep_bytes(l, T, 0));
            if (mixer_split) {
                finish_mixer_cb = [this, p, T, n_ep_mix, next_wr, next_gn, next_dst, is_gdp_l]() {
                    ep2_finish_i8_prefill_sum(pf.y->p, n_ep_mix);
                    const auto su_it = store.map.find(p + "ffn_up_shexp.weight");
                    const auto sd_it = store.map.find(p + "ffn_down_shexp.weight");
                    _Float16 *fp16_dst = (hc_f16_out_enabled() && T >= 16U && next_dst == pf.x->p &&
                                          (cfg.hidden & 63U) == 0U &&
                                          su_it != store.map.end() && su_it->second.dtype == GgmlType::IU4_G64_SOA &&
                                          sd_it != store.map.end() && sd_it->second.dtype == GgmlType::IU4_G64_SOA &&
                                          pf.hip_x16_tmp && pf.hip_x16_tmp->n >= size_t(T) * cfg.hidden)
                                             ? pf.hip_x16_tmp->p
                                             : nullptr;
                    hc_write_add_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                        pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                        pf.y->p, next_wr, next_gn, next_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps, fp16_dst);
                    if (is_gdp_l) pf_prof.gdp_out_ms += prof_mark();
                    else pf_prof.attn_out_ms += prof_mark();
                };
            } else {
                ep2_exchange_i8_prefill(pf.y->p, n_ep_mix, mix_tag, next_ep_bytes(l, T, 0));
                hc_write_add_read_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(
                    pf.lanes->p, store.f32(p + "hc_attn_mix.weight"), store.f32(p + "hc_attn_write.weight"),
                    pf.y->p, next_wr, next_gn, next_dst, cfg.hidden, cfg.hc_count, cfg.rms_eps);
                if (is_gdp_l) pf_prof.gdp_out_ms += prof_mark();
                else pf_prof.attn_out_ms += prof_mark();
            }
        } else
#endif
        if (gdp_state.count(l)) gdp_block_batch(l, T, save_gdp_snaps, skip_attn_hc, next_wr, next_gn, next_dst, multislot, multislot_verify2, false, local_full_width);
        else if (attn_cache.count(l)) attn_block_batch(l, T, d_pos0, skip_attn_hc, next_wr, next_gn, next_dst, multislot, multislot_verify2, false, local_full_width);

        // Fuse end-of-layer hc_write_add with next layer's hc_read_rmsnorm (pair if next is MoE!)
        const float *nwr0 = nullptr, *ngn0 = nullptr, *nwr1 = nullptr, *ngn1 = nullptr;
        float *ndst0 = nullptr, *ndst1 = nullptr;
        if (!no_hc_fuse && has_ffn && (l + 1U) < cfg.n_layers) {
            const std::string np = "blk." + std::to_string(l + 1U) + ".";
            const bool n_moe = (store.map.count(np + "ffn_up_exps.weight") != 0) && (store.map.count(np + "hc_moe_read.weight") != 0);
            const bool n_attn = (gdp_state.count(l + 1U) != 0) || (attn_cache.count(l + 1U) != 0);
            if (n_attn) {
                nwr0 = store.f32(np + "hc_attn_read.weight");
                ngn0 = store.f32(np + "attn_norm.weight");
                ndst0 = pf.x->p;
                if (n_moe) {
                    nwr1 = store.f32(np + "hc_moe_read.weight");
                    ngn1 = store.f32(np + "ffn_pre_exp_norm.weight");
                    ndst1 = pf.shortcut->p;
                }
                skip_next_layer_hc = true;
            }
        }
        if (has_dense_ffn) dense_ffn_batch(l, T, skip_ffn_hc, nwr0, ngn0, ndst0, nwr1, ngn1, ndst1, local_full_width);
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        else if (has_moe && mixer_split) {
            moe_ffn_batch(l, T, skip_ffn_hc, nwr0, ngn0, ndst0, nwr1, ngn1, ndst1, &mixer_split, &finish_mixer_cb, local_full_width, multislot);
            if (!mixer_split.is_done || !mixer_split.is_done())
                throw std::logic_error("split_allreduce: mixer split exchange did not finish inside moe_ffn_batch");
        }
        else if (has_moe) moe_ffn_batch(l, T, skip_ffn_hc, nwr0, ngn0, ndst0, nwr1, ngn1, ndst1, nullptr, nullptr, local_full_width, multislot);
#else
        else if (has_moe) moe_ffn_batch(l, T, skip_ffn_hc, nwr0, ngn0, ndst0, nwr1, ngn1, ndst1, local_full_width, multislot);
#endif
    }

    // -----------------------------------------------------------------------
    // Window-ring state handoff helpers (strix::pair::ring::Ops contract)
    // -----------------------------------------------------------------------
    // Reset all GDP recurrent state (S + conv history) to zero on `stream`.
    // Required on rank 0 before `window_ring::prefill`, because window 0 never calls `load`.
    void reset_recurrent_state() {
        for (auto &[l, st] : gdp_state) {
            (void)l;
            gpu::check(STRIX_GN_API(MemsetAsync)(st->memory.p, 0, st->memory.n * sizeof(float), stream));
            gpu::check(STRIX_GN_API(MemsetAsync)(st->history.p, 0, st->history.n * sizeof(float), stream));
        }
        gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
    }

    // Byte size of layer `l`'s wavefront handoff for window [win_start, win_start + win_rows).
    // GDP layers: full fixed-size FP32 S + conv history (independent of win_rows).
    // Attention layers: E4M3 KV rows + scales + (if enabled) index rows + scales for the window.
    [[nodiscard]] std::size_t layer_state_bytes(unsigned l, unsigned win_start, unsigned win_rows) const {
        if (auto it = gdp_state.find(l); it != gdp_state.end()) {
            const auto &st = *it->second;
            return (st.memory.n + st.history.n) * sizeof(float);
        }
        if (auto it = attn_cache.find(l); it != attn_cache.end()) {
            const auto &ac = *it->second;
            if (std::size_t(win_start) + std::size_t(win_rows) > std::size_t(ac.capacity))
                throw std::out_of_range("layer_state_bytes: attention window exceeds cache capacity");
            const std::size_t d_groups = (ac.d + 127U) >> 7U;
            const std::size_t m_groups = (ac.m + 127U) >> 7U;
            std::size_t total = std::size_t(win_rows) * 2U * ac.d;
            total += std::size_t(win_rows) * 2U * d_groups * sizeof(float);
            if (ac.m > 0U) {
                total += std::size_t(win_rows) * ac.m;
                total += std::size_t(win_rows) * m_groups * sizeof(float);
            }
            return total;
        }
        return 0U;
    }

    // Synchronously copy layer `l`'s post-window handoff bytes into `out` before returning.
    void export_layer_state(unsigned l, unsigned win_start, unsigned win_rows, std::span<std::byte> out) {
        const std::size_t want = layer_state_bytes(l, win_start, win_rows);
        if (out.size() != want)
            throw std::invalid_argument("export_layer_state: buffer size mismatch");
        if (want == 0U) return;
        std::byte *dst = out.data();
        if (auto it = gdp_state.find(l); it != gdp_state.end()) {
            const auto &st = *it->second;
            const std::size_t mem_b = st.memory.n * sizeof(float);
            const std::size_t hist_b = st.history.n * sizeof(float);
            gpu::check(STRIX_GN_API(MemcpyAsync)(dst, st.memory.p, mem_b, STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(dst + mem_b, st.history.p, hist_b, STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            return;
        }
        if (auto it = attn_cache.find(l); it != attn_cache.end()) {
            const auto &ac = *it->second;
            const std::size_t d_groups = (ac.d + 127U) >> 7U;
            const std::size_t m_groups = (ac.m + 127U) >> 7U;
            const std::size_t kv_off = std::size_t(win_start) * 2U * ac.d;
            const std::size_t kv_b = std::size_t(win_rows) * 2U * ac.d;
            const std::size_t kv_sc_off = std::size_t(win_start) * 2U * d_groups;
            const std::size_t kv_sc_b = std::size_t(win_rows) * 2U * d_groups * sizeof(float);
            gpu::check(STRIX_GN_API(MemcpyAsync)(dst, ac.kv.p + kv_off, kv_b, STRIX_GN_API(MemcpyDeviceToHost), stream));
            dst += kv_b;
            gpu::check(STRIX_GN_API(MemcpyAsync)(dst, ac.kv_scales.p + kv_sc_off, kv_sc_b, STRIX_GN_API(MemcpyDeviceToHost), stream));
            dst += kv_sc_b;
            if (ac.m > 0U) {
                const std::size_t idx_off = std::size_t(win_start) * ac.m;
                const std::size_t idx_b = std::size_t(win_rows) * ac.m;
                const std::size_t idx_sc_off = std::size_t(win_start) * m_groups;
                const std::size_t idx_sc_b = std::size_t(win_rows) * m_groups * sizeof(float);
                gpu::check(STRIX_GN_API(MemcpyAsync)(dst, ac.index.p + idx_off, idx_b, STRIX_GN_API(MemcpyDeviceToHost), stream));
                dst += idx_b;
                gpu::check(STRIX_GN_API(MemcpyAsync)(dst, ac.index_scales.p + idx_sc_off, idx_sc_b, STRIX_GN_API(MemcpyDeviceToHost), stream));
            }
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        }
    }

    // Synchronously restore layer `l`'s handoff bytes from `in` before returning.
    // For GDP layers, overwrites the ENTIRE S + conv history (clearing stale state from window k-2).
    void import_layer_state(unsigned l, unsigned win_start, unsigned win_rows, std::span<const std::byte> in) {
        const std::size_t want = layer_state_bytes(l, win_start, win_rows);
        if (in.size() != want)
            throw std::invalid_argument("import_layer_state: buffer size mismatch");
        if (want == 0U) return;
        const std::byte *src = in.data();
        if (auto it = gdp_state.find(l); it != gdp_state.end()) {
            auto &st = *it->second;
            const std::size_t mem_b = st.memory.n * sizeof(float);
            const std::size_t hist_b = st.history.n * sizeof(float);
            gpu::check(STRIX_GN_API(MemcpyAsync)(st.memory.p, src, mem_b, STRIX_GN_API(MemcpyHostToDevice), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(st.history.p, src + mem_b, hist_b, STRIX_GN_API(MemcpyHostToDevice), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            return;
        }
        if (auto it = attn_cache.find(l); it != attn_cache.end()) {
            auto &ac = *it->second;
            const std::size_t d_groups = (ac.d + 127U) >> 7U;
            const std::size_t m_groups = (ac.m + 127U) >> 7U;
            const std::size_t kv_off = std::size_t(win_start) * 2U * ac.d;
            const std::size_t kv_b = std::size_t(win_rows) * 2U * ac.d;
            const std::size_t kv_sc_off = std::size_t(win_start) * 2U * d_groups;
            const std::size_t kv_sc_b = std::size_t(win_rows) * 2U * d_groups * sizeof(float);
            gpu::check(STRIX_GN_API(MemcpyAsync)(ac.kv.p + kv_off, src, kv_b, STRIX_GN_API(MemcpyHostToDevice), stream));
            src += kv_b;
            gpu::check(STRIX_GN_API(MemcpyAsync)(ac.kv_scales.p + kv_sc_off, src, kv_sc_b, STRIX_GN_API(MemcpyHostToDevice), stream));
            src += kv_sc_b;
            if (ac.m > 0U) {
                const std::size_t idx_off = std::size_t(win_start) * ac.m;
                const std::size_t idx_b = std::size_t(win_rows) * ac.m;
                const std::size_t idx_sc_off = std::size_t(win_start) * m_groups;
                const std::size_t idx_sc_b = std::size_t(win_rows) * m_groups * sizeof(float);
                gpu::check(STRIX_GN_API(MemcpyAsync)(ac.index.p + idx_off, src, idx_b, STRIX_GN_API(MemcpyHostToDevice), stream));
                src += idx_b;
                gpu::check(STRIX_GN_API(MemcpyAsync)(ac.index_scales.p + idx_sc_off, src, idx_sc_b, STRIX_GN_API(MemcpyHostToDevice), stream));
            }
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        }
    }

    // Convenience overloads using std::vector<uint8_t> for callers outside window_ring::Ops.
    void export_layer_state(unsigned l, unsigned win_start, unsigned win_rows, std::vector<std::uint8_t> &out) {
        out.resize(layer_state_bytes(l, win_start, win_rows));
        export_layer_state(l, win_start, win_rows, std::as_writable_bytes(std::span(out)));
    }
    void import_layer_state(unsigned l, unsigned win_start, unsigned win_rows, const std::vector<std::uint8_t> &in) {
        import_layer_state(l, win_start, win_rows, std::as_bytes(std::span(in)));
    }

    [[nodiscard]] bool has_full_width_weights() const noexcept {
        return !tp2_shexp && !tp2_dense && !tp2_gdp && !tp2_attn && !tp2_moe &&
               local_gdp_heads == cfg.gdp_heads && local_attn_heads == cfg.attn_heads &&
               local_shexp_inter == 4096U && local_dinter == 12288U &&
               (ep_world <= 1U || ep_exp_count == cfg.experts);
    }

#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    // Opt-in wavefront prefill binding over strix::pair::ring::prefill + LinkMux.
    // Requires full-width weights resident on both ranks (enabled automatically by window_ring_mode).
    strix::pair::ring::Stats prefill_window_ring(const std::vector<unsigned> &prompt, unsigned window_width,
                                                 std::uint64_t identity) {
        namespace layers = strix::pair::layers;
        namespace ring = strix::pair::ring;
        if (ep_world != 2U)
            throw std::runtime_error("STRIX_NANO_PF_WINDOW_RING=1 requires --ep2-world 2");
        if (!has_full_width_weights()) {
            std::ostringstream oss;
            oss << "STRIX_NANO_PF_WINDOW_RING=1 refused: full-width weights are not resident on rank "
                << ep_rank << " (active slices:"
                << (tp2_shexp ? " tp2_shexp" : "")
                << (tp2_dense ? " tp2_dense" : "")
                << (tp2_gdp ? " tp2_gdp" : "")
                << (tp2_attn ? " tp2_attn" : "")
                << (tp2_moe ? " tp2_moe" : "")
                << ", ep_exp_count=" << ep_exp_count << "/" << cfg.experts << ").";
            throw std::runtime_error(oss.str());
        }
        if (!ep_hooks.host_send || !ep_hooks.host_receive || !ep_hooks.host_abort)
            throw std::runtime_error("STRIX_NANO_PF_WINDOW_RING=1 requires Ep2Hooks host_send/host_receive/host_abort");
        if (!ring::admits(prompt.size(), window_width))
            throw std::runtime_error("STRIX_NANO_PF_WINDOW_RING=1 requires at least two windows of --prefill-chunk");

        // Precondition from window_ring.hpp: window 0 never calls load, so reset rank 0 recurrent state.
        reset_recurrent_state();

        const auto ws = layers::windows(prompt.size(), window_width);
        bool skip_next_layer_hc = false;
        unsigned ring_pos0 = 0U;  // Outlives async H2D copy inside ops.run.
        ring::Ops ops;
        ops.run = [&](std::size_t k, const layers::Window &w, std::uint32_t l) {
            (void)k;
            const auto t = static_cast<unsigned>(w.rows);
            if (l == 0U) {
                ring_pos0 = static_cast<unsigned>(w.start);
                gpu::check(STRIX_GN_API(MemcpyAsync)(pf.d_tok_ids->p, prompt.data() + w.start,
                                                     t * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice), stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(d_pos.p, &ring_pos0, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), stream));
                embed_batch_device(t);
                skip_next_layer_hc = false;
            }
            forward_layer_batch_device(l, t, d_pos.p, false, false, false, skip_next_layer_hc, /*local_full_width=*/true);
            if (l + 1U == cfg.n_layers) head_norm_batch_device(t);
            // Attribute GPU layer compute to ring::Stats::run_ms rather than save_ms.
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        };
        ops.bytes = [this](const layers::Window &w, std::uint32_t l) {
            return layer_state_bytes(l, static_cast<unsigned>(w.start), static_cast<unsigned>(w.rows));
        };
        ops.save = [this](const layers::Window &w, std::uint32_t l, std::span<std::byte> out) {
            export_layer_state(l, static_cast<unsigned>(w.start), static_cast<unsigned>(w.rows), out);
        };
        ops.load = [this](const layers::Window &w, std::uint32_t l, std::span<const std::byte> in) {
            import_layer_state(l, static_cast<unsigned>(w.start), static_cast<unsigned>(w.rows), in);
        };

        strix::pair::LinkMux mux(ep_hooks.host_send, ep_hooks.host_receive, ep_hooks.host_abort, 1U, std::size_t{16} << 20U);
        const ring::Link lk{[&mux](std::span<const std::byte> d) { mux.send(0U, d); },
                            [&mux](std::span<std::byte> d) { mux.receive(0U, d); },
                            [&mux](const std::string &why) { mux.abort(why); }};
        const auto st = ring::prefill(ws, cfg.n_layers, ep_rank, identity, lk, ops);
        mux.close();
        // Sync final anchor hidden row (x_buf) from the last window's owner to peer so
        // argmax_single_device scores the exact same position on both ranks.
        const std::size_t last_w = ws.size() - 1U;
        std::vector<float> anchor_h(cfg.hidden);
        if (ep_rank == ring::owner(last_w)) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(anchor_h.data(), x_buf.p,
                                                 anchor_h.size() * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            ep_hooks.host_send(std::as_bytes(std::span(anchor_h)));
        } else {
            ep_hooks.host_receive(std::as_writable_bytes(std::span(anchor_h)));
            gpu::check(STRIX_GN_API(MemcpyAsync)(x_buf.p, anchor_h.data(),
                                                 anchor_h.size() * sizeof(float),
                                                 STRIX_GN_API(MemcpyHostToDevice), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
        }
        return st;
    }
#endif

    void forward_batch_device_impl(unsigned T, const unsigned *d_pos0, bool save_gdp_snaps,
                                   bool multislot, bool multislot_verify2 = false) {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        const bool use_ep_graph = (ep_world > 1U && !window_ring_mode && use_graph && T >= 1U && T <= kEpMaxGraphT &&
                                   !multislot && !(profile_decode && dec_prof_active) && !capture_expert_stats);
        if (use_ep_graph) {
            auto &seq = ep_fwd_graphs[T][save_gdp_snaps ? 1 : 0];
            if (seq.captured && seq.d_pos0 == d_pos0) {
                gpu::check(hipGraphLaunch(seq.pre_graph.exec, stream));
                for (auto &ex : seq.exchanges) {
                    ep2_do_decode_join(ex->d_mixed, ex->n_floats, ex->d_ids, ex->n_ids,
                                       ex->tag, ex->d_mixed2, ex->n_floats2);
                    gpu::check(hipGraphLaunch(ex->post_graph.exec, stream));
                }
                return;
            }
            seq.reset();
            seq.d_pos0 = d_pos0;
            seq.capturing = true;
            seq.cur_graph = &seq.pre_graph;
            ep_active_seq = &seq;
            gpu::check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        }
#endif
        embed_batch_device(T);
        bool skip_next_layer_hc = false;
        for (unsigned l = 0; l < cfg.n_layers; ++l) {
            forward_layer_batch_device(l, T, d_pos0, save_gdp_snaps, multislot, multislot_verify2,
                                       skip_next_layer_hc, /*local_full_width=*/window_ring_mode);
        }
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (T > 8U && ep_world > 1U && !window_ring_mode && ep_hooks.has_direct && ep_hooks.direct_quiesce)
            ep_hooks.direct_quiesce(stream);
#endif
        head_norm_batch_device(T);
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (ep_active_seq && ep_active_seq->capturing) {
            DecodeGraph *g = ep_active_seq->cur_graph;
            gpu::check(hipStreamEndCapture(stream, &g->graph));
            gpu::check(hipGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0));
            g->captured = true;
            gpu::check(hipGraphLaunch(g->exec, stream));
            ep_active_seq->capturing = false;
            ep_active_seq->cur_graph = nullptr;
            ep_active_seq->captured = true;
            ep_active_seq = nullptr;
        }
#endif
    }

    void argmax_iu4_device(const Byte *w_iu4, const float *h_batch, unsigned M, unsigned *out_ids,
                           unsigned vocab_n = 0U, unsigned grid_blocks = 0U) {
#ifdef __HIPCC__
        if (M == 0U || M > argmax_batch_cap) {
            throw std::invalid_argument("argmax_iu4_device: unsupported batch width M=" + std::to_string(M) +
                                        " (expected 1.." + std::to_string(argmax_batch_cap) + ")");
        }
        const unsigned vn = vocab_n ? vocab_n : cfg.vocab;
        const unsigned gb = grid_blocks ? grid_blocks : argmax_blocks;
        gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
        if (masked_width(M) && cfg.hidden % 64U == 0U && gb == (vn + 7U) / 8U) {
            const auto tile = strix::core::plan_lm_head_tiles(M, {8, 16}).last;
            auto partial = [&](const auto *x, const float *scales) {
                if (tile.physical_bm == 16)
                    strix::core::lm_head_masked_argmax_partial<16><<<gb, 256, 0, stream>>>(
                        w_iu4, x, scales, d_batch_part_val.p, d_batch_part_id.p, bad_flag.p, cfg.hidden, vn, tile);
                else
                    strix::core::lm_head_masked_argmax_partial<8><<<gb, 256, 0, stream>>>(
                        w_iu4, x, scales, d_batch_part_val.p, d_batch_part_id.p, bad_flag.p, cfg.hidden, vn, tile);
            };
            if (t8_q8_1_enabled()) {
                auto [q, scales] = q8_scratch(M, cfg.hidden);
                const unsigned groups = M * (cfg.hidden >> 6);
                strix::core::act_q8_1::quantize_f32_to_q8_1_g64_kernel<<<(groups + 3U) / 4U, 128, 0, stream>>>(
                    h_batch, q, scales, M, cfg.hidden);
                partial(q, scales);
            } else {
                partial(h_batch, nullptr);
            }
            strix::core::lm_head_masked_argmax_final<<<M, 256, 0, stream>>>(
                d_batch_part_val.p, d_batch_part_id.p, gb, out_ids, d_batch_best_val.p);
            return;
        }
        for (unsigned off = 0U; off < M;) {
            const unsigned rem = M - off;
            const float *ho = h_batch + size_t(off) * cfg.hidden;
            float *pvo = d_batch_part_val.p + size_t(off) * gb;
            unsigned *pio = d_batch_part_id.p + size_t(off) * gb;
            if (rem >= 16U && t8_q8_1_enabled() && (cfg.hidden & 63U) == 0U) {
                const unsigned n_groups = cfg.hidden >> 6;
                const size_t q_bytes = size_t(16U) * cfg.hidden;
                const size_t s_elems = size_t(16U) * n_groups;
                const size_t need_bytes = q_bytes + s_elems * sizeof(float);
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need_bytes) {
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>((need_bytes + 1U) / 2U);
                }
                auto *q_buf = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
                auto *s_buf = reinterpret_cast<float *>(q_buf + q_bytes);
                const unsigned total_groups = 16U * n_groups;
                strix::core::act_q8_1::quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
                    ho, q_buf, s_buf, 16U, cfg.hidden);
                argmax_iu4_g64_soa_batch_q8_1_partial_kernel<8, 16><<<gb, 256, 0, stream>>>(
                    w_iu4, q_buf, s_buf, pvo, pio, bad_flag.p, cfg.hidden, vn);
                off += 16U;
            } else if (rem >= 8U) {
                const bool use_t8_q8_1 = t8_q8_1_enabled();
                if (use_t8_q8_1 && (cfg.hidden & 63U) == 0U) {
                    const unsigned n_groups = cfg.hidden >> 6;
                    const size_t q_bytes = size_t(8U) * cfg.hidden;
                    const size_t s_elems = size_t(8U) * n_groups;
                    const size_t need_bytes = q_bytes + s_elems * sizeof(float);
                    if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need_bytes) {
                        pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>((need_bytes + 1U) / 2U);
                    }
                    auto *q_buf = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
                    auto *s_buf = reinterpret_cast<float *>(q_buf + q_bytes);
                    const unsigned total_groups = 8U * n_groups;
                    strix::core::act_q8_1::quantize_f32_to_q8_1_g64_kernel<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(
                        ho, q_buf, s_buf, 8U, cfg.hidden);
                    argmax_iu4_g64_soa_batch_q8_1_partial_kernel<8, 8><<<gb, 256, 0, stream>>>(
                        w_iu4, q_buf, s_buf, pvo, pio, bad_flag.p, cfg.hidden, vn);
                } else {
                    argmax_iu4_g64_soa_batch_partial_kernel<8, 8><<<gb, 256, 0, stream>>>(
                        w_iu4, ho, pvo, pio, bad_flag.p, cfg.hidden, vn);
                }
                off += 8U;
            } else if (rem >= 6U) {
                argmax_iu4_g64_soa_batch_partial_kernel<8, 6><<<gb, 256, 0, stream>>>(
                    w_iu4, ho, pvo, pio, bad_flag.p, cfg.hidden, vn);
                off += 6U;
            } else if (rem >= 4U) {
                argmax_iu4_g64_soa_batch_partial_kernel<8, 4><<<gb, 256, 0, stream>>>(
                    w_iu4, ho, pvo, pio, bad_flag.p, cfg.hidden, vn);
                off += 4U;
            } else if (rem == 3U) {
                argmax_iu4_g64_soa_batch_partial_kernel<8, 3><<<gb, 256, 0, stream>>>(
                    w_iu4, ho, pvo, pio, bad_flag.p, cfg.hidden, vn);
                off += 3U;
            } else if (rem == 2U) {
                argmax_iu4_g64_soa_batch_partial_kernel<8, 2><<<gb, 256, 0, stream>>>(
                    w_iu4, ho, pvo, pio, bad_flag.p, cfg.hidden, vn);
                off += 2U;
            } else {
                argmax_iu4_g64_soa_batch_partial_kernel<8, 1><<<gb, 256, 0, stream>>>(
                    w_iu4, ho, pvo, pio, bad_flag.p, cfg.hidden, vn);
                off += 1U;
            }
        }
        argmax_batch_final_kernel<<<M, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p, gb,
                                                         out_ids, d_batch_best_val.p);
#else
        (void)w_iu4; (void)h_batch; (void)M; (void)out_ids; (void)vocab_n; (void)grid_blocks;
#endif
    }

    void argmax_draft_device(const float *h, unsigned *out_id) {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (ep_world > 1U && !window_ring_mode) {
            if (draft_shortlist_enabled) {
                if (draft_shortlist_replicated && draft_head_shortlist_iu4 && draft_shortlist_to_vocab &&
                    draft_shortlist_k > 0U) {
                    argmax_iu4_device(draft_head_shortlist_iu4->p, h, 1U, out_id, draft_shortlist_k, draft_shortlist_blocks);
                    map_shortlist_id_kernel<<<1, 1, 0, stream>>>(out_id, draft_shortlist_to_vocab->p);
                    return;
                }
                if (draft_head_shortlist_iu4 && draft_shortlist_to_vocab && draft_shortlist_k > 0U) {
                    argmax_iu4_device(draft_head_shortlist_iu4->p, h, 1U, out_id, draft_shortlist_k, draft_shortlist_blocks);
                    map_shortlist_id_kernel<<<1, 1, 0, stream>>>(out_id, draft_shortlist_to_vocab->p);
                    gpu::check(hipMemcpyAsync(ep_h_ids.data(), out_id, sizeof(unsigned), hipMemcpyDeviceToHost, stream));
                    gpu::check(hipMemcpyAsync(ep_h_vals.data(), d_batch_best_val.p, sizeof(float), hipMemcpyDeviceToHost, stream));
                    gpu::check(hipStreamSynchronize(stream));
                } else {
                    gpu::check(hipStreamSynchronize(stream));
                    ep_h_ids[0] = 0xFFFFFFFFU;
                    ep_h_vals[0] = -INFINITY;
                }
                ep_mapped_join.check();
                ep_hooks.exchange_argmax(ep_h_ids.data(), ep_h_vals.data(), 1U);
                gpu::check(hipMemcpyAsync(out_id, ep_h_ids.data(), sizeof(unsigned), hipMemcpyHostToDevice, stream));
                return;
            }
            argmax_single_device(h, out_id);
            return;
        }
#endif
#ifdef __HIPCC__
        if (draft_head_shortlist_iu4 && draft_shortlist_to_vocab && draft_shortlist_k > 0U) {
            argmax_iu4_device(draft_head_shortlist_iu4->p, h, 1U, out_id, draft_shortlist_k, draft_shortlist_blocks);
            map_shortlist_id_kernel<<<1, 1, 0, stream>>>(out_id, draft_shortlist_to_vocab->p);
            return;
        }
        if (draft_head_iu4) {
            argmax_iu4_device(draft_head_iu4->p, h, 1U, out_id);
            return;
        }
#else
        if (draft_head_shortlist_iu4 && draft_shortlist_to_vocab && draft_shortlist_k > 0U) {
            gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
            const unsigned h2_smem = iu4_h2_smem_bytes(1U, cfg.hidden);
            argmax_soa_batch_partial_cuda_kernel<true, 8, 1><<<draft_shortlist_blocks, 256, h2_smem, stream>>>(
                draft_head_shortlist_iu4->p, h, d_batch_part_val.p, d_batch_part_id.p, bad_flag.p,
                cfg.hidden, draft_shortlist_k);
            argmax_batch_final_kernel<<<1, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p,
                                                             draft_shortlist_blocks, out_id, d_batch_best_val.p);
            map_shortlist_id_kernel<<<1, 1, 0, stream>>>(out_id, draft_shortlist_to_vocab->p);
            return;
        }
        if (draft_head_iu4) {
            gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
            const unsigned h2_smem = iu4_h2_smem_bytes(1U, cfg.hidden);
            argmax_soa_batch_partial_cuda_kernel<true, 8, 1><<<soa_argmax_blocks, 256, h2_smem, stream>>>(
                draft_head_iu4->p, h, d_batch_part_val.p, d_batch_part_id.p, bad_flag.p, cfg.hidden, cfg.vocab);
            argmax_batch_final_kernel<<<1, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p, soa_argmax_blocks,
                                                             out_id, d_batch_best_val.p);
            return;
        }
#endif
        argmax_single_device(h, out_id);
    }

#ifndef __HIPCC__
    void argmax_soa_batch_device(const Byte *weights, bool is_iu4, const float *h_batch, unsigned M,
                                 unsigned rows, unsigned blocks, unsigned *out_ids) {
        if (M == 0U || M > argmax_batch_cap)
            throw std::invalid_argument("argmax_soa_batch_device: unsupported batch width M=" + std::to_string(M));
        gpu::check(cudaMemsetAsync(bad_flag.p, 0, sizeof(unsigned), stream));
        auto dispatch = [&](auto iu4_tag) {
            constexpr bool IU4 = decltype(iu4_tag)::value;
            unsigned off = 0U;
            auto launch = [&](auto bm_tag) {
                constexpr int BM = decltype(bm_tag)::value;
                const unsigned smem = IU4 ? iu4_h2_smem_bytes(BM, cfg.hidden) : 0U;
                // Keep the split if a wider IU4 tile would switch from half to float inputs.
                const unsigned min_m = BM == 8 && (!IU4 || smem != 0U) ? 5U : BM;
                if (M - off < min_m) return;
                if constexpr (IU4)
                    ensure_cuda_dyn_smem(argmax_soa_batch_partial_cuda_kernel<true, 8, BM>, smem);
                do {
                    const unsigned valid_m = std::min<unsigned>(BM, M - off);
                    const float *x = h_batch + size_t(off) * cfg.hidden;
                    if constexpr (BM == 8) {
                        // Pad only the final 5..7 rows so all SoA dot paths can read a full tile.
                        if (valid_m < BM) {
                            const size_t n = size_t(valid_m) * cfg.hidden;
                            gpu::check(cudaMemcpyAsync(d_argmax_tail.p, x, n * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, stream));
                            gpu::check(cudaMemsetAsync(d_argmax_tail.p + n, 0,
                                                       (BM - valid_m) * cfg.hidden * sizeof(float), stream));
                            x = d_argmax_tail.p;
                        }
                    }
                    const size_t part = size_t(off) * blocks;
                    argmax_soa_batch_partial_cuda_kernel<IU4, 8, BM><<<blocks, 256, smem, stream>>>(
                        weights, x, d_batch_part_val.p + part,
                        d_batch_part_id.p + part, bad_flag.p, cfg.hidden, rows, valid_m);
                    off += valid_m;
                } while (M - off >= min_m);
            };
            launch(std::integral_constant<int, 8>{});
            launch(std::integral_constant<int, 4>{});
            launch(std::integral_constant<int, 3>{});
            launch(std::integral_constant<int, 2>{});
            launch(std::integral_constant<int, 1>{});
        };
        if (is_iu4) dispatch(std::true_type{});
        else dispatch(std::false_type{});
        argmax_batch_final_kernel<<<M, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p, blocks,
                                                         out_ids, d_batch_best_val.p);
    }
#endif

    void argmax_batch_device(const float *h_batch, unsigned M) {
        if (M == 0U || M > argmax_batch_cap) {
            throw std::invalid_argument("argmax_batch_device: unsupported batch width M=" + std::to_string(M) +
                                        " (expected 1.." + std::to_string(argmax_batch_cap) + ")");
        }
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (ep_world > 1U && !window_ring_mode) {
            const auto &out_w = store.req("output.weight");
            if (use_iu4_head) {
                if (out_w.dtype != GgmlType::IU4_G64_SOA) {
                    throw std::invalid_argument("argmax_batch_device: use_iu4_head set but output.weight is not IU4_G64_SOA");
                }
                argmax_iu4_device(out_w.dev->p, h_batch, M, d_batch_best_id.p, ep_vocab_count, ep_argmax_blocks);
            } else {
                if (out_w.dtype != GgmlType::BF16) {
                    throw std::invalid_argument("argmax_batch_device: unsupported output.weight dtype for TP2 BF16 LM head path");
                }
                gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
                if (M <= 4U) {
                    argmax_bf16_batch_partial_kernel<8, 4><<<ep_argmax_blocks, 256, 0, stream>>>(
                        reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h_batch, d_batch_part_val.p,
                        d_batch_part_id.p, bad_flag.p, M, cfg.hidden, ep_vocab_count);
                } else {
                    for (unsigned off = 0; off < M; off += 8U) {
                        const unsigned chunk_m = std::min(8U, M - off);
                        argmax_bf16_batch_partial_kernel<8, 8><<<ep_argmax_blocks, 256, 0, stream>>>(
                            reinterpret_cast<const std::uint16_t *>(out_w.dev->p),
                            h_batch + size_t(off) * cfg.hidden,
                            d_batch_part_val.p + size_t(off) * ep_argmax_blocks,
                            d_batch_part_id.p + size_t(off) * ep_argmax_blocks,
                            bad_flag.p, chunk_m, cfg.hidden, ep_vocab_count);
                    }
                }
                argmax_batch_final_kernel<<<M, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p,
                                                                 ep_argmax_blocks, d_batch_best_id.p,
                                                                 d_batch_best_val.p);
            }
            if (ep_vocab_start > 0U)
                ep_add_offset_kernel<<<(M + 31U) / 32U, 32, 0, stream>>>(d_batch_best_id.p, M, ep_vocab_start);
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_ids.data(), d_batch_best_id.p, M * sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_vals.data(), d_batch_best_val.p, M * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            ep_mapped_join.check();
            ep_hooks.exchange_argmax(ep_h_ids.data(), ep_h_vals.data(), M);
            gpu::check(STRIX_GN_API(MemcpyAsync)(d_batch_best_id.p, ep_h_ids.data(), M * sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyHostToDevice), stream));
            return;
        }
#endif
#ifdef __HIPCC__
        if (use_iu4_head) {
            const auto &out_w = store.req("output.weight");
            if (out_w.dtype != GgmlType::IU4_G64_SOA) {
                throw std::invalid_argument("argmax_batch_device: use_iu4_head set but output.weight is not IU4_G64_SOA");
            }
            argmax_iu4_device(out_w.dev->p, h_batch, M, d_batch_best_id.p);
            return;
        }
        if (screened_head && screened_head->usable() && M <= screened_head->max_lanes) {
            gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
            gpu::check(screened_head->enqueue_lanes(h_batch, M, cfg.hidden, d_screen_replies->p, stream));
            extract_screened_reply_batch_kernel<<<(M + 31U) / 32U, 32, 0, stream>>>(
                d_screen_replies->p, M, d_batch_best_id.p, bad_flag.p);
            return;
        }
#endif
        const auto &out_w = store.req("output.weight");
#ifndef __HIPCC__
        if (out_w.dtype == GgmlType::IU4_G64_SOA || out_w.dtype == GgmlType::Q8_0_SOA) {
            argmax_soa_batch_device(out_w.dev->p, out_w.dtype == GgmlType::IU4_G64_SOA, h_batch, M,
                                    cfg.vocab, soa_argmax_blocks, d_batch_best_id.p);
            return;
        }
        if (screened_head && M <= 4U) {
            screened_head->enqueue(reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h_batch, M,
                                   d_batch_part_val.p, d_batch_part_id.p, bad_flag.p,
                                   d_batch_best_id.p, d_batch_best_val.p, stream);
            return;
        }
#endif
        if (out_w.dtype != GgmlType::BF16) {
            throw std::invalid_argument("argmax_batch_device: unsupported output.weight dtype for BF16 LM head path");
        }
        gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
        if (M <= 4U) {
            argmax_bf16_batch_partial_kernel<8, 4><<<argmax_blocks, 256, 0, stream>>>(
                reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h_batch, d_batch_part_val.p,
                d_batch_part_id.p, bad_flag.p, M, cfg.hidden, cfg.vocab);
        } else {
            for (unsigned off = 0; off < M; off += 8U) {
                const unsigned chunk_m = std::min(8U, M - off);
                argmax_bf16_batch_partial_kernel<8, 8><<<argmax_blocks, 256, 0, stream>>>(
                    reinterpret_cast<const std::uint16_t *>(out_w.dev->p),
                    h_batch + size_t(off) * cfg.hidden,
                    d_batch_part_val.p + size_t(off) * argmax_blocks,
                    d_batch_part_id.p + size_t(off) * argmax_blocks,
                    bad_flag.p, chunk_m, cfg.hidden, cfg.vocab);
            }
        }
        argmax_batch_final_kernel<<<M, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p, argmax_blocks,
                                                         d_batch_best_id.p, d_batch_best_val.p);
    }

    void argmax_single_device(const float *h, unsigned *out_id) {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        if (ep_world > 1U && !window_ring_mode) {
            const auto &out_w = store.req("output.weight");
            if (use_iu4_head) {
                if (out_w.dtype != GgmlType::IU4_G64_SOA) {
                    throw std::invalid_argument("argmax_single_device: use_iu4_head set but output.weight is not IU4_G64_SOA");
                }
                argmax_iu4_device(out_w.dev->p, h, 1U, out_id, ep_vocab_count, ep_argmax_blocks);
            } else {
                if (out_w.dtype != GgmlType::BF16) {
                    throw std::invalid_argument("argmax_single_device: unsupported output.weight dtype for TP2 BF16 LM head path");
                }
                gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
                argmax_bf16_batch_partial_kernel<8, 4><<<ep_argmax_blocks, 256, 0, stream>>>(
                    reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h, d_batch_part_val.p,
                    d_batch_part_id.p, bad_flag.p, 1, cfg.hidden, ep_vocab_count);
                argmax_batch_final_kernel<<<1, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p,
                                                                 ep_argmax_blocks, out_id, d_batch_best_val.p);
            }
            if (ep_vocab_start > 0U)
                ep_add_offset_kernel<<<1, 1, 0, stream>>>(out_id, 1U, ep_vocab_start);
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_ids.data(), out_id, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(ep_h_vals.data(), d_batch_best_val.p, sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToHost), stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(stream));
            ep_mapped_join.check();
            ep_hooks.exchange_argmax(ep_h_ids.data(), ep_h_vals.data(), 1U);
            gpu::check(STRIX_GN_API(MemcpyAsync)(out_id, ep_h_ids.data(), sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyHostToDevice), stream));
            prof_dec_mark(&dec_prof.output_head_ms);
            if (dec_prof_active) dec_prof.output_head_bytes += out_w.dev->n;
            return;
        }
#endif
#ifdef __HIPCC__
        if (use_iu4_head) {
            const auto &out_w = store.req("output.weight");
            if (out_w.dtype != GgmlType::IU4_G64_SOA) {
                throw std::invalid_argument("argmax_single_device: use_iu4_head set but output.weight is not IU4_G64_SOA");
            }
            argmax_iu4_device(out_w.dev->p, h, 1U, out_id);
            prof_dec_mark(&dec_prof.output_head_ms);
            if (dec_prof_active) dec_prof.output_head_bytes += out_w.dev->n;
            return;
        }
        if (screened_head && screened_head->usable()) {
            gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
            gpu::check(screened_head->enqueue(h, d_screen_replies->p, stream));
            extract_screened_reply_single_kernel<<<1, 1, 0, stream>>>(
                d_screen_replies->p, out_id, bad_flag.p);
            return;
        }
#endif
        const auto &out_w = store.req("output.weight");
#ifndef __HIPCC__
        if (out_w.dtype == GgmlType::IU4_G64_SOA || out_w.dtype == GgmlType::Q8_0_SOA) {
            gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
            if (out_w.dtype == GgmlType::IU4_G64_SOA) {
                const unsigned h2_smem = iu4_h2_smem_bytes(1U, cfg.hidden);
                argmax_soa_batch_partial_cuda_kernel<true, 8, 1><<<soa_argmax_blocks, 256, h2_smem, stream>>>(
                    out_w.dev->p, h, d_batch_part_val.p, d_batch_part_id.p, bad_flag.p, cfg.hidden, cfg.vocab);
            } else {
                argmax_soa_batch_partial_cuda_kernel<false, 8, 1><<<soa_argmax_blocks, 256, 0, stream>>>(
                    out_w.dev->p, h, d_batch_part_val.p, d_batch_part_id.p, bad_flag.p, cfg.hidden, cfg.vocab);
            }
            argmax_batch_final_kernel<<<1, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p, soa_argmax_blocks,
                                                             out_id, d_batch_best_val.p);
            prof_dec_mark(&dec_prof.output_head_ms);
            if (dec_prof_active) dec_prof.output_head_bytes += out_w.dev->n;
            return;
        }
        if (screened_head) {
            screened_head->enqueue(reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h, 1U,
                                   d_batch_part_val.p, d_batch_part_id.p, bad_flag.p,
                                   out_id, d_batch_best_val.p, stream);
            prof_dec_mark(&dec_prof.output_head_ms);
            if (dec_prof_active)
                dec_prof.output_head_bytes += size_t(cfg.vocab) * screened_head->row_bytes;
            return;
        }
#endif
        if (out_w.dtype != GgmlType::BF16) {
            throw std::invalid_argument("argmax_single_device: unsupported output.weight dtype for BF16 LM head path");
        }
        gpu::check(STRIX_GN_API(MemsetAsync)(bad_flag.p, 0, sizeof(unsigned), stream));
        argmax_bf16_batch_partial_kernel<8, 4><<<argmax_blocks, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t *>(out_w.dev->p), h, d_batch_part_val.p, d_batch_part_id.p,
            bad_flag.p, 1, cfg.hidden, cfg.vocab);
        argmax_batch_final_kernel<<<1, 256, 0, stream>>>(d_batch_part_val.p, d_batch_part_id.p, argmax_blocks,
                                                         out_id, d_batch_best_val.p);
        prof_dec_mark(&dec_prof.output_head_ms);
        if (dec_prof_active) dec_prof.output_head_bytes += out_w.dev->n;
    }

    // Entire MTP draft+verify round for fixed K in [1..5] (100% CUDA Graph capturable!)
    void mtp_round_body(unsigned K, bool h_first) {
        const auto *emb_p = reinterpret_cast<const std::uint16_t *>(store.req("token_embd.weight").dev->p);
        const float *prev_h_ptr = mtp_prev_h.p;
        for (unsigned k = 0; k < K; ++k) {
            const unsigned *tok_ptr = (k == 0) ? d_token_id.p : (d_draft_ids.p + (k - 1));
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
            if (ep_world > 1U) {
                auto &mg = ep_mtp_graphs[k];
                const bool use_mg = use_graph && !(profile_decode && dec_prof_active);
                auto emit_pre = [&]() {
                    mtp_inc_pos_kernel<<<1, 1, 0, stream>>>(d_pos.p, d_mtp_pos[k].p, k);
                    embed_replicate_device_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(
                        emb_p, tok_ptr, mtp_emb_buf.p, nullptr, cfg.hidden, 0);
                    mtp_drafter->draft_step_ep2_pre(mtp_emb_buf.p, prev_h_ptr, d_mtp_pos[k].p, stream,
                                                    h_first, skip_indexer);
                };
                if (use_mg) mg.pre_graph.launch(stream, emit_pre);
                else emit_pre();
                ep2_do_decode_join(mtp_drafter->moe_mixed.p, cfg.latent, mtp_drafter->moe_ids.p,
                                    cfg.top_k, kDraftJoin, nullptr, 0U);
                auto emit_post = [&]() {
                    mtp_drafter->draft_step_ep2_post(mtp_h_out.p, stream);
                    if (draft_shortlist_enabled && draft_head_shortlist_iu4 &&
                        draft_shortlist_to_vocab && draft_shortlist_k > 0U) {
                        argmax_iu4_device(draft_head_shortlist_iu4->p, mtp_h_out.p, 1U,
                                          d_draft_ids.p + k, draft_shortlist_k, draft_shortlist_blocks);
                        map_shortlist_id_kernel<<<1, 1, 0, stream>>>(d_draft_ids.p + k, draft_shortlist_to_vocab->p);
                    }
                };
                if (use_mg) mg.post_graph.launch(stream, emit_post);
                else emit_post();
                if (draft_shortlist_enabled) {
                    if (draft_shortlist_replicated) {
                        // Both ranks hold the exact same shortlist head and identical mtp_h_out -> 0 USB4 sync!
                    } else {
                        if (draft_head_shortlist_iu4 && draft_shortlist_to_vocab && draft_shortlist_k > 0U) {
                            gpu::check(hipMemcpyAsync(ep_h_ids.data(), d_draft_ids.p + k, sizeof(unsigned),
                                                      hipMemcpyDeviceToHost, stream));
                            gpu::check(hipMemcpyAsync(ep_h_vals.data(), d_batch_best_val.p, sizeof(float),
                                                      hipMemcpyDeviceToHost, stream));
                            gpu::check(hipStreamSynchronize(stream));
                        } else {
                            gpu::check(hipStreamSynchronize(stream));
                            ep_h_ids[0] = 0xFFFFFFFFU;
                            ep_h_vals[0] = -INFINITY;
                        }
                        ep_mapped_join.check();
                        ep_hooks.exchange_argmax(ep_h_ids.data(), ep_h_vals.data(), 1U);
                        gpu::check(hipMemcpyAsync(d_draft_ids.p + k, ep_h_ids.data(), sizeof(unsigned),
                                                  hipMemcpyHostToDevice, stream));
                    }
                } else {
                    argmax_single_device(mtp_h_out.p, d_draft_ids.p + k);
                }
                prof_dec_mark(&dec_prof.draft_head_ms);
                prev_h_ptr = mtp_h_out.p;
                continue;
            }
#endif
            // mpos = pos - 1 + k (computed on device from *d_pos!)
            mtp_inc_pos_kernel<<<1, 1, 0, stream>>>(d_pos.p, d_mtp_pos[k].p, k);
            embed_replicate_device_kernel<<<(cfg.hidden + 255) / 256, 256, 0, stream>>>(
                emb_p, tok_ptr, mtp_emb_buf.p, nullptr, cfg.hidden, 0);
            prof_dec_mark(&dec_prof.draft_other_ms);
            mtp_drafter->draft_step(mtp_emb_buf.p, prev_h_ptr, d_mtp_pos[k].p, mtp_h_out.p, stream, h_first,
                                    dec_prof_active ? [&]() { prof_dec_mark(&dec_prof.draft_dense_ms); } : std::function<void()>{},
                                    dec_prof_active ? [&]() { prof_dec_mark(&dec_prof.draft_moe_ms); } : std::function<void()>{},
                                    dec_prof_active ? [&]() { prof_dec_mark(&dec_prof.draft_other_ms); } : std::function<void()>{},
                                    skip_indexer);
            argmax_draft_device(mtp_h_out.p, d_draft_ids.p + k);
            prof_dec_mark(&dec_prof.draft_head_ms);
            prev_h_ptr = mtp_h_out.p;
        }
        // Build verify batch V = [next_id, draft[0..K-1]] at target pos = *d_pos + 1
        mtp_build_verify_ids_kernel<<<1, K + 1, 0, stream>>>(d_token_id.p, d_draft_ids.p, pf.d_tok_ids->p, K);
        mtp_inc_pos_kernel<<<1, 1, 0, stream>>>(d_pos.p, d_mtp_pos[5].p, 1U);
        prof_dec_mark(&dec_prof.draft_other_ms);
        forward_batch_device(K + 1, d_mtp_pos[5].p, true);
        argmax_batch_device(pf.h_all->p, K + 1);
        prof_dec_mark(&dec_prof.output_head_ms);
    }

    void argmax_draft_batch_device(const float *h_batch, unsigned M, unsigned *out_ids) {
#ifdef __HIPCC__
        const bool use_sl = (draft_head_shortlist_iu4 && draft_shortlist_to_vocab && draft_shortlist_k > 0U);
        if (use_sl) {
            argmax_iu4_device(draft_head_shortlist_iu4->p, h_batch, M, out_ids,
                              draft_shortlist_k, draft_shortlist_blocks);
            strix::hip::core::nano_slot::map_shortlist_ids_batch_kernel<<<1, M, 0, stream>>>(
                out_ids, draft_shortlist_to_vocab->p, M);
        } else if (draft_head_iu4) {
            argmax_iu4_device(draft_head_iu4->p, h_batch, M, out_ids);
        } else {
            const auto &ow = store.req("output.weight");
            if (ow.dtype == GgmlType::IU4_G64_SOA) {
                argmax_iu4_device(ow.dev->p, h_batch, M, out_ids);
            } else {
                throw std::runtime_error("argmax_draft_batch_device on HIP requires IU4 draft head or IU4 output.weight");
            }
        }
#else
        const bool use_sl = (draft_head_shortlist_iu4 && draft_shortlist_to_vocab && draft_shortlist_k > 0U);
        const Byte *w_ptr = use_sl ? draft_head_shortlist_iu4->p
                                   : (draft_head_iu4 ? draft_head_iu4->p : store.req("output.weight").dev->p);
        const unsigned rows = use_sl ? draft_shortlist_k : cfg.vocab;
        const unsigned blocks = use_sl ? draft_shortlist_blocks : soa_argmax_blocks;
        const bool is_iu4 = use_sl || (draft_head_iu4 != nullptr) ||
                            (store.req("output.weight").dtype == GgmlType::IU4_G64_SOA);
        argmax_soa_batch_device(w_ptr, is_iu4, h_batch, M, rows, blocks, out_ids);
        if (use_sl)
            map_shortlist_ids_batch_kernel<<<1, M, 0, stream>>>(out_ids, draft_shortlist_to_vocab->p, M);
#endif
    }

    void draft_step_multislot(unsigned C, const float *emb_b, const float *prev_h_b,
                              const unsigned *d_mtp_pos_per_slot, float *out_h_b, bool h_first) {
        const std::string p = "blk." + std::to_string(mtp_drafter->layer_idx) + ".";
        auto &ms = mtp_drafter->store;
        auto &mc = mtp_drafter->cfg;
        const unsigned H = cfg.hidden;
#ifdef __HIPCC__
        strix::hip::core::nano_slot::mtp_concat_norm_batch_kernel<<<C, 256, 0, stream>>>(
            emb_b, prev_h_b, ms.f32(p + "nextn.enorm.weight"), ms.f32(p + "nextn.hnorm.weight"),
            mtp_eh_cat_slots->p, H, mc.rms_eps, h_first);
        launch_matmat_from(ms, p + "nextn.eh_proj.weight", mtp_eh_cat_slots->p, pf.h_all->p, C, H * 2U, H);
        strix::hip::core::nano_slot::rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, pf.x->p, ms.f32(p + "attn_norm.weight"), H, mc.rms_eps);
        const unsigned rq = mc.attn_heads * mc.head_dim, rk = mc.head_dim, rv = mc.head_dim;
        const unsigned ri = skip_indexer ? 0U : mc.idx_dim;
        launch_matmat_from(ms, p + "attn_q.weight", pf.x->p, pf.attn_q->p, C, H, rq);
        launch_matmat_from(ms, p + "attn_k.weight", pf.x->p, pf.attn_k->p, C, H, rk, -1.f, false, false, true);
        launch_matmat_from(ms, p + "attn_v.weight", pf.x->p, pf.attn_v->p, C, H, rv, -1.f, false, false, true);
        if (!skip_indexer) launch_matmat_from(ms, p + "indexer.attn_k.weight", pf.x->p, pf.idx_k->p, C, H, ri, -1.f, false, false, true);
        if (!skip_indexer)
            layernorm_batch_kernel<<<C, 256, 0, stream>>>(
                pf.idx_k->p, pf.idx_k->p, ms.f32(p + "indexer.k_norm.weight"), ms.f32(p + "indexer.k_norm.bias"), ri, mc.ln_eps);
        auto &as = *mtp_drafter->attn_cache_slots;
        strix::hip::core::nano_slot::attn_cache_append_multislot_dev_kernel<<<C, 96, 0, stream>>>(
            as.kv.p, as.kv_scales.p, as.index.p, as.index_scales.p,
            pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_mtp_pos_per_slot, as.d,
            skip_indexer ? 0U : as.m,
            as.kv_stride, as.kv_sc_stride, as.idx_stride, as.idx_sc_stride);
        strix::hip::core::nano_slot::attn_decode_mqa_multislot_dev_kernel<<<dim3(mc.attn_heads, C), 256, as.d * sizeof(float), stream>>>(
            as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_mtp_pos_per_slot, mc.attn_heads, as.d,
            as.kv_stride, as.kv_sc_stride);
        launch_matmat_from(ms, p + "attn_output.weight", pf.attn_out->p, pf.y->p, C, rq, H);
        strix::hip::core::nano_slot::mtp_add2_batch_kernel<<<(C * H + 255U) / 256U, 256, 0, stream>>>(pf.h_all->p, pf.y->p, nullptr, C * H);
        strix::hip::core::nano_slot::rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, pf.shortcut->p, ms.f32(p + "ffn_pre_exp_norm.weight"), H, mc.rms_eps);
        strix::hip::core::nano_slot::rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, pf.x->p, ms.f32(p + "ffn_norm.weight"), H, mc.rms_eps);
        launch_matmat_from(ms, p + "ffn_gate_inp.weight", pf.shortcut->p, pf.moe_logits->p, C, H, mc.experts);
        launch_matmat_from(ms, p + "ffn_latent_down.weight", pf.shortcut->p, pf.moe_z->p, C, H, mc.latent, -1.f, false, false, true);
        const unsigned total_slots = C * mc.top_k;
        const auto &up_exps = ms.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = ms.req(p + "ffn_down_exps.weight");
        route_fast_batch_kernel<<<C, 32, 0, stream>>>(
            pf.moe_logits->p, ms.f32(p + "exp_probs_b.bias"), mc.experts, mc.top_k,
            pf.moe_ids->p, pf.moe_weights->p);
        if (C >= 2U && C <= 8U && total_slots <= 128U) {
            const unsigned dedup_grid_y = (total_slots < 16U) ? total_slots : 16U;
            strix::hip::core::nano_slot::moe_dedup_slots128_kernel<<<1, 128, 0, stream>>>(
                pf.moe_ids->p, total_slots, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
            const bool use_moe_q8_1 = moe_q8_1_enabled();
            if (use_moe_q8_1 && (mc.latent & 63U) == 0U) {
                const size_t qz_bytes = size_t(C) * mc.latent;
                const size_t sz_bytes = size_t(C) * (mc.latent >> 6) * sizeof(float);
                const size_t qact_bytes = size_t(total_slots) * 4096U;
                const size_t sact_bytes = size_t(total_slots) * (4096U >> 6) * sizeof(float);
                const size_t need_bytes = std::max(qz_bytes + sz_bytes, qact_bytes + sact_bytes);
                if (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * sizeof(_Float16) < need_bytes) {
                    pf.hip_x16_tmp = std::make_unique<gpu::Buffer<_Float16>>((need_bytes + 1U) / 2U);
                }
                auto *q_buf = reinterpret_cast<std::int8_t *>(pf.hip_x16_tmp->p);
                auto *sz_buf = reinterpret_cast<float *>(q_buf + qz_bytes);
                auto *sact_buf = reinterpret_cast<float *>(q_buf + qact_bytes);
                strix::moe_core::q8_1::launch_quantize_moe_act_q8_1_g64(
                    pf.moe_z->p, q_buf, sz_buf, C, mc.latent, stream);
                if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                    strix::moe_core::q8_1::launch_moe_mxfp4_soa_up_dedup128_q8_1<16, 8>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        q_buf, sz_buf, pf.moe_act->p, mc.experts, mc.latent, 4096U, mc.top_k,
                        mc.expert_clamp, dedup_grid_y, stream);
                } else {
                    strix::moe_core::q8_1::launch_moe_b17_up_dedup128_q8_1<16, 8>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        q_buf, sz_buf, pf.moe_act->p, mc.latent, 4096U, mc.top_k,
                        mc.expert_clamp, dedup_grid_y, stream);
                }
                strix::moe_core::q8_1::launch_quantize_moe_act_q8_1_g64(
                    pf.moe_act->p, q_buf, sact_buf, total_slots, 4096U, stream);
                if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                    strix::moe_core::q8_1::launch_moe_mxfp4_soa_down_dedup128_q8_1<16, 8>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        q_buf, sact_buf, pf.moe_slots->p, mc.experts, 4096U, mc.latent,
                        dedup_grid_y, stream);
                } else {
                    strix::moe_core::q8_1::launch_moe_b17_down_dedup128_q8_1<16, 8>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        q_buf, sact_buf, pf.moe_slots->p, 4096U, mc.latent,
                        dedup_grid_y, stream);
                }
            } else {
                if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                    strix::hip::core::nano_slot::moe_mxfp4_soa_up_compact_dedup128_kernel<16, 8><<<dim3((4096U + 15U) / 16U, dedup_grid_y), 512, 0, stream>>>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_z->p, pf.moe_act->p, mc.experts, mc.latent, 4096U, mc.top_k, mc.expert_clamp);
                } else {
                    strix::hip::core::nano_slot::moe_b17_up_compact_dedup128_kernel<16, 8><<<dim3((4096U + 15U) / 16U, dedup_grid_y), 512, 0, stream>>>(
                        up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_z->p, pf.moe_act->p, mc.latent, 4096U, mc.top_k, mc.expert_clamp);
                }
                if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                    strix::hip::core::nano_slot::moe_mxfp4_soa_down_compact_dedup128_kernel<16, 8><<<dim3((mc.latent + 15U) / 16U, dedup_grid_y), 512, 0, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, mc.experts, 4096U, mc.latent);
                } else {
                    strix::hip::core::nano_slot::moe_b17_down_compact_dedup128_kernel<16, 8><<<dim3((mc.latent + 15U) / 16U, dedup_grid_y), 512, 0, stream>>>(
                        dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                        pf.moe_act->p, pf.moe_slots->p, 4096U, mc.latent);
                }
            }
        } else {
            if (up_exps.dtype == GgmlType::MXFP4_SOA) {
                moe_mxfp4_soa_up_compact_kernel<4><<<dim3((4096U + 3U) / 4U, total_slots), 128, 0, stream>>>(
                    up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, mc.experts, mc.latent, 4096U, mc.top_k,
                    mc.expert_clamp);
            } else {
                moe_b17_up_compact_kernel<4><<<dim3((4096U + 3U) / 4U, total_slots), 128, 0, stream>>>(
                    up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, mc.latent, 4096U, mc.top_k,
                    mc.expert_clamp);
            }
            if (dn_exps.dtype == GgmlType::MXFP4_SOA) {
                moe_mxfp4_soa_down_compact_kernel<4><<<dim3((mc.latent + 3U) / 4U, total_slots), 128, 0, stream>>>(
                    dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, mc.experts, 4096U, mc.latent);
            } else {
                moe_b17_down_compact_kernel<4><<<dim3((mc.latent + 3U) / 4U, total_slots), 128, 0, stream>>>(
                    dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, 4096U, mc.latent);
            }
        }
        moe_combine_rmsnorm_batch_kernel<<<C, 256, 0, stream>>>(
            pf.moe_slots->p, nullptr, pf.moe_weights->p, ms.f32(p + "ffn_routed_norm.weight"), pf.moe_mixed->p,
            mc.latent, mc.top_k, mc.expert_scale, mc.rms_eps);
        launch_matmat_from(ms, p + "ffn_latent_up.weight", pf.moe_mixed->p, pf.moe_up->p, C, mc.latent, H);
        launch_matmat_from(ms, p + "ffn_up_shexp.weight", pf.x->p, pf.shexp_act->p, C, H, 4096, mc.expert_clamp);
        launch_matmat_from(ms, p + "ffn_down_shexp.weight", pf.shexp_act->p, pf.shexp_out->p, C, 4096, H);
        strix::hip::core::nano_slot::mtp_add2_batch_kernel<<<(C * H + 255U) / 256U, 256, 0, stream>>>(pf.h_all->p, pf.moe_up->p, pf.shexp_out->p, C * H);
        strix::hip::core::nano_slot::rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, out_h_b, ms.f32(p + "nextn.shared_head_norm.weight"), H, mc.rms_eps);
#else
        mtp_concat_norm_batch_kernel<<<C, 256, 0, stream>>>(
            emb_b, prev_h_b, ms.f32(p + "nextn.enorm.weight"), ms.f32(p + "nextn.hnorm.weight"),
            mtp_eh_cat_slots->p, H, mc.rms_eps, h_first);
        launch_matmat_from(ms, p + "nextn.eh_proj.weight", mtp_eh_cat_slots->p, pf.h_all->p, C, H * 2U, H);
        rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, pf.x->p, ms.f32(p + "attn_norm.weight"), H, mc.rms_eps);
        const unsigned rq = mc.attn_heads * mc.head_dim, rk = mc.head_dim, rv = mc.head_dim;
        const unsigned ri = skip_indexer ? 0U : mc.idx_dim;
        const auto &tq = ms.req(p + "attn_q.weight");
        if ((tq.dtype == GgmlType::IU4_G64_SOA || tq.dtype == GgmlType::Q8_0_SOA) && (C == 2U || C == 4U || C == 8U)) {
            const bool is_iu4 = (tq.dtype == GgmlType::IU4_G64_SOA);
            if (is_iu4 && C == 8U && (H & 31U) == 0U) {
                constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                matmat_soa_attn4_iu4_ktiled_cuda_kernel<16, 8, 64><<<(rq + rk + rv + ri + 15) / 16, 512, s8k, stream>>>(
                    tq.dev->p, pf.attn_q->p, rq,
                    ms.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                    ms.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                    ms.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                    pf.x->p, H);
            } else {
                auto launch = [&](auto iu4_tag, auto bm_tag) {
                    const unsigned h2_smem = decltype(iu4_tag)::value ? iu4_h2_smem_bytes(C, H) : 0U;
                    constexpr int kRpb = decltype(iu4_tag)::value ? 16 : 8;
                    if constexpr (decltype(iu4_tag)::value)
                        ensure_cuda_dyn_smem(matmat_soa_attn4_cuda_kernel<true, kRpb, decltype(bm_tag)::value>, h2_smem);
                    matmat_soa_attn4_cuda_kernel<decltype(iu4_tag)::value, kRpb, decltype(bm_tag)::value><<<(rq + rk + rv + ri + kRpb - 1) / kRpb, kRpb * 32, h2_smem, stream>>>(
                        tq.dev->p, pf.attn_q->p, rq,
                        ms.req(p + "attn_k.weight").dev->p, pf.attn_k->p, rk,
                        ms.req(p + "attn_v.weight").dev->p, pf.attn_v->p, rv,
                        ms.req(p + "indexer.attn_k.weight").dev->p, pf.idx_k->p, ri,
                        pf.x->p, H);
                };
                if (is_iu4) {
                    if (C == 2U) launch(std::true_type{}, std::integral_constant<int, 2>{});
                    else launch(std::true_type{}, std::integral_constant<int, 4>{});
                } else {
                    if (C == 2U) launch(std::false_type{}, std::integral_constant<int, 2>{});
                    else if (C == 4U) launch(std::false_type{}, std::integral_constant<int, 4>{});
                    else launch(std::false_type{}, std::integral_constant<int, 8>{});
                }
            }
        } else {
            launch_matmat_from(ms, p + "attn_q.weight", pf.x->p, pf.attn_q->p, C, H, rq);
            launch_matmat_from(ms, p + "attn_k.weight", pf.x->p, pf.attn_k->p, C, H, rk, -1.f, false, false, true);
            launch_matmat_from(ms, p + "attn_v.weight", pf.x->p, pf.attn_v->p, C, H, rv, -1.f, false, false, true);
            if (!skip_indexer) launch_matmat_from(ms, p + "indexer.attn_k.weight", pf.x->p, pf.idx_k->p, C, H, ri, -1.f, false, false, true);
        }
        if (!skip_indexer)
            layernorm_batch_kernel<<<C, 256, 0, stream>>>(
                pf.idx_k->p, pf.idx_k->p, ms.f32(p + "indexer.k_norm.weight"), ms.f32(p + "indexer.k_norm.bias"), ri, mc.ln_eps);
        auto &as = *mtp_drafter->attn_cache_slots;
        attn_cache_append_multislot_dev_kernel<<<C, 96, 0, stream>>>(
            as.kv.p, as.kv_scales.p, as.index.p, as.index_scales.p,
            pf.attn_k->p, pf.attn_v->p, pf.idx_k->p, d_mtp_pos_per_slot, as.d,
            skip_indexer ? 0U : as.m,
            as.kv_stride, as.kv_sc_stride, as.idx_stride, as.idx_sc_stride);
        attn_decode_mqa_multislot_dev_kernel<<<dim3(mc.attn_heads, C), 256, as.d * sizeof(float), stream>>>(
            as.kv.p, as.kv_scales.p, pf.attn_q->p, pf.attn_out->p, d_mtp_pos_per_slot, mc.attn_heads, as.d,
            as.kv_stride, as.kv_sc_stride);
        launch_matmat_from(ms, p + "attn_output.weight", pf.attn_out->p, pf.y->p, C, rq, H);
        mtp_add2_batch_kernel<<<(C * H + 255U) / 256U, 256, 0, stream>>>(pf.h_all->p, pf.y->p, nullptr, C * H);
        rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, pf.shortcut->p, ms.f32(p + "ffn_pre_exp_norm.weight"), H, mc.rms_eps);
        rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, pf.x->p, ms.f32(p + "ffn_norm.weight"), H, mc.rms_eps);
        const auto &tg = ms.req(p + "ffn_gate_inp.weight");
        if ((tg.dtype == GgmlType::IU4_G64_SOA || tg.dtype == GgmlType::Q8_0_SOA) && (C == 2U || C == 4U || C == 8U)) {
            const bool is_iu4 = (tg.dtype == GgmlType::IU4_G64_SOA);
            if (is_iu4 && C == 8U && (H & 31U) == 0U) {
                constexpr unsigned s8k = 8U * 64U * 17U * unsigned(sizeof(__half2));
                matmat_soa_pair_iu4_ktiled_cuda_kernel<8, 8, 64><<<(mc.experts + mc.latent + 7) / 8, 256, s8k, stream>>>(
                    tg.dev->p, pf.moe_logits->p, mc.experts,
                    ms.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, mc.latent,
                    pf.shortcut->p, H);
            } else {
                auto launch = [&](auto iu4_tag, auto bm_tag) {
                    const unsigned h2_smem = decltype(iu4_tag)::value ? iu4_h2_smem_bytes(C, H) : 0U;
                    if constexpr (decltype(iu4_tag)::value)
                        ensure_cuda_dyn_smem(matmat_soa_pair_cuda_kernel<true, 8, decltype(bm_tag)::value>, h2_smem);
                    matmat_soa_pair_cuda_kernel<decltype(iu4_tag)::value, 8, decltype(bm_tag)::value><<<(mc.experts + mc.latent + 7) / 8, 256, h2_smem, stream>>>(
                        tg.dev->p, pf.moe_logits->p, mc.experts,
                        ms.req(p + "ffn_latent_down.weight").dev->p, pf.moe_z->p, mc.latent,
                        pf.shortcut->p, H);
                };
                if (is_iu4) {
                    if (C == 2U) launch(std::true_type{}, std::integral_constant<int, 2>{});
                    else launch(std::true_type{}, std::integral_constant<int, 4>{});
                } else {
                    if (C == 2U) launch(std::false_type{}, std::integral_constant<int, 2>{});
                    else if (C == 4U) launch(std::false_type{}, std::integral_constant<int, 4>{});
                    else launch(std::false_type{}, std::integral_constant<int, 8>{});
                }
            }
        } else {
            launch_matmat_from(ms, p + "ffn_gate_inp.weight", pf.shortcut->p, pf.moe_logits->p, C, H, mc.experts);
            launch_matmat_from(ms, p + "ffn_latent_down.weight", pf.shortcut->p, pf.moe_z->p, C, H, mc.latent, -1.f, false, false, true);
        }
        const unsigned total_slots = C * mc.top_k;
        const auto &up_exps = ms.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = ms.req(p + "ffn_down_exps.weight");
        const bool can_dedup4 = (C >= 2U && C <= 4U && total_slots <= 64U && mc.experts <= 512U &&
                                 up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA &&
                                 mc.latent == 768U);
        const bool can_dedup8 = (C == 8U && total_slots <= 128U && mc.experts <= 512U &&
                                 up_exps.dtype == GgmlType::MXFP4_SOA && dn_exps.dtype == GgmlType::MXFP4_SOA &&
                                 mc.latent == 768U);
        if (can_dedup4) {
            route_dedup_fast_batch_kernel<<<1, 32U * C, 0, stream>>>(
                pf.moe_logits->p, ms.f32(p + "exp_probs_b.bias"), mc.experts, mc.top_k, C,
                pf.moe_ids->p, pf.moe_weights->p,
                pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
            moe_mxfp4_soa_up_sub4_dedup_ih2_kernel<64, 4><<<dim3((4096 + 63) / 64, total_slots), 256, 0, stream>>>(
                up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                pf.moe_z->p, pf.moe_act->p, mc.experts, mc.latent, 4096, mc.top_k, mc.expert_clamp);
            moe_mxfp4_soa_down_sub16_dedup_ih2_kernel<16, 4><<<dim3((mc.latent + 15) / 16, total_slots), 256, 0, stream>>>(
                dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                pf.moe_act->p, pf.moe_slots->p, mc.experts, 4096, mc.latent);
        } else if (can_dedup8) {
            route_dedup_fast_batch128_kernel<<<1, 32U * 8U, 0, stream>>>(
                pf.moe_logits->p, ms.f32(p + "exp_probs_b.bias"), mc.experts, mc.top_k, C,
                pf.moe_ids->p, pf.moe_weights->p,
                pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p);
            moe_mxfp4_soa_up_sub4_dedup128_ih2_kernel<64, 8><<<dim3((4096 + 63) / 64, total_slots), 256, 0, stream>>>(
                up_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                pf.moe_z->p, pf.moe_act->p, mc.experts, mc.latent, 4096, mc.top_k, mc.expert_clamp);
            const unsigned dn_smem = 8U * 128U * 17U * unsigned(sizeof(__half2));
            ensure_cuda_dyn_smem(moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel<64, 8>, dn_smem);
            moe_mxfp4_soa_down_sub16_dedup128_ih2_kernel<64, 8><<<dim3((mc.latent + 63) / 64, total_slots), 1024, dn_smem, stream>>>(
                dn_exps.dev->p, pf.d_uniq_eid->p, pf.d_uniq_mask->p, pf.d_uniq_count->p,
                pf.moe_act->p, pf.moe_slots->p, mc.experts, 4096, mc.latent);
        } else {
            route_fast_batch_kernel<<<C, 32, 0, stream>>>(
                pf.moe_logits->p, ms.f32(p + "exp_probs_b.bias"), mc.experts, mc.top_k,
                pf.moe_ids->p, pf.moe_weights->p);
            moe_mxfp4_soa_up_sub4_ih2_kernel<64><<<dim3((4096 + 63) / 64, total_slots), 256, 0, stream>>>(
                up_exps.dev->p, pf.moe_ids->p, pf.moe_z->p, pf.moe_act->p, mc.experts, mc.latent, 4096,
                mc.expert_clamp, mc.top_k);
            moe_mxfp4_soa_down_sub16_ih2_kernel<16><<<dim3((mc.latent + 15) / 16, total_slots), 256, 0, stream>>>(
                dn_exps.dev->p, pf.moe_ids->p, pf.moe_act->p, pf.moe_slots->p, mc.experts, 4096, mc.latent);
        }
        moe_combine_rmsnorm_batch_kernel<<<C, 256, 0, stream>>>(
            pf.moe_slots->p, nullptr, pf.moe_weights->p, ms.f32(p + "ffn_routed_norm.weight"), pf.moe_mixed->p,
            mc.latent, mc.top_k, mc.expert_scale, mc.rms_eps);
        launch_matmat_from(ms, p + "ffn_latent_up.weight", pf.moe_mixed->p, pf.moe_up->p, C, mc.latent, H);
        launch_matmat_from(ms, p + "ffn_up_shexp.weight", pf.x->p, pf.shexp_act->p, C, H, 4096, mc.expert_clamp);
        launch_matmat_from(ms, p + "ffn_down_shexp.weight", pf.shexp_act->p, pf.shexp_out->p, C, 4096, H);
        mtp_add2_batch_kernel<<<(C * H + 255U) / 256U, 256, 0, stream>>>(pf.h_all->p, pf.moe_up->p, pf.shexp_out->p, C * H);
        rmsnorm_rows_kernel<<<C, 256, 0, stream>>>(
            pf.h_all->p, out_h_b, ms.f32(p + "nextn.shared_head_norm.weight"), H, mc.rms_eps);
#endif
    }

    void multislot_mtp_round_body(unsigned C, bool h_first) {
        const auto *emb_p = reinterpret_cast<const std::uint16_t *>(store.req("token_embd.weight").dev->p);
#ifdef __HIPCC__
        strix::hip::core::nano_slot::mtp_dec_pos_slots_kernel<<<1, C, 0, stream>>>(d_pos_slots->p, d_mtp_pos_slots->p, C);
        embed_replicate_batch_kernel<<<C, 256, 0, stream>>>(
            emb_p, d_slot_tok_ids->p, mtp_emb_slots->p, C, cfg.hidden, 1U);
        draft_step_multislot(C, mtp_emb_slots->p, mtp_prev_h_slots->p, d_mtp_pos_slots->p, mtp_h_out_slots->p, h_first);
        argmax_draft_batch_device(mtp_h_out_slots->p, C, d_slot_draft_ids->p);
        strix::hip::core::nano_slot::mtp_interleave_verify_ids_kernel<<<1, C, 0, stream>>>(d_slot_tok_ids->p, d_slot_draft_ids->p, pf.d_tok_ids->p, C);
#else
        mtp_dec_pos_slots_kernel<<<1, C, 0, stream>>>(d_pos_slots->p, d_mtp_pos_slots->p, C);
        embed_replicate_batch_kernel<<<C, 256, 0, stream>>>(
            emb_p, d_slot_tok_ids->p, mtp_emb_slots->p, C, cfg.hidden, 1U);
        draft_step_multislot(C, mtp_emb_slots->p, mtp_prev_h_slots->p, d_mtp_pos_slots->p, mtp_h_out_slots->p, h_first);
        argmax_draft_batch_device(mtp_h_out_slots->p, C, d_slot_draft_ids->p);
        mtp_interleave_verify_ids_kernel<<<1, C, 0, stream>>>(d_slot_tok_ids->p, d_slot_draft_ids->p, pf.d_tok_ids->p, C);
#endif
        forward_multislot_verify2_device(C, d_pos_slots->p);
        argmax_batch_device(pf.h_all->p, C * 2U);
    }
};

// ---------------------------------------------------------------------------
// Helpers & CLI entry point invoked from src/models/nemochonk/run.cu
// ---------------------------------------------------------------------------
inline std::vector<unsigned> parse_ids(const std::string &s) {
    std::vector<unsigned> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) ids.push_back(unsigned(std::stoul(tok)));
    return ids;
}

inline std::vector<std::string> discover_gguf_shards(const std::string &dir) {
    std::vector<std::string> out;
    if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) return out;
    for (const auto &entry : std::filesystem::directory_iterator(dir))
        if (entry.is_regular_file() && entry.path().extension() == ".gguf")
            out.push_back(entry.path().string());
    std::sort(out.begin(), out.end());
    return out;
}

inline std::string discover_mtp_sidecar(const std::string &model_dir) {
    if (model_dir.empty()) return {};
    const std::filesystem::path raw(model_dir);
    const std::filesystem::path base = (!raw.filename().empty() || raw.parent_path().empty())
        ? raw : raw.parent_path();
    const std::array<std::filesystem::path, 3> candidates = {
        base / "mtp",
        base.parent_path().empty() ? (base / ".." / "mtp") : (base.parent_path() / "mtp"),
        base,
    };
    for (const auto &dir : candidates) {
        std::error_code ec;
        if (dir.empty() || !std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) continue;
        std::vector<std::string> matches;
        for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const auto fname = entry.path().filename().string();
            if (entry.path().extension() == ".gguf" && fname.rfind("mtp-", 0) == 0)
                matches.push_back(entry.path().string());
        }
        if (!matches.empty()) {
            std::sort(matches.begin(), matches.end());
            return matches.front();
        }
    }
    return {};
}

inline bool is_gguf_invocation(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shard" && i + 1 < argc) return true;
        if ((a == "--model" || a == "--model-dir") && i + 1 < argc) {
            if (!discover_gguf_shards(argv[i + 1]).empty()) return true;
        }
    }
    return false;
}

inline std::vector<unsigned> encode_distinct_prompt_ids(const GgufSet &set,
                                                        const std::unordered_map<std::string, unsigned> &tok_map,
                                                        const std::string &text,
                                                        unsigned slot_idx) {
    std::vector<unsigned> ids;
    ids.push_back(set.cfg.bos_id);
    if (!tok_map.empty()) {
        static const std::string kSp = "\xe2\x96\x81"; // U+2581 '▁'
        static const std::string kGp = "\xc4\xa0";     // U+0120 'Ġ'
        size_t pos = 0;
        while (pos < text.size()) {
            bool leading_space = (text[pos] == ' ');
            size_t base = leading_space ? pos + 1 : pos;
            size_t max_len = std::min<size_t>(24, text.size() - base);
            bool matched = false;
            for (size_t len = max_len; len >= 1; --len) {
                std::string piece = text.substr(base, len);
                if (leading_space) {
                    auto it_g = tok_map.find(kGp + piece);
                    if (it_g != tok_map.end()) {
                        ids.push_back(it_g->second);
                        pos = base + len;
                        matched = true;
                        break;
                    }
                    auto it_s = tok_map.find(kSp + piece);
                    if (it_s != tok_map.end()) {
                        ids.push_back(it_s->second);
                        pos = base + len;
                        matched = true;
                        break;
                    }
                    auto it_r = tok_map.find(" " + piece);
                    if (it_r != tok_map.end()) {
                        ids.push_back(it_r->second);
                        pos = base + len;
                        matched = true;
                        break;
                    }
                } else {
                    auto it = tok_map.find(piece);
                    if (it != tok_map.end()) {
                        ids.push_back(it->second);
                        pos = base + len;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) ++pos;
        }
    }
    if (ids.size() < 4U) {
        // Deterministic fallback if GGUF vocab metadata is absent or sparse.
        ids.clear();
        ids.push_back(set.cfg.bos_id);
        const unsigned vocab_span = (set.cfg.vocab > 256U) ? (set.cfg.vocab - 256U) : 1U;
        for (unsigned k = 0; k < 12U; ++k) {
            ids.push_back(128U + ((slot_idx * 997U + k * 379U + 53U) % vocab_span));
        }
    }
    return ids;
}

inline std::vector<std::vector<unsigned>> build_distinct_prompts(const GgufSet &set,
                                                                 unsigned concurrency,
                                                                 const std::vector<unsigned> &slot0_prompt,
                                                                 bool slot0_explicit) {
    static const std::array<const char *, 8> kDistinctPool = {
        "The capital of France is",
        "def fib(n):\n    if n <= 1:\n        return n\n    return",
        "Explain quantum entanglement in one concise paragraph:",
        "SELECT department, COUNT(*) FROM employees GROUP BY",
        "The difference between TCP and UDP is that",
        "Write a haiku about a mountain stream in winter:",
        "The Roman Empire fell in 476 AD primarily because",
        "Photosynthesis converts sunlight, water, and carbon dioxide into",
    };
    std::unordered_map<std::string, unsigned> tok_map;
    if (!set.vocab_tokens.empty()) {
        tok_map.reserve(set.vocab_tokens.size() * 2U);
        for (size_t i = 0; i < set.vocab_tokens.size(); ++i)
            tok_map.emplace(set.vocab_tokens[i], unsigned(i));
    }
    std::vector<std::vector<unsigned>> prompts;
    prompts.reserve(concurrency);
    for (unsigned c = 0U; c < concurrency; ++c) {
        if (c == 0U && slot0_explicit) {
            prompts.push_back(slot0_prompt);
        } else {
            const unsigned round = c / unsigned(kDistinctPool.size());
            std::string text = kDistinctPool[c % kDistinctPool.size()];
            if (round > 0U) {
                static const std::array<const char *, 8> kVariants = {
                    " (brief)", " (detailed)", " (step by step)", " (with example)",
                    " (formal)", " (casual)", " (technical)", " (summary)",
                };
                text += kVariants[(c + round) % kVariants.size()];
            }
            prompts.push_back(encode_distinct_prompt_ids(set, tok_map, text, c));
        }
    }
    return prompts;
}

struct ServeRequest {
    bool quit = false;
    std::vector<std::string> images;
    bool has_images = false;
    std::string prompt_ids;
    std::string prompt_ids_file;
    unsigned max_tokens = 0U;
    std::string stream_out;
    bool has_stream = false;
    bool stream = false;
};

inline std::string json_escape_str(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8U);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20U) out += ' ';
        else out += c;
    }
    return out;
}

inline void parse_serve_request_json(const std::string &line, ServeRequest &req) {
    size_t i = 0;
    const size_t n = line.size();
    auto skip_ws = [&]() {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i;
    };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (i >= n || line[i] != '"') throw std::invalid_argument("expected JSON string");
        ++i;
        std::string s;
        while (i < n) {
            char c = line[i++];
            if (c == '"') return s;
            if (c == '\\') {
                if (i >= n) throw std::invalid_argument("unterminated JSON escape");
                char e = line[i++];
                if (e == '"' || e == '\\' || e == '/') s.push_back(e);
                else if (e == 'n') s.push_back('\n');
                else if (e == 'r') s.push_back('\r');
                else if (e == 't') s.push_back('\t');
                else s.push_back(e);
            } else {
                s.push_back(c);
            }
        }
        throw std::invalid_argument("unterminated JSON string");
    };
    auto parse_bool = [&]() -> bool {
        skip_ws();
        if (line.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (line.compare(i, 5, "false") == 0) { i += 5; return false; }
        throw std::invalid_argument("expected JSON boolean");
    };
    auto parse_uint = [&]() -> unsigned {
        skip_ws();
        size_t start = i;
        while (i < n && line[i] >= '0' && line[i] <= '9') ++i;
        if (i == start) throw std::invalid_argument("expected JSON unsigned integer");
        return static_cast<unsigned>(std::stoul(line.substr(start, i - start)));
    };
    auto skip_val = [&]() {
        skip_ws();
        if (i >= n) throw std::invalid_argument("unexpected EOF in JSON value");
        if (line[i] == '"') { (void)parse_str(); return; }
        while (i < n && line[i] != ',' && line[i] != '}') ++i;
    };
    skip_ws();
    if (i >= n || line[i] != '{') throw std::invalid_argument("expected JSON object");
    ++i;
    while (true) {
        skip_ws();
        if (i >= n) throw std::invalid_argument("unterminated JSON object");
        if (line[i] == '}') { ++i; break; }
        const std::string key = parse_str();
        skip_ws();
        if (i >= n || line[i] != ':') throw std::invalid_argument("expected ':' after key " + key);
        ++i;
        skip_ws();
        if (key == "quit") {
            req.quit = parse_bool();
        } else if (key == "prompt_ids") {
            req.prompt_ids = parse_str();
        } else if (key == "prompt_ids_file") {
            req.prompt_ids_file = parse_str();
        } else if (key == "max_tokens" || key == "tokens") {
            req.max_tokens = parse_uint();
        } else if (key == "stream_out") {
            req.stream_out = parse_str();
        } else if (key == "stream") {
            req.has_stream = true;
            req.stream = parse_bool();
        } else if (key == "images") {
            req.has_images = true;
            req.images.clear();
            if (i >= n || line[i] != '[') throw std::invalid_argument("expected '[' for images");
            ++i;
            while (true) {
                skip_ws();
                if (i >= n) throw std::invalid_argument("unterminated images array");
                if (line[i] == ']') { ++i; break; }
                req.images.push_back(parse_str());
                skip_ws();
                if (i < n && line[i] == ',') ++i;
            }
        } else {
            skip_val();
        }
        skip_ws();
        if (i < n && line[i] == ',') ++i;
    }
}

#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
inline int run_main(int argc, char **argv, Ep2Factory ep2_factory = {}) {
#else
inline int run_main(int argc, char **argv) {
#endif
    std::vector<std::string> shard_paths;
    std::string model_dir, mtp_path, prompt_ids_str = "1", prompt_ids_file, distinct_prompt_files, slots_out_prefix;
    std::string vision_path, stream_out_path, rot_lut_dir;
    std::vector<std::string> image_paths;
    bool prompt_ids_set = false, stream_tokens = false, serve_stdin = false;
    unsigned max_tokens = 128, ctx = 8192, prefill_chunk = 2048, mtp_draft = 0, prompt_fill = 0, screened_bits = 0;
    unsigned concurrency = 1U;
    bool distinct_prompts = false;
#ifdef __HIPCC__
    unsigned screen_bits = 8;
    bool screen_bits_set = false;
#else
    unsigned screen_bits = 0;
    bool screen_bits_set = false;
#endif
    DenseFmt dense_fmt = DenseFmt::BF16;
    DenseFmt draft_fmt = DenseFmt::BF16;
    HeadFmt head_fmt = HeadFmt::Auto;
    HeadFmt draft_head_fmt = HeadFmt::Auto;
    unsigned draft_shortlist_k = 0;
    std::string draft_shortlist_file;
    bool draft_shortlist_k_set = false;
    std::string profile = "turbo";
    bool dense_fmt_set = false, draft_fmt_set = false, head_fmt_set = false, draft_head_fmt_set = false;
    bool screened_bits_set = false, mtp_draft_set = false, prefill_chunk_set = false, no_mtp = false;
    bool use_graph = true, profile_prefill = false, profile_decode = false, mtp_h_first = false, mtp_pre_norm = false, mtp_adaptive = false;
    int device = 0;
    [[maybe_unused]] int ep2_rank = -1;
    [[maybe_unused]] unsigned ep2_world = 1U;
    [[maybe_unused]] bool ep2_world_set = false;
    [[maybe_unused]] std::string ep2_peer;
    [[maybe_unused]] unsigned ep2_timeout = 180U;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--shard") shard_paths.push_back(next());
        else if (a == "--prompt-ids") { prompt_ids_str = next(); prompt_ids_set = true; }
        else if (a == "--prompt-ids-file") { prompt_ids_file = next(); prompt_ids_set = true; }
        else if (a == "--distinct-prompt-files") { distinct_prompt_files = next(); distinct_prompts = true; }
        else if (a == "--slots-out-prefix") slots_out_prefix = next();
        else if (a == "--prompt-fill") prompt_fill = unsigned(std::stoul(next()));
        else if (a == "--max-tokens" || a == "--tokens") max_tokens = unsigned(std::stoul(next()));
        else if (a == "--ctx") ctx = unsigned(std::stoul(next()));
        else if (a == "--concurrency") concurrency = unsigned(std::stoul(next()));
        else if (a == "--distinct-prompts") distinct_prompts = true;
        else if (a == "--prefill-chunk") { prefill_chunk = unsigned(std::stoul(next())); prefill_chunk_set = true; }
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--vision") vision_path = next();
        else if (a == "--rot-lut-dir") rot_lut_dir = next();
        else if (a == "--image") image_paths.push_back(next());
        else if (a == "--stream") stream_tokens = true;
        else if (a == "--stream-out") { stream_out_path = next(); stream_tokens = true; }
        else if (a == "--serve-stdin") serve_stdin = true;
        else if (a == "--mtp-draft" || a == "--mtp-max-drafts") { mtp_draft = unsigned(std::stoul(next())); mtp_draft_set = true; }
        else if (a == "--mtp-adaptive") mtp_adaptive = true;
        else if (a == "--mtp-h-first") mtp_h_first = true;
        else if (a == "--mtp-pre-norm") mtp_pre_norm = true;
        else if (a == "--no-graph" || a == "--no-hip-graphs") use_graph = false;
        else if (a == "--profile") profile = next();
        else if (a == "--profile-prefill") profile_prefill = true;
        else if (a == "--profile-decode") profile_decode = true;
        else if (a == "--screened-bits") { screened_bits = unsigned(std::stoul(next())); screened_bits_set = true; }
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--screen-bits") { screen_bits = unsigned(std::stoul(next())); screen_bits_set = true; }
        else if (a == "--dense-fmt") { dense_fmt = parse_dense_fmt(next()); dense_fmt_set = true; }
        else if (a == "--draft-fmt") { draft_fmt = parse_dense_fmt(next()); draft_fmt_set = true; }
        else if (a == "--head-fmt") { head_fmt = parse_head_fmt(next()); head_fmt_set = true; }
        else if (a == "--draft-head-fmt") { draft_head_fmt = parse_head_fmt(next()); draft_head_fmt_set = true; }
        else if (a == "--draft-shortlist-k") { draft_shortlist_k = unsigned(std::stoul(next())); draft_shortlist_k_set = true; }
        else if (a == "--draft-shortlist-file") { draft_shortlist_file = next(); }
        else if (a == "--target-only") { mtp_draft = 0; mtp_draft_set = true; }
        else if (a == "--no-mtp") { no_mtp = true; mtp_draft = 0; mtp_draft_set = true; }
        else if (a == "--ep2-rank") {
            const std::string v = next();
            if (v != "0" && v != "1") throw std::invalid_argument("--ep2-rank must be 0 or 1");
            ep2_rank = v[0] - '0';
        } else if (a == "--ep2-peer") { ep2_peer = next(); }
        else if (a == "--ep2-world") {
            ep2_world = unsigned(std::stoul(next()));
            ep2_world_set = true;
            if (ep2_world != 1U && ep2_world != 2U)
                throw std::invalid_argument("--ep2-world must be 1 or 2");
        } else if (a == "--ep2-timeout") {
            ep2_timeout = unsigned(std::stoul(next()));
            if (!ep2_timeout || ep2_timeout > 86400U)
                throw std::invalid_argument("invalid --ep2-timeout seconds");
        }
        else if (a == "--help" || a == "-h") {
            std::cout << "strix-nemochonk-run (GGUF Nano-95B fast path)\n"
                      << "  --profile <exact|fast|turbo> Tier preset (default: fast)\n"
                      << "  --model/--model-dir <dir>  GGUF shard directory\n"
                      << "  --shard <path>             Explicit GGUF shard (repeatable)\n"
                      << "  --prompt-ids <csv>         Comma-separated prompt token IDs\n"
                      << "  --tokens/--max-tokens <N>  Tokens to generate (default: 128)\n"
                      << "  --ctx <N>                  KV cache capacity (default: 8192)\n"
                      << "  --concurrency <C>          Concurrent decode slots: 1|2|4|8|16|32|64 (HIP: 1x only; default: 1)\n"
                      << "  --distinct-prompts         Populate each concurrent slot with a distinct prompt (and print expert stats)\n"
                      << "  --prefill-chunk <N>        Prefill chunk size (default: HIP 4096 (2048 if <4 GiB free), HIP EP2 2048, CUDA 8192 (2048 if <12 GiB free); 1=ref)\n"
                      << "  --mtp <path>               MTP BF16 GGUF (blk.40.* only)\n"
                      << "  --vision <mmproj.gguf>     Pixtral vision tower GGUF (BF16/F32)\n"
                      << "  --rot-lut-dir <dir>        Resident rot-lut275 MoE expert directory (moe-XX.rotlut)\n"
                      << "  --image <path>             Input image (PNG/JPEG, repeatable for multi-image)\n"
                      << "  --stream                   Stream generated token text live to stdout (flushed)\n"
                      << "  --stream-out <path>        Stream generated token text live to file (flushed)\n"
                      << "  --serve-stdin              Keep model (+vision/MTP) loaded in VRAM and serve JSON-line requests on stdin\n"
                      << "  --mtp-draft <K>            MTP draft depth 0..5 (default: 0 or 1 in fast/turbo w/ --mtp)\n"
                      << "  --mtp-adaptive             Adapt MTP draft depth K in [0, --mtp-draft] online\n"
                      << "  --no-graph/--no-hip-graphs Disable CUDA/HIP Graphs\n"
                      << "  --profile-prefill          Print event-based prefill profile\n"
                      << "  --ep2-rank <0|1>           EP2 rank (with --ep2-peer)\n"
                      << "  --ep2-peer <spec>          EP2 transport (usb4auto|HOST:PORT|...)\n"
                      << "  --ep2-world <1|2>          EP2 world size (default: 2 when paired)\n"
                      << "  --ep2-timeout <sec>        EP2 connect timeout (default: 180)\n"
                      << "  --device <idx>             GPU index (default: 0)\n";
            return 0;
        }
    }

    // Auto-discover sibling MTP sidecar under exact/fast/turbo for C=1 unless explicitly disabled.
    // On real multi-user C>=2 traffic, mtp=off beats MTP K=1 on both RTX and Strix Halo.
    const bool exact_mtp_ok = (profile == "exact" && concurrency == 1U);
    if (mtp_path.empty() && !model_dir.empty() && !no_mtp && !(mtp_draft_set && mtp_draft == 0U) &&
        concurrency == 1U && (exact_mtp_ok || profile == "fast" || profile == "turbo")) {
        const std::string found_mtp = discover_mtp_sidecar(model_dir);
        if (!found_mtp.empty()) {
            mtp_path = found_mtp;
            std::cout << "[mtp] auto-discovered " << mtp_path << "\n";
        }
    }

    // Apply verified tier defaults (explicit flags always win).
    if (profile == "exact") {
        if (gdp_fp16_enabled())
            throw std::invalid_argument("STRIX_NANO_GDP_FP16=1 is incompatible with --profile exact");
        if (!dense_fmt_set) dense_fmt = DenseFmt::BF16;
        if (!head_fmt_set) head_fmt = HeadFmt::BF16;
#ifdef __HIPCC__
        if (!screen_bits_set) screen_bits = 8;
#else
        if (!screened_bits_set) screened_bits = 8;
#endif
        if (!mtp_draft_set && !mtp_path.empty() && concurrency == 1U) mtp_draft = 1;
    } else if (profile == "fast") {
        if (!dense_fmt_set) dense_fmt = DenseFmt::Q8_0;
        if (!head_fmt_set) head_fmt = HeadFmt::Q8_0;
#ifdef __HIPCC__
        if (!screen_bits_set) screen_bits = 6; // 128/128 bit-exact vs bf16
#else
        if (!screened_bits_set) screened_bits = 8;
        if (!draft_fmt_set && !mtp_path.empty()) draft_fmt = DenseFmt::IU4; // 128/128 exact vs K=0
        if (!draft_shortlist_k_set && !mtp_path.empty()) draft_shortlist_k = 32768U; // 8x smaller draft head
#endif
        if (!mtp_draft_set && !mtp_path.empty() && concurrency == 1U) mtp_draft = 1;
    } else if (profile == "turbo") {
        if (!dense_fmt_set) dense_fmt = DenseFmt::IU4;
        if (!head_fmt_set) head_fmt = HeadFmt::IU4;
#ifdef __HIPCC__
        t8_q8_1_turbo_default() = true;
        moe_q8_1_turbo_default() = true;
        if (!draft_fmt_set && !mtp_path.empty()) draft_fmt = DenseFmt::IU4;
        if (!mtp_draft_set && !mtp_path.empty() && concurrency == 1U) mtp_draft = 1; // 65.80 Paris / 80.65 fib K=1 on 1x Strix Halo
        if (!draft_shortlist_k_set && !mtp_path.empty()) draft_shortlist_k = 32768U; // 8x smaller draft head (51 MiB), 128/128 exact
#else
        t16_fp8_turbo_default() = true;
        if (!draft_fmt_set && !mtp_path.empty()) draft_fmt = DenseFmt::IU4; // 128/128 exact vs K=0
        if (!mtp_draft_set && !mtp_path.empty() && concurrency == 1U) mtp_draft = 1;
        if (!draft_shortlist_k_set && !mtp_path.empty()) draft_shortlist_k = 32768U; // 8x smaller draft head
#endif
    } else {
        throw std::invalid_argument("invalid --profile (expected exact|fast|turbo): " + profile);
    }
    std::cout << "Profile: " << profile << " (dense_fmt=" << dense_fmt_name(dense_fmt)
              << ", head_fmt=" << head_fmt_name(head_fmt)
#ifdef __HIPCC__
              << ", screen_bits=" << screen_bits
#else
              << ", screened_bits=" << screened_bits
#endif
              << ", mtp_draft=" << mtp_draft << ")\n";

    if (mtp_draft > 5) throw std::invalid_argument("--mtp-draft must be in [0, 5]");
    if (concurrency != 1U && concurrency != 2U && concurrency != 4U && concurrency != 8U &&
        concurrency != 16U && concurrency != 32U && concurrency != 64U)
        throw std::invalid_argument("--concurrency must be 1, 2, 4, 8, 16, 32, or 64");
    if (profile == "exact" && concurrency > 1U && concurrency * (mtp_draft > 0U ? 2U : 1U) > 8U)
        throw std::invalid_argument("--profile exact requires concurrent batch rows <= 8 (C * (mtp_draft>0?2:1) > 8 uses the prefill MoE path)");
    if (concurrency > 1U) {
#ifdef __HIPCC__
        if (ep2_world > 1U || ep2_rank >= 0 || !ep2_peer.empty())
            throw std::invalid_argument("--concurrency > 1 is not supported with EP2/TP2 on HIP");
#endif
        if (mtp_draft > 1U)
            throw std::invalid_argument("--concurrency > 1 currently supports --mtp-draft 0 or 1");
    }
    const bool ep2_paired = (ep2_rank >= 0) || !ep2_peer.empty();
    if (ep2_paired) {
        if (ep2_rank < 0 || ep2_peer.empty())
            throw std::invalid_argument("--ep2-rank and --ep2-peer go together");
        if (!ep2_world_set) ep2_world = 2U;
        if (ep2_world != 2U)
            throw std::invalid_argument("--ep2-rank/--ep2-peer require --ep2-world 2");
#if !defined(__HIPCC__) || !defined(STRIX_ROW_EP2)
        throw std::invalid_argument("EP2 requires HIP build with STRIX_ROW_EP2");
#endif
    } else if (ep2_world > 1U) {
        throw std::invalid_argument("--ep2-world 2 requires --ep2-rank and --ep2-peer");
    }
    const unsigned eff_ep_rank = ep2_paired ? unsigned(ep2_rank) : 0U;
    const unsigned eff_ep_world = ep2_paired ? ep2_world : 1U;
    gpu::check(STRIX_GN_API(SetDevice)(device));
#ifdef __HIPCC__
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    gpu::check(STRIX_GN_API(GetDeviceProperties)(&prop, device));
    std::cout << "Device " << device << ": " << prop.name
#ifdef __HIPCC__
              << " (HIP)\n";
#else
              << " (CUDA sm_" << prop.major << prop.minor << ", unified strix-nemochonk-run)\n";
#endif

    if (!model_dir.empty()) {
        auto found = discover_gguf_shards(model_dir);
        shard_paths.insert(shard_paths.end(), found.begin(), found.end());
    }
    if (shard_paths.empty()) throw std::runtime_error("no GGUF shards found");

    GgufSet set;
    for (size_t i = 0; i < shard_paths.size(); ++i)
        set.parse_shard(shard_paths[i], i == 0, false);
    if (!set.all_intact()) throw std::runtime_error("GGUF shard bounds check failed");

    auto parse_strict_flag = [](const char *name, bool default_value) -> bool {
        const char *raw = strix::envcfg::lookup_unrecorded(name);
        if (raw == nullptr || raw[0] == '\0') return default_value;
        if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "on") == 0) return true;
        if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0) return false;
        throw std::invalid_argument(std::string(name) + "=" + raw + ": expected 0|1|false|true|off|on");
    };
    const bool pf_window_ring = parse_strict_flag("STRIX_NANO_PF_WINDOW_RING", false);
    const bool want_expert_stats = distinct_prompts || strix::envcfg::flag("STRIX_NANO_EXPERT_STATS", false);
    if (distinct_prompts && pf_window_ring) {
        throw std::invalid_argument("--distinct-prompts is not supported with STRIX_NANO_PF_WINDOW_RING=1");
    }
    if (pf_window_ring) {
        if (eff_ep_world != 2U)
            throw std::runtime_error("STRIX_NANO_PF_WINDOW_RING=1 requires a HIP EP2 build (--ep2-world 2)");
        if (!mtp_path.empty())
            throw std::invalid_argument("--mtp is not yet supported with STRIX_NANO_PF_WINDOW_RING=1");
#if !defined(__HIPCC__) || !defined(STRIX_ROW_EP2)
        throw std::runtime_error("STRIX_NANO_PF_WINDOW_RING=1 requires a HIP EP2 build (--ep2-world 2)");
#endif
    }
    const unsigned max_argmax_batch = std::max(16U, concurrency * (mtp_draft > 0U ? 2U : 1U));
    NanoRunner runner(set.cfg, ctx, use_graph, max_argmax_batch);
#ifndef __HIPCC__
    if (!rot_lut_dir.empty()) runner.load_rot_lut_dir(rot_lut_dir);
#endif
    runner.ep_rank = eff_ep_rank;
    runner.ep_world = eff_ep_world;
    runner.local_gdp_heads = set.cfg.gdp_heads;
    runner.local_attn_heads = set.cfg.attn_heads;
    runner.local_dinter = 12288U;
    runner.local_shexp_inter = 4096U;
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    runner.window_ring_mode = (eff_ep_world == 2U && pf_window_ring);
    if (eff_ep_world == 2U && !runner.window_ring_mode) {
        runner.tp2_shexp = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_TP2_SHEXP") == nullptr);
        runner.tp2_dense = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_TP2_DENSE") == nullptr);
        runner.tp2_gdp = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_TP2_GDP") == nullptr);
        runner.tp2_attn = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_TP2_ATTN") == nullptr);
        runner.tp2_moe = (strix::envcfg::lookup_unrecorded("STRIX_NANO_NO_TP2_MOE") == nullptr);
        if (runner.tp2_gdp) runner.local_gdp_heads = set.cfg.gdp_heads / 2U;
        if (runner.tp2_attn) runner.local_attn_heads = set.cfg.attn_heads / 2U;
        if (runner.tp2_dense) runner.local_dinter = 12288U / 2U;
        if (runner.tp2_shexp) runner.local_shexp_inter = 4096U / 2U;
        if (runner.tp2_moe) runner.local_moe_inter = 4096U / 2U;
    }
#endif
    if ((set.cfg.experts % eff_ep_world) != 0U || (set.cfg.vocab % eff_ep_world) != 0U)
        throw std::runtime_error("experts and vocab must be divisible by --ep2-world");
    if (runner.window_ring_mode) {
        runner.ep_exp_count = set.cfg.experts;
        runner.ep_exp_start = 0U;
        runner.ep_vocab_count = set.cfg.vocab;
        runner.ep_vocab_start = 0U;
        runner.ep_argmax_blocks = runner.argmax_blocks;
    } else {
        runner.ep_exp_count = runner.tp2_moe ? set.cfg.experts : (set.cfg.experts / eff_ep_world);
        runner.ep_exp_start = runner.tp2_moe ? 0U : (eff_ep_rank * runner.ep_exp_count);
        runner.ep_vocab_count = set.cfg.vocab / eff_ep_world;
        runner.ep_vocab_start = eff_ep_rank * runner.ep_vocab_count;
        runner.ep_argmax_blocks = (runner.ep_vocab_count + 7U) / 8U;
    }
    runner.prefill_chunk = std::max(1U, prefill_chunk);
    runner.profile_prefill = profile_prefill;
    runner.profile_decode = profile_decode;
    {
        const bool split_kv_default = (profile == "fast" || profile == "turbo");
        runner.split_kv_enabled = parse_strict_flag("STRIX_NANO_SPLIT_KV", split_kv_default);
        if (profile == "exact" && runner.split_kv_enabled) {
            throw std::invalid_argument("STRIX_NANO_SPLIT_KV=1 is disallowed under --profile exact (changes FP reduction order)");
        }
        if (profile == "exact" && wmma_decode_enabled()) {
            throw std::invalid_argument("STRIX_NANO_WMMA_DECODE=1 is disallowed under --profile exact (FP16 activation rounding)");
        }
        const bool band128_req = bf16_band128_enabled();
        if (profile == "exact" && band128_req) {
            throw std::invalid_argument("STRIX_NANO_BF16_BAND128=1 is disallowed under --profile exact (enqueue_tight_rows changes FP32 reduction order vs raw BF16)");
        }
        if (dense_iu4a4_enabled() && dense_fmt != DenseFmt::IU4) {
            std::cerr << "WARNING: STRIX_NANO_DENSE_IU4A4 is enabled but --dense-fmt is not iu4; A4W4 dense tables will not be built\n";
        }
#ifdef __HIPCC__
        const bool band128_active = band128_req && (dense_fmt == DenseFmt::BF16);
        if (band128_req && dense_fmt != DenseFmt::BF16) {
            std::cerr << "WARNING: STRIX_NANO_BF16_BAND128 is enabled but --dense-fmt is not bf16; band128 packing skipped\n";
        }
#else
        const bool band128_active = false;
        if (band128_req) {
            std::cerr << "WARNING: STRIX_NANO_BF16_BAND128=1 requires a HIP backend; keeping raw BF16\n";
        }
#endif
#ifdef __HIPCC__
        const bool hc_f16_out = NanoRunner::hc_f16_out_enabled();
#else
        const bool hc_f16_out = false;
#endif
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        const bool mixer_ovl = NanoRunner::pf_mixer_overlap_enabled();
        const bool mapped_join = strix::hip::core::nano_mapped_join::mapped_decode_join_enabled();
#else
        const bool mixer_ovl = false;
        const bool mapped_join = false;
#endif
        std::cout << "Nano levers (rank " << eff_ep_rank << "): mixer_overlap=" << (mixer_ovl ? "on" : "off")
                  << " mapped_decode_join=" << (mapped_join ? "on" : "off")
                  << " split_kv=" << (runner.split_kv_enabled ? "on" : "off")
                  << " wmma_decode=" << (wmma_decode_enabled() ? "on" : "off")
                  << " gdp_fp16=" << (gdp_fp16_enabled() ? "on" : "off")
                  << " hc_f16_out=" << (hc_f16_out ? "on" : "off")
                  << " window_ring=" << (runner.window_ring_mode ? "on" : "off")
                  << " bf16_band128=" << (band128_active ? "on" : "off") << "\n";
    }
    if (!prompt_ids_file.empty()) {
        std::ifstream pif(prompt_ids_file);
        if (!pif) throw std::runtime_error("cannot open --prompt-ids-file " + prompt_ids_file);
        prompt_ids_str.assign((std::istreambuf_iterator<char>(pif)), {});
    }
    auto prompt = parse_ids(prompt_ids_str);
    if (prompt_fill > 0) {
        prompt.assign(prompt_fill, 1327U);
        prompt[0] = set.cfg.bos_id;
    }
    if (prompt.empty()) prompt.push_back(set.cfg.bos_id);
    if (!image_paths.empty() && vision_path.empty())
        throw std::invalid_argument("--image requires --vision MMPROJ.gguf");
    std::unique_ptr<gpu::Buffer<std::uint16_t>> d_vision_rows;
#ifdef STRIX_NEMOCHONK_VISION
    if (!serve_stdin && !image_paths.empty()) {
        if (concurrency > 1U)
            throw std::invalid_argument("--image currently supports --concurrency 1");
        if (distinct_prompts)
            throw std::invalid_argument("--image is not compatible with --distinct-prompts");
        const auto vt0 = Clock::now();
        vision::GgufWeights vw(std::filesystem::path(vision_path), vision_gguf_limits());
        VisionRecipe recipe;
        const VisionConfig vcfg = parse_gguf_vision_config(vw.info(), &recipe);
        if (vcfg.text_hidden_size != set.cfg.hidden) {
            throw std::runtime_error("vision: projection_dim (" + std::to_string(vcfg.text_hidden_size) +
                                     ") != language hidden (" + std::to_string(set.cfg.hidden) + ")");
        }
        VisionAdapter adapter(vcfg, std::string(64, '0'), recipe);
        vision::EncoderWeights ew;
        adapter.bind_gguf(vw, ew);
        const vision::EncoderConfig ecfg = adapter.config();
        std::unique_ptr<vision::EncoderBackend> enc;
#ifdef STRIX_NEMOCHONK_VISION_CUDA
        {
            std::string why;
            if (!vision::cuda_supported(ecfg, &why))
                throw std::runtime_error("vision: CUDA encoder does not support tower config: " + why);
            auto cuda_enc = std::make_unique<vision::CudaEncoder>(ecfg);
            cuda_enc->load(ew);
            enc = std::move(cuda_enc);
        }
#elif defined(STRIX_NEMOCHONK_VISION_HIP)
        {
            std::string why;
            if (!vision::hip_supported(ecfg, &why))
                throw std::runtime_error("vision: HIP encoder does not support tower config: " + why);
            auto hip_enc = std::make_unique<vision::Encoder>(ecfg);
            hip_enc->load(ew);
            enc = std::move(hip_enc);
        }
#else
        enc = std::make_unique<vision::ReferenceEncoder>(ecfg, ew);
#endif
        const double vload_ms = std::chrono::duration<double, std::milli>(Clock::now() - vt0).count();

        // Insert image tokens sequentially after [INST] (token 3), else after <s>, else at 0.
        size_t insert_at = (!prompt.empty() && prompt[0] == set.cfg.bos_id) ? 1U : 0U;
        {
            const auto it = std::find(prompt.begin(), prompt.end(), 3U /* [INST] */);
            if (it != prompt.end()) insert_at = static_cast<size_t>(it - prompt.begin()) + 1U;
        }
        std::vector<std::uint16_t> all_bf16;
        struct PendingSpan {
            unsigned prompt_pos = 0U;
            unsigned count = 0U;
            size_t row_offset = 0U;
        };
        std::vector<PendingSpan> spans;
        size_t total_img_tokens = 0U;
        const auto vt1 = Clock::now();
        for (size_t idx = 0; idx < image_paths.size(); ++idx) {
            const std::string &img_path = image_paths[idx];
            std::ifstream imf(img_path, std::ios::binary);
            if (!imf) throw std::runtime_error("vision: cannot open --image " + img_path);
            const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(imf)), {});
            const vision::Image img = vision::decode(bytes);
            const vision::PatchGrid grid = adapter.patches(img);
            const vision::PositionInputs pos_in = adapter.positions(ecfg, ew, grid);
            vision::EncoderOutput hidden = enc->encode(grid, pos_in);
            vision::ProjectedRows proj;
            adapter.project(hidden, grid, *enc, proj);
            const vision::SpanLayout lay = adapter.layout(grid);
            const auto img_tokens = build_image_prompt_tokens(lay.grid_h, lay.grid_w, vcfg);
            const size_t base_row = all_bf16.size() / vcfg.text_hidden_size;
            all_bf16.insert(all_bf16.end(), proj.bf16.begin(), proj.bf16.end());

            prompt.insert(prompt.begin() + static_cast<std::ptrdiff_t>(insert_at),
                          img_tokens.begin(), img_tokens.end());
            size_t row_cursor = 0U;
            for (size_t k = 0; k < img_tokens.size();) {
                if (img_tokens[k] != vcfg.image_token_id) { ++k; continue; }
                size_t run_end = k;
                while (run_end < img_tokens.size() && img_tokens[run_end] == vcfg.image_token_id) ++run_end;
                const unsigned n_run = static_cast<unsigned>(run_end - k);
                spans.push_back({static_cast<unsigned>(insert_at + k), n_run, base_row + row_cursor});
                row_cursor += n_run;
                k = run_end;
            }
            if (row_cursor != proj.rows)
                throw std::runtime_error("vision: image token count mismatch for " + img_path);
            insert_at += img_tokens.size();
            total_img_tokens += proj.rows;
            std::cout << "Vision [" << idx << "] " << img_path << " (" << img.width << "x" << img.height
                      << ") -> patches " << grid.grid_h << "x" << grid.grid_w
                      << ", grid " << lay.grid_h << "x" << lay.grid_w
                      << " (" << proj.rows << " rows, " << img_tokens.size() << " tokens, "
                      << enc->arithmetic() << ")\n";
        }
        const double venc_ms = std::chrono::duration<double, std::milli>(Clock::now() - vt1).count();
        std::cout << "Vision summary: " << image_paths.size() << " image(s), " << total_img_tokens
                  << " merged rows, max_image_size=" << vcfg.max_image_size
                  << ", load=" << std::fixed << std::setprecision(1) << vload_ms
                  << " ms, encode=" << venc_ms << " ms\n";
        d_vision_rows = std::make_unique<gpu::Buffer<std::uint16_t>>(all_bf16.size());
        gpu::check(STRIX_GN_API(MemcpyAsync)(d_vision_rows->p, all_bf16.data(),
                                             all_bf16.size() * sizeof(std::uint16_t),
                                             STRIX_GN_API(MemcpyHostToDevice), runner.stream));
        runner.embed_overrides.clear();
        runner.embed_overrides.reserve(spans.size());
        for (const auto &sp : spans) {
            runner.embed_overrides.push_back({
                sp.prompt_pos, sp.count, d_vision_rows->p + sp.row_offset * vcfg.text_hidden_size
            });
        }
        // Release vision tower VRAM before prefill/KV allocation if needed.
        enc.reset();
        gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
    }
#else
    if (!image_paths.empty() || !vision_path.empty())
        throw std::invalid_argument("--vision/--image requires building with -DSTRIX_NEMOCHONK_VISION=ON");
#endif
    std::vector<std::vector<unsigned>> distinct_slot_prompts;
    size_t max_prompt_len = prompt.size();
    if (distinct_prompts && concurrency > 1U) {
        distinct_slot_prompts = build_distinct_prompts(set, concurrency, prompt, prompt_ids_set || prompt_fill > 0);
        if (!distinct_prompt_files.empty()) {
            std::vector<std::vector<unsigned>> pool;
            std::stringstream fs(distinct_prompt_files);
            std::string fpath;
            while (std::getline(fs, fpath, ',')) {
                if (fpath.empty()) continue;
                std::ifstream pif(fpath);
                if (!pif) throw std::runtime_error("cannot open --distinct-prompt-files entry " + fpath);
                std::string s((std::istreambuf_iterator<char>(pif)), {});
                auto ids = parse_ids(s);
                if (ids.empty()) throw std::invalid_argument("empty --distinct-prompt-files entry " + fpath);
                pool.push_back(std::move(ids));
            }
            if (pool.empty()) throw std::invalid_argument("--distinct-prompt-files is empty");
            for (unsigned c = 0U; c < concurrency; ++c) {
                const auto &base = pool[c % pool.size()];
                const unsigned round = c / unsigned(pool.size());
                // Later rounds drop a per-slot head offset so repeated files do not share an identical prefix.
                const size_t drop = std::min<size_t>(size_t(round) * 37U + (round ? c : 0U), base.size() > 64U ? base.size() - 64U : 0U);
                distinct_slot_prompts[c].assign(base.begin() + std::ptrdiff_t(drop), base.end());
            }
        }
        prompt = distinct_slot_prompts[0];
        max_prompt_len = 0;
        for (const auto &dp : distinct_slot_prompts) {
            if (dp.size() > max_prompt_len) max_prompt_len = dp.size();
        }
    }
    const size_t mtp_verify_extra = (concurrency > 1U && mtp_draft > 0U) ? 1U : 0U;
    if (!serve_stdin && max_prompt_len + size_t(max_tokens) + mtp_verify_extra > size_t(ctx)) {
        throw std::invalid_argument("prompt length (" + std::to_string(max_prompt_len) +
                                    ") + max_tokens (" + std::to_string(max_tokens) +
                                    (mtp_verify_extra ? ") + 1 (MTP verify" : "") +
                                    ") exceeds --ctx (" + std::to_string(ctx) + ")");
    }
    const bool keep_dead_indexer = (strix::envcfg::lookup_unrecorded("STRIX_NANO_KEEP_DEAD_INDEXER") != nullptr) ||
                                   (strix::envcfg::lookup_unrecorded("STRIX_NANO_INDEXER_FORCE") != nullptr);
    runner.skip_indexer = !keep_dead_indexer;
    auto t0 = Clock::now();
    const unsigned load_ep_world = runner.window_ring_mode ? 1U : eff_ep_world;
    for (size_t i = 0; i < set.shards.size(); ++i)
        runner.store.load_shard_fast(set, i, eff_ep_rank, load_ep_world, runner.tp2_moe);
    runner.init_layers(set);
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    if (eff_ep_world > 1U) {
        if (!ep2_factory)
            throw std::runtime_error("EP2 transport factory not provided by run.cu");
        runner.ep_hooks = ep2_factory(eff_ep_rank, eff_ep_world, ep2_peer, ep2_timeout, set.cfg.latent);
        std::cout << "EP2 rank " << eff_ep_rank << " of " << eff_ep_world
                  << ": " << (runner.window_ring_mode
                      ? ("window_ring full-width (" + std::to_string(set.cfg.experts) + " experts")
                      : (runner.tp2_moe
                          ? ("tp_split INTER=2048/rank (all " + std::to_string(set.cfg.experts) + " experts")
                          : ("experts [" + std::to_string(runner.ep_exp_start) + ".." +
                             std::to_string(runner.ep_exp_start + runner.ep_exp_count - 1U) + "]")))
                  << (runner.window_ring_mode || runner.tp2_moe ? ")" : "")
                  << ", vocab [" << runner.ep_vocab_start << ".." << (runner.ep_vocab_start + runner.ep_vocab_count - 1U)
                  << "]\n";
    }
#endif
    if (!mtp_path.empty()) {
        const unsigned mtp_idx_dim = runner.skip_indexer ? 0U : set.cfg.idx_dim;
        ModelConfig mtp_cfg = set.cfg;
        mtp_cfg.idx_dim = mtp_idx_dim;
        runner.mtp_drafter = std::make_unique<MtpDrafter>(mtp_cfg, ctx, 40);
        runner.mtp_drafter->cfg.idx_dim = set.cfg.idx_dim;
        runner.mtp_drafter->load(mtp_path, eff_ep_rank, eff_ep_world, runner.tp2_moe);
    }
#ifdef __HIPCC__
    if (strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_SOA")) {
        runner.store.split_all_mxfp4_to_soa(runner.stream, "Main");
        if (runner.mtp_drafter) {
            runner.mtp_drafter->store.split_all_mxfp4_to_soa(runner.stream, "MTP");
        }
    }
    if (runner.mtp_drafter && draft_fmt != DenseFmt::BF16) {
        runner.mtp_drafter->store.quantize_all_dense(draft_fmt, runner.stream, "MTP");
    }
    if (dense_fmt != DenseFmt::BF16) {
        runner.store.quantize_all_dense(dense_fmt, runner.stream, "Main");
        if (dense_iu4a4_enabled() && dense_fmt == DenseFmt::IU4) {
            runner.store.build_all_a4w4_dense(runner.stream, "Main");
        }
    } else if (bf16_band128_enabled()) {
        runner.store.pack_all_dense_bf16_band128(runner.stream, "Main");
    }
    const HeadFmt eff_head_fmt =
        (head_fmt == HeadFmt::Auto)
            ? ((eff_ep_world > 1U && !runner.window_ring_mode) ? HeadFmt::IU4
                                   : (dense_fmt != DenseFmt::BF16 ? HeadFmt::Q8_0 : HeadFmt::BF16))
            : head_fmt;
    if (draft_head_fmt == HeadFmt::IU4 && eff_head_fmt != HeadFmt::IU4) {
        runner.draft_head_iu4 = runner.store.build_draft_head_iu4(runner.stream);
    }
    if (eff_head_fmt == HeadFmt::IU4) {
        runner.store.quantize_output_head_iu4(runner.stream, runner.ep_vocab_count);
        runner.use_iu4_head = true;
    } else if (eff_head_fmt == HeadFmt::Q8_0) {
        if (eff_ep_world > 1U && !runner.window_ring_mode) {
            std::cerr << "WARNING: TP2 output_head uses BF16 argmax (not Q8_0 screened) for {val,id} reduction\n";
        } else {
            runner.store.quantize_output_head_q8(runner.stream, runner.ep_vocab_count);
            if (!screen_bits_set) screen_bits = 6U;
        }
    }
    if (runner.mtp_drafter && draft_shortlist_k > 0U && draft_shortlist_k < set.cfg.vocab) {
        strix::spec::DraftShortlist sl;
        if (!draft_shortlist_file.empty()) {
            std::ifstream f(draft_shortlist_file);
            if (!f) throw std::runtime_error("cannot open --draft-shortlist-file: " + draft_shortlist_file);
            std::vector<std::uint32_t> ranked;
            std::uint32_t vid = 0;
            while (f >> vid && ranked.size() < draft_shortlist_k) ranked.push_back(vid);
            sl = strix::spec::build_draft_shortlist_from_ranked_ids(ranked, set.cfg.vocab);
        } else {
            std::vector<std::uint64_t> freqs(set.cfg.vocab);
            for (std::size_t i = 0; i < freqs.size(); ++i) freqs[i] = static_cast<std::uint64_t>(set.cfg.vocab - i);
            sl = strix::spec::build_draft_shortlist_from_frequencies(freqs, draft_shortlist_k);
        }
        unsigned local_k = 0U;
        const bool shard_sl = (eff_ep_world > 1U) && (strix::envcfg::lookup_unrecorded("STRIX_NANO_DRAFT_SL_SHARD") != nullptr);
        if (eff_ep_world > 1U && !shard_sl &&
            runner.store.build_draft_shortlist_iu4_hip_from_gguf(set, sl, runner.stream,
                                                                 runner.draft_head_shortlist_iu4,
                                                                 runner.draft_shortlist_to_vocab,
                                                                 &local_k)) {
            runner.draft_shortlist_enabled = true;
            runner.draft_shortlist_replicated = true;
            runner.draft_shortlist_k = local_k;
            runner.draft_shortlist_blocks = std::min<unsigned>((local_k + 7U) / 8U, runner.argmax_blocks);
        } else if (runner.store.build_draft_shortlist_iu4_hip(sl, runner.stream,
                                                              runner.draft_head_shortlist_iu4,
                                                              runner.draft_shortlist_to_vocab,
                                                              eff_ep_world > 1U ? runner.ep_vocab_start : 0U,
                                                              eff_ep_world > 1U ? runner.ep_vocab_count : 0U,
                                                              &local_k)) {
            runner.draft_shortlist_enabled = true;
            runner.draft_shortlist_replicated = false;
            runner.draft_shortlist_k = local_k;
            runner.draft_shortlist_blocks = (local_k > 0U)
                ? std::min<unsigned>((local_k + 7U) / 8U,
                                     eff_ep_world > 1U ? runner.ep_argmax_blocks : runner.argmax_blocks)
                : 0U;
        }
    }
#else
    if (!strix::envcfg::lookup_unrecorded("STRIX_NANO_MOE_B17")) {
        runner.store.split_all_mxfp4_to_soa(runner.stream, "Main");
        if (runner.mtp_drafter) {
            runner.mtp_drafter->store.split_all_mxfp4_to_soa(runner.stream, "MTP");
        }
    }
    if (runner.mtp_drafter && draft_fmt != DenseFmt::BF16) {
        runner.mtp_drafter->store.quantize_all_dense(draft_fmt, runner.stream, "MTP");
    }
    if (draft_head_fmt == HeadFmt::IU4 && dense_fmt != DenseFmt::IU4) {
        auto it_out = runner.store.map.find("output.weight");
        if (it_out != runner.store.map.end() && it_out->second.dtype == GgmlType::BF16) {
            runner.draft_head_iu4 = runner.store.build_draft_head_iu4_cuda(
                reinterpret_cast<const std::uint16_t *>(it_out->second.dev->p),
                size_t(it_out->second.info->dims[1]), size_t(it_out->second.info->dims[0]),
                runner.stream);
        }
    }
    if (runner.mtp_drafter && draft_shortlist_k > 0U && draft_shortlist_k < set.cfg.vocab) {
        strix::spec::DraftShortlist sl;
        if (!draft_shortlist_file.empty()) {
            std::ifstream f(draft_shortlist_file);
            if (!f) throw std::runtime_error("cannot open --draft-shortlist-file: " + draft_shortlist_file);
            std::vector<std::uint32_t> ranked;
            std::uint32_t vid = 0;
            while (f >> vid && ranked.size() < draft_shortlist_k) ranked.push_back(vid);
            sl = strix::spec::build_draft_shortlist_from_ranked_ids(ranked, set.cfg.vocab);
        } else {
            // Deterministic frequency proxy: ascending token id (special + most frequent BPE merges).
            std::vector<std::uint64_t> freqs(set.cfg.vocab);
            for (std::size_t i = 0; i < freqs.size(); ++i) freqs[i] = static_cast<std::uint64_t>(set.cfg.vocab - i);
            sl = strix::spec::build_draft_shortlist_from_frequencies(freqs, draft_shortlist_k);
        }
        if (runner.store.build_draft_shortlist_iu4_cuda(sl, runner.stream,
                                                        runner.draft_head_shortlist_iu4,
                                                        runner.draft_shortlist_to_vocab)) {
            runner.draft_shortlist_k = unsigned(sl.top_k);
            runner.draft_shortlist_blocks = std::min<unsigned>((runner.draft_shortlist_k + 7U) / 8U,
                                                               runner.soa_argmax_blocks);
        }
    }
    (void)draft_shortlist_k_set;
    if (screened_bits > 0 && (dense_fmt == DenseFmt::BF16 || screened_bits_set)) {
        const auto &out_w = runner.store.req("output.weight");
        if (out_w.dtype == GgmlType::BF16) {
            auto sh_ptr = std::make_unique<ExactScreenedHead>();
            if (sh_ptr->init(reinterpret_cast<const std::uint16_t *>(out_w.dev->p),
                             set.cfg.vocab, set.cfg.hidden, screened_bits, runner.stream))
                runner.screened_head = std::move(sh_ptr);
        }
    }
    if (dense_fmt != DenseFmt::BF16) {
        runner.store.quantize_all_dense(dense_fmt, runner.stream, "Main");
        if (!runner.screened_head)
            runner.store.quantize_output_head_soa(dense_fmt, runner.stream);
    }
#endif
#ifndef __HIPCC__
    if (!prefill_chunk_set) {
        size_t fb = 0, tb = 0;
        gpu::check(STRIX_GN_API(MemGetInfo)(&fb, &tb));
        if (fb >= (12ULL << 30)) runner.prefill_chunk = 8192U;
    }
#else
    if (!prefill_chunk_set && eff_ep_world == 1U) {
        size_t fb = 0, tb = 0;
        gpu::check(STRIX_GN_API(MemGetInfo)(&fb, &tb));
        if (fb >= (4ULL << 30)) runner.prefill_chunk = 4096U;
    }
#endif
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    if (eff_ep_world > 1U)
        runner.agree_ep_policy(runner.mtp_drafter ? mtp_draft : 0U, profile, concurrency);
#endif
    runner.ensure_prefill_scratch(std::max(runner.prefill_chunk, std::max(mtp_draft + 1, concurrency * (mtp_draft > 0U ? 2U : 1U))));
    if (concurrency > 1U) runner.init_multislot(concurrency, mtp_draft > 0U && runner.mtp_drafter != nullptr);
#ifndef __HIPCC__
    runner.preconfigure_cuda_dyn_smem();
#endif
#ifdef __HIPCC__
    runner.init_screened_head(screen_bits);
#else
    (void)screen_bits;
#endif
    gpu::check(STRIX_GN_API(DeviceSynchronize)());
    double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    size_t free_b = 0, total_b = 0;
    gpu::check(STRIX_GN_API(MemGetInfo)(&free_b, &total_b));
#ifdef __HIPCC__
    // hip_x16_tmp / hip_x16_act are pre-allocated in init_multislot() for C > 8.
    const bool multislot_graph_ok = true;
#else
    const bool multislot_graph_ok = true;
#endif
    std::cout << std::fixed << std::setprecision(2) << "Loaded "
              << (double(runner.store.total_bytes) / double(1ULL << 30)) << " GiB in " << load_s
              << " s | chunk=" << runner.prefill_chunk
              << " graph=" << (!use_graph ? "off" : (!multislot_graph_ok ? "off(c>8)" : "on"))
              << " concurrency=" << concurrency
              << " mtp=" << (runner.mtp_drafter ? "loaded" : "off")
              << " indexer=" << (runner.skip_indexer ? "skip(dead)" : "append")
              << " | VRAM=" << (double(total_b - free_b) / double(1ULL << 30)) << " / "
              << (double(total_b) / double(1ULL << 30)) << " GiB\n";

    const bool use_mtp = (mtp_draft > 0 && runner.mtp_drafter != nullptr);

#if defined(STRIX_NANO_HAS_BLAS) && !defined(__HIPCC__)
    // Warm up lazy cuBLAS handle/heuristics before timed prefill so gdp_q doesn't pay ~228 ms cold init.
    if (runner.pf.x_bf16 && runner.pf.y && runner.pf.x_bf16->n >= 64ULL * 64ULL && runner.pf.y->n >= 64ULL * 64ULL) {
        runner.cublas.gemm_bf16_f32(runner.pf.x_bf16->p, runner.pf.x_bf16->p, runner.pf.y->p, 64, 64, 64, runner.stream);
        gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
    }
    if (dense_fmt != DenseFmt::BF16 && prompt.size() > 8U) {
        const unsigned warm_t = unsigned(std::min<size_t>(runner.prefill_chunk, prompt.size()));
        runner.warmup_fp8_dense(warm_t);
    }
    if (concurrency >= 16U || (concurrency > 1U && use_mtp && (concurrency * 2U) >= 16U)) {
        if (!runner.pf.w_bf16_tmp || runner.pf.w_bf16_tmp->n < 12288ULL * 4096ULL)
            runner.pf.w_bf16_tmp = std::make_unique<gpu::Buffer<std::uint16_t>>(12288ULL * 4096ULL);
        if (dense_fmt != DenseFmt::BF16) {
            if (concurrency >= 16U) runner.warmup_fp8_dense(concurrency);
            if (use_mtp && (concurrency * 2U) >= 16U) runner.warmup_fp8_dense(concurrency * 2U);
        }
        if (use_mtp && concurrency >= 16U) {
            runner.warmup_fp8_dense(concurrency, &runner.mtp_drafter->store);
        }
    }
#endif

    if (use_mtp) {
        runner.ensure_prefill_scratch(std::max(runner.prefill_chunk, mtp_draft + 1));
        runner.ensure_gdp_snaps(mtp_draft + 1);
    }

    if (serve_stdin) {
        if (concurrency > 1U)
            throw std::invalid_argument("--serve-stdin requires --concurrency 1");
        if (distinct_prompts)
            throw std::invalid_argument("--serve-stdin is not compatible with --distinct-prompts");
        if (pf_window_ring)
            throw std::invalid_argument("--serve-stdin is not compatible with STRIX_NANO_PF_WINDOW_RING=1");
        bool serve_vision_ok = false;
#ifdef STRIX_NEMOCHONK_VISION
        std::unique_ptr<vision::GgufWeights> srv_vw;
        VisionConfig srv_vcfg{};
        VisionRecipe srv_recipe{};
        std::unique_ptr<VisionAdapter> srv_adapter;
        vision::EncoderWeights srv_ew;
        vision::EncoderConfig srv_ecfg{};
        std::unique_ptr<vision::EncoderBackend> srv_enc;
        vision::EmbeddingCache srv_embed_cache;
        if (!vision_path.empty()) {
            const auto vt0 = Clock::now();
            srv_vw = std::make_unique<vision::GgufWeights>(std::filesystem::path(vision_path), vision_gguf_limits());
            srv_vcfg = parse_gguf_vision_config(srv_vw->info(), &srv_recipe);
            if (srv_vcfg.text_hidden_size != set.cfg.hidden) {
                throw std::runtime_error("vision: projection_dim (" + std::to_string(srv_vcfg.text_hidden_size) +
                                         ") != language hidden (" + std::to_string(set.cfg.hidden) + ")");
            }
            srv_adapter = std::make_unique<VisionAdapter>(srv_vcfg, std::string(64, '0'), srv_recipe);
            srv_adapter->bind_gguf(*srv_vw, srv_ew);
            srv_ecfg = srv_adapter->config();
#ifdef STRIX_NEMOCHONK_VISION_CUDA
            {
                std::string why;
                if (!vision::cuda_supported(srv_ecfg, &why))
                    throw std::runtime_error("vision: CUDA encoder does not support tower config: " + why);
                auto cuda_enc = std::make_unique<vision::CudaEncoder>(srv_ecfg);
                cuda_enc->load(srv_ew);
                srv_enc = std::move(cuda_enc);
            }
#elif defined(STRIX_NEMOCHONK_VISION_HIP)
            {
                std::string why;
                if (!vision::hip_supported(srv_ecfg, &why))
                    throw std::runtime_error("vision: HIP encoder does not support tower config: " + why);
                auto hip_enc = std::make_unique<vision::Encoder>(srv_ecfg);
                hip_enc->load(srv_ew);
                srv_enc = std::move(hip_enc);
            }
#else
            srv_enc = std::make_unique<vision::ReferenceEncoder>(srv_ecfg, srv_ew);
#endif
            serve_vision_ok = true;
            const double vload_ms = std::chrono::duration<double, std::milli>(Clock::now() - vt0).count();
            size_t fb2 = 0, tb2 = 0;
            gpu::check(STRIX_GN_API(MemGetInfo)(&fb2, &tb2));
            std::cout << "Vision tower resident: load=" << std::fixed << std::setprecision(1) << vload_ms
                      << " ms | VRAM=" << std::setprecision(2)
                      << (double(tb2 - fb2) / double(1ULL << 30)) << " / "
                      << (double(tb2) / double(1ULL << 30)) << " GiB\n";
        }
#endif
        std::cout << "SERVE_READY {\"ctx\":" << ctx
                  << ",\"vision\":" << (serve_vision_ok ? "true" : "false")
                  << ",\"mtp\":" << (use_mtp ? "true" : "false")
                  << "}\n" << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            const auto first_non_ws = line.find_first_not_of(" \t\r\n");
            if (first_non_ws == std::string::npos) continue;
            try {
                ServeRequest req;
                parse_serve_request_json(line, req);
                if (req.quit) {
                    std::cout << "SERVE_BYE\n" << std::flush;
                    return 0;
                }
                const unsigned turn_max_tokens = req.max_tokens > 0U ? req.max_tokens : max_tokens;
                const bool turn_stream_stdout = req.has_stream ? req.stream : false;
                const std::string turn_stream_out = req.stream_out;

                std::string turn_pids_str = req.prompt_ids;
                if (!req.prompt_ids_file.empty()) {
                    std::ifstream pif(req.prompt_ids_file);
                    if (!pif) throw std::runtime_error("cannot open prompt_ids_file " + req.prompt_ids_file);
                    turn_pids_str.assign((std::istreambuf_iterator<char>(pif)), {});
                }
                std::vector<unsigned> turn_prompt = turn_pids_str.empty()
                    ? std::vector<unsigned>{set.cfg.bos_id}
                    : parse_ids(turn_pids_str);
                if (turn_prompt.empty()) turn_prompt.push_back(set.cfg.bos_id);

                // Reset transient per-turn state while keeping weights/vision/MTP resident.
                runner.reset_single_gdp();
                runner.embed_overrides.clear();
                d_vision_rows.reset();
                gpu::check(STRIX_GN_API(MemsetAsync)(runner.bad_flag.p, 0, sizeof(unsigned), runner.stream));
                double encode_ms = 0.0;
                std::uint64_t vis_cache_hits = 0U;

#ifdef STRIX_NEMOCHONK_VISION
                if (req.has_images && !req.images.empty()) {
                    if (!srv_enc) throw std::invalid_argument("request contains images but server was started without --vision");
                    size_t insert_at = (!turn_prompt.empty() && turn_prompt[0] == set.cfg.bos_id) ? 1U : 0U;
                    {
                        const auto it = std::find(turn_prompt.begin(), turn_prompt.end(), 3U /* [INST] */);
                        if (it != turn_prompt.end()) insert_at = static_cast<size_t>(it - turn_prompt.begin()) + 1U;
                    }
                    std::vector<std::uint16_t> all_bf16;
                    struct PendingSpan {
                        unsigned prompt_pos = 0U;
                        unsigned count = 0U;
                        size_t row_offset = 0U;
                    };
                    std::vector<PendingSpan> spans;
                    const auto vt1 = Clock::now();
                    for (size_t idx = 0; idx < req.images.size(); ++idx) {
                        const std::string &img_path = req.images[idx];
                        std::ifstream imf(img_path, std::ios::binary);
                        if (!imf) throw std::runtime_error("vision: cannot open image " + img_path);
                        const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(imf)), {});
                        const auto key = vision::EmbeddingCacheKey::make(bytes, srv_ecfg, srv_adapter->identity());
                        auto cached = srv_embed_cache.get(key);
                        vision::ProjectedRows proj;
                        vision::SpanLayout lay;
                        if (cached) {
                            ++vis_cache_hits;
                            proj = cached->projected;
                            lay = cached->layout;
                        } else {
                            const vision::Image img = vision::decode(bytes);
                            const vision::PatchGrid grid = srv_adapter->patches(img);
                            const vision::PositionInputs pos_in = srv_adapter->positions(srv_ecfg, srv_ew, grid);
                            vision::EncoderOutput hidden = srv_enc->encode(grid, pos_in);
                            srv_adapter->project(hidden, grid, *srv_enc, proj);
                            lay = srv_adapter->layout(grid);
                            srv_embed_cache.put(key, proj, lay);
                        }
                        const auto img_tokens = build_image_prompt_tokens(lay.grid_h, lay.grid_w, srv_vcfg);
                        const size_t base_row = all_bf16.size() / srv_vcfg.text_hidden_size;
                        all_bf16.insert(all_bf16.end(), proj.bf16.begin(), proj.bf16.end());

                        turn_prompt.insert(turn_prompt.begin() + static_cast<std::ptrdiff_t>(insert_at),
                                           img_tokens.begin(), img_tokens.end());
                        size_t row_cursor = 0U;
                        for (size_t k = 0; k < img_tokens.size();) {
                            if (img_tokens[k] != srv_vcfg.image_token_id) { ++k; continue; }
                            size_t run_end = k;
                            while (run_end < img_tokens.size() && img_tokens[run_end] == srv_vcfg.image_token_id) ++run_end;
                            const unsigned n_run = static_cast<unsigned>(run_end - k);
                            spans.push_back({static_cast<unsigned>(insert_at + k), n_run, base_row + row_cursor});
                            row_cursor += n_run;
                            k = run_end;
                        }
                        if (row_cursor != proj.rows)
                            throw std::runtime_error("vision: image token count mismatch for " + img_path);
                        insert_at += img_tokens.size();
                    }
                    encode_ms = std::chrono::duration<double, std::milli>(Clock::now() - vt1).count();
                    d_vision_rows = std::make_unique<gpu::Buffer<std::uint16_t>>(all_bf16.size());
                    gpu::check(STRIX_GN_API(MemcpyAsync)(d_vision_rows->p, all_bf16.data(),
                                                         all_bf16.size() * sizeof(std::uint16_t),
                                                         STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                    runner.embed_overrides.reserve(spans.size());
                    for (const auto &sp : spans) {
                        runner.embed_overrides.push_back({
                            sp.prompt_pos, sp.count, d_vision_rows->p + sp.row_offset * srv_vcfg.text_hidden_size
                        });
                    }
                    gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                }
#else
                if (req.has_images && !req.images.empty())
                    throw std::invalid_argument("server built without STRIX_NEMOCHONK_VISION");
#endif
                if (turn_prompt.size() + size_t(turn_max_tokens) > size_t(ctx)) {
                    throw std::invalid_argument("prompt length (" + std::to_string(turn_prompt.size()) +
                                                ") + max_tokens (" + std::to_string(turn_max_tokens) +
                                                ") exceeds --ctx (" + std::to_string(ctx) + ")");
                }

                // Prefill
                const auto tp0 = Clock::now();
                unsigned tpos = 0U;
                const unsigned tchunk = runner.prefill_chunk;
                for (size_t off = 0; off < turn_prompt.size(); off += tchunk) {
                    const unsigned t = unsigned(std::min<size_t>(tchunk, turn_prompt.size() - off));
                    gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, turn_prompt.data() + off,
                                                         t * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice),
                                                         runner.stream));
                    gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &tpos, sizeof(unsigned),
                                                         STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                    runner.override_active = !runner.embed_overrides.empty();
                    runner.active_override_pos0 = tpos;
                    runner.forward_batch_device(t, runner.d_pos.p, false);
                    runner.override_active = false;
                    if (use_mtp && t > 1U) {
                        const float *h_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
                        runner.warm_mtp_kv_batch(t - 1U, runner.pf.d_tok_ids->p + 1U, h_src, runner.d_pos.p, mtp_h_first);
                    }
                    tpos += t;
                }
                runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                unsigned tnext = 0U, tbad = 0U;
                gpu::check(STRIX_GN_API(MemcpyAsync)(&tnext, runner.d_batch_best_id.p, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(&tbad, runner.bad_flag.p, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                if (use_mtp) {
                    const unsigned last_t = unsigned((turn_prompt.size() - 1) % tchunk);
                    const float *h_last = (mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p) +
                                          size_t(last_t) * set.cfg.hidden;
                    gpu::check(STRIX_GN_API(MemcpyAsync)(runner.mtp_prev_h.p, h_last, set.cfg.hidden * sizeof(float),
                                                         STRIX_GN_API(MemcpyDeviceToDevice), runner.stream));
                }
                gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                const double tprefill_s = std::chrono::duration<double>(Clock::now() - tp0).count();
                if (tbad) throw std::runtime_error("non-finite logits on prefill");

                std::ofstream tstream_file;
                if (!turn_stream_out.empty()) {
                    tstream_file.open(turn_stream_out, std::ios::binary | std::ios::trunc);
                    if (!tstream_file) throw std::runtime_error("cannot open stream_out " + turn_stream_out);
                }
                auto temit = [&](unsigned tid) {
                    if (set.vocab_tokens.empty() || tid >= set.vocab_tokens.size()) return;
                    const std::string &piece = set.vocab_tokens[tid];
                    if (tstream_file.is_open()) {
                        tstream_file.write(piece.data(), static_cast<std::streamsize>(piece.size()));
                        tstream_file.flush();
                    }
                    if (turn_stream_stdout) {
                        std::cout.write(piece.data(), static_cast<std::streamsize>(piece.size()));
                        std::cout.flush();
                    }
                };

                std::vector<unsigned> tgen;
                tgen.reserve(std::min<size_t>(turn_max_tokens, 65536U));
                tgen.push_back(tnext);
                temit(tnext);

                const auto td0 = Clock::now();
                auto tlast_tp = td0;
                size_t tlast_gen = 1U;
                size_t trounds = 0U, tdrafted = 0U, taccepted = 0U;
                if (use_mtp) {
                    unsigned h_draft[5]{}, h_target[6]{};
                    strix::spec::AdaptiveMtpConfig srv_ap_cfg;
                    srv_ap_cfg.max_k = mtp_draft;
                    strix::spec::AdaptiveMtpPlanner srv_mtp_planner(srv_ap_cfg);
                    while (tgen.size() < turn_max_tokens && tnext != set.cfg.eos_id) {
                        const unsigned remaining = unsigned(turn_max_tokens - tgen.size());
                        const unsigned K = mtp_adaptive
                            ? srv_mtp_planner.choose_k(remaining, mtp_draft)
                            : std::min(mtp_draft, remaining > 0 ? remaining - 1U : 0U);
                        if (K == 0U) {
                            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, &tnext, sizeof(unsigned),
                                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &tpos, sizeof(unsigned),
                                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                            runner.forward_batch_device(1, runner.d_pos.p, false);
                            runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                            gpu::check(STRIX_GN_API(MemcpyAsync)(&tnext, runner.d_batch_best_id.p, sizeof(unsigned),
                                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                            tgen.push_back(tnext);
                            temit(tnext);
                            if (mtp_adaptive) {
                                srv_mtp_planner.observe_acceptance(0U, 0U);
                                ++tpos;
                                if (remaining > 1U) continue;
                            }
                            break;
                        }
                        const unsigned pos_m1 = tpos - 1U;
                        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_token_id.p, &tnext, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &pos_m1, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                        if (use_graph && runner.ep_world == 1U) {
                            runner.mtp_graphs[K].launch(runner.stream, [&]() { runner.mtp_round_body(K, mtp_h_first); });
                        } else {
                            runner.mtp_round_body(K, mtp_h_first);
                        }
                        gpu::check(STRIX_GN_API(MemcpyAsync)(h_draft, runner.d_draft_ids.p, K * sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                        gpu::check(STRIX_GN_API(MemcpyAsync)(h_target, runner.d_batch_best_id.p, (K + 1) * sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                        gpu::check(STRIX_GN_API(MemcpyAsync)(&tbad, runner.bad_flag.p, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                        gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                        if (tbad) throw std::runtime_error("non-finite logits during MTP verify");

                        unsigned accepted = 0U;
                        while (accepted < K && h_target[accepted] == h_draft[accepted]) ++accepted;
                        if (mtp_adaptive) srv_mtp_planner.observe_acceptance(K, accepted);
                        ++trounds;
                        tdrafted += K;
                        taccepted += accepted;
                        for (unsigned i = 0U; i < accepted && tgen.size() < turn_max_tokens; ++i) {
                            tgen.push_back(h_draft[i]);
                            temit(h_draft[i]);
                            if (h_draft[i] == set.cfg.eos_id) { tnext = set.cfg.eos_id; break; }
                        }
                        if (tnext != set.cfg.eos_id && tgen.size() < turn_max_tokens) {
                            tnext = h_target[accepted];
                            tgen.push_back(tnext);
                            temit(tnext);
                        }
                        if (tgen.size() - tlast_gen >= 512U ||
                            std::chrono::duration<double>(Clock::now() - tlast_tp).count() >= 5.0) {
                            const double el = std::chrono::duration<double>(Clock::now() - td0).count();
                            const double rate = double(tgen.size() > 1 ? tgen.size() - 1 : 0) / std::max(el, 1e-9);
                            const double acc_pct = 100.0 * double(taccepted) / std::max<size_t>(1, tdrafted);
                            std::cerr << "[progress] tok=" << tgen.size() << "/" << turn_max_tokens
                                      << " pos=" << (tpos + accepted + 1U)
                                      << " rate=" << std::fixed << std::setprecision(1) << rate << " tok/s"
                                      << " mtp_acc=" << acc_pct << "%\n" << std::flush;
                            tlast_tp = Clock::now();
                            tlast_gen = tgen.size();
                        }
                        if (accepted < K) runner.restore_gdp_snap(accepted);
                        const float *hv_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
                        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.mtp_prev_h.p, hv_src + size_t(accepted) * set.cfg.hidden,
                                                             set.cfg.hidden * sizeof(float),
                                                             STRIX_GN_API(MemcpyDeviceToDevice), runner.stream));
                        if (accepted == K && tnext != set.cfg.eos_id && tgen.size() < turn_max_tokens) {
                            const unsigned warm_pos = tpos + K - 1U;
                            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &warm_pos, sizeof(unsigned),
                                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                            runner.warm_mtp_kv_batch(1U, runner.pf.d_tok_ids->p + K,
                                                     hv_src + size_t(K - 1U) * set.cfg.hidden,
                                                     runner.d_pos.p, mtp_h_first);
                        }
                        tpos += accepted + 1U;
                    }
                } else {
                    for (unsigned step = 1U; step < turn_max_tokens && tnext != set.cfg.eos_id; ++step) {
                        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, &tnext, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &tpos, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                        if (use_graph && (runner.ep_world == 1U || runner.window_ring_mode)) {
                            runner.decode_graph.launch(runner.stream, [&]() {
                                runner.forward_batch_device(1, runner.d_pos.p, false);
                                runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                            });
                        } else {
                            runner.forward_batch_device(1, runner.d_pos.p, false);
                            runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                        }
                        gpu::check(STRIX_GN_API(MemcpyAsync)(&tnext, runner.d_batch_best_id.p, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                        gpu::check(STRIX_GN_API(MemcpyAsync)(&tbad, runner.bad_flag.p, sizeof(unsigned),
                                                             STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                        gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                        if (tbad) throw std::runtime_error("non-finite logits at decode step " + std::to_string(step));
                        tgen.push_back(tnext);
                        temit(tnext);
                        if (tgen.size() - tlast_gen >= 512U ||
                            std::chrono::duration<double>(Clock::now() - tlast_tp).count() >= 5.0) {
                            const double el = std::chrono::duration<double>(Clock::now() - td0).count();
                            const double rate = double(tgen.size() > 1 ? tgen.size() - 1 : 0) / std::max(el, 1e-9);
                            std::cerr << "[progress] tok=" << tgen.size() << "/" << turn_max_tokens
                                      << " pos=" << (tpos + 1U)
                                      << " rate=" << std::fixed << std::setprecision(1) << rate << " tok/s\n" << std::flush;
                            tlast_tp = Clock::now();
                            tlast_gen = tgen.size();
                        }
                        ++tpos;
                    }
                }
                gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                const double tdecode_s = std::chrono::duration<double>(Clock::now() - td0).count();
                const size_t n_dec = tgen.size() > 1 ? tgen.size() - 1 : 0;
                const double dtps = double(n_dec) / std::max(tdecode_s, 1e-9);
                const double mtp_acc = tdrafted > 0 ? (100.0 * double(taccepted) / double(tdrafted)) : 0.0;
                const char *stop_reason = (tnext == set.cfg.eos_id) ? "eos" : "length";
                if (turn_stream_stdout) std::cout << "\n";
                std::cout << std::fixed << std::setprecision(2)
                          << "SERVE_DONE {\"ok\":true,\"prefill_tokens\":" << turn_prompt.size()
                          << ",\"gen_tokens\":" << tgen.size()
                          << ",\"encode_ms\":" << encode_ms
                          << ",\"prefill_s\":" << tprefill_s
                          << ",\"decode_s\":" << tdecode_s
                          << ",\"decode_tps\":" << dtps
                          << ",\"mtp_acc\":" << mtp_acc
                          << ",\"vis_cache_hits\":" << vis_cache_hits
                          << ",\"stop\":\"" << stop_reason << "\"}\n" << std::flush;
            } catch (const std::exception &ex) {
                std::cout << "SERVE_ERROR {\"ok\":false,\"error\":\""
                          << json_escape_str(ex.what()) << "\"}\n" << std::flush;
            }
        }
        std::cout << "SERVE_BYE\n" << std::flush;
        return 0;
    }

    // Prefill
    auto p0 = Clock::now();
    unsigned pos = 0;
    const unsigned chunk = runner.prefill_chunk;
    if (pf_window_ring && prompt.size() > chunk) {
        if (use_mtp)
            throw std::invalid_argument("--mtp is not yet supported with STRIX_NANO_PF_WINDOW_RING=1");
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        const std::string ring_spec = "nano-ring|L=" + std::to_string(set.cfg.n_layers) +
                                      "|H=" + std::to_string(set.cfg.hidden) +
                                      "|E=" + std::to_string(set.cfg.experts) +
                                      "|prof=" + profile +
                                      "|dfmt=" + dense_fmt_name(dense_fmt) +
                                      "|hfmt=" + head_fmt_name(head_fmt) +
                                      "|split_kv=" + std::to_string(runner.split_kv_enabled ? 1 : 0) +
                                      "|skip_idx=" + std::to_string(runner.skip_indexer ? 1 : 0) +
                                      "|W=" + std::to_string(chunk) +
                                      "|P=" + std::to_string(prompt.size());
        const std::uint64_t ring_id = strix::pair::layers::fnv(
            strix::pair::layers::fnv(14695981039346656037ULL, ring_spec),
            std::span<const std::uint32_t>(prompt.data(), prompt.size()));
        const auto rs = runner.prefill_window_ring(prompt, chunk, ring_id);
        pos = static_cast<unsigned>(prompt.size());
        std::cout << "RING rank " << runner.ep_rank
                  << " windows_here=" << rs.windows_here
                  << " run_ms=" << rs.run_ms << " wait_ms=" << rs.wait_ms
                  << " load_ms=" << rs.load_ms << " save_ms=" << rs.save_ms
                  << " sent=" << rs.sent << " B recv=" << rs.received << " B\n";
#else
        throw std::runtime_error("STRIX_NANO_PF_WINDOW_RING=1 requires a HIP EP2 build (--ep2-world 2)");
#endif
    } else
    for (size_t off = 0; off < prompt.size(); off += chunk) {
        const unsigned t = unsigned(std::min<size_t>(chunk, prompt.size() - off));
        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, prompt.data() + off,
                                             t * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice),
                                             runner.stream));
        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &pos, sizeof(unsigned),
                                             STRIX_GN_API(MemcpyHostToDevice), runner.stream));
        const double chunk_t0 = profile_prefill ? std::chrono::duration<double>(Clock::now() - p0).count() : 0.0;
        runner.override_active = !runner.embed_overrides.empty();
        runner.active_override_pos0 = pos;
        runner.forward_batch_device(t, runner.d_pos.p, false);
        runner.override_active = false;
        if (profile_prefill) {
            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
            const double chunk_dt = std::chrono::duration<double>(Clock::now() - p0).count() - chunk_t0;
            std::cout << "  [chunk off=" << off << " t=" << t << "] " << std::fixed << std::setprecision(2)
                      << (chunk_dt * 1000.0) << " ms (" << (double(t) / std::max(chunk_dt, 1e-9)) << " tok/s)\n";
        }
        if (use_mtp) {
            const float *h_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
            if (off > 0U) {
                const unsigned prev_pos_host = pos - 1U;
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_mtp_pos[0].p, &prev_pos_host, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                runner.warm_mtp_kv_batch(1U, runner.pf.d_tok_ids->p, runner.mtp_prev_h.p,
                                         runner.d_mtp_pos[0].p, mtp_h_first);
            }
            if (t > 1U) {
                runner.warm_mtp_kv_batch(t - 1U, runner.pf.d_tok_ids->p + 1U, h_src, runner.d_pos.p, mtp_h_first);
            }
            if (off + t < prompt.size()) {
                gpu::check(STRIX_GN_API(MemcpyAsync)(
                    runner.mtp_prev_h.p, h_src + size_t(t - 1U) * set.cfg.hidden,
                    set.cfg.hidden * sizeof(float), STRIX_GN_API(MemcpyDeviceToDevice), runner.stream));
            }
        }
        pos += t;
    }
    runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
    unsigned next_id = 0, bad = 0;
    gpu::check(STRIX_GN_API(MemcpyAsync)(&next_id, runner.d_batch_best_id.p, sizeof(unsigned),
                                         STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
    gpu::check(STRIX_GN_API(MemcpyAsync)(&bad, runner.bad_flag.p, sizeof(unsigned),
                                         STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
    if (use_mtp) {
        const unsigned last_t = unsigned((prompt.size() - 1) % chunk);
        const float *h_last = (mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p) +
                              size_t(last_t) * set.cfg.hidden;
        gpu::check(STRIX_GN_API(MemcpyAsync)(runner.mtp_prev_h.p, h_last, set.cfg.hidden * sizeof(float),
                                             STRIX_GN_API(MemcpyDeviceToDevice), runner.stream));
    }
    gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
    double prefill_s = std::chrono::duration<double>(Clock::now() - p0).count();
    if (bad) throw std::runtime_error("non-finite logits on prefill");

    std::vector<unsigned> generated;
    generated.push_back(next_id);
    std::ofstream stream_file;
    if (!stream_out_path.empty()) {
        stream_file.open(stream_out_path, std::ios::binary | std::ios::trunc);
        if (!stream_file) throw std::runtime_error("cannot open --stream-out " + stream_out_path);
    }
    auto emit_tok = [&](unsigned tid) {
        if (!stream_tokens || set.vocab_tokens.empty() || tid >= set.vocab_tokens.size()) return;
        const std::string &piece = set.vocab_tokens[tid];
        if (!stream_out_path.empty()) {
            stream_file.write(piece.data(), static_cast<std::streamsize>(piece.size()));
            stream_file.flush();
        }
        std::cout.write(piece.data(), static_cast<std::streamsize>(piece.size()));
        std::cout.flush();
    };
    if (stream_tokens) {
        std::cout << "--- STREAM BEGIN ---\n" << std::flush;
        emit_tok(next_id);
    }
    auto last_progress_tp = Clock::now();
    size_t last_progress_gen = 1U;
    size_t mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
    size_t multislot_total_gen = 0;
    bool multislot_parity_ok = true;
    std::vector<std::vector<unsigned>> all_slot_gen;
    NanoRunner::ExpertStatsSummary expert_stats_summary{};
    unsigned expert_stats_step = 0U;
    unsigned expert_stats_rows = 0U;
    size_t stats_step_gen = 0;

    std::vector<unsigned> distinct_init_tok;
    std::vector<unsigned> distinct_init_pos;
    if (distinct_prompts && concurrency > 1U) {
        distinct_init_tok.assign(concurrency, next_id);
        distinct_init_pos.assign(concurrency, pos);
        runner.copy_single_state_to_slot(0U);
        for (unsigned c = 1U; c < concurrency; ++c) {
            const auto &dp = distinct_slot_prompts[c];
            runner.reset_single_gdp();
            unsigned dpos = 0U;
            for (size_t off = 0; off < dp.size(); off += chunk) {
                const unsigned t = unsigned(std::min<size_t>(chunk, dp.size() - off));
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, dp.data() + off,
                                                     t * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice),
                                                     runner.stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &dpos, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                runner.forward_batch_device(t, runner.d_pos.p, false);
                if (use_mtp && t > 1U) {
                    const float *h_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
                    runner.warm_mtp_kv_batch(t - 1U, runner.pf.d_tok_ids->p + 1U, h_src, runner.d_pos.p, mtp_h_first);
                }
                dpos += t;
            }
            runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
            unsigned snext = 0, sbad = 0;
            gpu::check(STRIX_GN_API(MemcpyAsync)(&snext, runner.d_batch_best_id.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(&sbad, runner.bad_flag.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            if (use_mtp) {
                const unsigned last_t = unsigned((dp.size() - 1) % chunk);
                const float *h_last = (mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p) +
                                      size_t(last_t) * set.cfg.hidden;
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.mtp_prev_h.p, h_last, set.cfg.hidden * sizeof(float),
                                                     STRIX_GN_API(MemcpyDeviceToDevice), runner.stream));
            }
            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
            if (sbad) throw std::runtime_error("non-finite logits on distinct prompt prefill slot " + std::to_string(c));
            distinct_init_tok[c] = snext;
            distinct_init_pos[c] = dpos;
            runner.copy_single_state_to_slot(c);
        }
    }

#ifndef __HIPCC__
    if (runner.d_w2_stats) {
        gpu::check(STRIX_GN_API(MemsetAsync)(runner.d_w2_stats->p, 0, 16 * sizeof(unsigned long long), runner.stream));
    }
#endif
    auto d0 = Clock::now();
    if (concurrency > 1U && use_mtp) {
        if (!distinct_prompts) {
            for (unsigned c = 0; c < concurrency; ++c) runner.copy_single_state_to_slot(c);
        }
        std::vector<std::vector<unsigned>> slot_gen(concurrency);
        std::vector<char> slot_done(concurrency, 0);
        unsigned slots_done_count = 0;
        std::vector<unsigned> slot_tok(concurrency, next_id);
        std::vector<unsigned> slot_pos(concurrency, pos);
        for (unsigned c = 0; c < concurrency; ++c) {
            if (distinct_prompts) {
                slot_tok[c] = distinct_init_tok[c];
                slot_pos[c] = distinct_init_pos[c];
                if (distinct_init_tok[c] == set.cfg.eos_id) {
                    slot_done[c] = 1;
                    ++slots_done_count;
                }
            }
            slot_gen[c].push_back(slot_tok[c]);
        }
        std::vector<unsigned> h_draft(concurrency, 0U);
        std::vector<unsigned> h_target(concurrency * 2U, 0U);
        std::vector<unsigned> h_accept(concurrency, 0U);
        unsigned mtp_round_idx = 0U;
        while (true) {
            bool all_done = true;
            for (unsigned c = 0; c < concurrency; ++c) {
                if (!slot_done[c] && slot_gen[c].size() < max_tokens) all_done = false;
            }
            if (all_done) break;
            ++mtp_round_idx;
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_slot_tok_ids->p, slot_tok.data(),
                                                 concurrency * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos_slots->p, slot_pos.data(),
                                                 concurrency * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            const bool do_stats_round = want_expert_stats && mtp_round_idx == 1U;
            if (do_stats_round) {
                runner.capture_expert_stats = true;
                runner.reset_expert_stats();
                runner.multislot_mtp_round_body(concurrency, mtp_h_first);
            } else if (use_graph) {
                runner.multislot_mtp_graph.launch(runner.stream, [&]() {
                    runner.multislot_mtp_round_body(concurrency, mtp_h_first);
                });
            } else {
                runner.multislot_mtp_round_body(concurrency, mtp_h_first);
            }
            gpu::check(STRIX_GN_API(MemcpyAsync)(h_draft.data(), runner.d_slot_draft_ids->p,
                                                 concurrency * sizeof(unsigned), STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(h_target.data(), runner.d_batch_best_id.p,
                                                 concurrency * 2U * sizeof(unsigned), STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(&bad, runner.bad_flag.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
            if (do_stats_round) {
                expert_stats_summary = runner.summarize_expert_stats();
                expert_stats_step = mtp_round_idx;
                expert_stats_rows = concurrency * 2U;
                runner.capture_expert_stats = false;
            }
            if (bad) throw std::runtime_error("non-finite logits during multislot MTP verify");
            bool any_reject = false;
            size_t round_emitted = 0;
            for (unsigned c = 0; c < concurrency; ++c) {
                if (slot_done[c] || slot_gen[c].size() >= max_tokens) {
                    h_accept[c] = 0U;
                    continue;
                }
                const bool acc = (h_target[c * 2U] == h_draft[c]) && (slot_gen[c].size() + 1U < max_tokens);
                h_accept[c] = acc ? 1U : 0U;
                if (!acc) any_reject = true;
                ++mtp_rounds;
                ++mtp_drafted;
                if (acc) {
                    ++mtp_accepted;
                    slot_gen[c].push_back(h_draft[c]);
                    if (distinct_prompts && h_draft[c] == set.cfg.eos_id) {
                        slot_done[c] = 1;
                        ++slots_done_count;
                        slot_pos[c] += 1U;
                        round_emitted += 1U;
                    } else {
                        slot_tok[c] = h_target[c * 2U + 1U];
                        slot_gen[c].push_back(slot_tok[c]);
                        if (distinct_prompts && slot_tok[c] == set.cfg.eos_id) {
                            slot_done[c] = 1;
                            ++slots_done_count;
                        }
                        slot_pos[c] += 2U;
                        round_emitted += 2U;
                    }
                } else {
                    if (slot_gen[c].size() < max_tokens) {
                        slot_tok[c] = h_target[c * 2U];
                        slot_gen[c].push_back(slot_tok[c]);
                        round_emitted += 1U;
                        if (distinct_prompts && slot_tok[c] == set.cfg.eos_id) {
                            slot_done[c] = 1;
                            ++slots_done_count;
                        }
                    }
                    slot_pos[c] += 1U;
                }
            }
            if (distinct_prompts && slots_done_count == concurrency) break;
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_slot_accept->p, h_accept.data(),
                                                 concurrency * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            if (any_reject) runner.restore_gdp_slot_snaps(concurrency, runner.d_slot_accept->p);
            const float *hv_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
#ifdef __HIPCC__
            strix::hip::core::nano_slot::mtp_copy_prev_h_slots_kernel<<<dim3((set.cfg.hidden + 255U) / 256U, concurrency), 256, 0, runner.stream>>>(
                runner.mtp_prev_h_slots->p, hv_src, runner.d_slot_accept->p, set.cfg.hidden);
#else
            mtp_copy_prev_h_slots_kernel<<<dim3((set.cfg.hidden + 255U) / 256U, concurrency), 256, 0, runner.stream>>>(
                runner.mtp_prev_h_slots->p, hv_src, runner.d_slot_accept->p, set.cfg.hidden);
#endif
            if (do_stats_round) {
                gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                stats_step_gen = round_emitted;
                d0 = Clock::now();
            }
        }
        generated = slot_gen[0];
        all_slot_gen = slot_gen;
        multislot_total_gen = 0;
        for (unsigned c = 0; c < concurrency; ++c) {
            if (slot_gen[c].size() > 1) multislot_total_gen += slot_gen[c].size() - 1;
            if (!distinct_prompts && slot_gen[c] != slot_gen[0]) multislot_parity_ok = false;
        }
    } else
    if (concurrency > 1U) {
        if (!distinct_prompts) {
            // Clone prefilled slot-0 state to all C slots (works identically for same-prompt parity verification).
            for (unsigned c = 0; c < concurrency; ++c) runner.copy_single_state_to_slot(c);
        }
        std::vector<std::vector<unsigned>> slot_gen(concurrency);
        std::vector<unsigned> slot_orig(concurrency);
        unsigned active_c = concurrency;
        std::vector<unsigned> slot_tok(concurrency, next_id);
        std::vector<unsigned> slot_pos(concurrency, pos);
        for (unsigned c = 0; c < concurrency; ++c) {
            slot_orig[c] = c;
            if (distinct_prompts) {
                slot_tok[c] = distinct_init_tok[c];
                slot_pos[c] = distinct_init_pos[c];
            }
            slot_gen[c].push_back(slot_tok[c]);
        }
        const auto compact_finished_slots = [&]() {
            const unsigned previous_c = active_c;
            for (unsigned c = active_c; c-- > 0U;) {
                if (slot_tok[c] == set.cfg.eos_id) {
                    --active_c;
                    if (c != active_c) {
                        runner.copy_slot_to_slot(c, active_c);
                        slot_orig[c] = slot_orig[active_c];
                        slot_tok[c] = slot_tok[active_c];
                        slot_pos[c] = slot_pos[active_c];
                    }
                }
            }
            // Width only decreases. After the synchronized readback the old
            // graph can never be reused. Capture the next width on demand.
            if (active_c != previous_c) runner.multislot_decode_graph.reset();
        };
        if (distinct_prompts) compact_finished_slots();
        for (unsigned step = 1; step < max_tokens && active_c > 0U; ++step) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, slot_tok.data(),
                                                 active_c * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos_slots->p, slot_pos.data(),
                                                 active_c * sizeof(unsigned), STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            const bool do_stats_step = want_expert_stats && step == 1U;
            if (do_stats_step) {
                runner.capture_expert_stats = true;
                runner.reset_expert_stats();
                runner.forward_multislot_device(active_c, runner.d_pos_slots->p);
                runner.argmax_batch_device(runner.pf.h_all->p, active_c);
            } else if (profile_decode && step >= 3 && step < 19) {
                runner.prof_begin_decode_step();
                runner.forward_multislot_device(active_c, runner.d_pos_slots->p);
                runner.argmax_batch_device(runner.pf.h_all->p, active_c);
                runner.prof_end_decode_step();
            } else if (use_graph && multislot_graph_ok) {
#if defined(STRIX_NANO_HAS_BLAS) && !defined(__HIPCC__)
                // A compacted FP8 width needs its own workspace and autotuning
                // before capture, just like the initial width at startup.
                if (!runner.multislot_decode_graph.captured && active_c < concurrency &&
                    dense_fmt != DenseFmt::BF16 && active_c > 8U)
                    runner.warmup_fp8_dense(active_c);
#endif
                // On HIP, init_multislot() pre-allocates pf.hip_x16_tmp / pf.hip_x16_act
                // for batch width max_m so stream capture succeeds for concurrency > 8 as well.
                runner.multislot_decode_graph.launch(runner.stream, [&]() {
                    runner.forward_multislot_device(active_c, runner.d_pos_slots->p);
                    runner.argmax_batch_device(runner.pf.h_all->p, active_c);
                });
            } else {
                runner.forward_multislot_device(active_c, runner.d_pos_slots->p);
                runner.argmax_batch_device(runner.pf.h_all->p, active_c);
            }
            gpu::check(STRIX_GN_API(MemcpyAsync)(slot_tok.data(), runner.d_batch_best_id.p,
                                                 active_c * sizeof(unsigned), STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(&bad, runner.bad_flag.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
            if (do_stats_step) {
                expert_stats_summary = runner.summarize_expert_stats();
                expert_stats_step = step;
                expert_stats_rows = active_c;
                runner.capture_expert_stats = false;
                stats_step_gen = active_c;
                d0 = Clock::now();
            }
            if (bad) throw std::runtime_error("non-finite logits at multislot decode step " + std::to_string(step));
            for (unsigned c = 0; c < active_c; ++c) {
                slot_gen[slot_orig[c]].push_back(slot_tok[c]);
                slot_pos[c] += 1U;
            }
            if (distinct_prompts) {
                compact_finished_slots();
                if (active_c == 0U) break;
            }
        }
        generated = slot_gen[0];
        all_slot_gen = slot_gen;
        multislot_total_gen = size_t(concurrency) * (generated.size() > 0 ? generated.size() - 1 : 0);
        if (distinct_prompts) {
            multislot_total_gen = 0;
            for (unsigned c = 0; c < concurrency; ++c)
                if (slot_gen[c].size() > 1) multislot_total_gen += slot_gen[c].size() - 1;
        }
        if (!distinct_prompts) {
            for (unsigned c = 1; c < concurrency; ++c) {
                if (slot_gen[c] != slot_gen[0]) multislot_parity_ok = false;
            }
        }
    } else
    if (use_mtp) {
        runner.ensure_prefill_scratch(std::max(runner.prefill_chunk, mtp_draft + 1));
        runner.ensure_gdp_snaps(mtp_draft + 1);
        unsigned h_draft[5]{}, h_target[6]{};
        strix::spec::AdaptiveMtpConfig ap_cfg;
        ap_cfg.max_k = mtp_draft;
        strix::spec::AdaptiveMtpPlanner mtp_planner(ap_cfg);
        while (generated.size() < max_tokens && next_id != set.cfg.eos_id) {
            const unsigned remaining = unsigned(max_tokens - generated.size());
            const unsigned K = mtp_adaptive
                ? mtp_planner.choose_k(remaining, mtp_draft)
                : std::min(mtp_draft, remaining > 0 ? remaining - 1 : 0U);
            if (K == 0) {
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, &next_id, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &pos, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                runner.forward_batch_device(1, runner.d_pos.p, false);
                runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                gpu::check(STRIX_GN_API(MemcpyAsync)(&next_id, runner.d_batch_best_id.p, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
                gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                generated.push_back(next_id);
                if (mtp_adaptive) {
                    mtp_planner.observe_acceptance(0U, 0U);
                    ++pos;
                    if (remaining > 1U) continue;
                }
                break;
            }
            const unsigned pos_m1 = pos - 1U;
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_token_id.p, &next_id, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &pos_m1, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            if (profile_decode && mtp_rounds >= 2 && mtp_rounds < 18) {
                runner.prof_begin_decode_step();
                runner.mtp_round_body(K, mtp_h_first);
                runner.prof_end_decode_step();
            } else if (use_graph && runner.ep_world == 1U) {
                if (profile_decode && mtp_rounds >= 18 && mtp_rounds < 34) {
                    runner.ensure_dev_events();
                    gpu::check(STRIX_GN_API(EventRecord)(runner.dev_ev[0], runner.stream));
                    runner.mtp_graphs[K].launch(runner.stream, [&]() { runner.mtp_round_body(K, mtp_h_first); });
                    gpu::check(STRIX_GN_API(EventRecord)(runner.dev_ev[1], runner.stream));
                    gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
                    float gms = 0.f;
                    gpu::check(STRIX_GN_API(EventElapsedTime)(&gms, runner.dev_ev[0], runner.dev_ev[1]));
                    runner.dec_prof.graphed_round_ms += double(gms);
                    runner.dec_prof.graphed_rounds++;
                } else {
                    runner.mtp_graphs[K].launch(runner.stream, [&]() { runner.mtp_round_body(K, mtp_h_first); });
                }
            } else {
                runner.mtp_round_body(K, mtp_h_first);
            }
            gpu::check(STRIX_GN_API(MemcpyAsync)(h_draft, runner.d_draft_ids.p, K * sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(h_target, runner.d_batch_best_id.p, (K + 1) * sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(&bad, runner.bad_flag.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
            if (bad) throw std::runtime_error("non-finite logits during MTP verify");

            unsigned accepted = 0;
            while (accepted < K && h_target[accepted] == h_draft[accepted]) ++accepted;
            if (mtp_adaptive) mtp_planner.observe_acceptance(K, accepted);
            ++mtp_rounds;
            mtp_drafted += K;
            mtp_accepted += accepted;
            for (unsigned i = 0; i < accepted && generated.size() < max_tokens; ++i) {
                generated.push_back(h_draft[i]);
                emit_tok(h_draft[i]);
                if (h_draft[i] == set.cfg.eos_id) { next_id = set.cfg.eos_id; break; }
            }
            if (next_id != set.cfg.eos_id && generated.size() < max_tokens) {
                next_id = h_target[accepted];
                generated.push_back(next_id);
                emit_tok(next_id);
            }
            if (stream_tokens && (generated.size() - last_progress_gen >= 256U ||
                                  std::chrono::duration<double>(Clock::now() - last_progress_tp).count() >= 5.0)) {
                const double el = std::chrono::duration<double>(Clock::now() - d0).count();
                const double rate = double(generated.size() > 1 ? generated.size() - 1 : 0) / std::max(el, 1e-9);
                const double acc_pct = 100.0 * double(mtp_accepted) / std::max<size_t>(1, mtp_drafted);
                std::cerr << "[progress] tok=" << generated.size() << "/" << max_tokens
                          << " pos=" << (pos + accepted + 1)
                          << " rate=" << std::fixed << std::setprecision(1) << rate << " tok/s"
                          << " mtp_acc=" << acc_pct << "%\n" << std::flush;
                last_progress_tp = Clock::now();
                last_progress_gen = generated.size();
            }
            if (accepted < K) runner.restore_gdp_snap(accepted);
            const float *hv_src = mtp_pre_norm ? runner.pf.h_raw_all->p : runner.pf.h_all->p;
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.mtp_prev_h.p, hv_src + size_t(accepted) * set.cfg.hidden,
                                                 set.cfg.hidden * sizeof(float),
                                                 STRIX_GN_API(MemcpyDeviceToDevice), runner.stream));
            if (accepted == K && next_id != set.cfg.eos_id && generated.size() < max_tokens) {
                const unsigned warm_pos = pos + K - 1U;
                gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &warm_pos, sizeof(unsigned),
                                                     STRIX_GN_API(MemcpyHostToDevice), runner.stream));
                runner.warm_mtp_kv_batch(1U, runner.pf.d_tok_ids->p + K,
                                         hv_src + size_t(K - 1U) * set.cfg.hidden,
                                         runner.d_pos.p, mtp_h_first);
            }
            pos += accepted + 1;
        }
    } else {
        for (unsigned step = 1; step < max_tokens && next_id != set.cfg.eos_id; ++step) {
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.pf.d_tok_ids->p, &next_id, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(runner.d_pos.p, &pos, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyHostToDevice), runner.stream));
            const bool do_stats_step = want_expert_stats && step == 1U;
            if (do_stats_step) {
                runner.capture_expert_stats = true;
                runner.reset_expert_stats();
                runner.forward_batch_device(1, runner.d_pos.p, false);
                runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
            } else if (profile_decode && step >= 3 && step < 19) {
                runner.prof_begin_decode_step();
                runner.forward_batch_device(1, runner.d_pos.p, false);
                runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                runner.prof_end_decode_step();
            } else if (use_graph && (runner.ep_world == 1U || runner.window_ring_mode)) {
                runner.decode_graph.launch(runner.stream, [&]() {
                    runner.forward_batch_device(1, runner.d_pos.p, false);
                    runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
                });
            } else {
                runner.forward_batch_device(1, runner.d_pos.p, false);
                runner.argmax_single_device(runner.x_buf.p, runner.d_batch_best_id.p);
            }
            gpu::check(STRIX_GN_API(MemcpyAsync)(&next_id, runner.d_batch_best_id.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(MemcpyAsync)(&bad, runner.bad_flag.p, sizeof(unsigned),
                                                 STRIX_GN_API(MemcpyDeviceToHost), runner.stream));
            gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
            if (do_stats_step) {
                expert_stats_summary = runner.summarize_expert_stats();
                expert_stats_step = step;
                expert_stats_rows = 1U;
                runner.capture_expert_stats = false;
                stats_step_gen = 1U;
                d0 = Clock::now();
            }
            if (bad) throw std::runtime_error("non-finite logits at decode step " + std::to_string(step));
            generated.push_back(next_id);
            emit_tok(next_id);
            if (stream_tokens && (generated.size() - last_progress_gen >= 256U ||
                                  std::chrono::duration<double>(Clock::now() - last_progress_tp).count() >= 5.0)) {
                const double el = std::chrono::duration<double>(Clock::now() - d0).count();
                const double rate = double(generated.size() > 1 ? generated.size() - 1 : 0) / std::max(el, 1e-9);
                std::cerr << "[progress] tok=" << generated.size() << "/" << max_tokens
                          << " pos=" << (pos + 1)
                          << " rate=" << std::fixed << std::setprecision(1) << rate << " tok/s\n" << std::flush;
                last_progress_tp = Clock::now();
                last_progress_gen = generated.size();
            }
            ++pos;
        }
    }
    gpu::check(STRIX_GN_API(StreamSynchronize)(runner.stream));
    double decode_s = std::chrono::duration<double>(Clock::now() - d0).count();

    std::cout << "Prefill: " << prompt.size() << " tok in " << prefill_s << " s ("
              << (double(prompt.size()) / std::max(prefill_s, 1e-9)) << " tok/s)\n";
    if (profile_prefill) runner.pf_prof.print();
    if (profile_decode && runner.dec_prof.steps > 0) runner.dec_prof.print();
#ifndef __HIPCC__
    if (runner.d_w2_stats) {
        std::array<unsigned long long, 16> hs{};
        gpu::check(STRIX_GN_API(Memcpy)(hs.data(), runner.d_w2_stats->p, 16 * sizeof(unsigned long long),
                                        STRIX_GN_API(MemcpyDeviceToHost)));
        const double slots = double(hs[0]);
        if (slots > 0.0) {
            auto sp = [](double nz, double tot) { return 100.0 * (1.0 - nz / std::max(tot, 1.0)); };
            std::cout << std::fixed << std::setprecision(2)
                      << "W2 Activation Sparsity (decode, " << hs[0] << " expert-slots, inter=4096):\n"
                      << "  1-elem (f32==0):       " << sp(double(hs[1]), slots * 4096.0) << "% zero\n"
                      << "  1-elem (fp16==0):      " << sp(double(hs[2]), slots * 4096.0) << "% zero\n"
                      << "  2-elem (h2 pair==0):   " << sp(double(hs[3]), slots * 2048.0) << "% zero\n"
                      << "  8-elem (u32 word==0):  " << sp(double(hs[4]), slots * 512.0)  << "% zero\n"
                      << "  16-elem (half-blk==0): " << sp(double(hs[5]), slots * 256.0)  << "% zero\n"
                      << "  32-elem (MXFP4 blk==0):" << sp(double(hs[6]), slots * 128.0)  << "% zero\n"
                      << "  64-elem (32B sec==0):  " << sp(double(hs[7]), slots * 64.0)   << "% zero\n"
                      << "  4096-elem (slot==0):   " << sp(double(hs[8]), slots)          << "% zero\n";
            if (hs[9] > 0ULL) {
                std::cout << "  dedup128 joint 32-elem:" << sp(double(hs[10]), double(hs[9]))  << "% zero (" << hs[9] << " uniq blks)\n"
                          << "  dedup128 joint 64-elem:" << sp(double(hs[12]), double(hs[11])) << "% zero (" << hs[11] << " uniq secs)\n";
            }
        }
    }
#endif
    if (concurrency > 1U && generated.size() > 1) {
        const size_t timed_total = (multislot_total_gen >= stats_step_gen)
                                       ? (multislot_total_gen - stats_step_gen)
                                       : 0U;
        const size_t per_slot = generated.size() - 1;
        std::cout << "Decode (C=" << concurrency << (distinct_prompts ? " distinct" : "") << "): "
                  << multislot_total_gen << " tok ("
                  << per_slot << " tok/slot) in " << decode_s << " s";
        if (stats_step_gen > 0U) std::cout << " [excl. " << stats_step_gen << " stats tok]";
        if (timed_total > 0U) {
            const double timed_per_slot = double(timed_total) / double(concurrency);
            const double agg_tps = double(timed_total) / std::max(decode_s, 1e-9);
            const double per_tps = timed_per_slot / std::max(decode_s, 1e-9);
            std::cout << " (" << agg_tps << " tok/s agg, " << per_tps << " tok/s/slot)";
        } else {
            std::cout << " (n/a tok/s agg, n/a tok/s/slot)";
        }
        std::cout << " | slot_parity=" << (distinct_prompts ? "DISTINCT" : (multislot_parity_ok ? "EXACT" : "MISMATCH")) << "\n";
        if (distinct_prompts && !use_mtp) {
            std::cout << "Active slots: " << concurrency;
            std::vector<size_t> eos_lengths;
            for (const auto &ids : all_slot_gen) {
                if (!ids.empty() && ids.back() == set.cfg.eos_id) eos_lengths.push_back(ids.size());
            }
            std::sort(eos_lengths.begin(), eos_lengths.end());
            for (size_t i = 0; i < eos_lengths.size(); ++i)
                std::cout << " -> " << (concurrency - i - 1) << " after token " << eos_lengths[i];
            std::cout << "\n";
        }
    } else if (generated.size() > 1) {
        const size_t total_gen = generated.size() - 1;
        const size_t timed_gen = (total_gen >= stats_step_gen) ? (total_gen - stats_step_gen) : 0U;
        std::cout << "Decode: " << total_gen << " tok in " << decode_s << " s";
        if (stats_step_gen > 0U) std::cout << " [excl. " << stats_step_gen << " stats tok]";
        if (timed_gen > 0U) {
            std::cout << " (" << (double(timed_gen) / std::max(decode_s, 1e-9)) << " tok/s)\n";
        } else {
            std::cout << " (n/a tok/s)\n";
        }
    }
    if (want_expert_stats && expert_stats_summary.layers > 0U) {
        std::cout << std::fixed << std::setprecision(1)
                  << "Expert stats (C=" << concurrency
                  << ", rows=" << expert_stats_rows
                  << ", step=" << expert_stats_step
                  << ", layers=" << expert_stats_summary.layers << "):"
                  << " uniq/layer min=" << expert_stats_summary.min_uniq
                  << " mean=" << expert_stats_summary.mean_uniq
                  << " max=" << expert_stats_summary.max_uniq
                  << " / " << set.cfg.experts
                  << " | pairs/step=" << expert_stats_summary.total_pairs
                  << " (" << (expert_stats_summary.total_pairs / expert_stats_summary.layers) << "/layer)\n"
                  << std::setprecision(2);
    }
    if (use_mtp && mtp_rounds > 0)
        std::cout << "MTP: K=" << mtp_draft << " rounds=" << mtp_rounds << " drafted=" << mtp_drafted
                  << " accepted=" << mtp_accepted << " ("
                  << (100.0 * double(mtp_accepted) / std::max<size_t>(1, mtp_drafted))
                  << "%) avg_tok/round=" << (double(mtp_accepted + mtp_rounds) / double(mtp_rounds)) << "\n";
    if (!slots_out_prefix.empty() && !all_slot_gen.empty() && !set.vocab_tokens.empty()) {
        for (size_t c = 0; c < all_slot_gen.size(); ++c) {
            const auto path = slots_out_prefix + "_slot" + std::to_string(c) + ".txt";
            std::ofstream sf(path, std::ios::binary | std::ios::trunc);
            if (!sf) throw std::runtime_error("cannot open --slots-out-prefix output " + path);
            for (unsigned id : all_slot_gen[c]) {
                if (id == set.cfg.eos_id) break;
                if (id < set.vocab_tokens.size()) sf << set.vocab_tokens[id];
            }
        }
    }
    std::cout << "Token IDs:";
    for (unsigned id : generated) std::cout << " " << id;
    std::cout << "\n";
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
    if (runner.ep_hooks.print_stats) {
        gpu::check(hipStreamSynchronize(runner.stream));
        runner.ep_mapped_join.check();
        runner.ep_hooks.print_stats(std::cout);
    }
#endif
    if (stream_tokens) {
        std::cout << "\n--- STREAM END ---\n" << std::flush;
    }
    if (!stream_tokens && !set.vocab_tokens.empty()) {
        std::cout << "Text: ";
        for (unsigned id : generated)
            if (id < set.vocab_tokens.size()) std::cout << set.vocab_tokens[id];
        std::cout << "\n";
    }
    return 0;
}

} // namespace strix::nemochonk::gguf_nano

#undef STRIX_GN_API
