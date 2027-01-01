#pragma once
// GPU-resident CUDA fast path for NemoChonk-Flash-422B (92 layers + 36 MoE blocks + MTP)
// on single-GPU RTX PRO 6000 (sm_120a) with TierStream expert streaming.
//
// Design:
//   - Dense trunk + shared_experts + output.weight resident in BF16 (~31.4 GiB VRAM,
//     tok_embeddings.weight [2.75 GiB] read on demand from host checkpoint to leave more
//     VRAM for TierStream experts). Zero weight modifications on disk.
//   - Routed experts (512/layer, 36 MoE layers + optional MTP slot 36):
//       * Optionally layers [0, ragged_layers) in lossless RaggedExpertBank.
//       * Remaining layers in TierStream (VRAM + DDR5 RAM + NVMe), resolving VRAM slot
//         pointers DIRECTLY on GPU via ts_dg_slot() — zero 11.73 MiB staging memcpy!
//   - Zero per-op std::vector<float> host<->device activation bounce across all 92 layers.
//   - Batched prefill & MTP verify use cublasGemmEx(BF16, BF16 -> BF16/F32, COMPUTE_32F)
//     Tensor Core GEMMs on Blackwell sm_120a.
//   - Single-token decode uses coalesced uint4 BF16 GEMVs + fused single-pass routed
//     MXFP4 kernels + 2-stage GPU LM-head argmax.
#if !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)

#include "cuda/core/common.cuh"
#include "cuda/core/attn_mqa_h4.cuh"
#include "cuda/core/dense/bf16_gemv.cuh"
#include "cuda/core/moe_verify_dedup.cuh"
#include "cuda/core/rot_lut325_cuda.cuh"
#include "core/rot_lut225_device.hpp"
#include "core/rot_lut275_device.hpp"
#include "cuda/core/hybrid_rot_lut_cuda.cuh"
#include "flash_mxf8.hpp"
#include "nemochonk/reference.hpp"
#include "ragged_bank.cuh"
#include "spec/adaptive_mtp_planner.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/gpu_rows.cuh"
#include "strix/nemochonk/rot_lut_experts.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/reference_checkpoint.hpp"
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemochonk::flash_fast_cuda {

namespace gpu = exec::gpu_rows;
namespace sf = weight::scalar_float;

static constexpr unsigned kD = strix::nemochonk::D; // 5632
static constexpr unsigned kLatent = 1536;
static constexpr unsigned kHidden = 7168;
static constexpr unsigned kExperts = 512;
static constexpr unsigned kTopK = 10;
static constexpr unsigned kVocab = 262144;
static constexpr float kRoutedScale = 3.16f;
static constexpr float kClamp = 16.0f;

// Planar MXFP4+E8M0 offsets within one 11,729,408 B expert unit
static constexpr std::size_t kW1WOff = 0;
static constexpr std::size_t kW1WBytes = std::size_t(kHidden) * (kLatent / 2); // 5,505,024
static constexpr std::size_t kW1SOff = kW1WOff + kW1WBytes;
static constexpr std::size_t kW1SBytes = std::size_t(kHidden) * (kLatent / 32); // 344,064
static constexpr std::size_t kW2WOff = kW1SOff + kW1SBytes;
static constexpr std::size_t kW2WBytes = std::size_t(kLatent) * (kHidden / 2); // 5,505,024
static constexpr std::size_t kW2SOff = kW2WOff + kW2WBytes;
static constexpr std::size_t kW2SBytes = std::size_t(kLatent) * (kHidden / 32); // 344,064
static constexpr std::size_t kExpertBytes = kW2SOff + kW2SBytes; // 11,729,408

// ---------------------------------------------------------------------------
// CUDA / cuBLAS helpers
// ---------------------------------------------------------------------------
inline void cublas_check(cublasStatus_t st, const char *what) {
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS error in ") + what + ": " + std::to_string(int(st)));
}

template <typename T>
struct DevBuf {
    T *ptr = nullptr;
    std::size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(std::size_t n) { alloc(n); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    ~DevBuf() { release(); }

    void alloc(std::size_t n) {
        release();
        if (n == 0) return;
        gpu::check(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)));
        count = n;
    }
    void ensure(std::size_t n) {
        if (n > count) alloc(n);
    }
    void zero(cudaStream_t s = nullptr) {
        if (ptr && count)
            gpu::check(cudaMemsetAsync(ptr, 0, count * sizeof(T), s));
    }
    void upload(const T *src, std::size_t n, cudaStream_t s = nullptr) {
        ensure(n);
        if (n)
            gpu::check(cudaMemcpyAsync(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice, s));
    }
    void release() {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
};

template <typename T>
struct PinnedBuf {
    T *ptr = nullptr;
    std::size_t count = 0;

    PinnedBuf() = default;
    PinnedBuf(const PinnedBuf &) = delete;
    PinnedBuf &operator=(const PinnedBuf &) = delete;
    PinnedBuf(PinnedBuf &&o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    PinnedBuf &operator=(PinnedBuf &&o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    ~PinnedBuf() { release(); }

    void alloc(std::size_t n) {
        release();
        if (n == 0) return;
        gpu::check(cudaHostAlloc(reinterpret_cast<void **>(&ptr), n * sizeof(T), cudaHostAllocDefault));
        count = n;
    }
    void ensure(std::size_t n) {
        if (n > count) alloc(n);
    }
    void release() {
        if (ptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
};

struct Bf16Mat {
    DevBuf<std::uint16_t> w;
    DevBuf<std::uint8_t> iu4_q;    // [rows * (cols/64) * 32] packed uint4 nibbles
    DevBuf<std::uint32_t> iu4_dm;  // [rows * (cols/64)] packed (bf16_scale << 16) | bf16_lo
    unsigned rows = 0;
    unsigned cols = 0;
    bool is_iu4 = false;
    std::size_t bytes() const {
        return is_iu4
            ? (iu4_q.count * sizeof(std::uint8_t) + iu4_dm.count * sizeof(std::uint32_t))
            : (w.count * sizeof(std::uint16_t));
    }
};

// ---------------------------------------------------------------------------
// IU4 group-64 quantization (32B nibbles + 4B (bf16_lo, bf16_scale) per 64 weights)
// Compression vs BF16: 0.5625 / 2.0 = 3.556x (~22.6 GiB VRAM freed on Flash-422B).
// ---------------------------------------------------------------------------
static constexpr unsigned kIu4Group = 64U;

__device__ __forceinline__ float bf16_lo(std::uint32_t u) { return __uint_as_float(u << 16U); }
__device__ __forceinline__ float bf16_hi(std::uint32_t u) { return __uint_as_float(u & 0xFFFF0000U); }

__global__ void bf16_to_iu4_g64_kernel(const std::uint16_t *__restrict__ src,
                                       std::uint8_t *__restrict__ dst_q,
                                       std::uint32_t *__restrict__ dst_dm,
                                       std::size_t n_groups) {
    const std::size_t g = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const __nv_bfloat16 *x = reinterpret_cast<const __nv_bfloat16 *>(src) + g * kIu4Group;
    float lo = __bfloat162float(x[0]);
    float hi = lo;
    for (unsigned i = 1; i < kIu4Group; ++i) {
        const float v = __bfloat162float(x[i]);
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    const __nv_bfloat16 bf_lo = __float2bfloat16_rn(lo);
    const float lo_q = __bfloat162float(bf_lo);
    const float span = hi - lo_q;
    const float sc = span > 0.0f ? (span / 15.0f) : 0.0f;
    const __nv_bfloat16 bf_sc = __float2bfloat16_rn(sc);
    const float sc_q = __bfloat162float(bf_sc);
    const float inv_sc = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
    const std::uint32_t lo_u = std::uint32_t(*reinterpret_cast<const std::uint16_t *>(&bf_lo));
    const std::uint32_t sc_u = std::uint32_t(*reinterpret_cast<const std::uint16_t *>(&bf_sc));
    dst_dm[g] = lo_u | (sc_u << 16U);
    std::uint8_t *q = dst_q + g * 32U;
    for (unsigned i = 0; i < 32U; ++i) {
        const float v0 = __bfloat162float(x[i * 2U]);
        const float v1 = __bfloat162float(x[i * 2U + 1U]);
        const int q0 = sc_q > 0.0f ? max(0, min(15, __float2int_rn((v0 - lo_q) * inv_sc))) : 0;
        const int q1 = sc_q > 0.0f ? max(0, min(15, __float2int_rn((v1 - lo_q) * inv_sc))) : 0;
        q[i] = std::uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4U));
    }
}

__global__ void dequant_iu4_g64_to_bf16_kernel(const std::uint8_t *__restrict__ src_q,
                                               const std::uint32_t *__restrict__ src_dm,
                                               __nv_bfloat16 *__restrict__ dst,
                                               std::size_t n_groups) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t g = idx >> 5U;
    if (g >= n_groups) return;
    const std::uint32_t dm = __ldg(src_dm + g);
    const float lo = bf16_lo(dm);
    const float sc = bf16_hi(dm);
    const std::uint8_t byte = __ldg(src_q + idx);
    const float v0 = fmaf(float(byte & 0x0FU), sc, lo);
    const float v1 = fmaf(float(byte >> 4U), sc, lo);
    reinterpret_cast<__nv_bfloat162 *>(dst)[idx] = __floats2bfloat162_rn(v0, v1);
}

// Coalesced half-group (16 B uint4 = 32 weights = 8 float4) warp dot product:
// - Adjacent lanes load contiguous 16 B uint4 words (perfect 512 B/warp coalescing;
//   eliminates 2x strided sector traffic vs 32 B/lane).
// - Splits k=1536 (n_grp=24 -> n_half=48) across all 32 lanes (0% completely idle lanes
//   vs 25% idle previously) and k=5632 (n_grp=88 -> n_half=176).
// - Uses 0x0F0F0F0FU nibble masking + dual independent accumulators to break FMA chains.
__device__ __forceinline__ float dot_iu4_g64_row_warp(const std::uint8_t *__restrict__ row_q,
                                                      const std::uint32_t *__restrict__ row_dm,
                                                      const float *__restrict__ X,
                                                      unsigned n_grp,
                                                      unsigned lane) {
    float acc = 0.0f;
    const unsigned n_half = n_grp << 1U;
    const uint4 *q4 = reinterpret_cast<const uint4 *>(row_q);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    for (unsigned hg = lane; hg < n_half; hg += 32U) {
        const std::uint32_t dm = __ldg(row_dm + (hg >> 1U));
        const float lo = bf16_lo(dm);
        const float sc = bf16_hi(dm);
        const uint4 w = __ldg(q4 + hg);
        const unsigned xb = hg << 3U; // 32 floats = 8 float4
        float qx0 = 0.0f, qx1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
        auto acc_u32 = [&](std::uint32_t u, unsigned off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            const std::uint32_t even = u & 0x0F0F0F0FU;
            const std::uint32_t odd = (u >> 4U) & 0x0F0F0F0FU;
            sx0 += a.x + a.z + b.x + b.z;
            sx1 += a.y + a.w + b.y + b.w;
            qx0 = fmaf(float(even & 0xFU), a.x, qx0);
            qx1 = fmaf(float(odd & 0xFU), a.y, qx1);
            qx0 = fmaf(float((even >> 8U) & 0xFU), a.z, qx0);
            qx1 = fmaf(float((odd >> 8U) & 0xFU), a.w, qx1);
            qx0 = fmaf(float((even >> 16U) & 0xFU), b.x, qx0);
            qx1 = fmaf(float((odd >> 16U) & 0xFU), b.y, qx1);
            qx0 = fmaf(float((even >> 24U) & 0xFU), b.z, qx0);
            qx1 = fmaf(float((odd >> 24U) & 0xFU), b.w, qx1);
        };
        acc_u32(w.x, 0U);
        acc_u32(w.y, 2U);
        acc_u32(w.z, 4U);
        acc_u32(w.w, 6U);
        acc = fmaf(lo, sx0 + sx1, fmaf(sc, qx0 + qx1, acc));
    }
    return acc;
}

struct ReadCoeff {
    float w0, w1, w2;
};

struct WriteCoeff {
    float r0, r1, r2;
    float g0, g1, g2;
};

inline ReadCoeff make_read_coeff(const float *logits) {
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    return {sig(logits[0]), sig(logits[1]), sig(logits[2])};
}

inline WriteCoeff make_write_coeff(const float *write_logits, const float *ret_logits, float max_forget = 0.1f) {
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    return {
        1.0f - max_forget * sig(-ret_logits[0]),
        1.0f - max_forget * sig(-ret_logits[1]),
        1.0f - max_forget * sig(-ret_logits[2]),
        2.0f * sig(write_logits[0]),
        2.0f * sig(write_logits[1]),
        2.0f * sig(write_logits[2]),
    };
}

// ---------------------------------------------------------------------------
// Device math helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float apply_sq_clamp(float v, float clamp) {
    if (clamp >= 0.0f) {
        v = fmaxf(v, 0.0f);
        if (clamp > 0.0f) v = clamp * tanhf(v / clamp);
        v *= v;
    }
    return v;
}

__device__ __forceinline__ float dev_e2m1_2x(std::uint32_t nib) {
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float dev_e8m0(std::uint8_t e) {
    return e == 0U ? 0.0f : __uint_as_float(std::uint32_t(e) << 23);
}

__device__ __forceinline__ float dev_group_scale(const float *x, unsigned n) {
    float peak = 0.0f;
    for (unsigned i = 0; i < n; ++i)
        peak = fmaxf(peak, fabsf(x[i]));
    if (peak == 0.0f) return 1.0f;
    return exp2f(ceilf(log2f(fmaxf(peak / 448.0f, 0x1p-126f))));
}

// ---------------------------------------------------------------------------
// Conversion, elementwise, wide-residual, norm kernels
// ---------------------------------------------------------------------------
__global__ void f32_to_bf16_kernel(const float *__restrict__ src,
                                   __nv_bfloat16 *__restrict__ dst,
                                   std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2bfloat16(src[i]);
}

__global__ void wide_read_batch_kernel(const float *__restrict__ lanes,
                                       float *__restrict__ out,
                                       ReadCoeff c, unsigned d, unsigned T) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * d;
    if (idx >= total) return;
    const unsigned t = unsigned(idx / d);
    const unsigned j = unsigned(idx - std::size_t(t) * d);
    const float *base = lanes + std::size_t(t) * 3U * d;
    out[idx] = c.w0 * base[j] + c.w1 * base[d + j] + c.w2 * base[2U * d + j];
}

__global__ void wide_write_batch_kernel(float *__restrict__ lanes,
                                        const float *__restrict__ y,
                                        WriteCoeff c, unsigned d, unsigned T) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * d;
    if (idx >= total) return;
    const unsigned t = unsigned(idx / d);
    const unsigned j = unsigned(idx - std::size_t(t) * d);
    float *base = lanes + std::size_t(t) * 3U * d;
    const float v = y[idx];
    base[j] = c.r0 * base[j] + c.g0 * v;
    base[d + j] = c.r1 * base[d + j] + c.g1 * v;
    base[2U * d + j] = c.r2 * base[2U * d + j] + c.g2 * v;
}

__global__ void add_inplace_kernel(float *__restrict__ dst,
                                   const float *__restrict__ src,
                                   std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void apply_sq_clamp_kernel(float *__restrict__ x, std::size_t n, float clamp) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = apply_sq_clamp(x[i], clamp);
}

__global__ void norm_batch_kernel(const float *__restrict__ src,
                                  float *__restrict__ dst,
                                  const float *__restrict__ gain,
                                  const float *__restrict__ bias,
                                  unsigned n, unsigned T, float eps) {
    const unsigned t = blockIdx.x;
    if (t >= T) return;
    const float *x = src + std::size_t(t) * n;
    float *y = dst + std::size_t(t) * n;
    __shared__ float warp_red[8];
    __shared__ float s_scalar;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5U;
    const unsigned lane = tid & 31U;

    const bool vec4 = ((n & 3U) == 0U);
    const unsigned n4 = n >> 2U;

    float mean = 0.0f;
    if (bias) {
        if (vec4) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x);
            for (unsigned j = tid; j < n4; j += 256U) {
                const float4 v = __ldg(x4 + j);
                mean += v.x + v.y + v.z + v.w;
            }
        } else {
            for (unsigned j = tid; j < n; j += 256U)
                mean += x[j];
        }
        mean = ::strix::cuda_core::warp_sum_xor(mean);
        if (lane == 0U) warp_red[wid] = mean;
        __syncthreads();
        if (wid == 0U) {
            float ws = (lane < 8U) ? warp_red[lane] : 0.0f;
            ws = ::strix::cuda_core::warp_sum_xor(ws);
            if (lane == 0U) s_scalar = ws / float(n);
        }
        __syncthreads();
        mean = s_scalar;
    }

    float ss = 0.0f;
    if (vec4) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        for (unsigned j = tid; j < n4; j += 256U) {
            const float4 v = __ldg(x4 + j);
            const float d0 = v.x - mean;
            const float d1 = v.y - mean;
            const float d2 = v.z - mean;
            const float d3 = v.w - mean;
            ss = fmaf(d0, d0, ss);
            ss = fmaf(d1, d1, ss);
            ss = fmaf(d2, d2, ss);
            ss = fmaf(d3, d3, ss);
        }
    } else {
        for (unsigned j = tid; j < n; j += 256U) {
            const float v = x[j] - mean;
            ss = fmaf(v, v, ss);
        }
    }
    ss = ::strix::cuda_core::warp_sum_xor(ss);
    if (lane == 0U) warp_red[wid] = ss;
    __syncthreads();
    if (wid == 0U) {
        float ws = (lane < 8U) ? warp_red[lane] : 0.0f;
        ws = ::strix::cuda_core::warp_sum_xor(ws);
        if (lane == 0U) s_scalar = rsqrtf(ws / float(n) + eps);
    }
    __syncthreads();
    const float inv = s_scalar;

    if (vec4) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        const float4 *g4 = reinterpret_cast<const float4 *>(gain);
        float4 *y4 = reinterpret_cast<float4 *>(y);
        if (bias) {
            const float4 *b4 = reinterpret_cast<const float4 *>(bias);
            for (unsigned j = tid; j < n4; j += 256U) {
                const float4 vx = __ldg(x4 + j);
                const float4 vg = __ldg(g4 + j);
                const float4 vb = __ldg(b4 + j);
                y4[j] = make_float4(
                    fmaf((vx.x - mean) * inv, vg.x, vb.x),
                    fmaf((vx.y - mean) * inv, vg.y, vb.y),
                    fmaf((vx.z - mean) * inv, vg.z, vb.z),
                    fmaf((vx.w - mean) * inv, vg.w, vb.w));
            }
        } else {
            for (unsigned j = tid; j < n4; j += 256U) {
                const float4 vx = __ldg(x4 + j);
                const float4 vg = __ldg(g4 + j);
                y4[j] = make_float4(
                    vx.x * inv * vg.x,
                    vx.y * inv * vg.y,
                    vx.z * inv * vg.z,
                    vx.w * inv * vg.w);
            }
        }
    } else {
        for (unsigned j = tid; j < n; j += 256U) {
            const float v = (x[j] - mean) * inv * gain[j];
            y[j] = bias ? v + bias[j] : v;
        }
    }
}

__global__ void concat_eh_batch_kernel(const float *__restrict__ e_norm,
                                       const float *__restrict__ h_norm,
                                       float *__restrict__ eh,
                                       unsigned d, unsigned T) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * d;
    if (i >= total) return;
    const unsigned t = unsigned(i / d);
    const unsigned j = unsigned(i - std::size_t(t) * d);
    eh[std::size_t(t) * 2U * d + j] = e_norm[i];
    eh[std::size_t(t) * 2U * d + d + j] = h_norm[i];
}

__global__ void init_lanes_bf16_batch_kernel(const std::uint16_t *__restrict__ emb,
                                             float *__restrict__ lanes,
                                             unsigned d, unsigned T) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * d;
    if (i >= total) return;
    const unsigned t = unsigned(i / d);
    const unsigned j = unsigned(i - std::size_t(t) * d);
    const float v = __uint_as_float(std::uint32_t(emb[i]) << 16);
    float *base = lanes + std::size_t(t) * 3U * d;
    base[j] = v;
    base[d + j] = v;
    base[2U * d + j] = v;
}

// ---------------------------------------------------------------------------
// Preserve the same optional squared clamp as the quantized projection.
struct Bf16ClampStore {
    float clamp;
    __device__ __forceinline__ void operator()(float& dst, float sum) const {
        dst = apply_sq_clamp(sum, clamp);
    }
};

template <int RPB = 4>
__global__ void matvec_iu4_g64_kernel(const std::uint8_t *__restrict__ Wq,
                                      const std::uint32_t *__restrict__ Wdm,
                                      const float *__restrict__ X,
                                      float *__restrict__ Y,
                                      unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const unsigned n_grp = k >> 6U;
    const float sum = ::strix::cuda_core::warp_sum_xor(dot_iu4_g64_row_warp(
        Wq + std::size_t(r) * (n_grp * 32U),
        Wdm + std::size_t(r) * n_grp,
        X, n_grp, lane));
    if (lane == 0)
        Y[r] = apply_sq_clamp(sum, clamp);
}

template <int RPB = 4, int TM = 4>
__global__ void matmat_iu4_g64_small_kernel(const std::uint8_t *__restrict__ Wq,
                                            const std::uint32_t *__restrict__ Wdm,
                                            const float *__restrict__ X,
                                            float *__restrict__ Y,
                                            unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const unsigned n_grp = k >> 6U;
    const unsigned n_half = n_grp << 1U;
    const uint4 *q4 = reinterpret_cast<const uint4 *>(Wq + std::size_t(r) * (n_grp * 32U));
    const std::uint32_t *row_dm = Wdm + std::size_t(r) * n_grp;
    float sum[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] = 0.0f;
    for (unsigned hg = lane; hg < n_half; hg += 32U) {
        const std::uint32_t dm = __ldg(row_dm + (hg >> 1U));
        const float lo = bf16_lo(dm);
        const float sc = bf16_hi(dm);
        const uint4 w = __ldg(q4 + hg);
        const unsigned xb = hg << 3U; // 32 floats = 8 float4
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            const float4 *x4 = reinterpret_cast<const float4 *>(X + std::size_t(t) * k);
            float qx0 = 0.0f, qx1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
            auto acc_u32 = [&](std::uint32_t u, unsigned off) {
                const float4 a = __ldg(x4 + xb + off);
                const float4 b = __ldg(x4 + xb + off + 1U);
                const std::uint32_t even = u & 0x0F0F0F0FU;
                const std::uint32_t odd = (u >> 4U) & 0x0F0F0F0FU;
                sx0 += a.x + a.z + b.x + b.z;
                sx1 += a.y + a.w + b.y + b.w;
                qx0 = fmaf(float(even & 0xFU), a.x, qx0);
                qx1 = fmaf(float(odd & 0xFU), a.y, qx1);
                qx0 = fmaf(float((even >> 8U) & 0xFU), a.z, qx0);
                qx1 = fmaf(float((odd >> 8U) & 0xFU), a.w, qx1);
                qx0 = fmaf(float((even >> 16U) & 0xFU), b.x, qx0);
                qx1 = fmaf(float((odd >> 16U) & 0xFU), b.y, qx1);
                qx0 = fmaf(float((even >> 24U) & 0xFU), b.z, qx0);
                qx1 = fmaf(float((odd >> 24U) & 0xFU), b.w, qx1);
            };
            acc_u32(w.x, 0U);
            acc_u32(w.y, 2U);
            acc_u32(w.z, 4U);
            acc_u32(w.w, 6U);
            sum[t] = fmaf(lo, sx0 + sx1, fmaf(sc, qx0 + qx1, sum[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        const float v = ::strix::cuda_core::warp_sum_xor(sum[t]);
        if (lane == 0)
            Y[std::size_t(t) * rows + r] = apply_sq_clamp(v, clamp);
    }
}

static constexpr unsigned kLmHeadMaxCtas = 2048U;

template <int RPB = 8>
__global__ void lm_head_argmax_iu4_g64_s1(const std::uint8_t *__restrict__ Wq,
                                          const std::uint32_t *__restrict__ Wdm,
                                          const float *__restrict__ X,
                                          float *__restrict__ block_val,
                                          unsigned *__restrict__ block_idx,
                                          unsigned k, unsigned vocab) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned n_grp = k >> 6U;
    const unsigned stride_r = gridDim.x * unsigned(RPB);
    float best_v = -INFINITY;
    unsigned best_i = 0;
    for (unsigned r = blockIdx.x * unsigned(RPB) + wid; r < vocab; r += stride_r) {
        const float v = ::strix::cuda_core::warp_sum_xor(dot_iu4_g64_row_warp(
            Wq + std::size_t(r) * (n_grp * 32U),
            Wdm + std::size_t(r) * n_grp,
            X, n_grp, lane));
        if (lane == 0 && (v > best_v || (v == best_v && r < best_i))) {
            best_v = v;
            best_i = r;
        }
    }
    __shared__ float sv[RPB];
    __shared__ unsigned si[RPB];
    if (lane == 0) {
        sv[wid] = best_v;
        si[wid] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0];
        unsigned bi = si[0];
        for (int i = 1; i < RPB; ++i) {
            if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) {
                bv = sv[i];
                bi = si[i];
            }
        }
        block_val[blockIdx.x] = bv;
        block_idx[blockIdx.x] = bi;
    }
}

template <int RPB = 8, int MAX_BM = 4>
__global__ void lm_head_argmax_iu4_g64_batch_s1(const std::uint8_t *__restrict__ Wq,
                                                const std::uint32_t *__restrict__ Wdm,
                                                const float *__restrict__ X,
                                                float *__restrict__ block_val,
                                                unsigned *__restrict__ block_idx,
                                                unsigned k, unsigned vocab,
                                                unsigned bm, unsigned n_blocks) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned n_grp = k >> 6U;
    const unsigned n_half = n_grp << 1U;
    const unsigned stride_r = gridDim.x * unsigned(RPB);
    float best_v[MAX_BM];
    unsigned best_i[MAX_BM];
#pragma unroll
    for (int b = 0; b < MAX_BM; ++b) {
        best_v[b] = -INFINITY;
        best_i[b] = 0;
    }
    for (unsigned r = blockIdx.x * unsigned(RPB) + wid; r < vocab; r += stride_r) {
        const uint4 *q4 = reinterpret_cast<const uint4 *>(Wq + std::size_t(r) * (n_grp * 32U));
        const std::uint32_t *row_dm = Wdm + std::size_t(r) * n_grp;
        float sum[MAX_BM];
#pragma unroll
        for (int b = 0; b < MAX_BM; ++b) sum[b] = 0.0f;
        for (unsigned hg = lane; hg < n_half; hg += 32U) {
            const std::uint32_t dm = __ldg(row_dm + (hg >> 1U));
            const float lo = bf16_lo(dm);
            const float sc = bf16_hi(dm);
            const uint4 w = __ldg(q4 + hg);
            const unsigned xb = hg << 3U;
#pragma unroll
            for (int b = 0; b < MAX_BM; ++b) {
                if (unsigned(b) < bm) {
                    const float4 *x4 = reinterpret_cast<const float4 *>(X + std::size_t(b) * k);
                    float qx0 = 0.0f, qx1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                    auto acc_u32 = [&](std::uint32_t u, unsigned off) {
                        const float4 a = __ldg(x4 + xb + off);
                        const float4 bb = __ldg(x4 + xb + off + 1U);
                        const std::uint32_t even = u & 0x0F0F0F0FU;
                        const std::uint32_t odd = (u >> 4U) & 0x0F0F0F0FU;
                        sx0 += a.x + a.z + bb.x + bb.z;
                        sx1 += a.y + a.w + bb.y + bb.w;
                        qx0 = fmaf(float(even & 0xFU), a.x, qx0);
                        qx1 = fmaf(float(odd & 0xFU), a.y, qx1);
                        qx0 = fmaf(float((even >> 8U) & 0xFU), a.z, qx0);
                        qx1 = fmaf(float((odd >> 8U) & 0xFU), a.w, qx1);
                        qx0 = fmaf(float((even >> 16U) & 0xFU), bb.x, qx0);
                        qx1 = fmaf(float((odd >> 16U) & 0xFU), bb.y, qx1);
                        qx0 = fmaf(float((even >> 24U) & 0xFU), bb.z, qx0);
                        qx1 = fmaf(float((odd >> 24U) & 0xFU), bb.w, qx1);
                    };
                    acc_u32(w.x, 0U);
                    acc_u32(w.y, 2U);
                    acc_u32(w.z, 4U);
                    acc_u32(w.w, 6U);
                    sum[b] = fmaf(lo, sx0 + sx1, fmaf(sc, qx0 + qx1, sum[b]));
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAX_BM; ++b) {
            if (unsigned(b) < bm) {
                const float v = ::strix::cuda_core::warp_sum_xor(sum[b]);
                if (lane == 0 && (v > best_v[b] || (v == best_v[b] && r < best_i[b]))) {
                    best_v[b] = v;
                    best_i[b] = r;
                }
            }
        }
    }
    __shared__ float sv[MAX_BM][RPB];
    __shared__ unsigned si[MAX_BM][RPB];
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < MAX_BM; ++b) {
            sv[b][wid] = best_v[b];
            si[b][wid] = best_i[b];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned b = 0; b < bm; ++b) {
            float bv = sv[b][0];
            unsigned bi = si[b][0];
            for (int i = 1; i < RPB; ++i) {
                if (sv[b][i] > bv || (sv[b][i] == bv && si[b][i] < bi)) {
                    bv = sv[b][i];
                    bi = si[b][i];
                }
            }
            block_val[std::size_t(b) * n_blocks + blockIdx.x] = bv;
            block_idx[std::size_t(b) * n_blocks + blockIdx.x] = bi;
        }
    }
}

// ---------------------------------------------------------------------------
// 2-stage BF16 LM-head argmax (zero logit transfer to host)
// ---------------------------------------------------------------------------
template <int RPB = 8>
__global__ void lm_head_argmax_bf16_s1(const std::uint16_t *__restrict__ W,
                                       const float *__restrict__ X,
                                       float *__restrict__ block_val,
                                       unsigned *__restrict__ block_idx,
                                       unsigned k, unsigned vocab) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned n8 = k >> 3;
    const unsigned stride_r = gridDim.x * unsigned(RPB);
    float best_v = -INFINITY;
    unsigned best_i = 0;
    for (unsigned r = blockIdx.x * unsigned(RPB) + wid; r < vocab; r += stride_r) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + std::size_t(r) * k);
        float sum = 0.0f;
        for (unsigned j = lane; j < n8; j += 32U) {
            const uint4 wv = __ldg(w4 + j);
            const float4 x0 = __ldg(reinterpret_cast<const float4 *>(X + (j << 3)));
            const float4 x1 = __ldg(reinterpret_cast<const float4 *>(X + (j << 3) + 4U));
            sum = fmaf(bf16_lo(wv.x), x0.x, sum);
            sum = fmaf(bf16_hi(wv.x), x0.y, sum);
            sum = fmaf(bf16_lo(wv.y), x0.z, sum);
            sum = fmaf(bf16_hi(wv.y), x0.w, sum);
            sum = fmaf(bf16_lo(wv.z), x1.x, sum);
            sum = fmaf(bf16_hi(wv.z), x1.y, sum);
            sum = fmaf(bf16_lo(wv.w), x1.z, sum);
            sum = fmaf(bf16_hi(wv.w), x1.w, sum);
        }
        const float v = ::strix::cuda_core::warp_sum_xor(sum);
        if (lane == 0 && (v > best_v || (v == best_v && r < best_i))) {
            best_v = v;
            best_i = r;
        }
    }
    __shared__ float sv[RPB];
    __shared__ unsigned si[RPB];
    if (lane == 0) {
        sv[wid] = best_v;
        si[wid] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0];
        unsigned bi = si[0];
        for (int i = 1; i < RPB; ++i) {
            if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) {
                bv = sv[i];
                bi = si[i];
            }
        }
        block_val[blockIdx.x] = bv;
        block_idx[blockIdx.x] = bi;
    }
}

__global__ void lm_head_argmax_s2(const float *__restrict__ block_val,
                                  const unsigned *__restrict__ block_idx,
                                  unsigned *__restrict__ out_idx,
                                  unsigned n) {
    __shared__ float sv[256];
    __shared__ unsigned si[256];
    const unsigned tid = threadIdx.x;
    float bv = -INFINITY;
    unsigned bi = 0;
    for (unsigned i = tid; i < n; i += 256U) {
        const float v = block_val[i];
        const unsigned idx = block_idx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    sv[tid] = bv;
    si[tid] = bi;
    for (unsigned s = 128U; s; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            const float ov = sv[tid + s];
            const unsigned oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
    }
    if (tid == 0) *out_idx = si[0];
}

// Batched 2-stage BF16 LM-head argmax: streams W [vocab, k] ONCE across up to MAX_BM rows.
template <int RPB = 8, int MAX_BM = 4>
__global__ void lm_head_argmax_bf16_batch_s1(const std::uint16_t *__restrict__ W,
                                             const float *__restrict__ X,
                                             float *__restrict__ block_val,
                                             unsigned *__restrict__ block_idx,
                                             unsigned k, unsigned vocab,
                                             unsigned bm, unsigned n_blocks) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned n8 = k >> 3;
    const unsigned stride_r = gridDim.x * unsigned(RPB);
    float best_v[MAX_BM];
    unsigned best_i[MAX_BM];
#pragma unroll
    for (int b = 0; b < MAX_BM; ++b) {
        best_v[b] = -INFINITY;
        best_i[b] = 0;
    }
    for (unsigned r = blockIdx.x * unsigned(RPB) + wid; r < vocab; r += stride_r) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + std::size_t(r) * k);
        float sum[MAX_BM];
#pragma unroll
        for (int b = 0; b < MAX_BM; ++b) sum[b] = 0.0f;
        for (unsigned j = lane; j < n8; j += 32U) {
            const uint4 wv = __ldg(w4 + j);
            const float w0 = bf16_lo(wv.x);
            const float w1 = bf16_hi(wv.x);
            const float w2 = bf16_lo(wv.y);
            const float w3 = bf16_hi(wv.y);
            const float w4v = bf16_lo(wv.z);
            const float w5 = bf16_hi(wv.z);
            const float w6 = bf16_lo(wv.w);
            const float w7 = bf16_hi(wv.w);
#pragma unroll
            for (int b = 0; b < MAX_BM; ++b) {
                if (unsigned(b) < bm) {
                    const float *xb = X + std::size_t(b) * k + (j << 3);
                    const float4 x0 = __ldg(reinterpret_cast<const float4 *>(xb));
                    const float4 x1 = __ldg(reinterpret_cast<const float4 *>(xb + 4U));
                    sum[b] = fmaf(w0, x0.x, sum[b]);
                    sum[b] = fmaf(w1, x0.y, sum[b]);
                    sum[b] = fmaf(w2, x0.z, sum[b]);
                    sum[b] = fmaf(w3, x0.w, sum[b]);
                    sum[b] = fmaf(w4v, x1.x, sum[b]);
                    sum[b] = fmaf(w5, x1.y, sum[b]);
                    sum[b] = fmaf(w6, x1.z, sum[b]);
                    sum[b] = fmaf(w7, x1.w, sum[b]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAX_BM; ++b) {
            if (unsigned(b) < bm) {
                const float v = ::strix::cuda_core::warp_sum_xor(sum[b]);
                if (lane == 0 && (v > best_v[b] || (v == best_v[b] && r < best_i[b]))) {
                    best_v[b] = v;
                    best_i[b] = r;
                }
            }
        }
    }
    __shared__ float sv[MAX_BM][RPB];
    __shared__ unsigned si[MAX_BM][RPB];
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < MAX_BM; ++b) {
            sv[b][wid] = best_v[b];
            si[b][wid] = best_i[b];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned b = 0; b < bm; ++b) {
            float bv = sv[b][0];
            unsigned bi = si[b][0];
            for (int i = 1; i < RPB; ++i) {
                if (sv[b][i] > bv || (sv[b][i] == bv && si[b][i] < bi)) {
                    bv = sv[b][i];
                    bi = si[b][i];
                }
            }
            block_val[std::size_t(b) * n_blocks + blockIdx.x] = bv;
            block_idx[std::size_t(b) * n_blocks + blockIdx.x] = bi;
        }
    }
}

__global__ void lm_head_argmax_batch_s2(const float *__restrict__ block_val,
                                        const unsigned *__restrict__ block_idx,
                                        unsigned *__restrict__ out_idx,
                                        unsigned n) {
    const unsigned b = blockIdx.y;
    const float *bv_row = block_val + std::size_t(b) * n;
    const unsigned *bi_row = block_idx + std::size_t(b) * n;
    __shared__ float sv[256];
    __shared__ unsigned si[256];
    const unsigned tid = threadIdx.x;
    float bv = -INFINITY;
    unsigned bi = 0;
    for (unsigned i = tid; i < n; i += 256U) {
        const float v = bv_row[i];
        const unsigned idx = bi_row[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    sv[tid] = bv;
    si[tid] = bi;
    for (unsigned s = 128U; s; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            const float ov = sv[tid + s];
            const unsigned oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
    }
    if (tid == 0) out_idx[b] = si[0];
}

// ---------------------------------------------------------------------------
// GDP linear attention batched kernel (40 heads, K=128, V=64, R=3, T=4)
// Matches gpu_rows::recurrence<128, 64, 3, 4> exactly; supports snapshot save.
// ---------------------------------------------------------------------------
static constexpr int kGdpHeads = 40;
static constexpr int kGdpK = 128;
static constexpr int kGdpV = 64;
static constexpr int kGdpR = 3;
static constexpr int kGdpTap = 4;
static constexpr int kGdpQ = kGdpK;            // 128
static constexpr int kGdpKw = kGdpK * kGdpR;   // 384
static constexpr int kGdpVw = kGdpV * kGdpR;   // 192
static constexpr int kGdpW = kGdpQ + kGdpKw + kGdpVw; // 704

__global__ void gdp_pack_qkv_batch_kernel(const float *__restrict__ q_in,
                                          const float *__restrict__ k_in,
                                          const float *__restrict__ v_in,
                                          float *__restrict__ qkv_out,
                                          unsigned T) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * kGdpHeads * kGdpW;
    if (idx >= total) return;
    const unsigned t = unsigned(idx / (kGdpHeads * kGdpW));
    const unsigned rem = unsigned(idx - std::size_t(t) * kGdpHeads * kGdpW);
    const unsigned h = rem / kGdpW;
    const unsigned c = rem - h * kGdpW;
    float val;
    if (c < kGdpQ)
        val = q_in[(std::size_t(t) * kGdpHeads + h) * kGdpQ + c];
    else if (c < kGdpQ + kGdpKw)
        val = k_in[(std::size_t(t) * kGdpHeads + h) * kGdpKw + (c - kGdpQ)];
    else
        val = v_in[(std::size_t(t) * kGdpHeads + h) * kGdpVw + (c - kGdpQ - kGdpKw)];
    qkv_out[idx] = val;
}

// Fast parallel prefill kernels for GDP (T > 1 && !save_snaps):
// 1. Conv1d + SiLU + L2-norm across all (h, tok) in parallel
// 2. Update conv1d history buffer (race-free after step 1)
// 3. Register-state warp-shuffle recurrence: 1 warp = 1 (h, j) row, 4 floats/lane in regs
// 4. Per-(h, tok) RMS norm with gain
__global__ void gdp_conv_norm_batch_kernel(const float *__restrict__ qkv,
                                           const float *__restrict__ history,
                                           const float *__restrict__ taps,
                                           float *__restrict__ x_out,
                                           unsigned T) {
    const int h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    if (tok >= T) return;
    const int j = threadIdx.x;
    __shared__ float x[kGdpW], inv[kGdpR + 1];

    for (int i = j; i < kGdpW; i += blockDim.x) {
        const int c = h * kGdpW + i;
        const float *hist_p = history + c * kGdpTap;
        const float *tap_p = taps + c * kGdpTap;
        float a = 0.0f;
        #pragma unroll
        for (int t = 0; t < kGdpTap; ++t) {
            const int src_tok = int(tok) + t - (kGdpTap - 1);
            const float v = (src_tok < 0)
                ? hist_p[kGdpTap + src_tok]
                : qkv[std::size_t(src_tok) * kGdpHeads * kGdpW + c];
            a += v * tap_p[t];
        }
        x[i] = a / (1.0f + expf(-a));
    }
    __syncthreads();

    // Parallel L2 norm for the 4 groups of size kGdpK=128 using 4 warps
    const int warp = j >> 5;
    const int lane = j & 31;
    if (warp <= kGdpR) {
        const int base = warp * kGdpK;
        float ss = x[base + lane] * x[base + lane]
                 + x[base + lane + 32] * x[base + lane + 32]
                 + x[base + lane + 64] * x[base + lane + 64]
                 + x[base + lane + 96] * x[base + lane + 96];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0)
            inv[warp] = 1.0f / sqrtf(ss + 1e-6f);
    }
    __syncthreads();

    float *dst = x_out + (std::size_t(tok) * kGdpHeads + h) * kGdpW;
    for (int i = j; i < kGdpW; i += blockDim.x) {
        const float val = (i < (1 + kGdpR) * kGdpK) ? (x[i] * inv[i / kGdpK]) : x[i];
        dst[i] = val;
    }
}

__global__ void gdp_update_history_batch_kernel(const float *__restrict__ qkv,
                                                float *__restrict__ history,
                                                unsigned T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kGdpHeads * kGdpW) return;
    float *hist_p = history + c * kGdpTap;
    float tmp[kGdpTap];
    #pragma unroll
    for (int t = 0; t < kGdpTap; ++t) {
        const int src_tok = int(T) + t - kGdpTap;
        tmp[t] = (src_tok < 0)
            ? hist_p[kGdpTap + src_tok]
            : qkv[std::size_t(src_tok) * kGdpHeads * kGdpW + c];
    }
    #pragma unroll
    for (int t = 0; t < kGdpTap; ++t)
        hist_p[t] = tmp[t];
}

// Fused conv1d + SiLU + L2-norm + history update (and optional per-token snapshot for MTP verify).
__global__ void gdp_conv_norm_update_kernel(const float *__restrict__ qkv,
                                            float *__restrict__ history,
                                            const float *__restrict__ taps,
                                            float *__restrict__ x_out,
                                            float *__restrict__ snap_hist,
                                            unsigned T,
                                            bool save_snaps) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const std::size_t hist_head_n = std::size_t(kGdpW) * kGdpTap;
    const std::size_t hist_total_n = std::size_t(kGdpHeads) * hist_head_n;
    __shared__ float x[kGdpW], inv[kGdpR + 1];

    for (unsigned tok = 0; tok < T; ++tok) {
        const float *inp = qkv + std::size_t(tok) * kGdpHeads * kGdpW;
        for (int i = j; i < kGdpW; i += blockDim.x) {
            const int c = h * kGdpW + i;
            float *hist_p = history + c * kGdpTap;
            const float *tap_p = taps + c * kGdpTap;
            float a = 0.0f;
            #pragma unroll
            for (int t = 0; t < kGdpTap; ++t) {
                const float v = (t + 1 < kGdpTap) ? hist_p[t + 1] : inp[c];
                hist_p[t] = v;
                a += v * tap_p[t];
            }
            x[i] = a / (1.0f + expf(-a));
        }
        __syncthreads();

        const int warp = j >> 5;
        const int lane = j & 31;
        if (warp <= kGdpR) {
            const int base = warp * kGdpK;
            float ss = x[base + lane] * x[base + lane]
                     + x[base + lane + 32] * x[base + lane + 32]
                     + x[base + lane + 64] * x[base + lane + 64]
                     + x[base + lane + 96] * x[base + lane + 96];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0)
                inv[warp] = 1.0f / sqrtf(ss + 1e-6f);
        }
        __syncthreads();

        float *dst = x_out + (std::size_t(tok) * kGdpHeads + h) * kGdpW;
        for (int i = j; i < kGdpW; i += blockDim.x) {
            dst[i] = (i < (1 + kGdpR) * kGdpK) ? (x[i] * inv[i / kGdpK]) : x[i];
        }
        if (save_snaps && snap_hist && tok + 1 < T) {
            float *sh = snap_hist + std::size_t(tok) * hist_total_n + std::size_t(h) * hist_head_n;
            for (int i = j; i < kGdpW; i += blockDim.x) {
                const float *hist_p = history + (h * kGdpW + i) * kGdpTap;
                #pragma unroll
                for (int t = 0; t < kGdpTap; ++t)
                    sh[i * kGdpTap + t] = hist_p[t];
            }
        }
        if (T > 1U) __syncthreads();
    }
}

// Grid: (kGdpHeads=40, kGdpV/4=16) = 640 blocks; Block: 128 threads (4 warps)
__global__ void gdp_state_batch_kernel(float *__restrict__ memory,
                                       const float *__restrict__ x_in,
                                       const float *__restrict__ beta,
                                       const float *__restrict__ decay,
                                       const float *__restrict__ log_a,
                                       const float *__restrict__ bias,
                                       const float *__restrict__ gate,
                                       float *__restrict__ out,
                                       unsigned T,
                                       float *__restrict__ snap_mem = nullptr,
                                       bool save_snaps = false) {
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.y * 4 + warp;

    float *s_ptr = memory + (std::size_t(h) * kGdpV + j) * kGdpK;
    float s0 = s_ptr[lane];
    float s1 = s_ptr[lane + 32];
    float s2 = s_ptr[lane + 64];
    float s3 = s_ptr[lane + 96];

    const float exp_log_a = expf(log_a[h]);
    const float bias_h = bias[h];
    const float inv_sqrt_k = 1.0f / sqrtf(float(kGdpK));
    const std::size_t x_stride = std::size_t(kGdpHeads) * kGdpW;
    const std::size_t b_stride = std::size_t(kGdpHeads) * kGdpR;
    const std::size_t v_stride = std::size_t(kGdpHeads) * kGdpV;
    const std::size_t mem_total_n = std::size_t(kGdpHeads) * kGdpV * kGdpK;

    for (unsigned tok = 0; tok < T; ++tok) {
        const float dt = decay[std::size_t(tok) * kGdpHeads + h] + bias_h;
        const float retain = expf(fmaxf(-20.0f, -exp_log_a * (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt))))));
        s0 *= retain;
        s1 *= retain;
        s2 *= retain;
        s3 *= retain;

        const float *x_tok = x_in + std::size_t(tok) * x_stride + h * kGdpW;
        const float *b_tok = beta + std::size_t(tok) * b_stride + h * kGdpR;

        #pragma unroll
        for (int r = 0; r < kGdpR; ++r) {
            const float *key = x_tok + (r + 1) * kGdpK;
            const float k0 = key[lane];
            const float k1 = key[lane + 32];
            const float k2 = key[lane + 64];
            const float k3 = key[lane + 96];
            float dot = k0 * s0 + k1 * s1 + k2 * s2 + k3 * s3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float d = (x_tok[(1 + kGdpR) * kGdpK + r * kGdpV + j] - dot)
                          / (1.0f + expf(-b_tok[r]));
            s0 += k0 * d;
            s1 += k1 * d;
            s2 += k2 * d;
            s3 += k3 * d;
        }

        float a = x_tok[lane] * s0 + x_tok[lane + 32] * s1
                + x_tok[lane + 64] * s2 + x_tok[lane + 96] * s3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) {
            const std::size_t out_idx = std::size_t(tok) * v_stride + h * kGdpV + j;
            const float g = gate[out_idx];
            out[out_idx] = a * inv_sqrt_k * (g / (1.0f + expf(-g)));
        }
        if (save_snaps && snap_mem && tok + 1 < T) {
            float *sm = snap_mem + std::size_t(tok) * mem_total_n + (std::size_t(h) * kGdpV + j) * kGdpK;
            sm[lane] = s0;
            sm[lane + 32] = s1;
            sm[lane + 64] = s2;
            sm[lane + 96] = s3;
        }
    }

    s_ptr[lane] = s0;
    s_ptr[lane + 32] = s1;
    s_ptr[lane + 64] = s2;
    s_ptr[lane + 96] = s3;
}

// Grid: (kGdpHeads, ceil(T/4)); Block: 128 threads (4 warps, 1 warp per (h, tok))
__global__ void gdp_rms_norm_batch_kernel(float *__restrict__ out,
                                          const float *__restrict__ gain,
                                          unsigned T) {
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned tok = blockIdx.y * 4U + unsigned(warp);
    if (tok >= T) return;
    const int b0 = h * kGdpV + lane;
    const int b1 = b0 + 32;
    float *p = out + std::size_t(tok) * kGdpHeads * kGdpV;
    const float y0 = p[b0];
    const float y1 = p[b1];
    float ss = y0 * y0 + y1 * y1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / float(kGdpV) + 1e-5f);
    p[b0] = y0 * gain[b0] * inv;
    p[b1] = y1 * gain[b1] * inv;
}

// ---------------------------------------------------------------------------
// DSA attention + E4M3 KV cache kernels (32 heads, dim=256, idx=128, top=2048)
// ---------------------------------------------------------------------------
static constexpr unsigned kDsaHeads = 32;
static constexpr unsigned kDsaDim = 256;
static constexpr unsigned kDsaIdxDim = 128;
static constexpr unsigned kDsaIdxHeads = 8;
static constexpr unsigned kDsaTop = 2048;

__global__ void dsa_append_kv_e4m3_kernel(const float *__restrict__ k_in,
                                          const float *__restrict__ v_in,
                                          const float *__restrict__ ik_in,
                                          std::uint8_t *__restrict__ kv,
                                          float *__restrict__ kv_scales,
                                          std::uint8_t *__restrict__ idx_keys,
                                          float *__restrict__ idx_scales,
                                          unsigned start_pos, unsigned T,
                                          const unsigned *__restrict__ d_start_pos = nullptr) {
    const unsigned t = blockIdx.x;
    if (t >= T) return;
    const unsigned pos = (d_start_pos ? *d_start_pos : start_pos) + t;
    const unsigned tid = threadIdx.x;
    // Group 0: K[0..127], Group 1: K[128..255], Group 2: V[0..127], Group 3: V[128..255], Group 4: IK[0..127]
    if (tid < 5) {
        const float *src;
        std::uint8_t *dst;
        float *sc_dst;
        if (tid < 2) {
            src = k_in + std::size_t(t) * kDsaDim + tid * 128U;
            dst = kv + std::size_t(pos) * 2U * kDsaDim + tid * 128U;
            sc_dst = kv_scales + std::size_t(pos) * 4U + tid;
        } else if (tid < 4) {
            const unsigned g = tid - 2U;
            src = v_in + std::size_t(t) * kDsaDim + g * 128U;
            dst = kv + (std::size_t(pos) * 2U + 1U) * kDsaDim + g * 128U;
            sc_dst = kv_scales + std::size_t(pos) * 4U + 2U + g;
        } else {
            src = ik_in + std::size_t(t) * kDsaIdxDim;
            dst = idx_keys + std::size_t(pos) * kDsaIdxDim;
            sc_dst = idx_scales + std::size_t(pos);
        }
        const float scale = dev_group_scale(src, 128U);
        *sc_dst = scale;
        for (unsigned j = 0; j < 128U; ++j)
            dst[j] = sf::e4m3_encode(src[j] / scale);
    }
}

__global__ void dsa_append_kv_plain_kernel(const float *__restrict__ k_in,
                                           const float *__restrict__ v_in,
                                           float *__restrict__ plain,
                                           unsigned start_pos, unsigned T) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = T * kDsaDim;
    if (i >= total) return;
    const unsigned t = i / kDsaDim;
    const unsigned j = i - t * kDsaDim;
    const unsigned pos = start_pos + t;
    plain[std::size_t(pos) * 2U * kDsaDim + j] = k_in[i];
    plain[(std::size_t(pos) * 2U + 1U) * kDsaDim + j] = v_in[i];
}

__global__ void dsa_round_iq_e4m3_kernel(const float *__restrict__ iq_in,
                                         float *__restrict__ iq_out,
                                         unsigned T) {
    const unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= T * kDsaIdxHeads) return;
    const float *src = iq_in + std::size_t(g) * kDsaIdxDim;
    float *dst = iq_out + std::size_t(g) * kDsaIdxDim;
    const float scale = dev_group_scale(src, kDsaIdxDim);
    for (unsigned j = 0; j < kDsaIdxDim; ++j)
        dst[j] = scale * sf::e4m3(sf::e4m3_encode(src[j] / scale));
}

// Causal full-context attention (when n <= kDsaTop) or selected top-k attention (when n > kDsaTop).
// For full-context, runs all T tokens in parallel with grid = (kDsaHeads, T).
// 4-head-tiled causal full-context attention (for n_end <= kDsaTop).
// Decodes shared E4M3 K and V ONCE per 4 heads (4x fewer decodes & global reads)
// and computes softmax peak via parallel block reduction (eliminates 256x serial scan).
// Dynamic smem = 4 * n_end * sizeof(float) (<= 32 KiB for n_end <= 2048).
__global__ __launch_bounds__(256) void dsa_attend_causal_batch_h4_kernel(const std::uint8_t *__restrict__ kv,
                                                  const float *__restrict__ kv_scales,
                                                  const float *__restrict__ plain,
                                                  const float *__restrict__ q_all,
                                                  float *__restrict__ out_all,
                                                  unsigned start_pos, unsigned T,
                                                  unsigned n_end,
                                                  const unsigned *__restrict__ d_start_pos = nullptr) {
    const unsigned n = (d_start_pos ? *d_start_pos : start_pos) + blockIdx.y + 1U;
    ::strix::cuda_core::attend_mqa_h4<kDsaHeads, kDsaDim, false>(
        kv, kv_scales, plain, nullptr, q_all, out_all, n, n_end);
}

__global__ void dsa_attend_causal_batch_kernel(const std::uint8_t *__restrict__ kv,
                                               const float *__restrict__ kv_scales,
                                               const float *__restrict__ plain,
                                               const float *__restrict__ q_all,
                                               float *__restrict__ out_all,
                                               unsigned start_pos, unsigned T) {
    const unsigned h = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned n = start_pos + t + 1U;
    const unsigned tid = threadIdx.x;
    const float *q = q_all + (std::size_t(t) * kDsaHeads + h) * kDsaDim;
    float *out = out_all + (std::size_t(t) * kDsaHeads + h) * kDsaDim;

    extern __shared__ float scores[];
    const float inv_sqrt_d = 1.0f / sqrtf(float(kDsaDim));
    for (unsigned p = tid; p < n; p += blockDim.x) {
        float a = 0.0f;
        if (plain) {
            const float *kp = plain + std::size_t(p) * 2U * kDsaDim;
            for (unsigned i = 0; i < kDsaDim; ++i)
                a += q[i] * kp[i];
        } else {
            const std::uint8_t *kp = kv + std::size_t(p) * 2U * kDsaDim;
            const float sc0 = kv_scales[std::size_t(p) * 4U];
            const float sc1 = kv_scales[std::size_t(p) * 4U + 1U];
            for (unsigned i = 0; i < 128U; ++i)
                a += q[i] * sf::e4m3(kp[i]) * sc0;
            for (unsigned i = 128U; i < kDsaDim; ++i)
                a += q[i] * sf::e4m3(kp[i]) * sc1;
        }
        scores[p] = a * inv_sqrt_d;
    }
    __syncthreads();
    if (tid < kDsaDim) {
        float peak = -INFINITY;
        for (unsigned p = 0; p < n; ++p)
            peak = fmaxf(peak, scores[p]);
        float total = 0.0f, sum = 0.0f;
        const float sc = plain ? 1.0f : kv_scales[0]; // unused when plain
        (void)sc;
        for (unsigned p = 0; p < n; ++p) {
            const float w = expf(scores[p] - peak);
            total += w;
            float v;
            if (plain)
                v = plain[(std::size_t(p) * 2U + 1U) * kDsaDim + tid];
            else
                v = sf::e4m3(kv[(std::size_t(p) * 2U + 1U) * kDsaDim + tid]) *
                    kv_scales[std::size_t(p) * 4U + 2U + (tid >> 7)];
            sum += w * v;
        }
        out[tid] = sum / total;
    }
}

// Fixed-shared-memory tiled online-softmax causal attention for long contexts (smem > 48 KiB).
// Uses only kTile floats of static shared memory (1 KiB), avoiding dynamic smem launch failures past ~57K tokens.
__global__ void dsa_attend_causal_batch_online_kernel(const std::uint8_t *__restrict__ kv,
                                                      const float *__restrict__ kv_scales,
                                                      const float *__restrict__ plain,
                                                      const float *__restrict__ q_all,
                                                      float *__restrict__ out_all,
                                                      unsigned start_pos, unsigned T) {
    constexpr unsigned kTile = 256U;
    const unsigned h = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned n = start_pos + t + 1U;
    const unsigned tid = threadIdx.x;
    const float *q = q_all + (std::size_t(t) * kDsaHeads + h) * kDsaDim;
    float *out = out_all + (std::size_t(t) * kDsaHeads + h) * kDsaDim;

    __shared__ float scores[kTile];
    const float inv_sqrt_d = 1.0f / sqrtf(float(kDsaDim));
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (unsigned base = 0U; base < n; base += kTile) {
        const unsigned cnt = min(kTile, n - base);
        if (tid < cnt) {
            const unsigned p = base + tid;
            float a = 0.0f;
            if (plain) {
                const float *kp = plain + std::size_t(p) * 2U * kDsaDim;
                for (unsigned i = 0; i < kDsaDim; ++i)
                    a += q[i] * kp[i];
            } else {
                const std::uint8_t *kp = kv + std::size_t(p) * 2U * kDsaDim;
                const float sc0 = kv_scales[std::size_t(p) * 4U];
                const float sc1 = kv_scales[std::size_t(p) * 4U + 1U];
                for (unsigned i = 0; i < 128U; ++i)
                    a += q[i] * sf::e4m3(kp[i]) * sc0;
                for (unsigned i = 128U; i < kDsaDim; ++i)
                    a += q[i] * sf::e4m3(kp[i]) * sc1;
            }
            scores[tid] = a * inv_sqrt_d;
        }
        __syncthreads();
        if (tid < kDsaDim) {
            float tile_max = running_max;
            for (unsigned j = 0; j < cnt; ++j)
                tile_max = fmaxf(tile_max, scores[j]);
            const float rescale = (running_max == -INFINITY) ? 0.0f : expf(running_max - tile_max);
            float tile_sum = running_sum * rescale;
            float tile_acc = acc * rescale;
            for (unsigned j = 0; j < cnt; ++j) {
                const unsigned p = base + j;
                const float w = expf(scores[j] - tile_max);
                tile_sum += w;
                float v;
                if (plain)
                    v = plain[(std::size_t(p) * 2U + 1U) * kDsaDim + tid];
                else
                    v = sf::e4m3(kv[(std::size_t(p) * 2U + 1U) * kDsaDim + tid]) *
                        kv_scales[std::size_t(p) * 4U + 2U + (tid >> 7)];
                tile_acc += w * v;
            }
            running_max = tile_max;
            running_sum = tile_sum;
            acc = tile_acc;
        }
        __syncthreads();
    }
    if (tid < kDsaDim)
        out[tid] = acc / running_sum;
}

// IEEE-754 float -> descending monotonic uint32 key (larger float => smaller key, NaN => 0xFFFFFFFF)
__device__ __forceinline__ std::uint32_t dsa_float_to_desc_key(float f) {
    if (isnan(f)) return 0xFFFFFFFFU;
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t mask = (u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return ~(u ^ mask);
}

// Tiled batched DSA indexer score kernel: loads/dequantizes BK=16 E4M3 keys once per BQ=8 queries.
// Exact math: sum_h w[h] * max(dot(q_h, k), 0) / sqrt(128 * 8).
__global__ __launch_bounds__(128) void dsa_index_scores_batch_kernel(
    const std::uint8_t *__restrict__ keys,
    const float *__restrict__ scales,
    const float *__restrict__ q,       // [B, 8, 128]
    const float *__restrict__ w,       // [B, 8]
    float *__restrict__ scores,        // [B, score_stride]
    unsigned base_pos,
    unsigned n_tok,
    unsigned max_n,
    unsigned score_stride,
    const unsigned *__restrict__ d_base_pos = nullptr) {
    constexpr unsigned BK = 16U;
    constexpr unsigned BQ = 8U;
    constexpr unsigned M = 128U;
    constexpr unsigned HEADS = 8U;

    __shared__ float s_k[BK][M + 1U]; // +1 pad eliminates 16-way shared memory bank conflict

    const unsigned tid = threadIdx.x;
    const unsigned kt = blockIdx.x * BK;
    const unsigned q0 = blockIdx.y * BQ;
    const unsigned bp = d_base_pos ? *d_base_pos : base_pos;

    const unsigned load_k = tid >> 3U;          // 0..15
    const unsigned load_c = (tid & 7U) << 4U;   // 0,16,...,112
    const unsigned gk = kt + load_k;
    if (gk < max_n && (!d_base_pos || gk < bp + n_tok)) {
        const uint4 kv = *reinterpret_cast<const uint4 *>(keys + std::size_t(gk) * M + load_c);
        const float sc = scales[gk];
        auto unpack = [&](std::uint32_t word, float *dst) {
            dst[0] = sf::e4m3(word & 0xFFU) * sc;
            dst[1] = sf::e4m3((word >> 8U) & 0xFFU) * sc;
            dst[2] = sf::e4m3((word >> 16U) & 0xFFU) * sc;
            dst[3] = sf::e4m3((word >> 24U) & 0xFFU) * sc;
        };
        unpack(kv.x, &s_k[load_k][load_c + 0U]);
        unpack(kv.y, &s_k[load_k][load_c + 4U]);
        unpack(kv.z, &s_k[load_k][load_c + 8U]);
        unpack(kv.w, &s_k[load_k][load_c + 12U]);
    }
    __syncthreads();

    const unsigned qi = tid >> 4U;   // 0..7
    const unsigned ki = tid & 15U;   // 0..15
    const unsigned tok_i = q0 + qi;
    const unsigned key_pos = kt + ki;
    if (tok_i >= n_tok || key_pos >= max_n) return;
    if (key_pos >= bp + tok_i + 1U) {
        scores[std::size_t(tok_i) * score_stride + key_pos] = -INFINITY;
        return;
    }
    const float *qt = q + std::size_t(tok_i) * (HEADS * M);
    const float *wt = w + std::size_t(tok_i) * HEADS;
    float sum = 0.0f;
#pragma unroll
    for (unsigned h = 0; h < HEADS; ++h) {
        const float *qh = qt + h * M;
        float a = 0.0f;
        for (unsigned j = 0; j < M; ++j)
            a = fmaf(qh[j], s_k[ki][j], a);
        sum = fmaf(wt[h], fmaxf(a, 0.0f), sum);
    }
    scores[std::size_t(tok_i) * score_stride + key_pos] = sum * 0.03125f; // 1 / sqrt(128 * 8)
}

// 100% GPU 4-pass 8-bit MSB radix select for top-K (K=2048) per query row.
// Deterministic lowest-index tie-breaking on threshold matches thrust::stable_sort_by_key.
template <unsigned K_SEL = 2048U>
__global__ __launch_bounds__(256) void dsa_topk_batch_kernel(
    const float *__restrict__ scores,  // [B, score_stride]
    unsigned *__restrict__ out_ids,    // [B, K_SEL]
    unsigned base_pos,
    unsigned score_stride,
    const unsigned *__restrict__ d_base_pos = nullptr) {
    const unsigned tok_i = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned n = (d_base_pos ? *d_base_pos : base_pos) + tok_i + 1U;
    const float *sr = scores + std::size_t(tok_i) * score_stride;
    unsigned *oi = out_ids + std::size_t(tok_i) * K_SEL;

    __shared__ unsigned s_hist[256];
    __shared__ unsigned s_warp[8];
    __shared__ unsigned s_prefix;
    __shared__ unsigned s_krem;
    __shared__ unsigned s_cnt;

    if (tid == 0U) {
        s_prefix = 0U;
        s_krem = K_SEL;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const unsigned shift = unsigned((3 - pass) * 8);
        const unsigned mask = (pass == 0) ? 0U : (0xFFFFFFFFU << (shift + 8U));
        const unsigned pref = s_prefix;
        s_hist[tid] = 0U;
        __syncthreads();

        for (unsigned i = tid; i < n; i += 256U) {
            const std::uint32_t k = dsa_float_to_desc_key(sr[i]);
            if ((k & mask) == pref)
                atomicAdd(&s_hist[(k >> shift) & 0xFFU], 1U);
        }
        __syncthreads();

        if (tid == 0U) {
            unsigned rem = s_krem;
            unsigned chosen = 255U;
            for (unsigned b = 0U; b < 256U; ++b) {
                const unsigned c = s_hist[b];
                if (c >= rem) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_krem = rem;
        }
        __syncthreads();
    }

    const std::uint32_t threshold = s_prefix;
    if (tid == 0U) s_cnt = 0U;
    __syncthreads();

    // Pass A: emit strictly-greater scores (key < threshold) in deterministic ascending index order
    {
        const unsigned w_id = tid >> 5U;
        const unsigned ln = tid & 31U;
        unsigned written = 0U;
        for (unsigned base = 0U; base < n; base += 256U) {
            const unsigned idx = base + tid;
            const unsigned lt = (idx < n && dsa_float_to_desc_key(sr[idx]) < threshold) ? 1U : 0U;
            unsigned v = lt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const unsigned up = __shfl_up_sync(0xFFFFFFFFU, v, d, 32);
                if (ln >= unsigned(d)) v += up;
            }
            if (ln == 31U) s_warp[w_id] = v;
            __syncthreads();
            if (w_id == 0U) {
                unsigned ws = (ln < 8U) ? s_warp[ln] : 0U;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const unsigned up = __shfl_up_sync(0x000000FFU, ws, d, 8);
                    if (ln >= unsigned(d) && ln < 8U) ws += up;
                }
                if (ln < 8U) s_warp[ln] = ws;
            }
            __syncthreads();
            const unsigned w_off = (w_id > 0U) ? s_warp[w_id - 1U] : 0U;
            const unsigned excl = w_off + v - lt;
            if (lt && (written + excl) < K_SEL)
                oi[written + excl] = idx;
            written += s_warp[7U];
            __syncthreads();
        }
        if (tid == 0U) s_cnt = written;
        __syncthreads();
    }

    // Pass B: emit ties (key == threshold) in ascending index order until K_SEL
    unsigned written = s_cnt;
    unsigned need = (written < K_SEL) ? (K_SEL - written) : 0U;
    if (need > 0U) {
        const unsigned w_id = tid >> 5U;
        const unsigned ln = tid & 31U;
        for (unsigned base = 0U; base < n && need > 0U; base += 256U) {
            const unsigned idx = base + tid;
            const unsigned eq = (idx < n && dsa_float_to_desc_key(sr[idx]) == threshold) ? 1U : 0U;
            unsigned v = eq;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const unsigned up = __shfl_up_sync(0xFFFFFFFFU, v, d, 32);
                if (ln >= unsigned(d)) v += up;
            }
            if (ln == 31U) s_warp[w_id] = v;
            __syncthreads();
            if (w_id == 0U) {
                unsigned ws = (ln < 8U) ? s_warp[ln] : 0U;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const unsigned up = __shfl_up_sync(0x000000FFU, ws, d, 8);
                    if (ln >= unsigned(d) && ln < 8U) ws += up;
                }
                if (ln < 8U) s_warp[ln] = ws;
            }
            __syncthreads();
            const unsigned w_off = (w_id > 0U) ? s_warp[w_id - 1U] : 0U;
            const unsigned excl = w_off + v - eq;
            if (eq && excl < need)
                oi[written + excl] = idx;
            const unsigned chunk_eq = s_warp[7U];
            if (chunk_eq >= need) {
                need = 0U;
            } else {
                written += chunk_eq;
                need -= chunk_eq;
            }
            __syncthreads();
        }
    }
}

// Grouped 4-head selected attention: decodes shared E4M3 K/V once per 4 heads (4x fewer decodes/reads).
// Grid: (kDsaHeads/4, q_cnt); Block: 256; smem: 4 * n_sel * sizeof(float) (32 KiB for n_sel=2048).
__global__ __launch_bounds__(256) void dsa_attend_selected_batch_h4_kernel(
    const std::uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const unsigned *__restrict__ ids_all,
    const float *__restrict__ q_all,
    float *__restrict__ out_all,
    unsigned n_sel) {
    ::strix::cuda_core::attend_mqa_h4<kDsaHeads, kDsaDim, true>(
        kv, kv_scales, nullptr, ids_all, q_all, out_all, n_sel, n_sel);
}

// ---------------------------------------------------------------------------
// Warp-per-token router kernel (matches gpu_rows::route exactly for finite
// logits: logits+bias top-k with lowest-index tie-breaking,
// softmax(log_sigmoid(logits[best])))
// ---------------------------------------------------------------------------
__global__ void route_batch_kernel(const float *__restrict__ logits_all,
                                   const float *__restrict__ bias,
                                   unsigned *__restrict__ ids_all,
                                   float *__restrict__ wts_all,
                                   unsigned T) {
    static_assert(kExperts == 512U, "route_batch_kernel assumes kExperts == 512");
    constexpr unsigned kPerLane = kExperts / 32U; // 16
    const unsigned t = blockIdx.x;
    if (t >= T) return;
    const unsigned lane = threadIdx.x;
    const float *logits = logits_all + std::size_t(t) * kExperts;
    unsigned *ids = ids_all + std::size_t(t) * kTopK;
    float *wts = wts_all + std::size_t(t) * kTopK;
    float lv[kPerLane], sv[kPerLane];
#pragma unroll
    for (unsigned r = 0; r < kPerLane; ++r) {
        const unsigned i = lane + r * 32U;
        lv[r] = logits[i];
        sv[r] = lv[r] + bias[i];
    }
    float peak = -INFINITY;
    for (unsigned j = 0; j < kTopK; ++j) {
        float best_val = sv[0];
        unsigned best_idx = lane;
#pragma unroll
        for (unsigned r = 1; r < kPerLane; ++r) {
            const unsigned i = lane + r * 32U;
            if (sv[r] > best_val || (sv[r] == best_val && i < best_idx)) {
                best_val = sv[r];
                best_idx = i;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
            const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        best_idx = __shfl_sync(0xffffffffU, best_idx, 0);
        float a_lane = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < kPerLane; ++r) {
            if (lane + r * 32U == best_idx) {
                a_lane = lv[r];
                sv[r] = -INFINITY;
            }
        }
        float a = __shfl_sync(0xffffffffU, a_lane, int(best_idx & 31U));
        if (lane == 0) {
            ids[j] = best_idx;
            a = fminf(a, 0.0f) - log1pf(expf(-fabsf(a)));
            wts[j] = a;
            peak = fmaxf(peak, a);
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (unsigned j = 0; j < kTopK; ++j)
            sum += wts[j] = expf(wts[j] - peak);
        for (unsigned j = 0; j < kTopK; ++j)
            wts[j] /= sum;
    }
}

#ifdef STRIX_ROW_TIERSTREAM
// Query residency of all kExperts (512) slots on GPU as a 512-bit (16 x uint32_t) mask.
__global__ void ts_residency_mask_kernel(ts_dg_device_view view,
                                         int gated_layer,
                                         unsigned first_u,
                                         unsigned unit_count,
                                         uint32_t *__restrict__ mask_out) {
    const unsigned eid = threadIdx.x; // 0..511
    unsigned bit = 0U;
    if (eid >= first_u && (eid - first_u) < unit_count &&
        *(volatile const uint32_t *)view.abort == 0U) {
        const uint32_t b = view.unit_base[gated_layer];
        const uint32_t id = eid - first_u;
        if (id < view.unit_base[gated_layer + 1U] - b) {
            const int32_t s = ((volatile const int32_t *)view.slot_of)[b + id];
            bit = (s >= 0 && uint32_t(s) < view.slots && uint32_t(s) != view.guard_slot) ? 1U : 0U;
        }
    }
    const uint32_t word = __ballot_sync(0xffffffffU, bit != 0U);
    if ((eid & 31U) == 0U)
        mask_out[eid >> 5] = word;
}
#endif

// ---------------------------------------------------------------------------
// Planar MXFP4+E8M0 TierStream kernels (zero 11.73 MiB staging copy!)
// ---------------------------------------------------------------------------
#ifdef STRIX_ROW_TIERSTREAM
// Single-token or batched 1-pass routed W1: grid = (ceil(kHidden/8), T * kTopK), block = 256 (8 warps)
// Thread 0 resolves ts_dg_slot once per CTA (256x fewer volatile loads) and caches
// z (6 KiB) in shared memory across all 8 warps.
template <bool Batched = false>
__global__ void mxfp4_w1_routed_ts_kernel(ts_dg_device_view view,
                                          int gated_layer,
                                          const unsigned *__restrict__ routed_ids,
                                          const float *__restrict__ z,
                                          float *__restrict__ act_slots,
                                          float clamp) {
    __shared__ int64_t s_ts_slot;
    __shared__ float4 s_z4[kLatent >> 2]; // 6 KiB
    const unsigned slot_k = blockIdx.y;
    const unsigned tok = Batched ? (slot_k / kTopK) : 0U;
    if (threadIdx.x == 0U) {
        const unsigned unit = routed_ids[slot_k];
        s_ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    }
    const float4 *z4_in = reinterpret_cast<const float4 *>(z + std::size_t(tok) * kLatent);
    for (unsigned i = threadIdx.x; i < (kLatent >> 2); i += blockDim.x)
        s_z4[i] = __ldg(z4_in + i);
    __syncthreads();
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 8U + wid;
    if (r >= kHidden) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kLatent >> 5; // 48
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + kW1WOff + std::size_t(r) * (kLatent >> 1));
    const std::uint8_t *s_row = base + kW1SOff + std::size_t(r) * n_grp;

    float acc = 0.0f;
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * dev_e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum = 0.0f;
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float4 a = s_z4[xb + off];
            const float4 b = s_z4[xb + off + 1U];
            part_sum = fmaf(dev_e2m1_2x(u), a.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 4), a.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 8), a.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 12), a.w, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 16), b.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 20), b.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 24), b.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 28), b.w, part_sum);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(part_sum, sc, acc);
    }
    acc = ::strix::cuda_core::warp_sum_xor(acc);
    if (lane == 0)
        act_slots[std::size_t(slot_k) * kHidden + r] = apply_sq_clamp(acc, clamp);
}

// Single-token routed W2: grid = (ceil(kLatent/8), kTopK), block = 256 (8 warps)
__global__ void mxfp4_w2_routed_ts_kernel(ts_dg_device_view view,
                                          int gated_layer,
                                          const unsigned *__restrict__ routed_ids,
                                          const float *__restrict__ act_slots,
                                          float *__restrict__ y_slots) {
    __shared__ int64_t s_ts_slot;
    const unsigned slot_k = blockIdx.y;
    if (threadIdx.x == 0U) {
        const unsigned unit = routed_ids[slot_k];
        s_ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    }
    __syncthreads();
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 8U + wid;
    if (r >= kLatent) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kHidden >> 5; // 224
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + kW2WOff + std::size_t(r) * (kHidden >> 1));
    const std::uint8_t *s_row = base + kW2SOff + std::size_t(r) * n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(act_slots + std::size_t(slot_k) * kHidden);

    float acc = 0.0f;
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * dev_e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum = 0.0f;
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            part_sum = fmaf(dev_e2m1_2x(u), a.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 4), a.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 8), a.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 12), a.w, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 16), b.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 20), b.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 24), b.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 28), b.w, part_sum);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(part_sum, sc, acc);
    }
    acc = ::strix::cuda_core::warp_sum_xor(acc);
    if (lane == 0)
        y_slots[std::size_t(slot_k) * kLatent + r] = acc;
}

using VerifyExpertGroup = ::strix::cuda_core::moe_verify_dedup::VerifyExpertGroup;

struct FlashVerifyDedupTraits {
    static constexpr std::size_t kW1WOff = ::strix::nemochonk::flash_fast_cuda::kW1WOff;
    static constexpr std::size_t kW1SOff = ::strix::nemochonk::flash_fast_cuda::kW1SOff;
    static constexpr std::size_t kW2WOff = ::strix::nemochonk::flash_fast_cuda::kW2WOff;
    static constexpr std::size_t kW2SOff = ::strix::nemochonk::flash_fast_cuda::kW2SOff;
    static constexpr float kUnit = ::strix::core::rot_lut_pair::kUnit;
    static __device__ __forceinline__ int64_t slot(const ts_dg_device_view &view, int gated_layer, int32_t unit) {
        return ts_dg_slot(&view, gated_layer, unit);
    }
    static __device__ __forceinline__ float e2m1_2x(std::uint32_t nib) { return dev_e2m1_2x(nib); }
    static __device__ __forceinline__ float e8m0(std::uint8_t e) { return dev_e8m0(e); }
    static __device__ __forceinline__ float apply_act(float v, float clamp) { return apply_sq_clamp(v, clamp); }
    static __device__ __forceinline__ std::uint16_t half_bits(std::uint32_t f) {
        return ::strix::core::rot_lut_pair::half_bits(f);
    }
};

__global__ void reduce_routed_slots_kernel(const float *__restrict__ y_slots,
                                           const float *__restrict__ wts,
                                           float *__restrict__ mixed,
                                           float scale) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= kLatent) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < kTopK; ++k)
        sum += scale * wts[k] * y_slots[std::size_t(k) * kLatent + r];
    mixed[r] = sum;
}

// ---------------------------------------------------------------------------
// Opt-in H64 rot-lut (225 / 275 / 325) TierStream kernels (zero NVMe stalls,
// ts_dg_slot() thread-0 + __shared__ broadcast for AR + MTP CUDA Graphs!)
// ---------------------------------------------------------------------------
namespace rot_lut_ts {

struct Tables225 {
    using Format = ::strix::core::rot_lut225::device::Pair225;
    static constexpr auto x = ::strix::cuda::core::rot_lut325::table8(::strix::core::rot_lut225::kX);
    static constexpr auto y = ::strix::cuda::core::rot_lut325::table8(::strix::core::rot_lut225::kY);
    static constexpr auto x_levels = ::strix::cuda::core::rot_lut325::signed_table8(::strix::core::rot_lut225::kX);
    static constexpr auto y_levels = ::strix::cuda::core::rot_lut325::signed_table8(::strix::core::rot_lut225::kY);
};
struct Tables275 {
    using Format = ::strix::core::rot_lut275::device::Pair275;
    static constexpr auto x = ::strix::cuda::core::rot_lut325::table(::strix::core::rot_lut275::kX);
    static constexpr auto y = ::strix::cuda::core::rot_lut325::table(::strix::core::rot_lut275::kY);
    static constexpr auto x_levels = ::strix::cuda::core::rot_lut325::signed_table(::strix::core::rot_lut275::kX);
    static constexpr auto y_levels = ::strix::cuda::core::rot_lut325::signed_table(::strix::core::rot_lut275::kY);
};
using Warp225 = ::strix::cuda::core::rot_lut325::Warp32Of<Tables225>;
using Warp275 = ::strix::cuda::core::rot_lut325::Warp32Of<Tables275>;
using Warp325 = ::strix::cuda::core::rot_lut325::Warp32;

inline constexpr unsigned kGroup = ::strix::core::rot_lut_pair::kGroup;       // 64
inline constexpr unsigned kW1Groups = kLatent / kGroup;                       // 24
inline constexpr unsigned kW1Lanes = 8U;                                      // 24 & -24
inline constexpr unsigned kW1PanelRows = 32U / kW1Lanes;                      // 4
inline constexpr unsigned kW1Panels = kHidden / kW1PanelRows;                 // 1792
inline constexpr unsigned kW1KSteps = kW1Groups / kW1Lanes;                   // 3

inline constexpr unsigned kW2Groups = kHidden / kGroup;                       // 112
inline constexpr unsigned kW2Lanes = 16U;                                     // 112 & -112
inline constexpr unsigned kW2PanelRows = 32U / kW2Lanes;                      // 2
inline constexpr unsigned kW2Panels = kLatent / kW2PanelRows;                 // 768
inline constexpr unsigned kW2KSteps = kW2Groups / kW2Lanes;                   // 7

template <class Ops>
__global__ void stage_a8_kernel(const float *__restrict__ input,
                                std::int8_t *__restrict__ codes,
                                float *__restrict__ steps,
                                unsigned groups) {
    ::strix::core::rot_lut325::device::stage_a8_row<Ops>(
        ::strix::core::rot_lut325::device::StageA8{input, codes, steps, groups, nullptr, nullptr},
        blockIdx.y);
}

// Routed W1 with thread-0 ts_dg_slot() + __shared__ broadcast (Chunk=1 / Batched T<=4).
// Grid: (ceil(kW1Panels / 4), T * kTopK), Block: 128 (4 warps).
template <class Ops, bool Batched = false>
__global__ __launch_bounds__(128) void w1_routed_ts_kernel(ts_dg_device_view view,
                                                           int gated_layer,
                                                           const unsigned *__restrict__ routed_ids,
                                                           const std::int8_t *__restrict__ z_codes,
                                                           const float *__restrict__ z_steps,
                                                           float *__restrict__ act_slots,
                                                           float clamp) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    constexpr unsigned kZVecs = kLatent / 16U; // 96 uint4s (1.5 KiB)
    __shared__ int64_t s_ts_slot;
    __shared__ uint4 s_z_codes[kZVecs];
    __shared__ float s_z_steps[kW1Groups];

    const unsigned slot_k = blockIdx.y;
    const unsigned tok = Batched ? (slot_k / kTopK) : 0U;
    if (threadIdx.x == 0U) {
        const unsigned unit = routed_ids[slot_k];
        s_ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    }
    const uint4 *zc_in = reinterpret_cast<const uint4 *>(z_codes + std::size_t(tok) * kLatent);
    const float *zs_in = z_steps + std::size_t(tok) * kW1Groups;
    if (threadIdx.x < kZVecs) s_z_codes[threadIdx.x] = __ldg(zc_in + threadIdx.x);
    if (threadIdx.x < kW1Groups) s_z_steps[threadIdx.x] = __ldg(zs_in + threadIdx.x);
    __syncthreads();

    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned panel = blockIdx.x * 4U + wid;
    if (panel >= kW1Panels) return;

    const unsigned lane = threadIdx.x & 31U;
    const unsigned within = lane & (kW1Lanes - 1U);
    const unsigned row = panel * kW1PanelRows + (lane >> 3U);

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    const std::size_t tile0 = std::size_t(panel) * (kW1KSteps * kTileBytes);
    const std::size_t tile_end = tile0 + std::size_t(kW1KSteps) * kTileBytes;

    typename Format::Words pref = Format::load_global(base + tile0, lane);
    float sum = 0.0f;
    #pragma unroll 1
    for (unsigned step = 0U; step < kW1KSteps; ++step) {
        const typename Format::Words cur = pref;
        const std::size_t next_off = tile0 + std::size_t(step + 1U) * kTileBytes;
        const std::size_t fetch_off = (next_off < tile_end) ? next_off : (tile_end - kTileBytes);
        if (step + 1U < kW1KSteps) pref = Format::load_global(base + fetch_off, lane);

        const unsigned g = step * kW1Lanes + within;
        const uint4 *qp = s_z_codes + g * 4U;
        const uint4 q[4]{qp[0], qp[1], qp[2], qp[3]};
        const float x = s_z_steps[g];
        const float sc = Ops::widen(::strix::core::rot_lut_pair::half_bits(cur.f)) * ::strix::core::rot_lut_pair::kUnit;
        const int dot = Format::template dot_group<Ops>(cur, q);
        sum = fmaf(static_cast<float>(dot), sc * x, sum);
    }
    sum += Ops::template peer<1>(sum);
    sum += Ops::template peer<2>(sum);
    sum += Ops::template peer<4>(sum);
    if (within == 0U)
        act_slots[std::size_t(slot_k) * kHidden + row] = apply_sq_clamp(sum, clamp);
}

// Routed W2 with thread-0 ts_dg_slot() + __shared__ broadcast (Chunk=1 / Batched T<=4).
// Grid: (ceil(kW2Panels / 4), T * kTopK), Block: 128 (4 warps).
template <class Ops>
__global__ __launch_bounds__(128) void w2_routed_ts_kernel(ts_dg_device_view view,
                                                           int gated_layer,
                                                           std::size_t w2_offset,
                                                           const unsigned *__restrict__ routed_ids,
                                                           const std::int8_t *__restrict__ h_codes,
                                                           const float *__restrict__ h_steps,
                                                           float *__restrict__ y_slots) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    __shared__ int64_t s_ts_slot;

    const unsigned slot_k = blockIdx.y;
    if (threadIdx.x == 0U) {
        const unsigned unit = routed_ids[slot_k];
        s_ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    }
    __syncthreads();

    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned panel = blockIdx.x * 4U + wid;
    if (panel >= kW2Panels) return;

    const unsigned lane = threadIdx.x & 31U;
    const unsigned within = lane & (kW2Lanes - 1U);
    const unsigned row = panel * kW2PanelRows + (lane >> 4U);

    const auto part = (view.n_parts >= 2U) ? view.parts[1] : view.parts[0];
    const std::size_t w2_off = (view.n_parts >= 2U) ? 0U : w2_offset;
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride + w2_off;
    const std::size_t tile0 = std::size_t(panel) * (kW2KSteps * kTileBytes);
    const std::size_t tile_end = tile0 + std::size_t(kW2KSteps) * kTileBytes;
    const uint4 *h_c = reinterpret_cast<const uint4 *>(h_codes + std::size_t(slot_k) * kHidden);
    const float *h_s = h_steps + std::size_t(slot_k) * kW2Groups;

    typename Format::Words pref = Format::load_global(base + tile0, lane);
    float sum = 0.0f;
    #pragma unroll 1
    for (unsigned step = 0U; step < kW2KSteps; ++step) {
        const typename Format::Words cur = pref;
        const std::size_t next_off = tile0 + std::size_t(step + 1U) * kTileBytes;
        const std::size_t fetch_off = (next_off < tile_end) ? next_off : (tile_end - kTileBytes);
        if (step + 1U < kW2KSteps) pref = Format::load_global(base + fetch_off, lane);

        const unsigned g = step * kW2Lanes + within;
        const uint4 *qp = h_c + g * 4U;
        const uint4 q[4]{__ldg(qp), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3)};
        const float x = __ldg(h_s + g);
        const float sc = Ops::widen(::strix::core::rot_lut_pair::half_bits(cur.f)) * ::strix::core::rot_lut_pair::kUnit;
        const int dot = Format::template dot_group<Ops>(cur, q);
        sum = fmaf(static_cast<float>(dot), sc * x, sum);
    }
    sum += Ops::template peer<1>(sum);
    sum += Ops::template peer<2>(sum);
    sum += Ops::template peer<4>(sum);
    sum += Ops::template peer<8>(sum);
    if (within == 0U)
        y_slots[std::size_t(slot_k) * kLatent + row] = sum;
}

// Per-expert W1/W2 for prefill (T > 4) when TierStream holds a single expert `eid`.
template <class Ops>
__global__ __launch_bounds__(128) void w1_expert_ts_kernel(ts_dg_device_view view,
                                                           int gated_layer,
                                                           unsigned eid,
                                                           const std::int8_t *__restrict__ z_codes,
                                                           const float *__restrict__ z_steps,
                                                           const unsigned *__restrict__ tok_idx,
                                                           unsigned n_rows,
                                                           float *__restrict__ act_out,
                                                           float clamp) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    __shared__ int64_t s_ts_slot;
    if (threadIdx.x == 0U) s_ts_slot = ts_dg_slot(&view, gated_layer, int32_t(eid));
    __syncthreads();
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned panel = blockIdx.x * 4U + wid;
    const unsigned ri = blockIdx.y;
    if (panel >= kW1Panels || ri >= n_rows) return;
    const unsigned tok = tok_idx[ri];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned within = lane & (kW1Lanes - 1U);
    const unsigned row = panel * kW1PanelRows + (lane >> 3U);

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    const std::size_t tile0 = std::size_t(panel) * (kW1KSteps * kTileBytes);
    const uint4 *z_c = reinterpret_cast<const uint4 *>(z_codes + std::size_t(tok) * kLatent);
    const float *z_s = z_steps + std::size_t(tok) * kW1Groups;
    float sum = 0.0f;
    #pragma unroll 1
    for (unsigned step = 0U; step < kW1KSteps; ++step) {
        const typename Format::Words cur = Format::load_global(base + tile0 + std::size_t(step) * kTileBytes, lane);
        const unsigned g = step * kW1Lanes + within;
        const uint4 *qp = z_c + g * 4U;
        const uint4 q[4]{__ldg(qp), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3)};
        const float sc = Ops::widen(::strix::core::rot_lut_pair::half_bits(cur.f)) * ::strix::core::rot_lut_pair::kUnit;
        sum = fmaf(static_cast<float>(Format::template dot_group<Ops>(cur, q)), sc * __ldg(z_s + g), sum);
    }
    sum += Ops::template peer<1>(sum);
    sum += Ops::template peer<2>(sum);
    sum += Ops::template peer<4>(sum);
    if (within == 0U)
        act_out[std::size_t(ri) * kHidden + row] = apply_sq_clamp(sum, clamp);
}

template <class Ops>
__global__ __launch_bounds__(128) void w2_expert_ts_kernel(ts_dg_device_view view,
                                                           int gated_layer,
                                                           std::size_t w2_offset,
                                                           unsigned eid,
                                                           const std::int8_t *__restrict__ h_codes,
                                                           const float *__restrict__ h_steps,
                                                           const unsigned *__restrict__ slot_idx,
                                                           unsigned n_rows,
                                                           float *__restrict__ y_slots) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    __shared__ int64_t s_ts_slot;
    if (threadIdx.x == 0U) s_ts_slot = ts_dg_slot(&view, gated_layer, int32_t(eid));
    __syncthreads();
    const int64_t ts_slot = s_ts_slot;
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned panel = blockIdx.x * 4U + wid;
    const unsigned ri = blockIdx.y;
    if (panel >= kW2Panels || ri >= n_rows) return;
    const unsigned dst_slot = slot_idx[ri];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned within = lane & (kW2Lanes - 1U);
    const unsigned row = panel * kW2PanelRows + (lane >> 4U);

    const auto part = (view.n_parts >= 2U) ? view.parts[1] : view.parts[0];
    const std::size_t w2_off = (view.n_parts >= 2U) ? 0U : w2_offset;
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride + w2_off;
    const std::size_t tile0 = std::size_t(panel) * (kW2KSteps * kTileBytes);
    const uint4 *h_c = reinterpret_cast<const uint4 *>(h_codes + std::size_t(ri) * kHidden);
    const float *h_s = h_steps + std::size_t(ri) * kW2Groups;
    float sum = 0.0f;
    #pragma unroll 1
    for (unsigned step = 0U; step < kW2KSteps; ++step) {
        const typename Format::Words cur = Format::load_global(base + tile0 + std::size_t(step) * kTileBytes, lane);
        const unsigned g = step * kW2Lanes + within;
        const uint4 *qp = h_c + g * 4U;
        const uint4 q[4]{__ldg(qp), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3)};
        const float sc = Ops::widen(::strix::core::rot_lut_pair::half_bits(cur.f)) * ::strix::core::rot_lut_pair::kUnit;
        sum = fmaf(static_cast<float>(Format::template dot_group<Ops>(cur, q)), sc * __ldg(h_s + g), sum);
    }
    sum += Ops::template peer<1>(sum);
    sum += Ops::template peer<2>(sum);
    sum += Ops::template peer<4>(sum);
    sum += Ops::template peer<8>(sum);
    if (within == 0U)
        y_slots[std::size_t(dst_slot) * kLatent + row] = sum;
}

template <class Ops, bool Batched>
inline void launch_routed_pair(ts_dg_device_view view,
                               int gated_layer,
                               std::size_t w2_offset,
                               unsigned T,
                               const unsigned *d_route_ids,
                               const float *d_z,
                               std::int8_t *d_z_codes,
                               float *d_z_steps,
                               float *d_act_slots,
                               std::int8_t *d_h_codes,
                               float *d_h_steps,
                               float *d_y_slots,
                               float clamp,
                               cudaStream_t stream) {
    const unsigned n_slots = Batched ? (T * kTopK) : kTopK;
    stage_a8_kernel<Ops><<<dim3((kW1Groups + 3U) / 4U, Batched ? T : 1U), 128, 0, stream>>>(
        d_z, d_z_codes, d_z_steps, kW1Groups);
    w1_routed_ts_kernel<Ops, Batched><<<dim3((kW1Panels + 3U) / 4U, n_slots), 128, 0, stream>>>(
        view, gated_layer, d_route_ids, d_z_codes, d_z_steps, d_act_slots, clamp);
    stage_a8_kernel<Ops><<<dim3((kW2Groups + 3U) / 4U, n_slots), 128, 0, stream>>>(
        d_act_slots, d_h_codes, d_h_steps, kW2Groups);
    w2_routed_ts_kernel<Ops><<<dim3((kW2Panels + 3U) / 4U, n_slots), 128, 0, stream>>>(
        view, gated_layer, w2_offset, d_route_ids, d_h_codes, d_h_steps, d_y_slots);
}

template <class Ops>
inline void launch_routed_pair_dedup(ts_dg_device_view view,
                                     int gated_layer,
                                     std::size_t w2_offset,
                                     unsigned T,
                                     const VerifyExpertGroup *d_groups,
                                     const float *d_z,
                                     std::int8_t *d_z_codes,
                                     float *d_z_steps,
                                     float *d_act_slots,
                                     std::int8_t *d_h_codes,
                                     float *d_h_steps,
                                     float *d_y_slots,
                                     float clamp,
                                     cudaStream_t stream) {
    const unsigned n_slots = T * kTopK;
    stage_a8_kernel<Ops><<<dim3((kW1Groups + 3U) / 4U, T), 128, 0, stream>>>(
        d_z, d_z_codes, d_z_steps, kW1Groups);
    ::strix::cuda_core::moe_verify_dedup::rot_lut_w1_routed_ts_dedup_kernel<
        Ops, FlashVerifyDedupTraits, ts_dg_device_view,
        kLatent, kHidden, kTopK,
        kW1Groups, kW1Lanes, kW1PanelRows, kW1Panels, kW1KSteps>
        <<<dim3((kW1Panels + 3U) / 4U, n_slots), 128, 0, stream>>>(
            view, gated_layer, d_groups, d_z_codes, d_z_steps, d_act_slots, clamp);
    stage_a8_kernel<Ops><<<dim3((kW2Groups + 3U) / 4U, n_slots), 128, 0, stream>>>(
        d_act_slots, d_h_codes, d_h_steps, kW2Groups);
    ::strix::cuda_core::moe_verify_dedup::rot_lut_w2_routed_ts_dedup_kernel<
        Ops, FlashVerifyDedupTraits, ts_dg_device_view,
        kLatent, kHidden,
        kW2Groups, kW2Lanes, kW2PanelRows, kW2Panels, kW2KSteps>
        <<<dim3((kW2Panels + 3U) / 4U, n_slots), 128, 0, stream>>>(
            view, gated_layer, w2_offset, d_groups, d_h_codes, d_h_steps, d_y_slots);
}

namespace hybrid = ::strix::cuda::core::hybrid_rot_lut;

struct ExpertLookup {
    ts_dg_device_view view;
    int layer;
    __device__ int32_t operator()(unsigned eid) const {
        return ts_dg_slot(&view, layer, int32_t(eid));
    }
};

// Keep opt-in until CUDA parity and throughput are measured.
inline bool rotlut_imma_enabled() {
    static const bool enabled = [] {
        const char *v = strix::envcfg::lookup_unrecorded("STRIX_F422_ROTLUT_IMMA");
        const bool res = v && std::strcmp(v, "1") == 0;
        strix::envcfg::record("STRIX_F422_ROTLUT_IMMA", v, res ? "1" : "0");
        return res;
    }();
    return enabled;
}

template <unsigned Bits>
inline bool launch_rotlut_imma_prefill(ExpertLookup lookup, std::size_t w2_offset,
                                       unsigned eid, unsigned n_rows, const unsigned *slots,
                                       const std::int8_t *codes, const float *steps,
                                       float *out, cudaStream_t stream) {
    constexpr unsigned shift = 4U;
    static_assert(kW2Lanes == (1U << shift) && kW2KSteps * kW2Lanes * kGroup == kHidden);
    static_assert(kLatent % 16U == 0U && kW2Panels * kW2PanelRows == kLatent);
    if (!hybrid::should_use_imma(n_rows, kLatent, shift) || !rotlut_imma_enabled()) return false;

    const bool split = lookup.view.n_parts >= 2U;
    const auto &part = lookup.view.parts[split ? 1 : 0];
    const std::size_t offset = split ? 0U : w2_offset;
    constexpr auto bytes = std::size_t(kW2Panels) * kW2KSteps * hybrid::FormatTraits<Bits>::kTileBytes;
    if (!part.base || offset > part.bytes || bytes > part.bytes - offset ||
        part.stride < offset + bytes || part.stride % 16U ||
        (reinterpret_cast<std::uintptr_t>(part.base) + offset) % 16U ||
        reinterpret_cast<std::uintptr_t>(codes) % 16U) return false;

    using Plain = hybrid::rld::Plain;
    // The device body is empty for images compiled below sm_80.
    cudaFuncAttributes attr{};
    gpu::check(cudaFuncGetAttributes(&attr, hybrid::prefill_imma_slot_kernel<Bits, Plain, kW2Lanes, true, ExpertLookup>));
    if (attr.binaryVersion < 80 || attr.ptxVersion < 80) return false;

    hybrid::PrefillImmaArgs<ExpertLookup> args{};
    args.arenas[0] = {static_cast<const std::uint8_t *>(part.base) + offset, part.stride};
    args.lookup = lookup;
    args.codes = codes;
    args.steps = steps;
    args.out = out;
    args.single_count = n_rows;
    args.single_expert = eid;
    args.pairs.pair_inputs = true; // compact H rows, scatter Y to original route slots
    args.pairs.output_slots = slots;
    args.rows = kLatent;
    args.lane_shift = shift;
    args.ksteps = kW2KSteps;
    args.panels = kW2Panels;
    args.groups = kW2Groups;
    gpu::check(hybrid::launch_prefill_imma_slot<Bits, Plain>(args, 1U, (n_rows + 15U) / 16U, stream));
    return true;
}

template <class Ops>
inline void launch_expert_pair(ts_dg_device_view view,
                               int gated_layer,
                               std::size_t w2_offset,
                               unsigned eid,
                               unsigned n_rows,
                               const unsigned *toks_p,
                               const unsigned *slots_p,
                               const std::int8_t *d_z_codes,
                               const float *d_z_steps,
                               float *d_act_slots,
                               std::int8_t *d_h_codes,
                               float *d_h_steps,
                               float *d_y_slots,
                               float clamp,
                               cudaStream_t stream) {
    w1_expert_ts_kernel<Ops><<<dim3((kW1Panels + 3U) / 4U, n_rows), 128, 0, stream>>>(
        view, gated_layer, eid, d_z_codes, d_z_steps, toks_p, n_rows, d_act_slots, clamp);
    stage_a8_kernel<Ops><<<dim3((kW2Groups + 3U) / 4U, n_rows), 128, 0, stream>>>(
        d_act_slots, d_h_codes, d_h_steps, kW2Groups);
    // W1 has eight lanes per row (unsupported by IMMA). Only W2 uses 16.
    if constexpr (std::is_same_v<Ops, Warp275> || std::is_same_v<Ops, Warp325>) {
        constexpr unsigned bits = std::is_same_v<Ops, Warp275> ? 275U : 325U;
        if (launch_rotlut_imma_prefill<bits>({view, gated_layer}, w2_offset, eid, n_rows,
                                             slots_p, d_h_codes, d_h_steps, d_y_slots, stream)) return;
    }
    w2_expert_ts_kernel<Ops><<<dim3((kW2Panels + 3U) / 4U, n_rows), 128, 0, stream>>>(
        view, gated_layer, w2_offset, eid, d_h_codes, d_h_steps, slots_p, n_rows, d_y_slots);
}

} // namespace rot_lut_ts

// Coalesced MXFP4+E8M0 planar -> BF16 dequant directly from TierStream VRAM slot!
// Reads each expert weight byte EXACTLY ONCE (eliminates n_rows x redundant weight reads).
__global__ void dequant_mxfp4_planar_to_bf16_ts_kernel(ts_dg_device_view view,
                                                       int gated_layer,
                                                       unsigned unit,
                                                       std::size_t w_off,
                                                       std::size_t s_off,
                                                       __nv_bfloat16 *__restrict__ dst,
                                                       unsigned rows, unsigned cols) {
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;
    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    const std::uint8_t *w_packed = base + w_off;
    const std::uint8_t *scales = base + s_off;

    const std::size_t n_bytes = std::size_t(rows) * (cols >> 1);
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_bytes) return;
    const std::uint8_t byte = __ldg(w_packed + idx);
    const std::uint8_t e = __ldg(scales + (idx >> 4)); // 1 scale per 32 elems = 16 bytes
    const float sc = 0.5f * dev_e8m0(e);
    const float v0 = dev_e2m1_2x(byte & 0x0FU) * sc;
    const float v1 = dev_e2m1_2x(byte >> 4) * sc;
    reinterpret_cast<__nv_bfloat162 *>(dst)[idx] = __floats2bfloat162_rn(v0, v1);
}

__global__ void gather_f32_to_bf16_kernel(const float *__restrict__ src,
                                          const unsigned *__restrict__ row_idx,
                                          __nv_bfloat16 *__restrict__ dst,
                                          unsigned cols, unsigned n_rows) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(n_rows) * cols;
    if (i >= total) return;
    const unsigned r = unsigned(i / cols);
    const unsigned c = unsigned(i - std::size_t(r) * cols);
    dst[i] = __float2bfloat16(src[std::size_t(row_idx[r]) * cols + c]);
}

__global__ void clamp_relu2_f32_to_bf16_kernel(const float *__restrict__ src,
                                               __nv_bfloat16 *__restrict__ dst,
                                               std::size_t n, float clamp) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(apply_sq_clamp(src[i], clamp));
}

__global__ void scatter_f32_slots_kernel(const float *__restrict__ src,
                                         const unsigned *__restrict__ slot_idx,
                                         float *__restrict__ y_slots_all,
                                         unsigned cols, unsigned n_rows) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(n_rows) * cols;
    if (i >= total) return;
    const unsigned r = unsigned(i / cols);
    const unsigned c = unsigned(i - std::size_t(r) * cols);
    y_slots_all[std::size_t(slot_idx[r]) * cols + c] = src[i];
}

// Batched single-expert W1 for prefill / verify: processes `n_rows` token-routes assigned to `unit`.
__global__ void mxfp4_w1_one_batch_ts_kernel(ts_dg_device_view view,
                                             int gated_layer,
                                             unsigned unit,
                                             const float *__restrict__ z_all,
                                             const unsigned *__restrict__ row_idx,
                                             unsigned n_rows,
                                             float *__restrict__ act_out,
                                             float clamp) {
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 4U + wid;
    const unsigned ri = blockIdx.y;
    if (r >= kHidden || ri >= n_rows) return;

    const unsigned tok = row_idx[ri];
    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kLatent >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + kW1WOff + std::size_t(r) * (kLatent >> 1));
    const std::uint8_t *s_row = base + kW1SOff + std::size_t(r) * n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(z_all + std::size_t(tok) * kLatent);

    float acc = 0.0f;
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * dev_e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum = 0.0f;
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            part_sum = fmaf(dev_e2m1_2x(u), a.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 4), a.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 8), a.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 12), a.w, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 16), b.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 20), b.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 24), b.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 28), b.w, part_sum);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(part_sum, sc, acc);
    }
    acc = ::strix::cuda_core::warp_sum_xor(acc);
    if (lane == 0)
        act_out[std::size_t(ri) * kHidden + r] = apply_sq_clamp(acc, clamp);
}

// Batched single-expert W2 writing into deterministic slot buffer [T * kTopK, kLatent]
__global__ void mxfp4_w2_one_batch_ts_kernel(ts_dg_device_view view,
                                             int gated_layer,
                                             unsigned unit,
                                             const float *__restrict__ act_in,
                                             const unsigned *__restrict__ slot_idx,
                                             unsigned n_rows,
                                             float *__restrict__ y_slots_all) {
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 8U + wid;
    const unsigned ri = blockIdx.y;
    if (r >= kLatent || ri >= n_rows) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kHidden >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + kW2WOff + std::size_t(r) * (kHidden >> 1));
    const std::uint8_t *s_row = base + kW2SOff + std::size_t(r) * n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(act_in + std::size_t(ri) * kHidden);

    float acc = 0.0f;
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * dev_e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum = 0.0f;
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            part_sum = fmaf(dev_e2m1_2x(u), a.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 4), a.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 8), a.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 12), a.w, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 16), b.x, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 20), b.y, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 24), b.z, part_sum);
            part_sum = fmaf(dev_e2m1_2x(u >> 28), b.w, part_sum);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(part_sum, sc, acc);
    }
    acc = ::strix::cuda_core::warp_sum_xor(acc);
    if (lane == 0)
        y_slots_all[std::size_t(slot_idx[ri]) * kLatent + r] = acc;
}

// Fused multi-row single-expert W1/W2 (n_rows in 2..8): decodes each packed MXFP4
// byte + E8M0 scale ONCE in registers and reuses across all NROWS token-routes.
// Matches the T=1 FP32 accumulation & ReLU^2+tanh clamp arithmetic exactly
// (zero BF16 weight expansion, zero BF16 activation rounding, 2 launches vs 7).
template <unsigned NROWS>
__device__ __forceinline__ void mxfp4_dot_row_multi_ts(const std::uint8_t *__restrict__ w_base,
                                                       const std::uint8_t *__restrict__ s_row,
                                                       unsigned n_grp,
                                                       unsigned lane,
                                                       const float4 *(&x4_rows)[NROWS],
                                                       float (&acc)[NROWS]) {
    const uint4 *w4 = reinterpret_cast<const uint4 *>(w_base);
#pragma unroll
    for (unsigned ri = 0; ri < NROWS; ++ri) acc[ri] = 0.0f;

    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = __ldg(w4 + g);
        const float sc = 0.5f * dev_e8m0(__ldg(s_row + g));
        const unsigned xb = g << 3;
        float part_sum[NROWS];
#pragma unroll
        for (unsigned ri = 0; ri < NROWS; ++ri) part_sum[ri] = 0.0f;

        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float w0 = dev_e2m1_2x(u);
            const float w1 = dev_e2m1_2x(u >> 4);
            const float w2 = dev_e2m1_2x(u >> 8);
            const float w3 = dev_e2m1_2x(u >> 12);
            const float w4v = dev_e2m1_2x(u >> 16);
            const float w5 = dev_e2m1_2x(u >> 20);
            const float w6 = dev_e2m1_2x(u >> 24);
            const float w7 = dev_e2m1_2x(u >> 28);
#pragma unroll
            for (unsigned ri = 0; ri < NROWS; ++ri) {
                const float4 a = __ldg(x4_rows[ri] + xb + off);
                const float4 b = __ldg(x4_rows[ri] + xb + off + 1U);
                float ps = part_sum[ri];
                ps = fmaf(w0, a.x, ps);
                ps = fmaf(w1, a.y, ps);
                ps = fmaf(w2, a.z, ps);
                ps = fmaf(w3, a.w, ps);
                ps = fmaf(w4v, b.x, ps);
                ps = fmaf(w5, b.y, ps);
                ps = fmaf(w6, b.z, ps);
                ps = fmaf(w7, b.w, ps);
                part_sum[ri] = ps;
            }
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
#pragma unroll
        for (unsigned ri = 0; ri < NROWS; ++ri)
            acc[ri] = fmaf(part_sum[ri], sc, acc[ri]);
    }
}

template <unsigned NROWS>
__global__ void mxfp4_w1_multi_batch_ts_kernel(ts_dg_device_view view,
                                               int gated_layer,
                                               unsigned unit,
                                               const float *__restrict__ z_all,
                                               const unsigned *__restrict__ row_idx,
                                               float *__restrict__ act_out,
                                               float clamp) {
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 4U + wid;
    if (r >= kHidden) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kLatent >> 5; // 48
    const std::uint8_t *w_row = base + kW1WOff + std::size_t(r) * (kLatent >> 1);
    const std::uint8_t *s_row = base + kW1SOff + std::size_t(r) * n_grp;

    const float4 *x4_rows[NROWS];
#pragma unroll
    for (unsigned ri = 0; ri < NROWS; ++ri)
        x4_rows[ri] = reinterpret_cast<const float4 *>(z_all + std::size_t(row_idx[ri]) * kLatent);

    float acc[NROWS];
    mxfp4_dot_row_multi_ts<NROWS>(w_row, s_row, n_grp, lane, x4_rows, acc);

#pragma unroll
    for (unsigned ri = 0; ri < NROWS; ++ri) {
        const float v = ::strix::cuda_core::warp_sum_xor(acc[ri]);
        if (lane == 0)
            act_out[std::size_t(ri) * kHidden + r] = apply_sq_clamp(v, clamp);
    }
}

template <unsigned NROWS>
__global__ void mxfp4_w2_multi_batch_ts_kernel(ts_dg_device_view view,
                                               int gated_layer,
                                               unsigned unit,
                                               const float *__restrict__ act_in,
                                               const unsigned *__restrict__ slot_idx,
                                               float *__restrict__ y_slots_all) {
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 4U + wid;
    if (r >= kLatent) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kHidden >> 5; // 224
    const std::uint8_t *w_row = base + kW2WOff + std::size_t(r) * (kHidden >> 1);
    const std::uint8_t *s_row = base + kW2SOff + std::size_t(r) * n_grp;

    const float4 *x4_rows[NROWS];
#pragma unroll
    for (unsigned ri = 0; ri < NROWS; ++ri)
        x4_rows[ri] = reinterpret_cast<const float4 *>(act_in + std::size_t(ri) * kHidden);

    float acc[NROWS];
    mxfp4_dot_row_multi_ts<NROWS>(w_row, s_row, n_grp, lane, x4_rows, acc);

#pragma unroll
    for (unsigned ri = 0; ri < NROWS; ++ri) {
        const float v = ::strix::cuda_core::warp_sum_xor(acc[ri]);
        if (lane == 0)
            y_slots_all[std::size_t(slot_idx[ri]) * kLatent + r] = v;
    }
}

template <unsigned NROWS>
inline void launch_mxfp4_multi_ts_pair(ts_dg_device_view view,
                                       int g,
                                       unsigned eid,
                                       const float *z_all,
                                       const unsigned *toks_p,
                                       const unsigned *slots_p,
                                       float *act_buf,
                                       float *y_slots_all,
                                       float clamp,
                                       cudaStream_t stream) {
    const dim3 g1((kHidden + 3U) / 4U, 1);
    mxfp4_w1_multi_batch_ts_kernel<NROWS><<<g1, 128, 0, stream>>>(
        view, g, eid, z_all, toks_p, act_buf, clamp);
    const dim3 g2((kLatent + 3U) / 4U, 1);
    mxfp4_w2_multi_batch_ts_kernel<NROWS><<<g2, 128, 0, stream>>>(
        view, g, eid, act_buf, slots_p, y_slots_all);
}

// ---------------------------------------------------------------------------
// Native Blackwell sm_120a mxf8f6f4 (FP4xFP8) prefill path for Flash-422B
// 2-matrix clamped ReLU(x)^2 experts. Opt-in via STRIX_F422_PF_MXF8=1.
// ---------------------------------------------------------------------------
// Read once at binding, from the same device image as the two kernel bodies.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
static __device__ __constant__ int mxf8_native_image = 1;
#else
static __device__ __constant__ int mxf8_native_image = 0;
#endif

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ unsigned mxf8_expand4(unsigned short value) {
    unsigned x = value;
    x = (x | (x << 8)) & 0x00ff00ffU;
    return ((x | (x << 4)) & 0x0f0f0f0fU) << 2;
}

__device__ __forceinline__ unsigned mxf8_slice4(unsigned a, unsigned b, unsigned u, unsigned t) {
    const unsigned lo = __shfl_sync(0xffffffffU, a, u, 4);
    const unsigned hi = __shfl_sync(0xffffffffU, b, u, 4);
    return mxf8_expand4(static_cast<unsigned short>(__byte_perm(lo, hi, 0x10U + 0x22U * t)));
}

__device__ __forceinline__ void mxf8_quantize32(const float *x, unsigned base_k, unsigned t,
                                                unsigned (&b)[2], unsigned &sb) {
    const unsigned mask = 15U << (threadIdx.x & 28U);
    float amax = 0.0f, vals[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        vals[j] = x[base_k + 4U * t + (j & 3U) + 16U * (j >> 2)];
        amax = fmaxf(amax, fabsf(vals[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    sb = min(254U, max(1U, (__float_as_uint(amax / 448.0f) + 0x7fffffU) >> 23));
    b[0] = b[1] = 0U;
    const float scale = __uint_as_float(sb << 23);
#pragma unroll
    for (unsigned j = 0; j < 8; j += 2) {
        unsigned short pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;"
            : "=h"(pair) : "f"(vals[j + 1] / scale), "f"(vals[j] / scale));
        b[j >> 2] |= unsigned(pair) << (8U * (j & 3U));
    }
}
#endif

// Quantize rows [n_rows, K] (optionally gathered via row_idx) to E4M3 + UE8M0.
template <unsigned K, bool Gather>
__global__ void mxfp4_pack_e4m3_ts_kernel(const float *__restrict__ src,
                                          const unsigned *__restrict__ row_idx,
                                          std::uint8_t *__restrict__ codes_out,
                                          std::uint8_t *__restrict__ scales_out,
                                          unsigned n_rows) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const unsigned ri = blockIdx.x;
    if (ri >= n_rows) return;
    const unsigned src_row = Gather ? row_idx[ri] : ri;
    const float *x = src + std::size_t(src_row) * K;
    std::uint8_t *c_row = codes_out + std::size_t(ri) * K;
    std::uint8_t *s_row = scales_out + std::size_t(ri) * (K >> 5);
    const unsigned t = threadIdx.x & 3U;
    for (unsigned i = (threadIdx.x >> 2) * 32U; i < K; i += blockDim.x * 8U) {
        unsigned b[2], sb;
        mxf8_quantize32(x, i, t, b, sb);
        unsigned *words = reinterpret_cast<unsigned *>(c_row + i);
        words[t] = b[0];
        words[t + 4U] = b[1];
        if (!t) s_row[i >> 5] = static_cast<std::uint8_t>(sb);
    }
#else
    __trap();
#endif
}

// Native sm_120a mxf8f6f4 block-scaled MMA for Flash-422B MXFP4 2-matrix experts.
// First=true:  W1 [kHidden, kLatent] x X [n_rows, kLatent]^T -> clamped relu^2 [n_rows, kHidden]
// First=false: W2 [kLatent, kHidden] x X [n_rows, kHidden]^T -> scatter to y_slots_all[slot_idx[r]]
template <bool First, unsigned TILES = 4U>
__global__ void mxfp4_mxf8_gemm_ts_kernel(ts_dg_device_view view,
                                          int gated_layer,
                                          unsigned unit,
                                          const std::uint8_t *__restrict__ x_codes,
                                          const std::uint8_t *__restrict__ x_scales,
                                          const unsigned *__restrict__ slot_idx,
                                          float *__restrict__ dst,
                                          unsigned n_rows,
                                          float clamp) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;

    constexpr unsigned N_OUT = First ? kHidden : kLatent;
    constexpr unsigned K = First ? kLatent : kHidden;
    constexpr std::size_t W_OFF = First ? kW1WOff : kW2WOff;
    constexpr std::size_t S_OFF = First ? kW1SOff : kW2SOff;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    const std::uint8_t *w_codes = base + W_OFF;
    const std::uint8_t *w_scales = base + S_OFF;

    const unsigned warp_id = threadIdx.x >> 5;
    const unsigned g = (threadIdx.x >> 2) & 7U;
    const unsigned t = threadIdx.x & 3U;
    const unsigned out = (blockIdx.x * 4U + warp_id) * 16U;
    const unsigned first = blockIdx.y * (8U * TILES);
    if (first >= n_rows || out >= N_OUT) return;

    unsigned row[TILES];
#pragma unroll
    for (unsigned m = 0; m < TILES; ++m)
        row[m] = min(first + 8U * m + g, n_rows - 1U);

    float acc[TILES][4]{};
    for (unsigned k_base = 0; k_base < K; k_base += 128U) {
        const std::uint8_t *a_ptr = w_codes + (std::size_t(out + g) * K + k_base) / 2U + t * 16U;
        const uint4 c0 = *reinterpret_cast<const uint4 *>(a_ptr);
        const uint4 c1 = *reinterpret_cast<const uint4 *>(a_ptr + 4U * K);
        const unsigned sa_idx = ((out + g + (t & 1U) * 8U) * K + k_base) >> 5;
        const unsigned sa_pack = *reinterpret_cast<const unsigned *>(w_scales + sa_idx);

#pragma unroll
        for (unsigned u = 0; u < 4U; ++u) {
            unsigned frag[4];
            frag[0] = mxf8_slice4(c0.x, c0.y, u, t);
            frag[1] = mxf8_slice4(c1.x, c1.y, u, t);
            frag[2] = mxf8_slice4(c0.z, c0.w, u, t);
            frag[3] = mxf8_slice4(c1.z, c1.w, u, t);
            const unsigned sa = (sa_pack >> (8U * u)) & 255U;

#pragma unroll
            for (unsigned m = 0; m < TILES; ++m) {
                const std::size_t pos = std::size_t(row[m]) * K + k_base + 32U * u;
                const unsigned *bw = reinterpret_cast<const unsigned *>(x_codes + pos);
                const unsigned b0 = bw[t];
                const unsigned b1 = bw[t + 4U];
                const unsigned sb = x_scales[pos >> 5];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                    ".f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(acc[m][0]), "+f"(acc[m][1]), "+f"(acc[m][2]), "+f"(acc[m][3])
                    : "r"(frag[0]), "r"(frag[1]), "r"(frag[2]), "r"(frag[3]),
                      "r"(b0), "r"(b1), "r"(sa), "r"(sb));
            }
        }
    }

#pragma unroll
    for (unsigned m = 0; m < TILES; ++m) {
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned ri = first + 8U * m + 2U * t + (j & 1U);
            if (ri < n_rows) {
                const unsigned oc = out + g + 8U * (j >> 1);
                if constexpr (First)
                    dst[std::size_t(ri) * N_OUT + oc] = apply_sq_clamp(acc[m][j], clamp);
                else
                    dst[std::size_t(slot_idx[ri]) * N_OUT + oc] = acc[m][j];
            }
        }
    }
#else
    __trap();
#endif
}
#endif

__global__ void reduce_routed_slots_batch_kernel(const float *__restrict__ y_slots_all,
                                                 const float *__restrict__ wts_all,
                                                 float *__restrict__ mixed_all,
                                                 float scale, unsigned T) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * kLatent;
    if (idx >= total) return;
    const unsigned t = unsigned(idx / kLatent);
    const unsigned r = unsigned(idx - std::size_t(t) * kLatent);
    const float *wts = wts_all + std::size_t(t) * kTopK;
    const float *ys = y_slots_all + std::size_t(t) * kTopK * kLatent;
    float sum = 0.0f;
    for (unsigned k = 0; k < kTopK; ++k)
        sum += scale * wts[k] * ys[std::size_t(k) * kLatent + r];
    mixed_all[idx] = sum;
}

// ---------------------------------------------------------------------------
// Per-layer resident GPU weights
// ---------------------------------------------------------------------------
struct CudaGDP {
    Bf16Mat wq, wk, wv, w_beta, w_decay, wo_gate, wo;
    DevBuf<float> taps, a_log, dt_bias, o_norm;
    DevBuf<float> memory, history;
    DevBuf<float> snap_mem, snap_hist;
};

struct CudaDSA {
    Bf16Mat wq, wk, wv, wo, idx_wk, idx_wq_b, idx_weights;
    DevBuf<float> idx_k_norm_w, idx_k_norm_b, idx_q_norm_w, idx_q_norm_b;
    DevBuf<std::uint8_t> kv, idx_keys;
    DevBuf<float> kv_scales, idx_scales, plain;
    unsigned used = 0;
};

struct CudaDenseFFN {
    Bf16Mat w1, w2;
};

struct CudaMoE {
    Bf16Mat gate, down_proj, up_proj, shared_w1, shared_w2;
    DevBuf<float> router_biases, routed_norm, shortcut_norm;
    ReadCoeff shortcut_read{};
    unsigned slot = 0;
};

struct CudaLayer {
    char kind = '-';
    bool has_moe = false;
    ReadCoeff attn_read{};
    WriteCoeff attn_write{};
    ReadCoeff ffn_read{};
    WriteCoeff ffn_write{};
    DevBuf<float> attn_norm, ffn_norm;
    std::unique_ptr<CudaGDP> gdp;
    std::unique_ptr<CudaDSA> dsa;
    std::unique_ptr<CudaDenseFFN> dense_ffn;
    std::unique_ptr<CudaMoE> moe;
};

struct CudaMTP {
    DevBuf<float> norm_e, norm_h, norm_out;
    Bf16Mat eh_linear;
    DevBuf<float> attn_norm, ffn_norm;
    std::unique_ptr<CudaDSA> dsa;
    std::unique_ptr<CudaMoE> moe;
    unsigned slot = 36;
};

// ---------------------------------------------------------------------------
// Complete GPU-resident dense + TierStream/Ragged expert CUDA runner
// ---------------------------------------------------------------------------
class FlashFastCudaRunner {
    weight::ReferenceCheckpoint w_;
    std::string pattern_;
    unsigned cap_ = 0;
    unsigned mtp_k_ = 0;
    unsigned max_bm_ = 4;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;

    std::vector<CudaLayer> layers_;
    std::unique_ptr<CudaMTP> mtp_;
    strix::spec::AdaptiveMtpPlanner adaptive_mtp_planner_{};
    bool adaptive_mtp_enabled_ = false; // opt-in; default preserves fixed mtp_k_ behavior
    DevBuf<float> final_norm_;
    ReadCoeff final_read_{};
    Bf16Mat lm_head_;
    std::size_t dense_bytes_ = 0;
    std::size_t head_bytes_ = 0;

    // Expert backends (non-owning, owned by caller/Runner)
#ifdef STRIX_ROW_TIERSTREAM
    struct TsExpertLayout {
        unsigned rot_lut_bits = 0;         // 0 = default planar MXFP4+E8M0; 225/275/325 = rot-lut
        std::size_t expert_bytes = kExpertBytes;
        std::size_t w1_bytes = kW1WBytes + kW1SBytes;
        std::size_t w2_offset = kW2WOff;
    };
    gpu::GatedBank *ts_bank_ = nullptr;
    unsigned ts_max_rows_ = 4U;
    tier::HintPriorRecorder *hint_prior_recorder_ = nullptr;
    ts_dg_device_view ts_view_{};
    unsigned rot_lut_ts_bits_ = 0;
    TsExpertLayout ts_layout_{};
    // Empty for uniform banks. Device launches receive a gated index, not a model slot.
    std::vector<TsExpertLayout> ts_layouts_;
    const TsExpertLayout &ts_layout_for(int g) const {
        return ts_layouts_.empty() ? ts_layout_ : ts_layouts_.at(std::size_t(g));
    }
    static TsExpertLayout rot_lut_layout(unsigned bits) {
        if (!rot_lut::valid_bits(bits))
            throw std::invalid_argument("flash_fast_cuda: invalid rot-lut bits (expected 225, 275, or 325)");
        const auto s = rot_lut::byte_summary(static_cast<rot_lut::Bits>(bits), 1U, kHidden, kLatent, 1U);
        return {bits, std::size_t(s.layer_bytes), std::size_t(s.w1_bytes), std::size_t(s.w1_bytes)};
    }
    DevBuf<std::int8_t> d_rlut_z_codes_, d_rlut_h_codes_;
    DevBuf<float> d_rlut_z_steps_, d_rlut_h_steps_;
    bool ts_1pass_enabled_ = true; // default on; override with STRIX_F422_TS_1PASS=0
    bool ts_t1_overlap_enabled_ = true; // default on; override with STRIX_F422_TS_T1_OVERLAP=0
    bool ts_prefetch_misses_enabled_ = false; // opt-in: STRIX_F422_PREFETCH_MISSES=1
    bool pf_miss_log_enabled_ = false; // diagnostic only; opt-in via STRIX_F422_PF_MISS_LOG=1
    bool ts_weighted_hold_enabled_ = false; // opt-in via STRIX_F422_WEIGHTED_HOLD=1
    bool ts_1pass_open_ = false;
    std::unique_ptr<gpu::Buffer<unsigned>> ts_route_view_buf_;
    std::vector<std::vector<int32_t>> ts_last_hot_;
    DevBuf<uint32_t> d_res_mask_;
    DevBuf<VerifyExpertGroup> d_verify_groups_;
    std::array<uint32_t, kExperts / 32U> h_res_mask_{};
    std::vector<unsigned> h_hits_, h_misses_;
    std::vector<uint32_t> h_hit_weights_, h_miss_weights_;
    std::vector<int32_t> h_pf_ids_;
#endif
    ragged_bank::RaggedExpertBank *ragged_ = nullptr;
    unsigned ts_slot_offset_ = 0;

    // Activation scratch (grown lazily for max chunk T)
    unsigned scratch_T_ = 0;
    unsigned last_row_ = 0;
    DevBuf<float> d_emb_, d_lanes_, d_x_, d_shortcut_, d_y_;
    DevBuf<float> d_q_, d_k_, d_v_, d_qkv_, d_g_x_, d_beta_, d_decay_, d_ogate_, d_gout_;
    DevBuf<float> d_ik_, d_iq_raw_, d_iq_, d_iw_, d_att_out_;
    DevBuf<float> d_ffn_h_, d_z_, d_logits_, d_mixed_, d_up_norm_, d_sh_h_, d_sh_out_;
    DevBuf<float> d_act_slots_, d_y_slots_, d_wts_, d_h_final_;
    DevBuf<float> d_eh_e_, d_eh_h_, d_eh_cat_, d_mtp_h_[4];
    DevBuf<unsigned> d_route_ids_, d_row_idx_, d_slot_idx_;
    DevBuf<__nv_bfloat16> d_x_bf16_;
    DevBuf<__nv_bfloat16> d_exp_w_bf16_, d_exp_x_bf16_;
    DevBuf<std::uint8_t> d_exp_x_q_, d_exp_x_s_;
    DevBuf<float> d_exp_y_f32_;
    double prof_ts_wait_s_ = 0.0, prof_moe_gpu_s_ = 0.0, prof_dense_s_ = 0.0;
    double prof_ts_release_s_ = 0.0, prof_ts_loop_pf_s_ = 0.0;
    double prof_emb_s_ = 0.0, prof_gdp_s_ = 0.0, prof_dsa_s_ = 0.0;
    double prof_ffn_s_ = 0.0, prof_moe_proj_s_ = 0.0, prof_moe_host_s_ = 0.0;
    double prof_mh_sync_s_ = 0.0, prof_mh_bucket_s_ = 0.0;
    double prof_mh_h2d_s_ = 0.0, prof_mh_pf_s_ = 0.0;
    std::uint64_t prof_prefetch_calls_ = 0, prof_prefetch_units_ = 0;
    bool pf_phase_log_enabled_ = false; // opt-in via STRIX_F422_PF_PHASE_LOG=1
    bool pf_phase_active_ = false;
    struct PfPhaseAccum {
        unsigned chunk_idx = 0;
        double scratch_ms = 0.0;
        double emb_ms = 0.0;
        double attn_ms = 0.0;
        double dense_router_ms = 0.0;
        double moe_route_ms = 0.0;
        double ts_hold_wait_ms = 0.0;
        double ts_rel_ms = 0.0;
        double moe_gpu_ms = 0.0;
        double hits_sync_ms = 0.0;
        double moe_reduce_ms = 0.0;
        std::uint64_t hits_only_layers = 0;
        std::uint64_t miss_layers = 0;
        std::uint64_t scratch_realloc = 0;
        void reset_chunk() noexcept {
            scratch_ms = emb_ms = attn_ms = dense_router_ms = moe_route_ms = 0.0;
            ts_hold_wait_ms = ts_rel_ms = moe_gpu_ms = hits_sync_ms = moe_reduce_ms = 0.0;
            hits_only_layers = miss_layers = scratch_realloc = 0;
        }
    };
    PfPhaseAccum pf_phase_{};
    DevBuf<float> d_idx_scores_;
    DevBuf<unsigned> d_idx_ids_;
    DevBuf<float> d_arg_val_;
    DevBuf<unsigned> d_arg_idx_, d_arg_out_;
    // Full-step T=1 AR decode CUDA Graph state (default ON when eligible under non-compacted TS 1-pass; disable via STRIX_F422_CUDA_GRAPHS=0)
    bool cuda_graphs_enabled_ = false;
    bool graph_warmup_done_ = false;
    bool graph_inelig_logged_ = false;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    int graph_mode_ = -1; // 0 = causal (n_end <= kDsaTop), 1 = selected (n_end > kDsaTop)
    unsigned graph_dsa_cap_ = 0U;
    struct VerifyGraphSlot {
        cudaGraphExec_t exec = nullptr;
        int mode = -1;
        unsigned dsa_cap = 0U;
    };
    static constexpr unsigned kMaxVerifyGraphBm = 4U;
    VerifyGraphSlot verify_graphs_[kMaxVerifyGraphBm + 1U]{}; // keyed by BM in [2, kMaxVerifyGraphBm]
    std::uint64_t graphs_captured_ = 0ULL;
    std::uint64_t graphs_replayed_ = 0ULL;
    DevBuf<unsigned> d_dsa_pos_;
    const weight::RawTensor *emb_tensor_ = nullptr;
    weight::MappedBytes emb_map_{};
    bool emb_mapped_ = false;
    std::vector<std::uint16_t> h_emb_bf16_;
    struct EmbedOverrideRef {
        std::size_t prompt_pos = 0;
        std::uint32_t rows = 0;
        const std::uint16_t *bf16 = nullptr;
    };
    std::vector<EmbedOverrideRef> embed_overrides_{};
    std::size_t embed_cursor_ = 0;
    const std::uint16_t *find_embed_override(std::size_t prompt_pos) const noexcept {
        for (const auto &ov : embed_overrides_) {
            if (ov.bf16 && prompt_pos >= ov.prompt_pos && prompt_pos - ov.prompt_pos < ov.rows)
                return ov.bf16 + (prompt_pos - ov.prompt_pos) * kD;
        }
        return nullptr;
    }
    PinnedBuf<std::uint16_t> h_emb_bf16_pin_;
    PinnedBuf<unsigned> h_dsa_pos_pin_;
    PinnedBuf<unsigned> h_pick_pin_;
    DevBuf<std::uint16_t> d_emb_bf16_;
    std::vector<unsigned> h_route_ids_, h_row_idx_, h_slot_idx_;
    std::vector<unsigned> h_union_, h_hot_;
    std::array<unsigned, kExperts> exp_cnt_{}, exp_off_{}, exp_cur_{};
    std::vector<std::uint8_t> h_bf16_stage_;

    DevBuf<std::uint16_t> d_stage_bf16_;
    DevBuf<__nv_bfloat16> d_dense_w_bf16_;
    bool dense_iu4_ = false;
    bool head_iu4_ = false;
    bool router_bf16_ = false;
    unsigned dsa_layers_ = 0;

    // Host read helpers
    static bool str_is_iu4(const std::string &v) {
        return v == "iu4" || v == "IU4" || v == "q4";
    }
    static bool resolve_iu4(const char *env_name, const std::string &cli_val, bool fallback) {
        const auto parse = [&](const std::string &val, const char *src) {
            if (val == "iu4" || val == "IU4" || val == "q4") return true;
            if (val == "bf16" || val == "BF16") return false;
            throw std::invalid_argument(std::string("unsupported CUDA format for ") + src + ": " + val +
                                        " (supported: bf16, iu4)");
        };
        const char *v = strix::envcfg::lookup_unrecorded(env_name);
        bool res = fallback;
        if (v && *v) res = parse(v, env_name);
        else if (!cli_val.empty()) res = parse(cli_val, env_name);
        strix::envcfg::record(env_name, v, res ? "iu4" : "bf16");
        return res;
    }

    void read_f32_vec(const std::string &name, std::size_t expected, DevBuf<float> &dst) {
        auto vec = w_.dense(name, {expected});
        dst.upload(vec.data(), vec.size(), stream_);
    }

    void read_f32_raw(const std::string &name, std::size_t expected, DevBuf<float> &dst) {
        auto vec = w_.dense(name, {expected}, "F32");
        dst.upload(vec.data(), vec.size(), stream_);
    }

    Bf16Mat load_bf16(const std::string &key, unsigned rows, unsigned cols, bool is_head = false,
                      bool force_bf16 = false) {
        auto &t = w_.require(key, {rows, cols}, "BF16");
        const std::size_t n = std::size_t(rows) * cols;
        const std::size_t nbytes = n * sizeof(std::uint16_t);
        if (h_bf16_stage_.size() < nbytes)
            h_bf16_stage_.resize(nbytes);
        weight::check_read(weight::read_slice(
            t.payload, std::as_writable_bytes(std::span<std::uint8_t>(h_bf16_stage_.data(), nbytes))));
        Bf16Mat mat;
        mat.rows = rows;
        mat.cols = cols;
        const bool use_iu4 = !force_bf16 && (is_head ? head_iu4_ : dense_iu4_) && (cols % kIu4Group == 0U);
        if (use_iu4) {
            const std::size_t n_grp = n / kIu4Group;
            d_stage_bf16_.ensure(n);
            gpu::check(cudaMemcpyAsync(d_stage_bf16_.ptr, h_bf16_stage_.data(), nbytes, cudaMemcpyHostToDevice, stream_));
            mat.iu4_q.alloc(n_grp * 32U);
            mat.iu4_dm.alloc(n_grp);
            bf16_to_iu4_g64_kernel<<<unsigned((n_grp + 255U) / 256U), 256, 0, stream_>>>(
                d_stage_bf16_.ptr, mat.iu4_q.ptr, mat.iu4_dm.ptr, n_grp);
            gpu::check(cudaStreamSynchronize(stream_));
            mat.is_iu4 = true;
            if (is_head) head_bytes_ += mat.bytes();
            else dense_bytes_ += mat.bytes();
        } else {
            mat.w.alloc(n);
            gpu::check(cudaMemcpy(mat.w.ptr, h_bf16_stage_.data(), nbytes, cudaMemcpyHostToDevice));
            if (is_head) head_bytes_ += nbytes;
            else dense_bytes_ += nbytes;
        }
        return mat;
    }

    ReadCoeff load_read(const std::string &key) {
        auto v = w_.dense(key + ".read_logit", {3});
        return make_read_coeff(v.data());
    }

    WriteCoeff load_write(const std::string &key) {
        auto wl = w_.dense(key + ".writer.write_logit", {3});
        auto rl = w_.dense(key + ".writer.discount.retention_logit", {3});
        return make_write_coeff(wl.data(), rl.data(), 0.1f);
    }

    void ensure_scratch(unsigned T) {
        if (T <= scratch_T_) return;
        destroy_decode_graph();
        scratch_T_ = T;
        d_emb_.ensure(std::size_t(T) * kD);
        d_emb_bf16_.ensure(std::size_t(T) * kD);
        d_dsa_pos_.ensure(1U);
        d_lanes_.ensure(std::size_t(T) * 3U * kD);
        d_x_.ensure(std::size_t(T) * kD);
        d_shortcut_.ensure(std::size_t(T) * kD);
        d_y_.ensure(std::size_t(T) * kD);
        d_q_.ensure(std::size_t(T) * 8192U);
        d_k_.ensure(std::size_t(T) * kGdpHeads * kGdpKw);
        d_v_.ensure(std::size_t(T) * kGdpHeads * kGdpVw);
        d_qkv_.ensure(std::size_t(T) * kGdpHeads * kGdpW);
        d_beta_.ensure(std::size_t(T) * kGdpHeads * kGdpR);
        d_decay_.ensure(std::size_t(T) * kGdpHeads);
        d_ogate_.ensure(std::size_t(T) * kGdpHeads * kGdpV);
        d_gout_.ensure(std::size_t(T) * kGdpHeads * kGdpV);
        d_ik_.ensure(std::size_t(T) * kDsaIdxDim);
        d_iq_raw_.ensure(std::size_t(T) * kDsaIdxHeads * kDsaIdxDim);
        d_iq_.ensure(std::size_t(T) * kDsaIdxHeads * kDsaIdxDim);
        d_iw_.ensure(std::size_t(T) * kDsaIdxHeads);
        d_att_out_.ensure(std::size_t(T) * 8192U);
        d_ffn_h_.ensure(std::size_t(T) * 22528U);
        d_z_.ensure(std::size_t(T) * kLatent);
        d_logits_.ensure(std::size_t(T) * kExperts);
        d_mixed_.ensure(std::size_t(T) * kLatent);
        d_up_norm_.ensure(std::size_t(T) * kLatent);
        d_sh_h_.ensure(std::size_t(T) * kHidden);
        d_sh_out_.ensure(std::size_t(T) * kD);
        d_wts_.ensure(std::size_t(T) * kTopK);
        d_route_ids_.ensure(std::size_t(T) * kTopK);
        d_row_idx_.ensure(std::size_t(T) * kTopK);
        d_slot_idx_.ensure(std::size_t(T) * kTopK);
        // Reserve full verify-batch capacity (kMaxVerifyGraphBm * kTopK) up front so
        // late growth on the MXFP4 path can never free a buffer referenced by a captured graph.
        d_act_slots_.ensure(std::size_t(std::max(T, kMaxVerifyGraphBm * kTopK)) * kHidden);
        d_y_slots_.ensure(std::size_t(T) * kTopK * kLatent);
        d_h_final_.ensure(std::size_t(T) * kD);
        d_x_bf16_.ensure(std::size_t(T) * 22528U);
        h_route_ids_.resize(std::size_t(T) * kTopK);
        h_row_idx_.reserve(std::size_t(T) * kTopK);
        h_slot_idx_.reserve(std::size_t(T) * kTopK);
        h_union_.reserve(kExperts);
        h_hot_.reserve(kExperts);
#ifdef STRIX_ROW_TIERSTREAM
        d_res_mask_.ensure(kExperts / 32U);
        d_verify_groups_.ensure(kMaxVerifyGraphBm * kTopK);
        h_hits_.reserve(kExperts);
        h_misses_.reserve(kExperts);
        h_pf_ids_.reserve(kExperts);
#endif
        if (dsa_layers_ > 0U) {
            // Size d_idx_ids_ here (not lazily in run_dsa) so any growth triggers destroy_decode_graph()
            // and a captured T=1 decode graph can never replay against a freed buffer in multi-turn runs.
            d_idx_ids_.ensure(std::size_t(T) * kDsaTop);
            if (T > 1U) {
                // Pre-size indexer score tile buffer to 64 MiB so it never cudaFree+reallocs at 6K/8K.
                d_idx_scores_.ensure((64ULL << 20) / sizeof(float));
            }
        }
    }

    // Linear projection: Y[T, rows] = X[T, cols] @ W[rows, cols]^T
    void linear_proj(const Bf16Mat &W, const float *X, float *Y, unsigned T, float clamp = -1.0f,
                     bool x_already_bf16 = false) {
        if (T == 1U) {
            const unsigned blocks = (W.rows + 3U) / 4U;
            if (W.is_iu4) {
                matvec_iu4_g64_kernel<4><<<blocks, 128, 0, stream_>>>(
                    W.iu4_q.ptr, W.iu4_dm.ptr, X, Y, W.cols, W.rows, clamp);
            } else {
                ::strix::cuda_core::bf16_gemv_kernel<true><<<blocks, 128, 0, stream_>>>(
                    W.w.ptr, X, Y, W.rows, W.cols, Bf16ClampStore{clamp});
            }
            return;
        }
        if (W.is_iu4 && T >= 2U && T <= 4U) {
            const unsigned blocks = (W.rows + 3U) / 4U;
            if (T == 2U)
                matmat_iu4_g64_small_kernel<4, 2><<<blocks, 128, 0, stream_>>>(
                    W.iu4_q.ptr, W.iu4_dm.ptr, X, Y, W.cols, W.rows, clamp);
            else if (T == 3U)
                matmat_iu4_g64_small_kernel<4, 3><<<blocks, 128, 0, stream_>>>(
                    W.iu4_q.ptr, W.iu4_dm.ptr, X, Y, W.cols, W.rows, clamp);
            else
                matmat_iu4_g64_small_kernel<4, 4><<<blocks, 128, 0, stream_>>>(
                    W.iu4_q.ptr, W.iu4_dm.ptr, X, Y, W.cols, W.rows, clamp);
            return;
        }
        const std::size_t x_n = std::size_t(T) * W.cols;
        if (!x_already_bf16) {
            d_x_bf16_.ensure(x_n);
            f32_to_bf16_kernel<<<(x_n + 255U) / 256U, 256, 0, stream_>>>(X, d_x_bf16_.ptr, x_n);
        }
        const __nv_bfloat16 *w_bf16_ptr = reinterpret_cast<const __nv_bfloat16 *>(W.w.ptr);
        if (W.is_iu4) {
            const std::size_t w_n = std::size_t(W.rows) * W.cols;
            const std::size_t n_grp = w_n / kIu4Group;
            d_dense_w_bf16_.ensure(w_n);
            dequant_iu4_g64_to_bf16_kernel<<<unsigned((n_grp * 32U + 255U) / 256U), 256, 0, stream_>>>(
                W.iu4_q.ptr, W.iu4_dm.ptr, d_dense_w_bf16_.ptr, n_grp);
            w_bf16_ptr = d_dense_w_bf16_.ptr;
        }
        const float alpha = 1.0f, beta = 0.0f;
        cublas_check(cublasGemmEx(cublas_,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  int(W.rows), int(T), int(W.cols),
                                  &alpha,
                                  w_bf16_ptr, CUDA_R_16BF, int(W.cols),
                                  d_x_bf16_.ptr, CUDA_R_16BF, int(W.cols),
                                  &beta,
                                  Y, CUDA_R_32F, int(W.rows),
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                     "cublasGemmEx(BF16->F32)");
        if (clamp >= 0.0f) {
            const std::size_t y_n = std::size_t(T) * W.rows;
            apply_sq_clamp_kernel<<<(y_n + 255U) / 256U, 256, 0, stream_>>>(Y, y_n, clamp);
        }
    }

    void do_norm(const float *src, float *dst, const DevBuf<float> &gain,
                 const DevBuf<float> *bias, unsigned n, unsigned T, float eps) {
        norm_batch_kernel<<<T, 256, 0, stream_>>>(
            src, dst, gain.ptr, bias ? bias->ptr : nullptr, n, T, eps);
    }

    void load_gdp(const std::string &p, CudaGDP &g) {
        auto a = p + "attention.";
        g.wq = load_bf16(a + "wq.weight", kGdpHeads * kGdpQ, kD);
        g.wk = load_bf16(a + "wk.weight", kGdpHeads * kGdpKw, kD);
        g.wv = load_bf16(a + "wv.weight", kGdpHeads * kGdpVw, kD);
        g.w_beta = load_bf16(a + "w_beta.weight", kGdpHeads * kGdpR, kD);
        g.w_decay = load_bf16(a + "w_decay.weight", kGdpHeads, kD);
        g.wo_gate = load_bf16(a + "wo_gate.weight", kGdpHeads * kGdpV, kD);
        g.wo = load_bf16(a + "wo.weight", kD, kGdpHeads * kGdpV);

        // Reorder conv1d taps into head-major [40, 704, 4] matching Reference::gdp_layer
        std::vector<float> taps(kGdpHeads * kGdpW * kGdpTap);
        unsigned off = 0;
        for (auto [name, width] : {std::pair{"q", 128U}, {"k", 384U}, {"v", 192U}}) {
            auto t = w_.dense(a + name + "_conv1d.weight", {kGdpHeads * width, kGdpTap});
            for (unsigned h = 0; h < kGdpHeads; ++h) {
                auto dst = h * kGdpW + off;
                std::copy_n(t.data() + h * width * kGdpTap, width * kGdpTap, taps.data() + dst * kGdpTap);
            }
            off += width;
        }
        g.taps.upload(taps.data(), taps.size(), stream_);
        read_f32_vec(a + "decay.A_log", kGdpHeads, g.a_log);
        read_f32_vec(a + "decay.dt_bias", kGdpHeads, g.dt_bias);
        read_f32_vec(a + "o_norm.weight", kGdpHeads * kGdpV, g.o_norm);
        g.memory.alloc(std::size_t(kGdpHeads) * kGdpV * kGdpK);
        g.memory.zero(stream_);
        g.history.alloc(std::size_t(kGdpHeads) * kGdpW * kGdpTap);
        g.history.zero(stream_);
        if (mtp_k_ > 0) {
            g.snap_mem.alloc(std::size_t(max_bm_) * kGdpHeads * kGdpV * kGdpK);
            g.snap_hist.alloc(std::size_t(max_bm_) * kGdpHeads * kGdpW * kGdpTap);
        }
    }

    void load_dsa(const std::string &p, CudaDSA &d, bool fp8) {
        auto a = p + "attention.";
        auto idx = a + "indexer.";
        d.wq = load_bf16(a + "wq.weight", 8192U, kD);
        d.wk = load_bf16(a + "wk.weight", kDsaDim, kD);
        d.wv = load_bf16(a + "wv.weight", kDsaDim, kD);
        d.wo = load_bf16(a + "wo.weight", kD, 8192U);
        d.idx_wk = load_bf16(idx + "wk.weight", kDsaIdxDim, kD);
        d.idx_wq_b = load_bf16(idx + "wq_b.weight", kDsaIdxHeads * kDsaIdxDim, kD);
        d.idx_weights = load_bf16(idx + "weights_proj.weight", kDsaIdxHeads, kD);
        read_f32_vec(idx + "k_norm.weight", kDsaIdxDim, d.idx_k_norm_w);
        read_f32_vec(idx + "k_norm.bias", kDsaIdxDim, d.idx_k_norm_b);
        read_f32_vec(idx + "q_input_norm.weight", kD, d.idx_q_norm_w);
        read_f32_vec(idx + "q_input_norm.bias", kD, d.idx_q_norm_b);
        if (fp8) {
            d.kv.alloc(std::size_t(cap_) * 2U * kDsaDim);
            d.kv_scales.alloc(std::size_t(cap_) * 4U);
            d.idx_keys.alloc(std::size_t(cap_) * kDsaIdxDim);
            d.idx_scales.alloc(std::size_t(cap_));
        } else {
            d.plain.alloc(std::size_t(cap_) * 2U * kDsaDim);
        }
    }

    void load_moe(const std::string &p, unsigned slot, bool is_mtp, CudaMoE &m) {
        m.slot = slot;
        m.gate = load_bf16(p + "gate.weight", kExperts, kD, false, router_bf16_);
        m.down_proj = load_bf16(p + "routed_expert_down_proj.weight", kLatent, kD);
        m.up_proj = load_bf16(p + "routed_expert_up_proj.weight", kD, kLatent);
        m.shared_w1 = load_bf16(p + "shared_experts.w1.weight", kHidden, kD);
        m.shared_w2 = load_bf16(p + "shared_experts.w2.weight", kD, kHidden);
        read_f32_raw(p + "router_biases", kExperts, m.router_biases);
        read_f32_vec(p + "routed_expert_norm.weight", kLatent, m.routed_norm);
        if (!is_mtp) {
            read_f32_vec(p + "shortcut_moe_pre_norm.weight", kD, m.shortcut_norm);
            m.shortcut_read = load_read(p + "shortcut_moe_reader");
        }
    }

    void run_gdp(CudaGDP &g, unsigned T, bool save_snaps) {
        linear_proj(g.wq, d_x_.ptr, d_q_.ptr, T);
        linear_proj(g.wk, d_x_.ptr, d_k_.ptr, T, -1.0f, true);
        linear_proj(g.wv, d_x_.ptr, d_v_.ptr, T, -1.0f, true);
        const std::size_t n_qkv = std::size_t(T) * kGdpHeads * kGdpW;
        gdp_pack_qkv_batch_kernel<<<(n_qkv + 255U) / 256U, 256, 0, stream_>>>(
            d_q_.ptr, d_k_.ptr, d_v_.ptr, d_qkv_.ptr, T);
        linear_proj(g.w_beta, d_x_.ptr, d_beta_.ptr, T, -1.0f, true);
        linear_proj(g.w_decay, d_x_.ptr, d_decay_.ptr, T, -1.0f, true);
        linear_proj(g.wo_gate, d_x_.ptr, d_ogate_.ptr, T, -1.0f, true);
        if (T == 1U) {
            d_g_x_.ensure(std::size_t(kGdpHeads) * kGdpW);
            gdp_conv_norm_update_kernel<<<kGdpHeads, 128, 0, stream_>>>(
                d_qkv_.ptr, g.history.ptr, g.taps.ptr, d_g_x_.ptr, nullptr, 1U, false);
            gdp_state_batch_kernel<<<dim3(kGdpHeads, kGdpV / 4), 128, 0, stream_>>>(
                g.memory.ptr, d_g_x_.ptr, d_beta_.ptr, d_decay_.ptr, g.a_log.ptr, g.dt_bias.ptr,
                d_ogate_.ptr, d_gout_.ptr, 1U, nullptr, false);
            gdp_rms_norm_batch_kernel<<<dim3(kGdpHeads, 1U), 128, 0, stream_>>>(
                d_gout_.ptr, g.o_norm.ptr, 1U);
        } else if (!save_snaps) {
            constexpr unsigned kTile = 256U;
            const unsigned tile_n = std::min(T, kTile);
            d_g_x_.ensure(std::size_t(tile_n) * kGdpHeads * kGdpW);
            for (unsigned off = 0U; off < T; off += kTile) {
                const unsigned cur = std::min(kTile, T - off);
                const float *qkv_p = d_qkv_.ptr + std::size_t(off) * kGdpHeads * kGdpW;
                const float *beta_p = d_beta_.ptr + std::size_t(off) * kGdpHeads * kGdpR;
                const float *decay_p = d_decay_.ptr + std::size_t(off) * kGdpHeads;
                const float *gate_p = d_ogate_.ptr + std::size_t(off) * kGdpHeads * kGdpV;
                float *out_p = d_gout_.ptr + std::size_t(off) * kGdpHeads * kGdpV;
                gdp_conv_norm_batch_kernel<<<dim3(kGdpHeads, cur), 128, 0, stream_>>>(
                    qkv_p, g.history.ptr, g.taps.ptr, d_g_x_.ptr, cur);
                gdp_update_history_batch_kernel<<<(kGdpHeads * kGdpW + 255U) / 256U, 256, 0, stream_>>>(
                    qkv_p, g.history.ptr, cur);
                gdp_state_batch_kernel<<<dim3(kGdpHeads, kGdpV / 4), 128, 0, stream_>>>(
                    g.memory.ptr, d_g_x_.ptr, beta_p, decay_p, g.a_log.ptr, g.dt_bias.ptr,
                    gate_p, out_p, cur, nullptr, false);
            }
            gdp_rms_norm_batch_kernel<<<dim3(kGdpHeads, (T + 3U) / 4U), 128, 0, stream_>>>(
                d_gout_.ptr, g.o_norm.ptr, T);
        } else {
            d_g_x_.ensure(std::size_t(T) * kGdpHeads * kGdpW);
            gdp_conv_norm_update_kernel<<<kGdpHeads, 128, 0, stream_>>>(
                d_qkv_.ptr, g.history.ptr, g.taps.ptr, d_g_x_.ptr, g.snap_hist.ptr, T, true);
            gdp_state_batch_kernel<<<dim3(kGdpHeads, kGdpV / 4), 128, 0, stream_>>>(
                g.memory.ptr, d_g_x_.ptr, d_beta_.ptr, d_decay_.ptr, g.a_log.ptr, g.dt_bias.ptr,
                d_ogate_.ptr, d_gout_.ptr, T, g.snap_mem.ptr, true);
            gdp_rms_norm_batch_kernel<<<dim3(kGdpHeads, (T + 3U) / 4U), 128, 0, stream_>>>(
                d_gout_.ptr, g.o_norm.ptr, T);
        }
        linear_proj(g.wo, d_gout_.ptr, d_y_.ptr, T);
    }

    void run_dsa(CudaDSA &d, unsigned T) {
        if (d.used + T > cap_)
            throw std::runtime_error("DSA KV cache capacity exceeded");
        linear_proj(d.wq, d_x_.ptr, d_q_.ptr, T);
        linear_proj(d.wk, d_x_.ptr, d_k_.ptr, T, -1.0f, true);
        linear_proj(d.wv, d_x_.ptr, d_v_.ptr, T, -1.0f, true);
        if (d.plain.count == 0) {
            linear_proj(d.idx_wk, d_x_.ptr, d_ik_.ptr, T, -1.0f, true);
            do_norm(d_ik_.ptr, d_ik_.ptr, d.idx_k_norm_w, &d.idx_k_norm_b, kDsaIdxDim, T, 1e-6f);
            dsa_append_kv_e4m3_kernel<<<T, 32, 0, stream_>>>(
                d_k_.ptr, d_v_.ptr, d_ik_.ptr,
                d.kv.ptr, d.kv_scales.ptr, d.idx_keys.ptr, d.idx_scales.ptr,
                d.used, T);
            const unsigned n_end = d.used + T;
            if (n_end <= kDsaTop) {
                const dim3 grid(kDsaHeads / 4U, T);
                const std::size_t smem = 4U * std::size_t(n_end) * sizeof(float);
                dsa_attend_causal_batch_h4_kernel<<<grid, 256, smem, stream_>>>(
                    d.kv.ptr, d.kv_scales.ptr, nullptr, d_q_.ptr, d_att_out_.ptr, d.used, T, n_end);
            } else {
                // Batched 100% GPU indexer + 4-pass MSB radix top-2048 selection (zero host sync!)
                do_norm(d_x_.ptr, d_y_.ptr, d.idx_q_norm_w, &d.idx_q_norm_b, kD, T, 1e-6f);
                linear_proj(d.idx_wq_b, d_y_.ptr, d_iq_raw_.ptr, T);
                dsa_round_iq_e4m3_kernel<<<(T * kDsaIdxHeads + 63U) / 64U, 64, 0, stream_>>>(
                    d_iq_raw_.ptr, d_iq_.ptr, T);
                linear_proj(d.idx_weights, d_x_.ptr, d_iw_.ptr, T);

                const unsigned n_causal = (d.used < kDsaTop) ? std::min(T, kDsaTop - d.used) : 0U;
                if (n_causal > 0U) {
                    const dim3 grid(kDsaHeads / 4U, n_causal);
                    const unsigned max_c = d.used + n_causal;
                    const std::size_t smem = 4U * std::size_t(max_c) * sizeof(float);
                    dsa_attend_causal_batch_h4_kernel<<<grid, 256, smem, stream_>>>(
                        d.kv.ptr, d.kv_scales.ptr, nullptr, d_q_.ptr, d_att_out_.ptr, d.used, n_causal, max_c);
                }
                if (n_causal < T) {
                    const unsigned sel_start = n_causal;
                    const unsigned sel_total = T - sel_start;
                    // Tile queries so d_idx_scores_ stays <= 64 MiB regardless of context length.
                    const unsigned max_q_tile = std::max(1U, unsigned((64ULL << 20) / (std::size_t(n_end) * sizeof(float))));
                    const unsigned q_tile_cap = std::min(sel_total, max_q_tile);
                    d_idx_scores_.ensure(std::size_t(q_tile_cap) * n_end);
                    // d_idx_ids_ is sized in ensure_scratch(T) to T * kDsaTop (>= q_tile_cap * kDsaTop)
                    // so growing it always invalidates any captured decode CUDA graph.
                    if (d_idx_ids_.count < std::size_t(q_tile_cap) * kDsaTop)
                        throw std::logic_error("flash_fast_cuda: d_idx_ids_ undersized (missing ensure_scratch)");
                    for (unsigned off = 0U; off < sel_total; off += q_tile_cap) {
                        const unsigned q_cnt = std::min(q_tile_cap, sel_total - off);
                        const unsigned t0 = sel_start + off;
                        const unsigned base_pos = d.used + t0;
                        const unsigned max_n_tile = base_pos + q_cnt;
                        const dim3 s_grid((max_n_tile + 15U) / 16U, (q_cnt + 7U) / 8U);
                        dsa_index_scores_batch_kernel<<<s_grid, 128, 0, stream_>>>(
                            d.idx_keys.ptr, d.idx_scales.ptr,
                            d_iq_.ptr + std::size_t(t0) * kDsaIdxHeads * kDsaIdxDim,
                            d_iw_.ptr + std::size_t(t0) * kDsaIdxHeads,
                            d_idx_scores_.ptr, base_pos, q_cnt, max_n_tile, n_end);
                        dsa_topk_batch_kernel<kDsaTop><<<q_cnt, 256, 0, stream_>>>(
                            d_idx_scores_.ptr, d_idx_ids_.ptr, base_pos, n_end);
                        const dim3 a_grid(kDsaHeads / 4U, q_cnt);
                        dsa_attend_selected_batch_h4_kernel<<<a_grid, 256, 4U * std::size_t(kDsaTop) * sizeof(float), stream_>>>(
                            d.kv.ptr, d.kv_scales.ptr, d_idx_ids_.ptr,
                            d_q_.ptr + std::size_t(t0) * 8192U,
                            d_att_out_.ptr + std::size_t(t0) * 8192U, kDsaTop);
                    }
                }
            }
        } else {
            dsa_append_kv_plain_kernel<<<(T * kDsaDim + 255U) / 256U, 256, 0, stream_>>>(
                d_k_.ptr, d_v_.ptr, d.plain.ptr, d.used, T);
            const unsigned n_end = d.used + T;
            if (n_end <= kDsaTop) {
                const dim3 grid(kDsaHeads / 4U, T);
                dsa_attend_causal_batch_h4_kernel<<<grid, 256, 4U * std::size_t(n_end) * sizeof(float), stream_>>>(
                    nullptr, nullptr, d.plain.ptr, d_q_.ptr, d_att_out_.ptr, d.used, T, n_end);
            } else {
                const dim3 grid(kDsaHeads, T);
                const std::size_t smem = std::size_t(n_end) * sizeof(float);
                if (smem <= (48ULL << 10)) {
                    dsa_attend_causal_batch_kernel<<<grid, 256, smem, stream_>>>(
                        nullptr, nullptr, d.plain.ptr, d_q_.ptr, d_att_out_.ptr, d.used, T);
                } else {
                    dsa_attend_causal_batch_online_kernel<<<grid, 256, 0, stream_>>>(
                        nullptr, nullptr, d.plain.ptr, d_q_.ptr, d_att_out_.ptr, d.used, T);
                }
            }
        }
        d.used += T;
        linear_proj(d.wo, d_att_out_.ptr, d_y_.ptr, T);
    }

#ifdef STRIX_ROW_TIERSTREAM
    static int mxfp4_multi_mode() {
        static const int mode = [] {
            const char *v = strix::envcfg::lookup_unrecorded("STRIX_F422_MXFP4_MULTI");
            int res = 1; // default: verify / small T <= 4
            if (v && *v) {
                if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) res = 0;
                else if (std::strcmp(v, "2") == 0 || std::strcmp(v, "all") == 0) res = 2; // also prefill n_rows <= 8
            }
            strix::envcfg::record("STRIX_F422_MXFP4_MULTI", v, std::to_string(res));
            return res;
        }();
        return mode;
    }
    bool pf_mxf8_enabled_ = false;
    void launch_ts_expert(int g, unsigned eid, std::size_t w1_bytes, std::size_t w2_bytes, unsigned T = 1U) {
        const unsigned n_rows = exp_cnt_[eid];
        if (!n_rows || n_rows > T)
            throw std::runtime_error("flash_fast_cuda: invalid routed expert row count");
        const unsigned off = exp_off_[eid];
        const unsigned *toks_p = d_row_idx_.ptr + off;
        const unsigned *slots_p = d_slot_idx_.ptr + off;

        const auto &layout = ts_layout_for(g);
        if (layout.rot_lut_bits != 0U) {
            d_act_slots_.ensure(std::size_t(n_rows) * kHidden);
            d_rlut_h_codes_.ensure(std::size_t(n_rows) * kHidden);
            d_rlut_h_steps_.ensure(std::size_t(n_rows) * rot_lut_ts::kW2Groups);
            switch (layout.rot_lut_bits) {
            case 225U:
                rot_lut_ts::launch_expert_pair<rot_lut_ts::Warp225>(
                    ts_view_, g, layout.w2_offset, eid, n_rows, toks_p, slots_p,
                    d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                    d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
                break;
            case 275U:
                rot_lut_ts::launch_expert_pair<rot_lut_ts::Warp275>(
                    ts_view_, g, layout.w2_offset, eid, n_rows, toks_p, slots_p,
                    d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                    d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
                break;
            case 325U:
                rot_lut_ts::launch_expert_pair<rot_lut_ts::Warp325>(
                    ts_view_, g, layout.w2_offset, eid, n_rows, toks_p, slots_p,
                    d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                    d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
                break;
            default:
                throw std::runtime_error("flash_fast_cuda: unsupported rot-lut bit width");
            }
            return;
        }

        if (n_rows == 1U) {
            d_act_slots_.ensure(kHidden);
            const dim3 g1((kHidden + 3U) / 4U, 1);
            mxfp4_w1_one_batch_ts_kernel<<<g1, 128, 0, stream_>>>(
                ts_view_, g, eid, d_z_.ptr, toks_p, 1U, d_act_slots_.ptr, kClamp);
            const dim3 g2((kLatent + 7U) / 8U, 1);
            mxfp4_w2_one_batch_ts_kernel<<<g2, 256, 0, stream_>>>(
                ts_view_, g, eid, d_act_slots_.ptr, slots_p, 1U, d_y_slots_.ptr);
        } else if (n_rows <= 8U && ((mxfp4_multi_mode() == 1 && T <= 4U) || mxfp4_multi_mode() == 2)) {
            d_act_slots_.ensure(std::size_t(n_rows) * kHidden);
            switch (n_rows) {
                case 2U: launch_mxfp4_multi_ts_pair<2U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
                case 3U: launch_mxfp4_multi_ts_pair<3U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
                case 4U: launch_mxfp4_multi_ts_pair<4U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
                case 5U: launch_mxfp4_multi_ts_pair<5U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
                case 6U: launch_mxfp4_multi_ts_pair<6U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
                case 7U: launch_mxfp4_multi_ts_pair<7U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
                default: launch_mxfp4_multi_ts_pair<8U>(ts_view_, g, eid, d_z_.ptr, toks_p, slots_p, d_act_slots_.ptr, d_y_slots_.ptr, kClamp, stream_); break;
            }
        } else if (mxf8::eligible(pf_mxf8_enabled_, n_rows)) {
            // Native sm_120a mxf8f6f4 (FP4xFP8) prefill path: zero BF16 weight expansion!
            static_assert(kHidden >= kLatent && kHidden % 128U == 0 && kLatent % 128U == 0);
            constexpr unsigned kMxf8Tiles = mxf8::tiles;
            constexpr unsigned kMxf8RowsPerBlk = mxf8::rows_per_block;
            d_exp_x_q_.ensure(std::size_t(n_rows) * kHidden);
            d_exp_x_s_.ensure(std::size_t(n_rows) * (kHidden >> 5));
            d_exp_y_f32_.ensure(std::size_t(n_rows) * kHidden);

            // 1. Gather x[n_rows, kLatent] -> E4M3 + UE8M0
            mxfp4_pack_e4m3_ts_kernel<kLatent, true><<<n_rows, 128, 0, stream_>>>(
                d_z_.ptr, toks_p, d_exp_x_q_.ptr, d_exp_x_s_.ptr, n_rows);

            // 2. W1 native MMA [n_rows, kHidden] with fused clamp_relu2 -> F32
            const dim3 g1(kHidden / 64U, (n_rows + kMxf8RowsPerBlk - 1U) / kMxf8RowsPerBlk);
            mxfp4_mxf8_gemm_ts_kernel<true, kMxf8Tiles><<<g1, 128, 0, stream_>>>(
                ts_view_, g, eid, d_exp_x_q_.ptr, d_exp_x_s_.ptr, nullptr, d_exp_y_f32_.ptr, n_rows, kClamp);

            // 3. Quantize act[n_rows, kHidden] -> E4M3 + UE8M0
            mxfp4_pack_e4m3_ts_kernel<kHidden, false><<<n_rows, 128, 0, stream_>>>(
                d_exp_y_f32_.ptr, nullptr, d_exp_x_q_.ptr, d_exp_x_s_.ptr, n_rows);

            // 4. W2 native MMA [n_rows, kLatent] with fused scatter -> d_y_slots_
            const dim3 g2(kLatent / 64U, (n_rows + kMxf8RowsPerBlk - 1U) / kMxf8RowsPerBlk);
            mxfp4_mxf8_gemm_ts_kernel<false, kMxf8Tiles><<<g2, 128, 0, stream_>>>(
                ts_view_, g, eid, d_exp_x_q_.ptr, d_exp_x_s_.ptr, slots_p, d_y_slots_.ptr, n_rows, kClamp);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            // Fast path: dequantize W1/W2 ONCE into BF16 + cublasGemmEx BF16 TC!
            d_exp_x_bf16_.ensure(std::size_t(n_rows) * kHidden);
            d_exp_y_f32_.ensure(std::size_t(n_rows) * kHidden);

            // Gather x[n_rows, kLatent] -> BF16
            const std::size_t gx_n = std::size_t(n_rows) * kLatent;
            gather_f32_to_bf16_kernel<<<(gx_n + 255U) / 256U, 256, 0, stream_>>>(
                d_z_.ptr, toks_p, d_exp_x_bf16_.ptr, kLatent, n_rows);

            // Dequant W1 [kHidden, kLatent] ONCE -> BF16
            dequant_mxfp4_planar_to_bf16_ts_kernel<<<(w1_bytes + 255U) / 256U, 256, 0, stream_>>>(
                ts_view_, g, eid, kW1WOff, kW1SOff, d_exp_w_bf16_.ptr, kHidden, kLatent);

            // W1 GEMM: [n_rows, kHidden] = [n_rows, kLatent] @ [kHidden, kLatent]^T
            cublas_check(cublasGemmEx(cublas_,
                                      CUBLAS_OP_T, CUBLAS_OP_N,
                                      int(kHidden), int(n_rows), int(kLatent),
                                      &alpha,
                                      d_exp_w_bf16_.ptr, CUDA_R_16BF, int(kLatent),
                                      d_exp_x_bf16_.ptr, CUDA_R_16BF, int(kLatent),
                                      &beta,
                                      d_exp_y_f32_.ptr, CUDA_R_32F, int(kHidden),
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                         "cublasGemmEx(MoE W1 BF16)");

            // Fused clamp_relu2 F32 -> BF16 [n_rows, kHidden]
            const std::size_t h_n = std::size_t(n_rows) * kHidden;
            clamp_relu2_f32_to_bf16_kernel<<<(h_n + 255U) / 256U, 256, 0, stream_>>>(
                d_exp_y_f32_.ptr, d_exp_x_bf16_.ptr, h_n, kClamp);

            // Dequant W2 [kLatent, kHidden] ONCE -> BF16
            dequant_mxfp4_planar_to_bf16_ts_kernel<<<(w2_bytes + 255U) / 256U, 256, 0, stream_>>>(
                ts_view_, g, eid, kW2WOff, kW2SOff, d_exp_w_bf16_.ptr, kLatent, kHidden);

            // W2 GEMM: [n_rows, kLatent] = [n_rows, kHidden] @ [kLatent, kHidden]^T
            cublas_check(cublasGemmEx(cublas_,
                                      CUBLAS_OP_T, CUBLAS_OP_N,
                                      int(kLatent), int(n_rows), int(kHidden),
                                      &alpha,
                                      d_exp_w_bf16_.ptr, CUDA_R_16BF, int(kHidden),
                                      d_exp_x_bf16_.ptr, CUDA_R_16BF, int(kHidden),
                                      &beta,
                                      d_exp_y_f32_.ptr, CUDA_R_32F, int(kLatent),
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                         "cublasGemmEx(MoE W2 BF16)");

            // Scatter into deterministic slot buffer [T * kTopK, kLatent]
            scatter_f32_slots_kernel<<<(gx_n + 255U) / 256U, 256, 0, stream_>>>(
                d_exp_y_f32_.ptr, slots_p, d_y_slots_.ptr, kLatent, n_rows);
        }
    }

    // Prepare routing, counting-sort buckets, residency hit/miss split, and landing prefetch
    // for batched TierStream MoE (T > 1). Assumes route_batch_kernel has already been enqueued.
    void record_ts_routes(unsigned ts_slot, unsigned T, const unsigned *ids, bool downloaded) {
        if (!hint_prior_recorder_ || !ids || ts_slot >= hint_prior_recorder_->prior_layers()) return;
        // Batched miss planning already downloaded the routes alongside the residency mask.
        if (!downloaded) {
            gpu::check(cudaMemcpyAsync(h_route_ids_.data(), d_route_ids_.ptr,
                                       std::size_t(T) * kTopK * sizeof(unsigned), cudaMemcpyDeviceToHost, stream_));
            gpu::check(cudaStreamSynchronize(stream_));
        }
        for (unsigned t = 0; t < T; ++t)
            hint_prior_recorder_->record(static_cast<std::int32_t>(ids[t]), ts_slot,
                std::span<const std::uint32_t>(h_route_ids_.data() + std::size_t(t) * kTopK, kTopK));
    }

    void prepare_ts_route_and_prefetch(unsigned ts_slot, int g, unsigned T, const unsigned *ids) {
        const auto th0 = std::chrono::steady_clock::now();
        const std::size_t total_routes = std::size_t(T) * kTopK;
        const unsigned first_u = ts_bank_->first_unit();
        ts_residency_mask_kernel<<<1U, kExperts, 0, stream_>>>(
            ts_view_, g, first_u, ts_bank_->unit_count(), d_res_mask_.ptr);
        gpu::check(cudaMemcpyAsync(h_route_ids_.data(), d_route_ids_.ptr,
                                   total_routes * sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaMemcpyAsync(h_res_mask_.data(), d_res_mask_.ptr,
                                   h_res_mask_.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        const auto th_sync = std::chrono::steady_clock::now();
        prof_mh_sync_s_ += std::chrono::duration<double>(th_sync - th0).count();

        record_ts_routes(ts_slot, T, ids, true);

        // Build unique sorted expert list & flat contiguous assignment arrays
        // via zero-alloc counting sort (1 H2D upload each instead of 512 tiny uploads!)
        exp_cnt_.fill(0U);
        for (std::size_t sidx = 0; sidx < total_routes; ++sidx)
            ++exp_cnt_[h_route_ids_[sidx]];
        h_union_.clear();
        unsigned running = 0U;
        for (unsigned eid = 0U; eid < kExperts; ++eid) {
            const unsigned c = exp_cnt_[eid];
            if (c) {
                h_union_.push_back(eid);
                exp_off_[eid] = running;
                exp_cur_[eid] = running;
                running += c;
            }
        }
        h_row_idx_.resize(total_routes);
        h_slot_idx_.resize(total_routes);
        for (unsigned t = 0; t < T; ++t) {
            const unsigned base = t * kTopK;
            for (unsigned k = 0; k < kTopK; ++k) {
                const unsigned sidx = base + k;
                const unsigned eid = h_route_ids_[sidx];
                const unsigned dst = exp_cur_[eid]++;
                h_row_idx_[dst] = t;
                h_slot_idx_[dst] = sidx;
            }
        }
        const auto th_bkt = std::chrono::steady_clock::now();
        prof_mh_bucket_s_ += std::chrono::duration<double>(th_bkt - th_sync).count();

        d_row_idx_.upload(h_row_idx_.data(), h_row_idx_.size(), stream_);
        d_slot_idx_.upload(h_slot_idx_.data(), h_slot_idx_.size(), stream_);
        const auto th_h2d = std::chrono::steady_clock::now();
        prof_mh_h2d_s_ += std::chrono::duration<double>(th_h2d - th_bkt).count();

        // Partition active experts into already-resident VRAM hits vs Host/File misses
        // using the GPU-computed 512-bit residency bitmask fetched with route IDs.
        h_hits_.clear();
        h_misses_.clear();
        for (unsigned eid : h_union_) {
            if ((h_res_mask_[eid >> 5] >> (eid & 31U)) & 1U) h_hits_.push_back(eid);
            else h_misses_.push_back(eid);
        }

        // Prefetch THIS layer's exact missing experts into TierStream landing blocks immediately
        // so 3x NVMe I/O overlaps with GDP/DSA/shared_expert + already-resident MoE hits!
        if (ts_last_hot_.size() <= ts_slot)
            ts_last_hot_.resize(ts_slot + 1);
        if (!h_misses_.empty()) {
            h_pf_ids_.resize(h_misses_.size());
            for (std::size_t i = 0; i < h_misses_.size(); ++i)
                h_pf_ids_[i] = int32_t(h_misses_[i] - first_u);
            gpu::checked(ts_dg_prefetch_landings(
                ts_bank_->context(), g, h_pf_ids_.data(), int(h_pf_ids_.size())));
            ++prof_prefetch_calls_;
            prof_prefetch_units_ += h_pf_ids_.size();
        } else if (ts_slot + 1 < ts_last_hot_.size() && !ts_last_hot_[ts_slot + 1].empty()) {
            // 100% VRAM hit on this layer: use the window to prefetch next layer's predicted hot set.
            const int g_next = ts_dg_gated_index(ts_bank_->context(), int(ts_slot + 1));
            if (g_next >= 0) {
                const auto &pred = ts_last_hot_[ts_slot + 1];
                gpu::checked(ts_dg_prefetch_landings(
                    ts_bank_->context(), g_next, pred.data(), int(pred.size())));
                ++prof_prefetch_calls_;
                prof_prefetch_units_ += pred.size();
            }
        }

        // Save top-64 experts for next-chunk next-layer prefetch (local ids for ts_dg_prefetch_landings).
        // With STRIX_F422_PREFETCH_MISSES=1, prioritize non-resident experts (misses from this chunk)
        // by descending frequency, filling any remaining slots up to 64 with the hottest resident hits.
        {
            constexpr std::size_t kPrefetchKeep = 64U;
            if (ts_prefetch_misses_enabled_) {
                h_hot_.clear();
                h_hot_.insert(h_hot_.end(), h_misses_.begin(), h_misses_.end());
                const std::size_t n_miss = h_hot_.size();
                if (n_miss >= kPrefetchKeep) {
                    std::partial_sort(h_hot_.begin(), h_hot_.begin() + kPrefetchKeep, h_hot_.end(),
                                      [&](unsigned a, unsigned b) { return exp_cnt_[a] > exp_cnt_[b]; });
                    h_hot_.resize(kPrefetchKeep);
                } else {
                    const std::size_t need = kPrefetchKeep - n_miss;
                    h_hot_.insert(h_hot_.end(), h_hits_.begin(), h_hits_.end());
                    const std::size_t total = h_hot_.size();
                    const std::size_t take_hits = std::min(need, total - n_miss);
                    if (take_hits < total - n_miss) {
                        std::partial_sort(h_hot_.begin() + n_miss,
                                          h_hot_.begin() + n_miss + take_hits,
                                          h_hot_.end(),
                                          [&](unsigned a, unsigned b) { return exp_cnt_[a] > exp_cnt_[b]; });
                    }
                    h_hot_.resize(n_miss + take_hits);
                }
            } else {
                h_hot_.assign(h_union_.begin(), h_union_.end());
                const std::size_t keep = std::min<std::size_t>(h_hot_.size(), kPrefetchKeep);
                std::partial_sort(h_hot_.begin(), h_hot_.begin() + keep, h_hot_.end(),
                                  [&](unsigned a, unsigned b) { return exp_cnt_[a] > exp_cnt_[b]; });
                h_hot_.resize(keep);
            }
            const std::size_t keep = h_hot_.size();
            std::sort(h_hot_.begin(), h_hot_.end());
            auto &dst_hot = ts_last_hot_[ts_slot];
            dst_hot.resize(keep);
            for (std::size_t i = 0; i < keep; ++i)
                dst_hot[i] = int32_t(h_hot_[i] - first_u);
        }
        const auto th_end = std::chrono::steady_clock::now();
        prof_mh_pf_s_ += std::chrono::duration<double>(th_end - th_h2d).count();
        const double mh_total_s = std::chrono::duration<double>(th_end - th0).count();
        prof_moe_host_s_ += mh_total_s;
        if (pf_phase_active_)
            pf_phase_.moe_route_ms += mh_total_s * 1000.0;
    }

    // Hit-first execution: hold already-resident VRAM experts (records prompt heat and protects
    // their slots while the first miss group is held), launch them to overlap with in-flight
    // landing reads, then hold & run only Host/File misses.
    void run_ts_hits_then_misses(unsigned ts_slot, int g, unsigned T) {
        d_exp_w_bf16_.ensure(std::size_t(kHidden) * kLatent);
        const auto &layout = ts_layout_for(g);
        const std::size_t w1_bytes = (layout.rot_lut_bits != 0U)
            ? layout.w1_bytes
            : (std::size_t(kHidden) * (kLatent >> 1));
        const std::size_t w2_bytes = (layout.rot_lut_bits != 0U)
            ? (layout.expert_bytes - layout.w2_offset)
            : (std::size_t(kLatent) * (kHidden >> 1));
        if (layout.rot_lut_bits != 0U) {
            d_rlut_z_codes_.ensure(std::size_t(T) * kLatent);
            d_rlut_z_steps_.ensure(std::size_t(T) * rot_lut_ts::kW1Groups);
            const dim3 gs((rot_lut_ts::kW1Groups + 3U) / 4U, T);
            switch (layout.rot_lut_bits) {
            case 225U:
                rot_lut_ts::stage_a8_kernel<rot_lut_ts::Warp225><<<gs, 128, 0, stream_>>>(
                    d_z_.ptr, d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, rot_lut_ts::kW1Groups);
                break;
            case 275U:
                rot_lut_ts::stage_a8_kernel<rot_lut_ts::Warp275><<<gs, 128, 0, stream_>>>(
                    d_z_.ptr, d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, rot_lut_ts::kW1Groups);
                break;
            case 325U:
                rot_lut_ts::stage_a8_kernel<rot_lut_ts::Warp325><<<gs, 128, 0, stream_>>>(
                    d_z_.ptr, d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, rot_lut_ts::kW1Groups);
                break;
            default:
                throw std::runtime_error("flash_fast_cuda: unsupported rot-lut bit width");
            }
        }

        // Phase 1: already-resident VRAM hits (writes into deterministic d_slot_idx_ positions).
        if (pf_miss_log_enabled_) {
            std::cerr << "[pf_miss] ts_slot=" << ts_slot
                      << " g=" << g
                      << " T=" << T
                      << " unique=" << h_union_.size()
                      << " hits=" << h_hits_.size()
                      << " misses=" << h_misses_.size()
                      << "\n";
        }
        bool hits_held = false;
        if (!h_hits_.empty()) {
            const auto tw0 = std::chrono::steady_clock::now();
            if (ts_weighted_hold_enabled_) {
                h_hit_weights_.resize(h_hits_.size());
                for (std::size_t i = 0; i < h_hits_.size(); ++i)
                    h_hit_weights_[i] = uint32_t(exp_cnt_[h_hits_[i]]);
                hits_held = (ts_bank_->hold_weighted(ts_slot, h_hits_, h_hit_weights_, h_hits_.size()) == h_hits_.size());
            } else {
                hits_held = (ts_bank_->hold(ts_slot, h_hits_, h_hits_.size()) == h_hits_.size());
            }
            const double tw_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            prof_ts_wait_s_ += tw_s;
            if (pf_phase_active_)
                pf_phase_.ts_hold_wait_ms += tw_s * 1000.0;
            const auto tg0 = std::chrono::steady_clock::now();
            for (unsigned eid : h_hits_)
                launch_ts_expert(g, eid, w1_bytes, w2_bytes, T);
            const double tg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            prof_moe_gpu_s_ += tg_s;
            if (pf_phase_active_)
                pf_phase_.moe_gpu_ms += tg_s * 1000.0;
        }

        // Phase 2: Host/File misses (only wait for queued GDP/DSA/shared_expert + hits if any miss exists).
        if (!h_misses_.empty()) {
            if (pf_phase_active_)
                ++pf_phase_.miss_layers;
            // If resident hits could not be held for capacity, sync stream_ so their kernels
            // finish before hold() can evict unheld slots of this layer.
            if (!h_hits_.empty() && !hits_held)
                gpu::check(cudaStreamSynchronize(stream_));
            if (ts_weighted_hold_enabled_) {
                h_miss_weights_.resize(h_misses_.size());
                for (std::size_t i = 0; i < h_misses_.size(); ++i)
                    h_miss_weights_[i] = uint32_t(exp_cnt_[h_misses_[i]]);
            }
            const unsigned first_u = ts_bank_->first_unit();
            std::size_t pos = 0;
            std::size_t max_grp = 64;
            while (pos < h_misses_.size()) {
                const std::size_t rem = h_misses_.size() - pos;
                std::span<const unsigned> slice(h_misses_.data() + pos, rem);
                std::size_t taken = 0;
                const auto tw0 = std::chrono::steady_clock::now();
                for (;;) {
                    if (ts_weighted_hold_enabled_) {
                        std::span<const uint32_t> wslice(h_miss_weights_.data() + pos, rem);
                        taken = ts_bank_->hold_weighted(ts_slot, slice, wslice, std::min(max_grp, rem));
                    } else {
                        taken = ts_bank_->hold(ts_slot, slice, std::min(max_grp, rem));
                    }
                    if (taken) break;
                    max_grp /= 2;
                    if (!max_grp)
                        throw std::runtime_error("flash_fast_cuda: TierStream cannot hold one expert");
                    if (hits_held) {
                        gpu::check(cudaStreamSynchronize(stream_));
                        hits_held = false;
                    }
                    const auto tr0 = std::chrono::steady_clock::now();
                    ts_bank_->release();
                    const double rel0_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
                    prof_ts_release_s_ += rel0_s;
                    if (pf_phase_active_)
                        pf_phase_.ts_rel_ms += rel0_s * 1000.0;
                }
                hits_held = false;
                const double tw1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                prof_ts_wait_s_ += tw1_s;
                if (pf_phase_active_)
                    pf_phase_.ts_hold_wait_ms += tw1_s * 1000.0;

                // Overlap NVMe reads for the NEXT exact miss group of THIS layer (or next layer's
                // predicted hot set on the final group) with GPU dequant + cuBLAS GEMMs of this group.
                const auto tlp0 = std::chrono::steady_clock::now();
                if (pos + taken < h_misses_.size()) {
                    const std::size_t next_pos = pos + taken;
                    const std::size_t next_n = std::min<std::size_t>(32U, h_misses_.size() - next_pos);
                    int32_t next_ids[32];
                    for (std::size_t i = 0; i < next_n; ++i)
                        next_ids[i] = int32_t(h_misses_[next_pos + i] - first_u);
                    gpu::checked(ts_dg_prefetch_landings(
                        ts_bank_->context(), g, next_ids, int(next_n)));
                    ++prof_prefetch_calls_;
                    prof_prefetch_units_ += next_n;
                } else if (ts_slot + 1 < ts_last_hot_.size() && !ts_last_hot_[ts_slot + 1].empty()) {
                    const int g_next = ts_dg_gated_index(ts_bank_->context(), int(ts_slot + 1));
                    if (g_next >= 0) {
                        const auto &pred = ts_last_hot_[ts_slot + 1];
                        gpu::checked(ts_dg_prefetch_landings(
                            ts_bank_->context(), g_next, pred.data(), int(pred.size())));
                        ++prof_prefetch_calls_;
                        prof_prefetch_units_ += pred.size();
                    }
                }
                prof_ts_loop_pf_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tlp0).count();

                const auto tg0 = std::chrono::steady_clock::now();
                for (std::size_t ui = 0; ui < taken; ++ui)
                    launch_ts_expert(g, h_misses_[pos + ui], w1_bytes, w2_bytes, T);
                gpu::check(cudaStreamSynchronize(stream_));
                const double tg1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                prof_moe_gpu_s_ += tg1_s;
                if (pf_phase_active_)
                    pf_phase_.moe_gpu_ms += tg1_s * 1000.0;
                const auto tr1 = std::chrono::steady_clock::now();
                ts_bank_->release();
                const double rel1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr1).count();
                prof_ts_release_s_ += rel1_s;
                if (pf_phase_active_)
                    pf_phase_.ts_rel_ms += rel1_s * 1000.0;
                pos += taken;
            }
        } else if (hits_held) {
            const auto ths0 = std::chrono::steady_clock::now();
            gpu::check(cudaStreamSynchronize(stream_));
            const double hs_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ths0).count();
            prof_moe_gpu_s_ += hs_s;
            if (pf_phase_active_) {
                const double hs_ms = hs_s * 1000.0;
                pf_phase_.hits_sync_ms += hs_ms;
                pf_phase_.moe_gpu_ms += hs_ms;
                ++pf_phase_.hits_only_layers;
            }
            const auto tr2 = std::chrono::steady_clock::now();
            ts_bank_->release();
            const double rel2_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr2).count();
            prof_ts_release_s_ += rel2_s;
            if (pf_phase_active_)
                pf_phase_.ts_rel_ms += rel2_s * 1000.0;
        }

        const std::size_t n_mix = std::size_t(T) * kLatent;
        if (pf_phase_active_) {
            const auto trd0 = std::chrono::steady_clock::now();
            reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
                d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
            pf_phase_.moe_reduce_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - trd0).count();
        } else {
            reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
                d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
        }
    }

    template <bool Batched>
    void launch_rot_lut_ts_routed(int g, unsigned T) {
        const auto &layout = ts_layout_for(g);
        switch (layout.rot_lut_bits) {
        case 225U:
            rot_lut_ts::launch_routed_pair<rot_lut_ts::Warp225, Batched>(
                ts_view_, g, layout.w2_offset, T, d_route_ids_.ptr, d_z_.ptr,
                d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
            return;
        case 275U:
            rot_lut_ts::launch_routed_pair<rot_lut_ts::Warp275, Batched>(
                ts_view_, g, layout.w2_offset, T, d_route_ids_.ptr, d_z_.ptr,
                d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
            return;
        case 325U:
            rot_lut_ts::launch_routed_pair<rot_lut_ts::Warp325, Batched>(
                ts_view_, g, layout.w2_offset, T, d_route_ids_.ptr, d_z_.ptr,
                d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
            return;
        default:
            throw std::runtime_error("flash_fast_cuda: unsupported rot-lut bit width");
        }
    }

    void launch_routed_ts_t1(int g) {
        if (rot_lut_ts_bits_ != 0U) {
            launch_rot_lut_ts_routed<false>(g, 1U);
            reduce_routed_slots_kernel<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
                d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale);
            return;
        }
        const dim3 g1((kHidden + 7U) / 8U, kTopK);
        mxfp4_w1_routed_ts_kernel<false><<<g1, 256, 0, stream_>>>(
            ts_view_, g, d_route_ids_.ptr, d_z_.ptr, d_act_slots_.ptr, kClamp);
        const dim3 g2((kLatent + 7U) / 8U, kTopK);
        mxfp4_w2_routed_ts_kernel<<<g2, 256, 0, stream_>>>(
            ts_view_, g, d_route_ids_.ptr, d_act_slots_.ptr, d_y_slots_.ptr);
        reduce_routed_slots_kernel<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
            d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale);
    }

    void launch_rot_lut_ts_routed_dedup(int g, unsigned T) {
        const auto &layout = ts_layout_for(g);
        switch (layout.rot_lut_bits) {
        case 225U:
            rot_lut_ts::launch_routed_pair_dedup<rot_lut_ts::Warp225>(
                ts_view_, g, layout.w2_offset, T, d_verify_groups_.ptr, d_z_.ptr,
                d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
            return;
        case 275U:
            rot_lut_ts::launch_routed_pair_dedup<rot_lut_ts::Warp275>(
                ts_view_, g, layout.w2_offset, T, d_verify_groups_.ptr, d_z_.ptr,
                d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
            return;
        case 325U:
            rot_lut_ts::launch_routed_pair_dedup<rot_lut_ts::Warp325>(
                ts_view_, g, layout.w2_offset, T, d_verify_groups_.ptr, d_z_.ptr,
                d_rlut_z_codes_.ptr, d_rlut_z_steps_.ptr, d_act_slots_.ptr,
                d_rlut_h_codes_.ptr, d_rlut_h_steps_.ptr, d_y_slots_.ptr, kClamp, stream_);
            return;
        default:
            throw std::runtime_error("flash_fast_cuda: unsupported rot-lut bit width");
        }
    }

    void launch_routed_ts_batch(int g, unsigned T) {
        const unsigned n_slots = T * kTopK;
        d_act_slots_.ensure(std::size_t(n_slots) * kHidden);
        static_assert(kMaxVerifyGraphBm * kTopK <= 64U, "build_verify_expert_groups_kernel expects n_slots <= 64");
        static const bool verify_dedup = strix::envcfg::flag("STRIX_FLASH_VERIFY_DEDUP", false);
        if (verify_dedup && T >= 2U && T <= kMaxVerifyGraphBm) {
            // Device-side expert deduplication across verify rows (zero host sync, CUDA Graph safe).
            d_verify_groups_.ensure(n_slots);
            ::strix::cuda_core::moe_verify_dedup::build_verify_expert_groups_kernel<kTopK>
                <<<1, 64, 0, stream_>>>(d_route_ids_.ptr, n_slots, d_verify_groups_.ptr);
            if (rot_lut_ts_bits_ != 0U) {
                launch_rot_lut_ts_routed_dedup(g, T);
            } else {
                const dim3 g1((kHidden + 7U) / 8U, n_slots);
                ::strix::cuda_core::moe_verify_dedup::mxfp4_w1_routed_ts_dedup_kernel<
                    FlashVerifyDedupTraits, ts_dg_device_view, kLatent, kHidden, kTopK>
                    <<<g1, 256, 0, stream_>>>(
                        ts_view_, g, d_verify_groups_.ptr, d_z_.ptr, d_act_slots_.ptr, kClamp);
                const dim3 g2((kLatent + 7U) / 8U, n_slots);
                ::strix::cuda_core::moe_verify_dedup::mxfp4_w2_routed_ts_dedup_kernel<
                    FlashVerifyDedupTraits, ts_dg_device_view, kLatent, kHidden>
                    <<<g2, 256, 0, stream_>>>(
                        ts_view_, g, d_verify_groups_.ptr, d_act_slots_.ptr, d_y_slots_.ptr);
            }
            const std::size_t n_mix = std::size_t(T) * kLatent;
            reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
                d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
            return;
        }
        if (rot_lut_ts_bits_ != 0U) {
            launch_rot_lut_ts_routed<true>(g, T);
            const std::size_t n_mix = std::size_t(T) * kLatent;
            reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
                d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
            return;
        }
        const dim3 g1((kHidden + 7U) / 8U, n_slots);
        mxfp4_w1_routed_ts_kernel<true><<<g1, 256, 0, stream_>>>(
            ts_view_, g, d_route_ids_.ptr, d_z_.ptr, d_act_slots_.ptr, kClamp);
        const dim3 g2((kLatent + 7U) / 8U, n_slots);
        mxfp4_w2_routed_ts_kernel<<<g2, 256, 0, stream_>>>(
            ts_view_, g, d_route_ids_.ptr, d_act_slots_.ptr, d_y_slots_.ptr);
        const std::size_t n_mix = std::size_t(T) * kLatent;
        reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
            d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
    }
#endif

    void run_moe(CudaMoE &m, const float *routed_in, unsigned T, const unsigned *token_ids = nullptr) {
        const auto tp0 = std::chrono::steady_clock::now();
        linear_proj(m.down_proj, routed_in, d_z_.ptr, T);
        linear_proj(m.gate, routed_in, d_logits_.ptr, T);
        route_batch_kernel<<<T, 32, 0, stream_>>>(
            d_logits_.ptr, m.router_biases.ptr, d_route_ids_.ptr, d_wts_.ptr, T);
        prof_moe_proj_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

        // Compute routed experts via RaggedExpertBank (if compacted) or TierStream (direct VRAM slot)
        if (ragged_ && ragged_->is_compacted(m.slot)) {
            gpu::check(cudaMemcpyAsync(h_route_ids_.data(), d_route_ids_.ptr,
                                       std::size_t(T) * kTopK * sizeof(unsigned),
                                       cudaMemcpyDeviceToHost, stream_));
            gpu::check(cudaStreamSynchronize(stream_));
            const auto &cl = *ragged_->compact_layers[m.slot];
            for (unsigned t = 0; t < T; ++t) {
                for (unsigned k = 0; k < kTopK; ++k) {
                    const unsigned eid = h_route_ids_[std::size_t(t) * kTopK + k];
                    cl.run_expert(eid,
                                  d_z_.ptr + std::size_t(t) * kLatent,
                                  d_act_slots_.ptr,
                                  d_y_slots_.ptr + (std::size_t(t) * kTopK + k) * kLatent,
                                  kClamp, stream_);
                }
            }
            const std::size_t n_mix = std::size_t(T) * kLatent;
            reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
                d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
        }
#ifdef STRIX_ROW_TIERSTREAM
        else if (ts_bank_ && m.slot >= ts_slot_offset_) {
            const unsigned ts_slot = m.slot - ts_slot_offset_;
            const int g = ts_bank_->gated_layer(ts_slot);
            if (T == 1U) {
                record_ts_routes(ts_slot, T, token_ids, false);
                if (ts_1pass_open_) {
                    ts_bank_->export_wait_layer(
                        ts_slot, reinterpret_cast<const int32_t *>(d_route_ids_.ptr), int(kTopK), stream_);
                    launch_routed_ts_t1(g);
                } else {
                    gpu::check(cudaStreamSynchronize(stream_));
                    if (!ts_route_view_buf_)
                        ts_route_view_buf_ = std::make_unique<gpu::Buffer<unsigned>>(1);
                    gpu::Buffer<unsigned> &route_view_buf = *ts_route_view_buf_;
                    unsigned *const orig_p = route_view_buf.p;
                    const std::size_t orig_n = route_view_buf.n;
                    route_view_buf.p = d_route_ids_.ptr;
                    route_view_buf.n = kTopK;
                    struct RestoreView {
                        gpu::Buffer<unsigned> &b;
                        unsigned *p;
                        std::size_t n;
                        ~RestoreView() { b.p = p; b.n = n; }
                    } restore_guard{route_view_buf, orig_p, orig_n};
                    ts_bank_->begin(ts_slot, route_view_buf, {}, 1U);
                    launch_routed_ts_t1(g);
                    gpu::check(cudaStreamSynchronize(stream_));
                    ts_bank_->end();
                }
            } else {
                // Batched prefill / MTP verify: route + residency hit/miss split + landing prefetch,
                // then hit-first execution before holding only Host/File misses.
                prepare_ts_route_and_prefetch(ts_slot, g, T, token_ids);
                run_ts_hits_then_misses(ts_slot, g, T);
            }
        }
#endif
        else {
            throw std::runtime_error("flash_fast_cuda: no expert backend for slot " + std::to_string(m.slot));
        }

        // Routed up_proj + shared_experts
        const auto tp1 = std::chrono::steady_clock::now();
        do_norm(d_mixed_.ptr, d_up_norm_.ptr, m.routed_norm, nullptr, kLatent, T, 1e-5f);
        linear_proj(m.up_proj, d_up_norm_.ptr, d_y_.ptr, T);
        linear_proj(m.shared_w1, d_x_.ptr, d_sh_h_.ptr, T, kClamp);
        linear_proj(m.shared_w2, d_sh_h_.ptr, d_sh_out_.ptr, T);
        const std::size_t n_out = std::size_t(T) * kD;
        add_inplace_kernel<<<(n_out + 255U) / 256U, 256, 0, stream_>>>(d_y_.ptr, d_sh_out_.ptr, n_out);
        prof_moe_proj_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp1).count();
    }

    void run_dsa_graph_batch(CudaDSA &d, unsigned bm, unsigned mode, unsigned dsa_cap) {
        linear_proj(d.wq, d_x_.ptr, d_q_.ptr, bm);
        linear_proj(d.wk, d_x_.ptr, d_k_.ptr, bm);
        linear_proj(d.wv, d_x_.ptr, d_v_.ptr, bm);
        linear_proj(d.idx_wk, d_x_.ptr, d_ik_.ptr, bm);
        do_norm(d_ik_.ptr, d_ik_.ptr, d.idx_k_norm_w, &d.idx_k_norm_b, kDsaIdxDim, bm, 1e-6f);
        dsa_append_kv_e4m3_kernel<<<bm, 32, 0, stream_>>>(
            d_k_.ptr, d_v_.ptr, d_ik_.ptr,
            d.kv.ptr, d.kv_scales.ptr, d.idx_keys.ptr, d.idx_scales.ptr,
            0U, bm, d_dsa_pos_.ptr);
        if (mode == 0U) {
            const dim3 grid(kDsaHeads / 4U, bm);
            const std::size_t smem = 4U * std::size_t(kDsaTop) * sizeof(float);
            dsa_attend_causal_batch_h4_kernel<<<grid, 256, smem, stream_>>>(
                d.kv.ptr, d.kv_scales.ptr, nullptr, d_q_.ptr, d_att_out_.ptr,
                0U, bm, kDsaTop, d_dsa_pos_.ptr);
        } else {
            do_norm(d_x_.ptr, d_y_.ptr, d.idx_q_norm_w, &d.idx_q_norm_b, kD, bm, 1e-6f);
            linear_proj(d.idx_wq_b, d_y_.ptr, d_iq_raw_.ptr, bm);
            dsa_round_iq_e4m3_kernel<<<(bm * kDsaIdxHeads + 63U) / 64U, 64, 0, stream_>>>(
                d_iq_raw_.ptr, d_iq_.ptr, bm);
            linear_proj(d.idx_weights, d_x_.ptr, d_iw_.ptr, bm);
            const dim3 s_grid((dsa_cap + 15U) / 16U, (bm + 7U) / 8U);
            dsa_index_scores_batch_kernel<<<s_grid, 128, 0, stream_>>>(
                d.idx_keys.ptr, d.idx_scales.ptr,
                d_iq_.ptr, d_iw_.ptr,
                d_idx_scores_.ptr, 0U, bm, dsa_cap, dsa_cap, d_dsa_pos_.ptr);
            dsa_topk_batch_kernel<kDsaTop><<<bm, 256, 0, stream_>>>(
                d_idx_scores_.ptr, d_idx_ids_.ptr, 0U, dsa_cap, d_dsa_pos_.ptr);
            const dim3 a_grid(kDsaHeads / 4U, bm);
            dsa_attend_selected_batch_h4_kernel<<<a_grid, 256, 4U * std::size_t(kDsaTop) * sizeof(float), stream_>>>(
                d.kv.ptr, d.kv_scales.ptr, d_idx_ids_.ptr,
                d_q_.ptr, d_att_out_.ptr, kDsaTop);
        }
        linear_proj(d.wo, d_att_out_.ptr, d_y_.ptr, bm);
    }

    void destroy_ar_graph() {
        if (decode_graph_exec_) {
            (void)cudaGraphExecDestroy(decode_graph_exec_);
            decode_graph_exec_ = nullptr;
        }
        graph_mode_ = -1;
        graph_dsa_cap_ = 0U;
    }

    void destroy_verify_graphs() {
        for (auto &slot : verify_graphs_) {
            if (slot.exec) {
                (void)cudaGraphExecDestroy(slot.exec);
                slot.exec = nullptr;
            }
            slot.mode = -1;
            slot.dsa_cap = 0U;
        }
    }

    void destroy_decode_graph() {
        destroy_ar_graph();
        destroy_verify_graphs();
    }

    unsigned lm_head_ctas() const {
        return std::min((kVocab + 7U) / 8U, kLmHeadMaxCtas);
    }

    void launch_lm_head_argmax_t1(const float *hidden) {
        const unsigned n_blocks = lm_head_ctas();
        if (lm_head_.is_iu4) {
            lm_head_argmax_iu4_g64_s1<8><<<n_blocks, 256, 0, stream_>>>(
                lm_head_.iu4_q.ptr, lm_head_.iu4_dm.ptr, hidden,
                d_arg_val_.ptr, d_arg_idx_.ptr, kD, kVocab);
        } else {
            lm_head_argmax_bf16_s1<8><<<n_blocks, 256, 0, stream_>>>(
                lm_head_.w.ptr, hidden, d_arg_val_.ptr, d_arg_idx_.ptr, kD, kVocab);
        }
        lm_head_argmax_s2<<<1, 256, 0, stream_>>>(
            d_arg_val_.ptr, d_arg_idx_.ptr, d_arg_out_.ptr, n_blocks);
    }

    void launch_lm_head_argmax_batch(const float *hidden, unsigned bm) {
        const unsigned n_blocks = lm_head_ctas();
        if (lm_head_.is_iu4) {
            lm_head_argmax_iu4_g64_batch_s1<8, 4><<<n_blocks, 256, 0, stream_>>>(
                lm_head_.iu4_q.ptr, lm_head_.iu4_dm.ptr, hidden,
                d_arg_val_.ptr, d_arg_idx_.ptr, kD, kVocab, bm, n_blocks);
        } else {
            lm_head_argmax_bf16_batch_s1<8, 4><<<n_blocks, 256, 0, stream_>>>(
                lm_head_.w.ptr, hidden, d_arg_val_.ptr, d_arg_idx_.ptr, kD, kVocab, bm, n_blocks);
        }
        lm_head_argmax_batch_s2<<<dim3(1, bm), 256, 0, stream_>>>(
            d_arg_val_.ptr, d_arg_idx_.ptr, d_arg_out_.ptr, n_blocks);
    }

    void load_emb_t1_to_host(unsigned id) {
        if (id >= kVocab)
            throw std::out_of_range("tok_embeddings.weight");
        h_emb_bf16_pin_.ensure(kD);
        const std::size_t row_bytes = std::size_t(kD) * sizeof(std::uint16_t);
        if (emb_mapped_) {
            const auto *base = reinterpret_cast<const std::uint8_t *>(emb_map_.bytes.data());
            std::memcpy(h_emb_bf16_pin_.ptr, base + std::size_t(id) * row_bytes, row_bytes);
        } else {
            weight::Slice sl;
            weight::check_read(weight::subslice(
                emb_tensor_->payload, {std::uint64_t(id) * row_bytes, row_bytes}, sl));
            weight::check_read(weight::read_slice(
                sl, std::as_writable_bytes(std::span<std::uint16_t>(h_emb_bf16_pin_.ptr, kD))));
        }
    }

    void emit_decode_step_graph_body(unsigned bm, unsigned mode, unsigned dsa_cap, [[maybe_unused]] bool use_ts_1pass) {
        const bool save_snaps = (bm > 1U);
        const std::size_t n_td = std::size_t(bm) * kD;
        init_lanes_bf16_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
            d_emb_bf16_.ptr, d_lanes_.ptr, kD, bm);
#ifdef STRIX_ROW_TIERSTREAM
        if (use_ts_1pass)
            ts_bank_->enqueue_begin_pass(stream_);
#endif
        for (unsigned l = 0; l < layers_.size(); ++l) {
            auto &L = layers_[l];
            if (L.kind == 'E') continue;
            if (L.has_moe) {
                auto &m = *L.moe;
                wide_read_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, m.shortcut_read, kD, bm);
                do_norm(d_x_.ptr, d_shortcut_.ptr, m.shortcut_norm, nullptr, kD, bm, 1e-5f);
#ifdef STRIX_ROW_TIERSTREAM
                const bool use_ts_layer = (use_ts_1pass && m.slot >= ts_slot_offset_);
                const bool overlap_ts = (use_ts_layer && ts_t1_overlap_enabled_);
                if (overlap_ts) {
                    const unsigned ts_slot = m.slot - ts_slot_offset_;
                    linear_proj(m.down_proj, d_shortcut_.ptr, d_z_.ptr, bm);
                    linear_proj(m.gate, d_shortcut_.ptr, d_logits_.ptr, bm);
                    route_batch_kernel<<<bm, 32, 0, stream_>>>(
                        d_logits_.ptr, m.router_biases.ptr, d_route_ids_.ptr, d_wts_.ptr, bm);
                    ts_bank_->export_layer(
                        ts_slot, reinterpret_cast<const int32_t *>(d_route_ids_.ptr), int(bm * kTopK), stream_);
                }
#endif
                wide_read_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.attn_read, kD, bm);
                do_norm(d_x_.ptr, d_x_.ptr, L.attn_norm, nullptr, kD, bm, 1e-5f);
                if (L.kind == 'M')
                    run_gdp(*L.gdp, bm, save_snaps);
                else
                    run_dsa_graph_batch(*L.dsa, bm, mode, dsa_cap);
                wide_write_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.attn_write, kD, bm);

                wide_read_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.ffn_read, kD, bm);
                do_norm(d_x_.ptr, d_x_.ptr, L.ffn_norm, nullptr, kD, bm, 1e-5f);
#ifdef STRIX_ROW_TIERSTREAM
                if (overlap_ts) {
                    linear_proj(m.shared_w1, d_x_.ptr, d_sh_h_.ptr, bm, kClamp);
                    linear_proj(m.shared_w2, d_sh_h_.ptr, d_sh_out_.ptr, bm);

                    const unsigned ts_slot = m.slot - ts_slot_offset_;
                    const int g = ts_bank_->gated_layer(ts_slot);
                    ts_bank_->wait_layer(ts_slot, stream_);
                    if (bm == 1U) launch_routed_ts_t1(g);
                    else launch_routed_ts_batch(g, bm);
                    do_norm(d_mixed_.ptr, d_up_norm_.ptr, m.routed_norm, nullptr, kLatent, bm, 1e-5f);
                    linear_proj(m.up_proj, d_up_norm_.ptr, d_y_.ptr, bm);
                } else
#endif
                {
                    linear_proj(m.down_proj, d_shortcut_.ptr, d_z_.ptr, bm);
                    linear_proj(m.gate, d_shortcut_.ptr, d_logits_.ptr, bm);
                    route_batch_kernel<<<bm, 32, 0, stream_>>>(
                        d_logits_.ptr, m.router_biases.ptr, d_route_ids_.ptr, d_wts_.ptr, bm);
#ifdef STRIX_ROW_TIERSTREAM
                    if (use_ts_layer) {
                        const unsigned ts_slot = m.slot - ts_slot_offset_;
                        const int g = ts_bank_->gated_layer(ts_slot);
                        ts_bank_->export_wait_layer(
                            ts_slot, reinterpret_cast<const int32_t *>(d_route_ids_.ptr), int(bm * kTopK), stream_);
                        if (bm == 1U) launch_routed_ts_t1(g);
                        else launch_routed_ts_batch(g, bm);
                    }
#endif
                    do_norm(d_mixed_.ptr, d_up_norm_.ptr, m.routed_norm, nullptr, kLatent, bm, 1e-5f);
                    linear_proj(m.up_proj, d_up_norm_.ptr, d_y_.ptr, bm);
                    linear_proj(m.shared_w1, d_x_.ptr, d_sh_h_.ptr, bm, kClamp);
                    linear_proj(m.shared_w2, d_sh_h_.ptr, d_sh_out_.ptr, bm);
                }
                add_inplace_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(d_y_.ptr, d_sh_out_.ptr, n_td);
                wide_write_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.ffn_write, kD, bm);
            } else if (L.kind == 'M') {
                wide_read_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.attn_read, kD, bm);
                do_norm(d_x_.ptr, d_x_.ptr, L.attn_norm, nullptr, kD, bm, 1e-5f);
                run_gdp(*L.gdp, bm, save_snaps);
                wide_write_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.attn_write, kD, bm);
            } else {
                wide_read_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.ffn_read, kD, bm);
                do_norm(d_x_.ptr, d_x_.ptr, L.ffn_norm, nullptr, kD, bm, 1e-5f);
                linear_proj(L.dense_ffn->w1, d_x_.ptr, d_ffn_h_.ptr, bm, kClamp);
                linear_proj(L.dense_ffn->w2, d_ffn_h_.ptr, d_y_.ptr, bm);
                wide_write_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.ffn_write, kD, bm);
            }
        }
        wide_read_batch_kernel<<<(n_td + 255U) / 256U, 256, 0, stream_>>>(
            d_lanes_.ptr, d_x_.ptr, final_read_, kD, bm);
        do_norm(d_x_.ptr, d_h_final_.ptr, final_norm_, nullptr, kD, bm, 1e-5f);
#ifdef STRIX_ROW_TIERSTREAM
        if (use_ts_1pass)
            ts_bank_->enqueue_end_pass(stream_);
#endif
        if (bm == 1U)
            launch_lm_head_argmax_t1(d_h_final_.ptr);
        else
            launch_lm_head_argmax_batch(d_h_final_.ptr, bm);
    }

    void forward_rows(std::span<const unsigned> ids, bool save_snaps) {
        const unsigned T = unsigned(ids.size());
        if (pf_phase_active_) {
            const bool will_realloc = (T > scratch_T_);
            const auto ts0 = std::chrono::steady_clock::now();
            ensure_scratch(T);
            pf_phase_.scratch_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
            if (will_realloc)
                pf_phase_.scratch_realloc = 1;
        } else {
            ensure_scratch(T);
        }
        last_row_ = T > 0 ? (T - 1U) : 0U;
        const auto te0 = std::chrono::steady_clock::now();
        h_emb_bf16_.resize(std::size_t(T) * kD);
        const std::size_t row_bytes = std::size_t(kD) * sizeof(std::uint16_t);
        if (emb_mapped_) {
            const auto *base = reinterpret_cast<const std::uint8_t *>(emb_map_.bytes.data());
            for (unsigned t = 0; t < T; ++t) {
                if (const std::uint16_t *ov =
                        embed_overrides_.empty() ? nullptr : find_embed_override(embed_cursor_ + t)) {
                    std::memcpy(h_emb_bf16_.data() + std::size_t(t) * kD, ov, row_bytes);
                    continue;
                }
                const unsigned id = ids[t];
                if (id >= kVocab)
                    throw std::out_of_range("tok_embeddings.weight");
                std::memcpy(h_emb_bf16_.data() + std::size_t(t) * kD,
                            base + std::size_t(id) * row_bytes, row_bytes);
            }
        } else {
            for (unsigned t = 0; t < T; ++t) {
                if (const std::uint16_t *ov =
                        embed_overrides_.empty() ? nullptr : find_embed_override(embed_cursor_ + t)) {
                    std::memcpy(h_emb_bf16_.data() + std::size_t(t) * kD, ov, row_bytes);
                    continue;
                }
                const unsigned id = ids[t];
                if (id >= kVocab)
                    throw std::out_of_range("tok_embeddings.weight");
                weight::Slice sl;
                weight::check_read(weight::subslice(
                    emb_tensor_->payload, {std::uint64_t(id) * row_bytes, row_bytes}, sl));
                weight::check_read(weight::read_slice(
                    sl, std::as_writable_bytes(std::span<std::uint16_t>(
                            h_emb_bf16_.data() + std::size_t(t) * kD, kD))));
            }
        }
        embed_cursor_ += T;
        d_emb_bf16_.upload(h_emb_bf16_.data(), std::size_t(T) * kD, stream_);
        init_lanes_bf16_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
            d_emb_bf16_.ptr, d_lanes_.ptr, kD, T);
        const double emb_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        prof_emb_s_ += emb_s;
        if (pf_phase_active_)
            pf_phase_.emb_ms += emb_s * 1000.0;

#ifdef STRIX_ROW_TIERSTREAM
        struct TsPassGuard {
            gpu::GatedBank *bank = nullptr;
            cudaStream_t stream = nullptr;
            bool *flag = nullptr;
            bool committed = false;
            TsPassGuard() = default;
            TsPassGuard(const TsPassGuard &) = delete;
            TsPassGuard &operator=(const TsPassGuard &) = delete;
            ~TsPassGuard() {
                if (!committed && bank && flag && *flag) {
                    *flag = false;
                    bank->abort_pass(stream);
                }
            }
        } ts_pass_guard{};
        if (ts_bank_ && ts_1pass_enabled_ && T <= ts_max_rows_) {
            unsigned ts_trunk_moe = 0U;
            for (const auto &L : layers_)
                if (L.has_moe && L.moe->slot >= ts_slot_offset_ &&
                    !(ragged_ && ragged_->is_compacted(L.moe->slot)))
                    ++ts_trunk_moe;
            if (ts_trunk_moe > 0U) {
                if (T == 1U && ts_bank_->winpf_enabled()) {
                    const int32_t sym = static_cast<int32_t>(ids[0]);
                    (void)ts_bank_->hint_window(&sym, nullptr, 1U);
                }
                ts_bank_->begin_pass(stream_, ts_trunk_moe, T);
                ts_1pass_open_ = true;
                ts_pass_guard.bank = ts_bank_;
                ts_pass_guard.stream = stream_;
                ts_pass_guard.flag = &ts_1pass_open_;
            }
        }
#endif

        for (unsigned l = 0; l < layers_.size(); ++l) {
            auto &L = layers_[l];
            if (L.kind == 'E') continue;
            if (L.has_moe) {
                wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.moe->shortcut_read, kD, T);
                do_norm(d_x_.ptr, d_shortcut_.ptr, L.moe->shortcut_norm, nullptr, kD, T, 1e-5f);
#ifdef STRIX_ROW_TIERSTREAM
                const bool use_ts_layer = (ts_bank_ && L.moe->slot >= ts_slot_offset_ &&
                                           !(ragged_ && ragged_->is_compacted(L.moe->slot)));
                const bool use_ts_overlap = use_ts_layer &&
                                            (T > 1U || (ts_1pass_open_ && ts_t1_overlap_enabled_));
#else
                constexpr bool use_ts_overlap = false;
#endif
                if (use_ts_overlap) {
#ifdef STRIX_ROW_TIERSTREAM
                    // route-first: router depends only on d_shortcut_ (computed before this layer's attention!).
                    // Compute down_proj, gate, route, and issue TierStream export (T=1 1-pass) or landing
                    // prefetch (T>1) BEFORE launching GDP/DSA, attn_write, ffn_norm, shared_expert.
                    const unsigned ts_slot = L.moe->slot - ts_slot_offset_;
                    const int g = ts_bank_->gated_layer(ts_slot);
                    const auto tp0 = std::chrono::steady_clock::now();
                    linear_proj(L.moe->down_proj, d_shortcut_.ptr, d_z_.ptr, T);
                    linear_proj(L.moe->gate, d_shortcut_.ptr, d_logits_.ptr, T);
                    route_batch_kernel<<<T, 32, 0, stream_>>>(
                        d_logits_.ptr, L.moe->router_biases.ptr, d_route_ids_.ptr, d_wts_.ptr, T);
                    const double tp0_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                    prof_moe_proj_s_ += tp0_s;
                    if (pf_phase_active_)
                        pf_phase_.dense_router_ms += tp0_s * 1000.0;
                    if (ts_1pass_open_) {
                        record_ts_routes(ts_slot, T, ids.data(), false);
                        ts_bank_->export_layer(
                            ts_slot, reinterpret_cast<const int32_t *>(d_route_ids_.ptr), int(T * kTopK), stream_);
                    } else {
                        prepare_ts_route_and_prefetch(ts_slot, g, T, ids.data());
                    }

                    // Attention + FFN norm + shared_expert (queued on stream_, overlapping with TierStream fetch).
                    wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_x_.ptr, L.attn_read, kD, T);
                    do_norm(d_x_.ptr, d_x_.ptr, L.attn_norm, nullptr, kD, T, 1e-5f);
                    const auto ta0 = std::chrono::steady_clock::now();
                    if (L.kind == 'M') {
                        run_gdp(*L.gdp, T, save_snaps);
                        const double ta_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
                        prof_gdp_s_ += ta_s;
                        if (pf_phase_active_)
                            pf_phase_.attn_ms += ta_s * 1000.0;
                    } else {
                        run_dsa(*L.dsa, T);
                        const double ta_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
                        prof_dsa_s_ += ta_s;
                        if (pf_phase_active_)
                            pf_phase_.attn_ms += ta_s * 1000.0;
                    }
                    wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_y_.ptr, L.attn_write, kD, T);

                    wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_x_.ptr, L.ffn_read, kD, T);
                    do_norm(d_x_.ptr, d_x_.ptr, L.ffn_norm, nullptr, kD, T, 1e-5f);
                    const auto tsh0 = std::chrono::steady_clock::now();
                    linear_proj(L.moe->shared_w1, d_x_.ptr, d_sh_h_.ptr, T, kClamp);
                    linear_proj(L.moe->shared_w2, d_sh_h_.ptr, d_sh_out_.ptr, T);
                    const double tsh_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsh0).count();
                    prof_moe_proj_s_ += tsh_s;
                    if (pf_phase_active_)
                        pf_phase_.dense_router_ms += tsh_s * 1000.0;

                    if (ts_1pass_open_) {
                        ts_bank_->wait_layer(ts_slot, stream_);
                        if (T == 1U) launch_routed_ts_t1(g);
                        else launch_routed_ts_batch(g, T);
                    } else {
                        // hit-first MoE: run VRAM-resident hits before hold()/wait for Host/File misses,
                        // then reduce in fixed top-k order (100% bit-exact).
                        run_ts_hits_then_misses(ts_slot, g, T);
                    }

                    const auto tp1 = std::chrono::steady_clock::now();
                    do_norm(d_mixed_.ptr, d_up_norm_.ptr, L.moe->routed_norm, nullptr, kLatent, T, 1e-5f);
                    linear_proj(L.moe->up_proj, d_up_norm_.ptr, d_y_.ptr, T);
                    const std::size_t n_out = std::size_t(T) * kD;
                    add_inplace_kernel<<<(n_out + 255U) / 256U, 256, 0, stream_>>>(d_y_.ptr, d_sh_out_.ptr, n_out);
                    const double tp1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp1).count();
                    prof_moe_proj_s_ += tp1_s;
                    if (pf_phase_active_)
                        pf_phase_.dense_router_ms += tp1_s * 1000.0;
                    wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_y_.ptr, L.ffn_write, kD, T);
#endif
                } else {
                    wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_x_.ptr, L.attn_read, kD, T);
                    do_norm(d_x_.ptr, d_x_.ptr, L.attn_norm, nullptr, kD, T, 1e-5f);
                    const auto ta0 = std::chrono::steady_clock::now();
                    if (L.kind == 'M') {
                        run_gdp(*L.gdp, T, save_snaps);
                        prof_gdp_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
                    } else {
                        run_dsa(*L.dsa, T);
                        prof_dsa_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
                    }
                    wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_y_.ptr, L.attn_write, kD, T);

                    wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_x_.ptr, L.ffn_read, kD, T);
                    do_norm(d_x_.ptr, d_x_.ptr, L.ffn_norm, nullptr, kD, T, 1e-5f);
                    run_moe(*L.moe, d_shortcut_.ptr, T, ids.data());
                    wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                        d_lanes_.ptr, d_y_.ptr, L.ffn_write, kD, T);
                }
            } else if (L.kind == 'M') {
                wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.attn_read, kD, T);
                do_norm(d_x_.ptr, d_x_.ptr, L.attn_norm, nullptr, kD, T, 1e-5f);
                const auto tg0 = std::chrono::steady_clock::now();
                run_gdp(*L.gdp, T, save_snaps);
                const double tg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                prof_gdp_s_ += tg_s;
                if (pf_phase_active_)
                    pf_phase_.attn_ms += tg_s * 1000.0;
                wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.attn_write, kD, T);
            } else {
                const auto tf0 = std::chrono::steady_clock::now();
                wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.ffn_read, kD, T);
                do_norm(d_x_.ptr, d_x_.ptr, L.ffn_norm, nullptr, kD, T, 1e-5f);
                linear_proj(L.dense_ffn->w1, d_x_.ptr, d_ffn_h_.ptr, T, kClamp);
                linear_proj(L.dense_ffn->w2, d_ffn_h_.ptr, d_y_.ptr, T);
                wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.ffn_write, kD, T);
                const double tf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
                prof_ffn_s_ += tf_s;
                if (pf_phase_active_)
                    pf_phase_.dense_router_ms += tf_s * 1000.0;
            }
        }
        wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
            d_lanes_.ptr, d_x_.ptr, final_read_, kD, T);
        do_norm(d_x_.ptr, d_h_final_.ptr, final_norm_, nullptr, kD, T, 1e-5f);
#ifdef STRIX_ROW_TIERSTREAM
        if (ts_1pass_open_) {
            ts_pass_guard.committed = true;
            ts_1pass_open_ = false;
            ts_bank_->end_pass(stream_);
        }
#endif
        prof_dense_s_ = prof_emb_s_ + prof_gdp_s_ + prof_dsa_s_ + prof_ffn_s_ + prof_moe_proj_s_;
    }

  public:
    FlashFastCudaRunner(const std::string &root, const std::string &pattern, unsigned cap,
                        unsigned mtp_k, ragged_bank::RaggedExpertBank *ragged, unsigned ts_slot_offset,
                        const std::string &dense_fmt = {}, const std::string &head_fmt = {})
        : w_(root + "/consolidated.safetensors.index.json"),
          pattern_(pattern),
          cap_(cap),
          mtp_k_(mtp_k),
          max_bm_(1U + mtp_k),
          ragged_(ragged),
          ts_slot_offset_(ts_slot_offset) {
        gpu::check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        cublas_check(cublasCreate(&cublas_), "cublasCreate");
        cublas_check(cublasSetStream(cublas_, stream_), "cublasSetStream");
        cublas_check(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
        dense_iu4_ = resolve_iu4("STRIX_F422_DENSE_FMT", dense_fmt, false);
        router_bf16_ = strix::envcfg::strict_flag("STRIX_F422_ROUTER_BF16", false);
        if (router_bf16_ && dense_iu4_)
            std::cerr << "[flash-cuda] STRIX_F422_ROUTER_BF16=1: keeping MoE router gate weights in BF16\n";
        const bool head_inherited = (head_fmt.empty() || head_fmt == "auto") &&
                                    !(strix::envcfg::lookup_unrecorded("STRIX_F422_HEAD_FMT") && *strix::envcfg::lookup_unrecorded("STRIX_F422_HEAD_FMT"));
        head_iu4_ = resolve_iu4("STRIX_F422_HEAD_FMT",
                                (head_fmt.empty() || head_fmt == "auto") ? std::string{} : head_fmt,
                                dense_iu4_);
        if (head_inherited && head_iu4_)
            std::cerr << "[flash-cuda] head_fmt=auto inherited iu4 from dense_fmt=iu4 (pass --head-fmt bf16 to keep BF16 head)\n";
#ifdef STRIX_ROW_TIERSTREAM
        ts_1pass_enabled_ = strix::envcfg::strict_flag("STRIX_F422_TS_1PASS", true);
        ts_t1_overlap_enabled_ = strix::envcfg::strict_flag("STRIX_F422_TS_T1_OVERLAP", true);
        ts_prefetch_misses_enabled_ = strix::envcfg::strict_flag("STRIX_F422_PREFETCH_MISSES", false);
        pf_miss_log_enabled_ = strix::envcfg::strict_flag("STRIX_F422_PF_MISS_LOG", false);
        ts_weighted_hold_enabled_ = strix::envcfg::strict_flag("STRIX_F422_WEIGHTED_HOLD", false);
#endif
        cuda_graphs_enabled_ = strix::envcfg::strict_flag("STRIX_F422_CUDA_GRAPHS", true);
        pf_phase_log_enabled_ = strix::envcfg::strict_flag("STRIX_F422_PF_PHASE_LOG", false);
        emb_tensor_ = &w_.require("tok_embeddings.weight", {kVocab, kD}, "BF16");
        if (emb_tensor_->payload.source) {
            const auto ms = emb_tensor_->payload.source->map(emb_tensor_->payload.range, emb_map_);
            emb_mapped_ = static_cast<bool>(ms) && emb_map_.bytes.size() == emb_tensor_->payload.range.bytes;
        }

        layers_.resize(pattern_.size());
        unsigned slot = 0;
        for (unsigned l = 0; l < pattern_.size(); ++l) {
            auto &L = layers_[l];
            L.kind = pattern_[l];
            if (L.kind == 'E') continue;
            const std::string p = "layers." + std::to_string(l) + ".";
            L.has_moe = (l + 1 < pattern_.size() && pattern_[l + 1] == 'E');
            if (L.kind == 'M' || L.has_moe) {
                L.attn_read = load_read(p + "attention_connection.reader");
                L.attn_write = load_write(p + "attention_connection");
                L.attn_norm.alloc(kD);
                read_f32_vec(p + "attention_norm.weight", kD, L.attn_norm);
                if (L.kind == 'M') {
                    L.gdp = std::make_unique<CudaGDP>();
                    load_gdp(p, *L.gdp);
                } else {
                    L.dsa = std::make_unique<CudaDSA>();
                    load_dsa(p, *L.dsa, true);
                    ++dsa_layers_;
                }
            }
            if (L.has_moe) {
                L.ffn_read = load_read(p + "ffn_connection.reader");
                L.ffn_write = load_write(p + "ffn_connection");
                L.ffn_norm.alloc(kD);
                read_f32_vec(p + "ffn_norm.weight", kD, L.ffn_norm);
                L.moe = std::make_unique<CudaMoE>();
                load_moe(p, slot++, false, *L.moe);
            } else if (L.kind == '-') {
                L.ffn_read = load_read(p + "ffn_connection.reader");
                L.ffn_write = load_write(p + "ffn_connection");
                L.ffn_norm.alloc(kD);
                read_f32_vec(p + "ffn_norm.weight", kD, L.ffn_norm);
                L.dense_ffn = std::make_unique<CudaDenseFFN>();
                L.dense_ffn->w1 = load_bf16(p + "ffn.ffn.w1.weight", 22528U, kD);
                L.dense_ffn->w2 = load_bf16(p + "ffn.ffn.w2.weight", kD, 22528U);
            }
        }
        final_read_ = load_read("wide_residual_readout");
        read_f32_vec("norm.weight", kD, final_norm_);
        lm_head_ = load_bf16("output.weight", kVocab, kD, true);

        const unsigned n_arg_blocks = lm_head_ctas();
        d_arg_val_.alloc(std::size_t(max_bm_) * n_arg_blocks);
        d_arg_idx_.alloc(std::size_t(max_bm_) * n_arg_blocks);
        d_arg_out_.alloc(max_bm_);
        h_emb_bf16_pin_.alloc(std::size_t(max_bm_) * kD);
        h_dsa_pos_pin_.alloc(1U);
        h_pick_pin_.alloc(max_bm_);

        if (mtp_k_ > 0) {
            mtp_ = std::make_unique<CudaMTP>();
            const std::string p = "mtp_layers.0.";
            read_f32_vec("mtp_norm_e.weight", kD, mtp_->norm_e);
            read_f32_vec("mtp_norm_h.weight", kD, mtp_->norm_h);
            read_f32_vec("mtp_norm.weight", kD, mtp_->norm_out);
            mtp_->eh_linear = load_bf16("mtp_linear.weight", kD, 2U * kD);
            read_f32_vec(p + "attention_norm.weight", kD, mtp_->attn_norm);
            read_f32_vec(p + "ffn_norm.weight", kD, mtp_->ffn_norm);
            mtp_->dsa = std::make_unique<CudaDSA>();
            load_dsa(p, *mtp_->dsa, false);
            mtp_->moe = std::make_unique<CudaMoE>();
            load_moe(p, 36U, true, *mtp_->moe);
            d_eh_e_.alloc(kD);
            d_eh_h_.alloc(kD);
            d_eh_cat_.alloc(2U * kD);
            for (unsigned i = 0; i < 4; ++i)
                d_mtp_h_[i].alloc(kD);
        }
        // Free temporary BF16 upload staging buffer after all dense/head weights are quantized.
        d_stage_bf16_.release();
        if (dense_iu4_) {
            d_dense_w_bf16_.alloc(std::size_t(22528U) * kD);
            dense_bytes_ += d_dense_w_bf16_.count * sizeof(__nv_bfloat16);
        }
        gpu::check(cudaStreamSynchronize(stream_));
    }

    ~FlashFastCudaRunner() {
        destroy_decode_graph();
        if (cublas_) (void)cublasDestroy(cublas_);
        if (stream_) (void)cudaStreamDestroy(stream_);
    }

#ifdef STRIX_ROW_TIERSTREAM
    bool ts_1pass_enabled() const noexcept { return ts_1pass_enabled_; }
    unsigned rot_lut_ts_bits() const noexcept { return rot_lut_ts_bits_; }
    void set_rot_lut_ts_widths(const std::vector<unsigned> &widths) {
        if (!ts_bank_ || widths.empty() || widths.size() != ts_bank_->gated_layer_count())
            throw std::invalid_argument("flash_fast_cuda: expected one width per TierStream layer");
        const unsigned widest = *std::max_element(widths.begin(), widths.end());
        if (std::all_of(widths.begin(), widths.end(), [widest](unsigned b) { return b == widest; })) {
            set_rot_lut_ts_bits(widest);
            return;
        }
        // The bank has a fixed slot capacity. Narrower payloads start at each part's base.
        std::vector<TsExpertLayout> layouts(widths.size());
        for (unsigned slot = 0; slot < widths.size(); ++slot) {
            const auto layout = rot_lut_layout(widths[slot]);
            if (ts_view_.n_parts == 2U &&
                (layout.w1_bytes > ts_view_.parts[0].bytes ||
                 layout.expert_bytes - layout.w2_offset > ts_view_.parts[1].bytes))
                throw std::invalid_argument("flash_fast_cuda: rot-lut payload exceeds TierStream part");
            layouts.at(std::size_t(ts_bank_->gated_layer(slot))) = layout;
        }
        set_rot_lut_ts_bits(widest);
        ts_layouts_ = std::move(layouts);
    }
    void set_rot_lut_ts_bits(unsigned bits) {
        destroy_decode_graph();
        if (bits == 0U) {
            ts_layouts_.clear();
            rot_lut_ts_bits_ = 0U;
            ts_layout_ = TsExpertLayout{};
            return;
        }
        const auto layout = rot_lut_layout(bits);
        if (ts_bank_) {
            const std::uint64_t unit_b = (ts_view_.n_parts >= 2U)
                ? (std::uint64_t(ts_view_.parts[0].bytes) + std::uint64_t(ts_view_.parts[1].bytes))
                : std::uint64_t(ts_view_.parts[0].stride);
            if (unit_b != 0 && unit_b != layout.expert_bytes)
                throw std::invalid_argument("flash_fast_cuda: TierStream expert unit size does not match rot-lut byte_summary");
        }
        ts_layouts_.clear();
        rot_lut_ts_bits_ = bits;
        ts_layout_ = layout;
        constexpr unsigned kMaxRotLutT = 4U;
        constexpr unsigned kMaxRotLutSlots = kMaxRotLutT * kTopK;
        d_rlut_z_codes_.ensure(std::size_t(kMaxRotLutT) * kLatent);
        d_rlut_z_steps_.ensure(std::size_t(kMaxRotLutT) * rot_lut_ts::kW1Groups);
        d_rlut_h_codes_.ensure(std::size_t(kMaxRotLutSlots) * kHidden);
        d_rlut_h_steps_.ensure(std::size_t(kMaxRotLutSlots) * rot_lut_ts::kW2Groups);
        d_act_slots_.ensure(std::size_t(kMaxRotLutSlots) * kHidden);
        std::cerr << "flash_fast_cuda: enabled TierStream " << rot_lut::bits_name(static_cast<rot_lut::Bits>(bits))
                  << " (expert=" << ts_layout_.expert_bytes << " B, w1=" << ts_layout_.w1_bytes
                  << " B, w2_off=" << ts_layout_.w2_offset << " B)\n";
    }
    void set_tierstream_bank(gpu::GatedBank *bank, unsigned max_rows = 4U) {
        destroy_decode_graph();
        if (!ts_layouts_.empty()) set_rot_lut_ts_bits(0U);
        ts_bank_ = bank;
        ts_max_rows_ = std::clamp(max_rows, 1U, kMaxVerifyGraphBm);
        if (bank) {
            (void)bank->set_single_pass_tokens(ts_1pass_enabled_);
            gpu::checked(ts_dg_get_device_view(bank->context(), &ts_view_));
            if (rot_lut_ts_bits_ == 0U) {
                const std::uint64_t unit_b = (ts_view_.n_parts >= 2U)
                    ? (std::uint64_t(ts_view_.parts[0].bytes) + std::uint64_t(ts_view_.parts[1].bytes))
                    : std::uint64_t(ts_view_.parts[0].stride);
                for (const rot_lut::Bits b : {rot_lut::Bits::b225, rot_lut::Bits::b275, rot_lut::Bits::b325}) {
                    if (unit_b == rot_lut::byte_summary(b, 1U, kHidden, kLatent, 1U).layer_bytes) {
                        set_rot_lut_ts_bits(static_cast<unsigned>(b));
                        break;
                    }
                }
            }
        }
    }
    void configure_pf_mxf8() {
        pf_mxf8_enabled_ = false;
        if (!strix::envcfg::strict_flag("STRIX_F422_PF_MXF8", false)) return;
        const bool planar = ts_bank_ && !rot_lut_ts_bits_;
        int device = 0, major = 0, minor = 0, native = 0;
        if (planar) {
            // The incumbent planar kernels also address both matrices through part zero.
            if (ts_view_.n_parts != 1U || !ts_view_.parts[0].base ||
                reinterpret_cast<std::uintptr_t>(ts_view_.parts[0].base) % 16U ||
                ts_view_.parts[0].stride < kExpertBytes || ts_view_.parts[0].stride % 16U)
                throw std::runtime_error("STRIX_F422_PF_MXF8: invalid planar expert slot");
            gpu::check(cudaGetDevice(&device));
            gpu::check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
            gpu::check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
            if (major == 12 && minor == 0)
                gpu::check(cudaMemcpyFromSymbol(&native, mxf8_native_image, sizeof(native)));
        }
        if (const char *why = mxf8::fallback(planar, major, minor, native != 0)) {
            std::cerr << "flash_fast_cuda: STRIX_F422_PF_MXF8=1 effective=0 fallback=incumbent reason="
                      << why << "\n";
            return;
        }
        pf_mxf8_enabled_ = true;
        std::cerr << "flash_fast_cuda: STRIX_F422_PF_MXF8=1 effective=1 experimental sm_120a"
                     " expert_rows=9.." << mxf8::max_rows << " otherwise=incumbent\n";
    }
    void set_hint_prior_recorder(tier::HintPriorRecorder *recorder) noexcept {
        hint_prior_recorder_ = recorder;
    }
#endif

    void reset_prof() {
        prof_ts_wait_s_ = prof_moe_gpu_s_ = prof_dense_s_ = 0.0;
        prof_ts_release_s_ = prof_ts_loop_pf_s_ = 0.0;
        prof_emb_s_ = prof_gdp_s_ = prof_dsa_s_ = 0.0;
        prof_ffn_s_ = prof_moe_proj_s_ = prof_moe_host_s_ = 0.0;
        prof_mh_sync_s_ = prof_mh_bucket_s_ = prof_mh_h2d_s_ = prof_mh_pf_s_ = 0.0;
        prof_prefetch_calls_ = prof_prefetch_units_ = 0;
    }
    void print_prof(const char *tag) const {
        const std::size_t kv_bpt = std::size_t(dsa_layers_) * (2U * kDsaDim + 4U * 4U + kDsaIdxDim + 4U);
        std::cerr << "prof[" << tag << "] ts_wait=" << prof_ts_wait_s_
                  << "s rel=" << prof_ts_release_s_
                  << "s loop_pf=" << prof_ts_loop_pf_s_
                  << "s moe_gpu=" << prof_moe_gpu_s_
                  << "s moe_sync=" << prof_moe_host_s_
                  << "s (sync=" << prof_mh_sync_s_
                  << "s bkt=" << prof_mh_bucket_s_
                  << "s h2d=" << prof_mh_h2d_s_
                  << "s pf=" << prof_mh_pf_s_
                  << "s) dense=" << prof_dense_s_
                  << "s (emb=" << prof_emb_s_
                  << "s gdp=" << prof_gdp_s_
                  << "s dsa=" << prof_dsa_s_
                  << "s ffn=" << prof_ffn_s_
                  << "s moe_proj=" << prof_moe_proj_s_
                  << "s) prefetch=" << prof_prefetch_calls_
                  << "(" << prof_prefetch_units_ << ")"
                  << " fmt=" << (dense_iu4_ ? "iu4" : "bf16") << "/" << (head_iu4_ ? "iu4" : "bf16")
                  << " dsa_layers=" << dsa_layers_
                  << " kv_bpt=" << kv_bpt << "\n";
    }
    void sync() const { gpu::check(cudaStreamSynchronize(stream_)); }
    // Upper-bound device bytes allocated by ensure_scratch(T) and lazy prefill temporaries
    // so TierStream VRAM sizing reserves prefill scratch up front (prevents OOM at 4096/8192).
    std::size_t prefill_scratch_bytes(unsigned T, bool has_rot_lut = false) const noexcept {
        if (T == 0U) return 0U;
        const std::size_t t = std::size_t(T);
        const std::size_t act_rows = std::size_t(std::max(T, kMaxVerifyGraphBm * kTopK));
        // float buffers in ensure_scratch(T)
        const std::size_t f32_elems =
            t * kD +                              // d_emb_
            t * 3U * kD +                         // d_lanes_
            t * kD +                              // d_x_
            t * kD +                              // d_shortcut_
            t * kD +                              // d_y_
            t * 8192U +                           // d_q_
            t * kGdpHeads * kGdpKw +              // d_k_
            t * kGdpHeads * kGdpVw +              // d_v_
            t * kGdpHeads * kGdpW +               // d_qkv_
            t * kGdpHeads * kGdpR +               // d_beta_
            t * kGdpHeads +                       // d_decay_
            t * kGdpHeads * kGdpV +               // d_ogate_
            t * kGdpHeads * kGdpV +               // d_gout_
            t * kDsaIdxDim +                      // d_ik_
            t * kDsaIdxHeads * kDsaIdxDim +       // d_iq_raw_
            t * kDsaIdxHeads * kDsaIdxDim +       // d_iq_
            t * kDsaIdxHeads +                    // d_iw_
            t * 8192U +                           // d_att_out_
            t * 22528U +                          // d_ffn_h_
            t * kLatent +                         // d_z_
            t * kExperts +                        // d_logits_
            t * kLatent +                         // d_mixed_
            t * kLatent +                         // d_up_norm_
            t * kHidden +                         // d_sh_h_
            t * kD +                              // d_sh_out_
            t * kTopK +                           // d_wts_
            act_rows * kHidden +                  // d_act_slots_
            t * kTopK * kLatent +                 // d_y_slots_
            t * kD;                               // d_h_final_
        // unsigned buffers in ensure_scratch(T)
        const std::size_t u32_elems =
            1U +                                  // d_dsa_pos_
            t * kTopK +                           // d_route_ids_
            t * kTopK +                           // d_row_idx_
            t * kTopK;                            // d_slot_idx_
        // uint16_t / __nv_bfloat16 buffers in ensure_scratch(T)
        const std::size_t u16_elems =
            t * kD +                              // d_emb_bf16_
            t * 22528U;                           // d_x_bf16_
        std::size_t bytes =
            f32_elems * sizeof(float) +
            u32_elems * sizeof(unsigned) +
            u16_elems * sizeof(__nv_bfloat16);
#ifdef STRIX_ROW_TIERSTREAM
        bytes += (kExperts / 32U) * sizeof(uint32_t);                                // d_res_mask_
        bytes += std::size_t(kMaxVerifyGraphBm * kTopK) * sizeof(VerifyExpertGroup); // d_verify_groups_
        // Lazy MoE prefill expert buffers (worst-case n_rows <= T)
        bytes += std::size_t(kHidden) * kLatent * sizeof(__nv_bfloat16);             // d_exp_w_bf16_
        bytes += t * kHidden * sizeof(__nv_bfloat16);                                // d_exp_x_bf16_ (also bounds mxf8 q+s)
        bytes += t * kHidden * sizeof(float);                                        // d_exp_y_f32_
        if (has_rot_lut) {
            const std::size_t rt = std::size_t(std::max(T, 4U));
            const std::size_t rslots = rt * kTopK;
            bytes += rt * kLatent;                                                   // d_rlut_z_codes_
            bytes += rt * rot_lut_ts::kW1Groups * sizeof(float);                     // d_rlut_z_steps_
            bytes += rslots * kHidden;                                               // d_rlut_h_codes_
            bytes += rslots * rot_lut_ts::kW2Groups * sizeof(float);                 // d_rlut_h_steps_
        }
#endif
        if (dsa_layers_ > 0U) {
            bytes += t * kDsaTop * sizeof(unsigned);                                 // d_idx_ids_
            if (T > 1U)
                bytes += (64ULL << 20);                                              // d_idx_scores_ (64 MiB tile)
        }
        // Lazy GDP tile buffer (run_gdp non-save_snaps)
        bytes += std::size_t(std::min(T, 256U)) * kGdpHeads * kGdpW * sizeof(float); // d_g_x_
        // Lazy dense IU4->BF16 dequant buffer (largest linear_proj matrix is g.wk: kGdpHeads*kGdpKw x kD)
        if (dense_iu4_)
            bytes += std::size_t(kGdpHeads) * kGdpKw * kD * sizeof(__nv_bfloat16);   // d_dense_w_bf16_
        return bytes;
    }

    double dense_gib() const { return double(dense_bytes_) / double(1ULL << 30); }
    double head_gib() const { return double(head_bytes_) / double(1ULL << 30); }
    bool has_mtp() const { return mtp_ != nullptr; }
    unsigned mtp_used() const { return mtp_ ? mtp_->dsa->used : 0U; }
    void set_mtp_used(unsigned u) { if (mtp_) mtp_->dsa->used = u; }
    void set_adaptive_mtp(bool enable, strix::spec::AdaptiveMtpConfig cfg = {}) {
        adaptive_mtp_enabled_ = enable;
        adaptive_mtp_planner_ = strix::spec::AdaptiveMtpPlanner(cfg);
    }
    bool adaptive_mtp_enabled() const { return adaptive_mtp_enabled_; }
    strix::spec::AdaptiveMtpPlanner &adaptive_mtp_planner() { return adaptive_mtp_planner_; }
    const strix::spec::AdaptiveMtpPlanner &adaptive_mtp_planner() const { return adaptive_mtp_planner_; }
    unsigned suggest_mtp_k(unsigned remaining_tokens,
                           unsigned hard_cap = strix::spec::kMaxAdaptiveMtpK) {
        if (!adaptive_mtp_enabled_ || !mtp_) {
            return remaining_tokens > 1U ? std::min({mtp_k_, hard_cap, remaining_tokens - 1U}) : 0U;
        }
        return adaptive_mtp_planner_.choose_k(remaining_tokens, std::min(mtp_k_, hard_cap));
    }
    void observe_mtp_round(unsigned drafted_k,
                           unsigned accepted,
                           double total_draft_ms = -1.0,
                           double verify_ms = -1.0,
                           double rollback_ms = -1.0) {
        if (!adaptive_mtp_enabled_) return;
        adaptive_mtp_planner_.observe_round(drafted_k, accepted, total_draft_ms, verify_ms, rollback_ms);
    }
    void warm_mtp_kv_from_ver_hidden(unsigned ver_row, unsigned pos) {
        if (!mtp_ || !mtp_->dsa) return;
        auto &d = *mtp_->dsa;
        if (pos >= cap_)
            throw std::runtime_error("MTP KV cache capacity exceeded");
        // Immediately after full acceptance, eager and graph verify both retain
        // the next token's BF16 row. The next draft overwrites it on stream_.
        const auto *accepted_emb = d_emb_bf16_.ptr + std::size_t(ver_row + 1U) * kD;
        init_lanes_bf16_batch_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(
            accepted_emb, d_lanes_.ptr, kD, 1U);
        do_norm(d_lanes_.ptr, d_eh_e_.ptr, mtp_->norm_e, nullptr, kD, 1U, 1e-5f);
        do_norm(hidden_ptr(ver_row), d_eh_h_.ptr, mtp_->norm_h, nullptr, kD, 1U, 1e-5f);
        concat_eh_batch_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(
            d_eh_e_.ptr, d_eh_h_.ptr, d_eh_cat_.ptr, kD, 1U);
        linear_proj(mtp_->eh_linear, d_eh_cat_.ptr, d_lanes_.ptr, 1U);
        do_norm(d_lanes_.ptr, d_x_.ptr, mtp_->attn_norm, nullptr, kD, 1U, 1e-5f);
        linear_proj(d.wk, d_x_.ptr, d_k_.ptr, 1U);
        linear_proj(d.wv, d_x_.ptr, d_v_.ptr, 1U);
        if (d.plain.count != 0) {
            dsa_append_kv_plain_kernel<<<(kDsaDim + 255U) / 256U, 256, 0, stream_>>>(
                d_k_.ptr, d_v_.ptr, d.plain.ptr, pos, 1U);
        } else {
            linear_proj(d.idx_wk, d_x_.ptr, d_ik_.ptr, 1U);
            do_norm(d_ik_.ptr, d_ik_.ptr, d.idx_k_norm_w, &d.idx_k_norm_b, kDsaIdxDim, 1U, 1e-6f);
            dsa_append_kv_e4m3_kernel<<<1U, 32, 0, stream_>>>(
                d_k_.ptr, d_v_.ptr, d_ik_.ptr,
                d.kv.ptr, d.kv_scales.ptr, d.idx_keys.ptr, d.idx_scales.ptr,
                pos, 1U);
        }
        d.used = pos + 1U;
    }
    const float *hidden_ptr(unsigned row) const { return d_h_final_.ptr + std::size_t(row) * kD; }
    const float *hidden_ptr() const { return d_h_final_.ptr + std::size_t(last_row_) * kD; }
    float *mtp_h_ptr(unsigned i) { return d_mtp_h_[i].ptr; }

    // Optional embedding-row splice for multimodal prefill (empty on text-only runs).
    struct EmbedOverride {
        std::size_t prompt_pos = 0;  // 0-based prompt token index for row 0
        std::uint32_t rows = 0;
        const std::uint16_t *bf16 = nullptr;  // [rows][kD], must stay valid until prefill completes
    };
    void set_embed_override(std::vector<EmbedOverride> overrides) {
        embed_overrides_.clear();
        embed_overrides_.reserve(overrides.size());
        for (const auto &ov : overrides)
            embed_overrides_.push_back({ov.prompt_pos, ov.rows, ov.bf16});
    }
    void reset_embed_cursor() noexcept { embed_cursor_ = 0; }
    void clear_embed_overrides() noexcept {
        embed_overrides_.clear();
        embed_cursor_ = 0;
    }

    void forward_prefill_chunk(std::span<const unsigned> ids) {
        if (!pf_phase_log_enabled_) {
            forward_rows(ids, false);
            return;
        }
        pf_phase_.reset_chunk();
        pf_phase_active_ = true;
        const auto tc0 = std::chrono::steady_clock::now();
        struct PhaseGuard {
            bool &active;
            ~PhaseGuard() { active = false; }
        } guard{pf_phase_active_};
        forward_rows(ids, false);
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tc0).count();
        const double summed_ms = pf_phase_.scratch_ms + pf_phase_.emb_ms + pf_phase_.attn_ms +
                                 pf_phase_.dense_router_ms + pf_phase_.moe_route_ms +
                                 pf_phase_.ts_hold_wait_ms + pf_phase_.ts_rel_ms +
                                 pf_phase_.moe_gpu_ms + pf_phase_.moe_reduce_ms;
        const double other_ms = total_ms - summed_ms;
        std::cerr << "[pf_phase] chunk=" << pf_phase_.chunk_idx++
                  << " T=" << ids.size()
                  << " scratch_realloc=" << pf_phase_.scratch_realloc
                  << " scratch=" << pf_phase_.scratch_ms
                  << " emb=" << pf_phase_.emb_ms
                  << " attn=" << pf_phase_.attn_ms
                  << " dense_router=" << pf_phase_.dense_router_ms
                  << " moe_route=" << pf_phase_.moe_route_ms
                  << " ts_hold_wait=" << pf_phase_.ts_hold_wait_ms
                  << " ts_rel=" << pf_phase_.ts_rel_ms
                  << " moe_gpu=" << pf_phase_.moe_gpu_ms
                  << " (hits_sync=" << pf_phase_.hits_sync_ms
                  << " hits_only_layers=" << pf_phase_.hits_only_layers
                  << " miss_layers=" << pf_phase_.miss_layers
                  << ") moe_reduce=" << pf_phase_.moe_reduce_ms
                  << " other=" << other_ms
                  << " total_chunk_ms=" << total_ms
                  << "\n";
    }

    bool cuda_graphs_enabled() const { return cuda_graphs_enabled_; }
    std::uint64_t graphs_captured() const { return graphs_captured_; }
    std::uint64_t graphs_replayed() const { return graphs_replayed_; }

    unsigned forward_token_and_select(unsigned id) {
#ifdef STRIX_ROW_TIERSTREAM
        const bool has_ts_bank = (ts_bank_ != nullptr);
        const bool use_ts_1pass = (has_ts_bank && ts_1pass_enabled_);
#else
        constexpr bool has_ts_bank = false;
        constexpr bool use_ts_1pass = false;
#endif
        const char *inelig_reason = nullptr;
        bool can_graph = cuda_graphs_enabled_;
#ifdef STRIX_ROW_TIERSTREAM
        if (can_graph && hint_prior_recorder_ != nullptr) {
            can_graph = false;
            inelig_reason = "hint-prior capture active";
        }
#endif
        if (can_graph && has_ts_bank && !use_ts_1pass) {
            can_graph = false;
            inelig_reason = "STRIX_F422_TS_1PASS is disabled";
        }
        if (can_graph && !graph_warmup_done_) {
            graph_warmup_done_ = true;
            forward_token(id);
            return select_next();
        }
        unsigned dsa_pos = 0U;
        bool has_dsa = false;
#ifdef STRIX_ROW_TIERSTREAM
        unsigned ts_trunk_moe = 0U;
#endif
        if (can_graph) {
            for (const auto &L : layers_) {
                if (L.kind == 'E') continue;
                if (L.has_moe) {
                    if (ragged_ && ragged_->is_compacted(L.moe->slot)) {
                        can_graph = false;
                        inelig_reason = "compacted ragged MoE layer present";
                        break;
                    }
#ifdef STRIX_ROW_TIERSTREAM
                    if (ts_bank_ && L.moe->slot >= ts_slot_offset_) ++ts_trunk_moe;
                    else {
                        can_graph = false;
                        inelig_reason = "MoE layer is not backed by TierStream";
                        break;
                    }
#else
                    can_graph = false;
                    inelig_reason = "TierStream disabled at build time for MoE layer";
                    break;
#endif
                }
                if (L.dsa) {
                    if (L.dsa->plain.count != 0) {
                        can_graph = false;
                        inelig_reason = "plain (non-E4M3) DSA KV cache present";
                        break;
                    }
                    if (!has_dsa) { dsa_pos = L.dsa->used; has_dsa = true; }
                    else if (L.dsa->used != dsa_pos) {
                        can_graph = false;
                        inelig_reason = "DSA layers have mismatched KV positions";
                        break;
                    }
                }
            }
        }
        if (!can_graph) {
            if (cuda_graphs_enabled_ && inelig_reason && !graph_inelig_logged_) {
                graph_inelig_logged_ = true;
                std::cerr << "[flash-cuda] CUDA Graphs ineligible (" << inelig_reason << "); staying eager\n";
            }
            forward_token(id);
            return select_next();
        }
        if (has_dsa && dsa_pos + 1U > cap_)
            throw std::runtime_error("DSA KV cache capacity exceeded");
        const unsigned n_end = dsa_pos + 1U;
        const int mode = (n_end <= kDsaTop) ? 0 : 1;
        const unsigned dsa_cap = (mode == 0) ? kDsaTop : std::min(cap_, (n_end + 1023U) & ~1023U);

        ensure_scratch(1U);
        last_row_ = 0U;

        const bool need_capture = (decode_graph_exec_ == nullptr) ||
                                  (mode != graph_mode_) ||
                                  (dsa_cap != graph_dsa_cap_);
        if (need_capture) {
            destroy_ar_graph();
            if (mode == 1 && dsa_cap > d_idx_scores_.count) {
                destroy_verify_graphs();
                d_idx_scores_.ensure(dsa_cap);
            }
            gpu::check(cudaStreamSynchronize(stream_));
            bool capturing = false;
            const char *cause = nullptr;
            std::string detail;
            auto capture_body = [&]() {
                emit_decode_step_graph_body(1U, unsigned(mode), dsa_cap, use_ts_1pass);
            };
            cudaGraph_t graph = device::native::record_step_graph(
                stream_, capturing, capture_body, &cause, &detail);
            if (!graph) {
                std::cerr << "[flash-cuda] CUDA Graph capture failed ("
                          << (cause ? cause : "unknown")
                          << (detail.empty() ? "" : (": " + detail))
                          << "); falling back to eager\n";
                cuda_graphs_enabled_ = false;
                forward_token(id);
                return select_next();
            }
            const cudaError_t inst = device::native::instantiate_step_graph(&decode_graph_exec_, graph);
            (void)cudaGraphDestroy(graph);
            if (inst != cudaSuccess || !decode_graph_exec_) {
                decode_graph_exec_ = nullptr;
                std::cerr << "[flash-cuda] CUDA Graph instantiate failed ("
                          << cudaGetErrorString(inst) << "); falling back to eager\n";
                cuda_graphs_enabled_ = false;
                forward_token(id);
                return select_next();
            }
            graph_mode_ = mode;
            graph_dsa_cap_ = dsa_cap;
            ++graphs_captured_;
        }

        // Upload per-step inputs outside the graph using pinned host buffers (zero pageable staging).
        load_emb_t1_to_host(id);
        *h_dsa_pos_pin_.ptr = dsa_pos;
        d_emb_bf16_.upload(h_emb_bf16_pin_.ptr, kD, stream_);
        d_dsa_pos_.upload(h_dsa_pos_pin_.ptr, 1U, stream_);

#ifdef STRIX_ROW_TIERSTREAM
        struct TsHostPassGuard {
            gpu::GatedBank *bank = nullptr;
            bool committed = false;
            TsHostPassGuard() = default;
            TsHostPassGuard(const TsHostPassGuard &) = delete;
            TsHostPassGuard &operator=(const TsHostPassGuard &) = delete;
            ~TsHostPassGuard() {
                if (!committed && bank) bank->abort_pass_host();
            }
        } ts_host_guard{};
        if (use_ts_1pass && ts_trunk_moe > 0U) {
            ts_bank_->begin_pass_host(ts_trunk_moe);
            ts_host_guard.bank = ts_bank_;
        }
#endif
        gpu::check(cudaGraphLaunch(decode_graph_exec_, stream_));
        ++graphs_replayed_;
        gpu::check(cudaMemcpyAsync(h_pick_pin_.ptr, d_arg_out_.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        const unsigned pick = *h_pick_pin_.ptr;
#ifdef STRIX_ROW_TIERSTREAM
        if (use_ts_1pass && ts_trunk_moe > 0U) {
            ts_host_guard.committed = true;
            ts_bank_->end_pass_host();
        }
#endif
        for (auto &L : layers_)
            if (L.dsa)
                L.dsa->used += 1U;
        return pick;
    }

    void forward_token(unsigned id) {
        forward_rows(std::span<const unsigned>(&id, 1), false);
    }

    unsigned select_next() { return select_next(last_row_); }
    unsigned select_next(unsigned row) {
        launch_lm_head_argmax_t1(hidden_ptr(row));
        gpu::check(cudaMemcpyAsync(h_pick_pin_.ptr, d_arg_out_.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        return *h_pick_pin_.ptr;
    }

    unsigned draft_next(const float *h_prev, unsigned tok_in, float *h_out) {
        ensure_scratch(1U);
        load_emb_t1_to_host(tok_in);
        d_emb_bf16_.upload(h_emb_bf16_pin_.ptr, kD, stream_);
        init_lanes_bf16_batch_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(
            d_emb_bf16_.ptr, d_lanes_.ptr, kD, 1U);
        do_norm(d_lanes_.ptr, d_eh_e_.ptr, mtp_->norm_e, nullptr, kD, 1U, 1e-5f);
        do_norm(h_prev, d_eh_h_.ptr, mtp_->norm_h, nullptr, kD, 1U, 1e-5f);
        concat_eh_batch_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(
            d_eh_e_.ptr, d_eh_h_.ptr, d_eh_cat_.ptr, kD, 1U);
        linear_proj(mtp_->eh_linear, d_eh_cat_.ptr, d_lanes_.ptr, 1U);
        // Attention
        do_norm(d_lanes_.ptr, d_x_.ptr, mtp_->attn_norm, nullptr, kD, 1U, 1e-5f);
        run_dsa(*mtp_->dsa, 1U);
        add_inplace_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_.ptr, d_y_.ptr, kD);
        // MoE (use 1-pass single-layer TierStream pass to eliminate 2 legacy stream syncs)
        do_norm(d_lanes_.ptr, d_x_.ptr, mtp_->ffn_norm, nullptr, kD, 1U, 1e-5f);
#ifdef STRIX_ROW_TIERSTREAM
        struct DraftTsGuard {
            gpu::GatedBank *bank = nullptr;
            cudaStream_t stream = nullptr;
            bool *flag = nullptr;
            bool committed = false;
            ~DraftTsGuard() {
                if (!committed && bank && flag && *flag) {
                    *flag = false;
                    bank->abort_pass(stream);
                }
            }
        } draft_ts_guard{};
        if (ts_bank_ && ts_1pass_enabled_ && mtp_->moe->slot >= ts_slot_offset_ &&
            !(ragged_ && ragged_->is_compacted(mtp_->moe->slot))) {
            ts_bank_->begin_layer_pass(stream_, mtp_->moe->slot - ts_slot_offset_, 1U);
            ts_1pass_open_ = true;
            draft_ts_guard.bank = ts_bank_;
            draft_ts_guard.stream = stream_;
            draft_ts_guard.flag = &ts_1pass_open_;
        }
#endif
        run_moe(*mtp_->moe, d_x_.ptr, 1U);
#ifdef STRIX_ROW_TIERSTREAM
        if (ts_1pass_open_) {
            draft_ts_guard.committed = true;
            ts_1pass_open_ = false;
            ts_bank_->end_pass(stream_);
        }
#endif
        add_inplace_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_.ptr, d_y_.ptr, kD);
        do_norm(d_lanes_.ptr, h_out, mtp_->norm_out, nullptr, kD, 1U, 1e-5f);
        launch_lm_head_argmax_t1(h_out);
        gpu::check(cudaMemcpyAsync(h_pick_pin_.ptr, d_arg_out_.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        return *h_pick_pin_.ptr;
    }

    std::vector<unsigned> verify_batch(std::span<const unsigned> ids) {
        const unsigned BM = unsigned(ids.size());
        std::vector<unsigned> picks(BM);
        if (BM == 0U) return picks;
        if (BM == 1U) {
            picks[0] = cuda_graphs_enabled_ ? forward_token_and_select(ids[0]) : (forward_token(ids[0]), select_next(0U));
            return picks;
        }

        // Opt-in CUDA Graph path for MTP verify (BM in 2..4, TierStream host pass outside graph).
#ifdef STRIX_ROW_TIERSTREAM
        const bool has_ts_bank = (ts_bank_ != nullptr);
        const bool use_ts_1pass = (has_ts_bank && ts_1pass_enabled_);
#else
        constexpr bool has_ts_bank = false;
        constexpr bool use_ts_1pass = false;
#endif
        bool can_graph = cuda_graphs_enabled_ && BM <= 4U && (!has_ts_bank || use_ts_1pass);
#ifdef STRIX_ROW_TIERSTREAM
        if (can_graph && hint_prior_recorder_ != nullptr) can_graph = false;
#endif
        unsigned dsa_pos = 0U;
        bool has_dsa = false;
#ifdef STRIX_ROW_TIERSTREAM
        unsigned ts_trunk_moe = 0U;
#endif
        if (can_graph) {
            for (const auto &L : layers_) {
                if (L.kind == 'E') continue;
                if (L.has_moe) {
                    if (ragged_ && ragged_->is_compacted(L.moe->slot)) { can_graph = false; break; }
#ifdef STRIX_ROW_TIERSTREAM
                    if (ts_bank_ && L.moe->slot >= ts_slot_offset_) ++ts_trunk_moe;
                    else { can_graph = false; break; }
#else
                    can_graph = false; break;
#endif
                }
                if (L.dsa) {
                    if (L.dsa->plain.count != 0) { can_graph = false; break; }
                    if (!has_dsa) { dsa_pos = L.dsa->used; has_dsa = true; }
                    else if (L.dsa->used != dsa_pos) { can_graph = false; break; }
                }
            }
            if (can_graph && has_dsa) {
                if (dsa_pos + BM > cap_)
                    throw std::runtime_error("DSA KV cache capacity exceeded");
                // Stay eager on the single window straddling the 2048-token causal->selected boundary.
                if (dsa_pos < kDsaTop && dsa_pos + BM > kDsaTop)
                    can_graph = false;
            }
        }
        if (can_graph) {
            const unsigned n_end = dsa_pos + BM;
            const int mode = (n_end <= kDsaTop) ? 0 : 1;
            const unsigned dsa_cap = (mode == 0) ? kDsaTop : std::min(cap_, (n_end + 1023U) & ~1023U);
            ensure_scratch(BM);
            last_row_ = BM - 1U;
            auto &vslot = verify_graphs_[BM];
            const bool need_capture = (vslot.exec == nullptr) ||
                                      (mode != vslot.mode) ||
                                      (dsa_cap != vslot.dsa_cap);
            if (need_capture) {
                if (vslot.exec) {
                    (void)cudaGraphExecDestroy(vslot.exec);
                    vslot.exec = nullptr;
                }
                vslot.mode = -1;
                vslot.dsa_cap = 0U;
                if (mode == 1) {
                    const std::size_t need_scores = std::size_t(BM) * dsa_cap;
                    if (need_scores > d_idx_scores_.count) {
                        destroy_ar_graph();
                        destroy_verify_graphs();
                        d_idx_scores_.ensure(need_scores);
                    }
                }
                gpu::check(cudaStreamSynchronize(stream_));
                bool capturing = false;
                const char *cause = nullptr;
                std::string detail;
                auto capture_body = [&]() {
                    emit_decode_step_graph_body(BM, unsigned(mode), dsa_cap, use_ts_1pass);
                };
                cudaGraph_t graph = device::native::record_step_graph(
                    stream_, capturing, capture_body, &cause, &detail);
                if (!graph) {
                    can_graph = false;
                } else {
                    const cudaError_t inst = device::native::instantiate_step_graph(&vslot.exec, graph);
                    (void)cudaGraphDestroy(graph);
                    if (inst != cudaSuccess || !vslot.exec) {
                        vslot.exec = nullptr;
                        can_graph = false;
                    } else {
                        vslot.mode = mode;
                        vslot.dsa_cap = dsa_cap;
                        ++graphs_captured_;
                    }
                }
            }
            if (can_graph) {
                h_emb_bf16_pin_.ensure(std::size_t(BM) * kD);
                const std::size_t row_bytes = std::size_t(kD) * sizeof(std::uint16_t);
                if (emb_mapped_) {
                    const auto *base = reinterpret_cast<const std::uint8_t *>(emb_map_.bytes.data());
                    for (unsigned t = 0; t < BM; ++t) {
                        if (ids[t] >= kVocab) throw std::out_of_range("tok_embeddings.weight");
                        std::memcpy(h_emb_bf16_pin_.ptr + std::size_t(t) * kD,
                                    base + std::size_t(ids[t]) * row_bytes, row_bytes);
                    }
                } else {
                    for (unsigned t = 0; t < BM; ++t) {
                        if (ids[t] >= kVocab) throw std::out_of_range("tok_embeddings.weight");
                        weight::Slice sl;
                        weight::check_read(weight::subslice(
                            emb_tensor_->payload, {std::uint64_t(ids[t]) * row_bytes, row_bytes}, sl));
                        weight::check_read(weight::read_slice(
                            sl, std::as_writable_bytes(std::span<std::uint16_t>(
                                    h_emb_bf16_pin_.ptr + std::size_t(t) * kD, kD))));
                    }
                }
                *h_dsa_pos_pin_.ptr = dsa_pos;
                d_emb_bf16_.upload(h_emb_bf16_pin_.ptr, std::size_t(BM) * kD, stream_);
                d_dsa_pos_.upload(h_dsa_pos_pin_.ptr, 1U, stream_);
#ifdef STRIX_ROW_TIERSTREAM
                struct TsHostPassGuard {
                    gpu::GatedBank *bank = nullptr;
                    bool committed = false;
                    ~TsHostPassGuard() { if (!committed && bank) bank->abort_pass_host(); }
                } ts_host_guard{};
                if (use_ts_1pass && ts_trunk_moe > 0U) {
                    ts_bank_->begin_pass_host(ts_trunk_moe, BM);
                    ts_host_guard.bank = ts_bank_;
                }
#endif
                gpu::check(cudaGraphLaunch(vslot.exec, stream_));
                ++graphs_replayed_;
                h_pick_pin_.ensure(BM);
                gpu::check(cudaMemcpyAsync(h_pick_pin_.ptr, d_arg_out_.ptr,
                                           std::size_t(BM) * sizeof(unsigned),
                                           cudaMemcpyDeviceToHost, stream_));
                gpu::check(cudaStreamSynchronize(stream_));
#ifdef STRIX_ROW_TIERSTREAM
                if (use_ts_1pass && ts_trunk_moe > 0U) {
                    ts_host_guard.committed = true;
                    ts_bank_->end_pass_host();
                }
#endif
                for (auto &L : layers_)
                    if (L.dsa)
                        L.dsa->used += BM;
                std::memcpy(picks.data(), h_pick_pin_.ptr, std::size_t(BM) * sizeof(unsigned));
                return picks;
            }
        }

        forward_rows(ids, BM > 1U);
        const unsigned n_blocks = lm_head_ctas();
        constexpr unsigned kMaxHeadBatch = 4U;
        for (unsigned base = 0; base < BM; base += kMaxHeadBatch) {
            const unsigned chunk = std::min(kMaxHeadBatch, BM - base);
            d_arg_val_.ensure(std::size_t(chunk) * n_blocks);
            d_arg_idx_.ensure(std::size_t(chunk) * n_blocks);
            d_arg_out_.ensure(chunk);
            launch_lm_head_argmax_batch(hidden_ptr(base), chunk);
            h_pick_pin_.ensure(chunk);
            gpu::check(cudaMemcpyAsync(h_pick_pin_.ptr, d_arg_out_.ptr,
                                       std::size_t(chunk) * sizeof(unsigned),
                                       cudaMemcpyDeviceToHost, stream_));
            gpu::check(cudaStreamSynchronize(stream_));
            std::memcpy(picks.data() + base, h_pick_pin_.ptr, std::size_t(chunk) * sizeof(unsigned));
        }
        return picks;
    }

    void rollback_verify(unsigned kept, unsigned total) {
        if (!kept || kept >= total) return;
        const std::size_t mem_n = std::size_t(kGdpHeads) * kGdpV * kGdpK;
        const std::size_t hist_n = std::size_t(kGdpHeads) * kGdpW * kGdpTap;
        for (auto &L : layers_) {
            if (L.gdp) {
                gpu::check(cudaMemcpyAsync(L.gdp->memory.ptr,
                                           L.gdp->snap_mem.ptr + std::size_t(kept - 1U) * mem_n,
                                           mem_n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                gpu::check(cudaMemcpyAsync(L.gdp->history.ptr,
                                           L.gdp->snap_hist.ptr + std::size_t(kept - 1U) * hist_n,
                                           hist_n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
            if (L.dsa)
                L.dsa->used -= (total - kept);
        }
        // Subsequent state reads are ordered on stream_ (including digest copies).
        last_row_ = kept - 1U;
    }

    std::uint64_t hidden_digest() { return hidden_digest(last_row_); }
    std::uint64_t hidden_digest(unsigned row) {
        std::vector<float> h(kD);
        gpu::check(cudaMemcpyAsync(h.data(), hidden_ptr(row), kD * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        std::uint64_t dig = 14695981039346656037ULL;
        for (auto byte : std::as_bytes(std::span<const float>(h)))
            dig = (dig ^ std::uint64_t(byte)) * 1099511628211ULL;
        return dig;
    }

    std::size_t total_dense_bytes() const { return dense_bytes_ + head_bytes_; }
};

} // namespace strix::nemochonk::flash_fast_cuda
#endif // !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
