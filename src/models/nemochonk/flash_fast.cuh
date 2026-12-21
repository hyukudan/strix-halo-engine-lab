#pragma once
// GPU-resident HIP fast path for NemoChonk-Flash-422B (92 layers + 36 MoE blocks)
// on 2x Strix Halo (gfx1151, ROCm 10.1, EP2 over usb4auto).
//
// Keeps all activations 100% GPU-resident across all 92 layers with zero
// per-op std::vector<float> host<->device bounce:
//   - Dense trunk + shared_experts + output.weight resident in Q8_0_SOA (~16.5 GiB)
//     or BF16 (~30.5 GiB) via --dense-fmt q8_0|bf16.
//   - Routed experts (256/rank in EP2):
//       * moe-00..ragged_layers-1: lossless ragged dead-neuron compaction (-16 GiB/rank)
//       * moe-ragged_layers..35:   resident planar MXFP4+E8M0 with Wave32 NT uint4 kernels
//   - EP2 exchange: 1 round of 6 KiB FP32 partial-latent sum per MoE layer (36 rounds/tok)
//     over dist::Transport (usb4auto) with Lockstep + route FNV-1a verification.
#ifdef __HIPCC__

#include "gguf_nano_adapter.cuh"
#include "nemochonk/reference.hpp"
#include "ragged_bank.cuh"
#include "strix/exec/gpu_rows.cuh"
#include "strix/weight/reference_checkpoint.hpp"
#ifdef STRIX_ROW_EP2
#include "strix/dist/communicator.hpp"
#include "strix/dist/frame_checksum.hpp"
#include "strix/dist/transport.hpp"
#include "strix/pair/lockstep.hpp"
#endif

#ifdef STRIX_NANO_USE_HIPBLAS
#include <hipblas/hipblas.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <hip/hip_runtime.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <vector>

namespace strix::nemochonk::flash_fast {

namespace gpu = exec::gpu_rows;
namespace rc = moe::ragged;
namespace sf = weight::scalar_float;

static constexpr unsigned kD = strix::nemochonk::D;          // 5632
static constexpr unsigned kLatent = 1536;
static constexpr unsigned kHidden = 7168;
static constexpr unsigned kExperts = 512;
static constexpr unsigned kTopK = 10;
static constexpr unsigned kVocab = 262144;
static constexpr float kRoutedScale = 3.16f;
static constexpr float kClamp = 16.0f;

// ---------------------------------------------------------------------------
// Dense weight handle: BF16, in-memory 16B-aligned SoA Q8_0, or SoA IU4 g64
// ---------------------------------------------------------------------------
enum class DenseFormat : std::uint8_t { BF16 = 0, Q8_0 = 1, IU4 = 2 };

inline DenseFormat parse_dense_format(const std::string &s) {
    if (s == "bf16" || s == "BF16") return DenseFormat::BF16;
    if (s == "q8_0" || s == "Q8_0" || s == "q8") return DenseFormat::Q8_0;
    if (s == "iu4" || s == "IU4" || s == "q4") return DenseFormat::IU4;
    throw std::invalid_argument("invalid --dense-fmt (expected bf16|q8_0|iu4): " + s);
}

inline const char *dense_format_name(DenseFormat f) {
    switch (f) {
    case DenseFormat::IU4: return "iu4";
    case DenseFormat::Q8_0: return "q8_0";
    default: return "bf16";
    }
}

inline DenseFormat parse_head_format(const std::string &s, DenseFormat fallback) {
    if (s.empty() || s == "auto" || s == "AUTO") return fallback;
    if (s == "bf16" || s == "BF16") return DenseFormat::BF16;
    if (s == "q8_0" || s == "Q8_0" || s == "q8") return DenseFormat::Q8_0;
    if (s == "iu4" || s == "IU4" || s == "q4") return DenseFormat::IU4;
    throw std::invalid_argument("invalid --head-fmt (expected auto|bf16|q8_0|iu4): " + s);
}

struct DenseMat {
    std::uint8_t *ptr = nullptr;
    std::uint64_t bytes = 0;
    unsigned rows = 0;
    unsigned cols = 0;
    DenseFormat fmt = DenseFormat::Q8_0;

    DenseMat() = default;
    DenseMat(const DenseMat &) = delete;
    DenseMat &operator=(const DenseMat &) = delete;
    DenseMat(DenseMat &&o) noexcept
        : ptr(o.ptr), bytes(o.bytes), rows(o.rows), cols(o.cols), fmt(o.fmt) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DenseMat &operator=(DenseMat &&o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            bytes = o.bytes;
            rows = o.rows;
            cols = o.cols;
            fmt = o.fmt;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    ~DenseMat() { release(); }

    void release() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }
};

// ---------------------------------------------------------------------------
// Wide-residual coefficients passed by value (zero extra memory reads)
// ---------------------------------------------------------------------------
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
// Fast Wave32 NT BF16 GEMV (RPB=4 rows/block, uint4 = 8 BF16 elements/load)
// ---------------------------------------------------------------------------
template <int RPB = 4>
__global__ void matvec_bf16_nt_kernel(const std::uint16_t *__restrict__ W,
                                      const float *__restrict__ X,
                                      float *__restrict__ Y,
                                      unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const unsigned n8 = k >> 3;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
    float sum = 0.0f;
    for (unsigned j = lane; j < n8; j += 32U) {
        const uint4 wv = load_nt_u4(w4 + j);
        const float4 x0 = __ldg(reinterpret_cast<const float4 *>(X + (j << 3)));
        const float4 x1 = __ldg(reinterpret_cast<const float4 *>(X + (j << 3) + 4U));
        auto bf16_lo = [](std::uint32_t u) { return __uint_as_float(u << 16U); };
        auto bf16_hi = [](std::uint32_t u) { return __uint_as_float(u & 0xFFFF0000U); };
        sum = fmaf(bf16_lo(wv.x), x0.x, sum);
        sum = fmaf(bf16_hi(wv.x), x0.y, sum);
        sum = fmaf(bf16_lo(wv.y), x0.z, sum);
        sum = fmaf(bf16_hi(wv.y), x0.w, sum);
        sum = fmaf(bf16_lo(wv.z), x1.x, sum);
        sum = fmaf(bf16_hi(wv.z), x1.y, sum);
        sum = fmaf(bf16_lo(wv.w), x1.z, sum);
        sum = fmaf(bf16_hi(wv.w), x1.w, sum);
    }
    sum = gguf_nano::warp_sum32(sum);
    if (lane == 0)
        Y[r] = gguf_nano::apply_sq_clamp(sum, clamp);
}

// ---------------------------------------------------------------------------
// Single-pass LM head argmax (stage 1: per-block best, stage 2: final best)
// ---------------------------------------------------------------------------
template <int RPB = 4>
__global__ void lm_head_argmax_q8_0_soa_kernel(const std::uint8_t *__restrict__ W,
                                               const float *__restrict__ X,
                                               float *__restrict__ block_val,
                                               unsigned *__restrict__ block_idx,
                                               unsigned k, unsigned vocab) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    float best_v = -INFINITY;
    unsigned best_i = 0;
    if (r < vocab) {
        const unsigned n_blocks = k >> 5;
        const unsigned n16 = k >> 4;
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
        const std::uint16_t *sc =
            reinterpret_cast<const std::uint16_t *>(W + size_t(vocab) * k) + size_t(r) * n_blocks;
        float sum = 0.0f;
        for (unsigned j = lane; j < n16; j += 32U) {
            const uint4 wv = load_nt_u4(w4 + j);
            const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (j >> 1U)));
            const unsigned xb = j << 2U;
            float g = gguf_nano::dot_f4_f4(gguf_nano::decode_i8x4(wv.x), __ldg(reinterpret_cast<const float4 *>(X) + xb));
            g += gguf_nano::dot_f4_f4(gguf_nano::decode_i8x4(wv.y), __ldg(reinterpret_cast<const float4 *>(X) + xb + 1U));
            g += gguf_nano::dot_f4_f4(gguf_nano::decode_i8x4(wv.z), __ldg(reinterpret_cast<const float4 *>(X) + xb + 2U));
            g += gguf_nano::dot_f4_f4(gguf_nano::decode_i8x4(wv.w), __ldg(reinterpret_cast<const float4 *>(X) + xb + 3U));
            sum = fmaf(d, g, sum);
        }
        const float v = gguf_nano::warp_sum32(sum);
        if (lane == 0) {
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
#pragma unroll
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

template <int RPB = 4>
__global__ void lm_head_argmax_iu4_g64_soa_kernel(const std::uint8_t *__restrict__ W,
                                                  const float *__restrict__ X,
                                                  float *__restrict__ block_val,
                                                  unsigned *__restrict__ block_idx,
                                                  unsigned k, unsigned vocab) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    float best_v = -INFINITY;
    unsigned best_i = 0;
    if (r < vocab) {
        const unsigned n_groups = k >> 6;
        const unsigned n32 = k >> 5;
        const size_t packed_total = size_t(vocab) * (k >> 1U);
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
        const std::uint16_t *sc =
            reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
        const float4 *x4 = reinterpret_cast<const float4 *>(X);
        float sum = 0.0f;
        for (unsigned j = lane; j < n32; j += 32U) {
            const uint4 wv = load_nt_u4(w4 + j);
            const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (j >> 1U)));
            const unsigned xb = j << 3U;
            float g = 0.0f;
            auto acc_word = [&](std::uint32_t word, unsigned off) {
                float4 wa, wb;
                gguf_nano::decode_i4x8(word, wa, wb);
                g += gguf_nano::dot_f4_f4(wa, __ldg(x4 + off)) +
                     gguf_nano::dot_f4_f4(wb, __ldg(x4 + off + 1U));
            };
            acc_word(wv.x, xb);
            acc_word(wv.y, xb + 2U);
            acc_word(wv.z, xb + 4U);
            acc_word(wv.w, xb + 6U);
            sum = fmaf(d, g, sum);
        }
        const float v = gguf_nano::warp_sum32(sum);
        if (lane == 0) {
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
#pragma unroll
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

template <int RPB = 4>
__global__ void lm_head_argmax_bf16_kernel(const std::uint16_t *__restrict__ W,
                                           const float *__restrict__ X,
                                           float *__restrict__ block_val,
                                           unsigned *__restrict__ block_idx,
                                           unsigned k, unsigned vocab) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    float best_v = -INFINITY;
    unsigned best_i = 0;
    if (r < vocab) {
        const unsigned n8 = k >> 3;
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * k);
        float sum = 0.0f;
        for (unsigned j = lane; j < n8; j += 32U) {
            const uint4 wv = load_nt_u4(w4 + j);
            const float4 x0 = __ldg(reinterpret_cast<const float4 *>(X + (j << 3)));
            const float4 x1 = __ldg(reinterpret_cast<const float4 *>(X + (j << 3) + 4U));
            auto bf16_lo = [](std::uint32_t u) { return __uint_as_float(u << 16U); };
            auto bf16_hi = [](std::uint32_t u) { return __uint_as_float(u & 0xFFFF0000U); };
            sum = fmaf(bf16_lo(wv.x), x0.x, sum);
            sum = fmaf(bf16_hi(wv.x), x0.y, sum);
            sum = fmaf(bf16_lo(wv.y), x0.z, sum);
            sum = fmaf(bf16_hi(wv.y), x0.w, sum);
            sum = fmaf(bf16_lo(wv.z), x1.x, sum);
            sum = fmaf(bf16_hi(wv.z), x1.y, sum);
            sum = fmaf(bf16_lo(wv.w), x1.z, sum);
            sum = fmaf(bf16_hi(wv.w), x1.w, sum);
        }
        const float v = gguf_nano::warp_sum32(sum);
        if (lane == 0) {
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
#pragma unroll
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

__global__ void argmax_reduce_final_kernel(const float *__restrict__ vals,
                                           const unsigned *__restrict__ idxs,
                                           unsigned n,
                                           unsigned *__restrict__ out_id) {
    __shared__ float sv[256];
    __shared__ unsigned si[256];
    const unsigned t = threadIdx.x;
    float bv = -INFINITY;
    unsigned bi = UINT32_MAX;
    for (unsigned i = t; i < n; i += 256U) {
        const float v = vals[i];
        const unsigned idx = idxs[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        if (t < s) {
            if (sv[t + s] > sv[t] || (sv[t + s] == sv[t] && si[t + s] < si[t])) {
                sv[t] = sv[t + s];
                si[t] = si[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) *out_id = si[0];
}

// ---------------------------------------------------------------------------
// Fast GPU-resident residual, norm, scatter, and add kernels
// ---------------------------------------------------------------------------
// Fused wide_read + RMSNorm (cuts ~96 kernel launches per token across 92 layers!)
__global__ void wide_read_rms_norm_kernel(const float *__restrict__ lanes,
                                          ReadCoeff c,
                                          const float *__restrict__ gain,
                                          float *__restrict__ out,
                                          unsigned n, float eps) {
    __shared__ float work[256];
    const unsigned t = threadIdx.x;
    float ss = 0.0f;
    for (unsigned j = t; j < n; j += 256U) {
        const float v = c.w0 * lanes[j] + c.w1 * lanes[n + j] + c.w2 * lanes[2U * n + j];
        out[j] = v;
        ss = fmaf(v, v, ss);
    }
    work[t] = ss;
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        __syncthreads();
        if (t < s) work[t] += work[t + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = t; j < n; j += 256U)
        out[j] = out[j] * inv * gain[j];
}

__global__ void wide_read_kernel(const float *__restrict__ lanes,
                                 ReadCoeff c,
                                 float *__restrict__ out,
                                 unsigned d) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < d)
        out[j] = c.w0 * lanes[j] + c.w1 * lanes[d + j] + c.w2 * lanes[2U * d + j];
}

__global__ void wide_write_kernel(float *__restrict__ lanes,
                                  WriteCoeff c,
                                  const float *__restrict__ y,
                                  unsigned d) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < d) {
        const float u = y[j];
        lanes[j] = fmaf(c.r0, lanes[j], c.g0 * u);
        lanes[d + j] = fmaf(c.r1, lanes[d + j], c.g1 * u);
        lanes[2U * d + j] = fmaf(c.r2, lanes[2U * d + j], c.g2 * u);
    }
}

__global__ void rms_norm_out_kernel(const float *__restrict__ x,
                                    const float *__restrict__ gain,
                                    const float *__restrict__ bias,
                                    float *__restrict__ out,
                                    unsigned n, float eps) {
    __shared__ float work[256];
    const unsigned t = threadIdx.x;
    float mean = 0.0f;
    if (bias) {
        for (unsigned j = t; j < n; j += 256U) mean += x[j];
        work[t] = mean;
        for (unsigned s = 128U; s > 0; s >>= 1U) {
            __syncthreads();
            if (t < s) work[t] += work[t + s];
        }
        __syncthreads();
        mean = work[0] / float(n);
        __syncthreads();
    }
    float ss = 0.0f;
    for (unsigned j = t; j < n; j += 256U) {
        const float a = x[j] - mean;
        ss = fmaf(a, a, ss);
    }
    work[t] = ss;
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        __syncthreads();
        if (t < s) work[t] += work[t + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = t; j < n; j += 256U) {
        const float v = (x[j] - mean) * inv * gain[j];
        out[j] = bias ? (v + bias[j]) : v;
    }
}

__global__ void vec_add_kernel(float *__restrict__ dst, const float *__restrict__ src, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] += src[j];
}

__global__ void vec_add_into_kernel(float *__restrict__ dst,
                                    const float *__restrict__ a,
                                    const float *__restrict__ b,
                                    unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = a[j] + b[j];
}

__global__ void init_lanes_from_bf16_kernel(const std::uint16_t *__restrict__ emb_bf16,
                                            float *__restrict__ lanes,
                                            unsigned d) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < d) {
        const float v = __uint_as_float(unsigned(emb_bf16[j]) << 16U);
        lanes[j] = v;
        lanes[d + j] = v;
        lanes[2U * d + j] = v;
    }
}

// Pack q[40,128], k[40,384], v[40,192] into head-major qkv[40,704] on GPU.
__global__ void scatter_qkv_kernel(const float *__restrict__ q,
                                   const float *__restrict__ k,
                                   const float *__restrict__ v,
                                   float *__restrict__ qkv) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 40U * 704U) return;
    const unsigned h = idx / 704U;
    const unsigned c = idx - h * 704U;
    if (c < 128U) qkv[idx] = q[h * 128U + c];
    else if (c < 512U) qkv[idx] = k[h * 384U + (c - 128U)];
    else qkv[idx] = v[h * 192U + (c - 512U)];
}

// GPU-side E4M3 quantization for 128-element groups (KV cache / indexer keys)
__global__ void append_e4m3_kernel(const float *__restrict__ src,
                                   std::uint8_t *__restrict__ dst,
                                   float *__restrict__ scales,
                                   unsigned width) {
    const unsigned g = blockIdx.x;
    const unsigned base = g * 128U;
    const unsigned cnt = min(128U, width - base);
    const unsigned t = threadIdx.x;
    __shared__ float smax[128];
    smax[t] = (t < cnt) ? fabsf(src[base + t]) : 0.0f;
    __syncthreads();
    for (unsigned s = 64U; s > 0; s >>= 1U) {
        if (t < s) smax[t] = fmaxf(smax[t], smax[t + s]);
        __syncthreads();
    }
    const float peak = smax[0];
    const float scale = (peak == 0.0f) ? 1.0f : exp2f(ceilf(log2f(fmaxf(peak / 448.0f, 0x1p-126f))));
    if (t == 0) scales[g] = scale;
    if (t < cnt) dst[base + t] = sf::e4m3_encode(src[base + t] / scale);
}

// Fast attention kernel for n <= top (no index sort needed) OR indirect via ids[]
__global__ void selected_fast_kernel(const std::uint8_t *__restrict__ kv,
                                     const float *__restrict__ kv_scales,
                                     const unsigned *__restrict__ ids, // may be nullptr when linear [0..n)
                                     const float *__restrict__ q,
                                     float *__restrict__ out,
                                     unsigned n, unsigned d) {
    extern __shared__ float scores[];
    const unsigned j = threadIdx.x;
    const unsigned h = blockIdx.x;
    const unsigned groups = (d + 127U) / 128U;
    const float inv_sqrt_d = rsqrtf(float(d));
    for (unsigned t = j; t < n; t += blockDim.x) {
        const unsigned row = ids ? ids[t] : t;
        const std::uint8_t *kptr = kv + size_t(row * 2U) * d;
        const float *ksptr = kv_scales + size_t(row * 2U) * groups;
        float a = 0.0f;
        for (unsigned i = 0; i < d; ++i)
            a = fmaf(q[h * d + i], sf::e4m3(kptr[i]) * ksptr[i >> 7], a);
        scores[t] = a * inv_sqrt_d;
    }
    __syncthreads();
    if (j < d) {
        float peak = -INFINITY;
        for (unsigned i = 0; i < n; ++i) peak = fmaxf(peak, scores[i]);
        float total = 0.0f, sum = 0.0f;
        const unsigned gj = j >> 7;
        for (unsigned i = 0; i < n; ++i) {
            const float a = expf(scores[i] - peak);
            total += a;
            const unsigned row = ids ? ids[i] : i;
            const std::uint8_t *vptr = kv + size_t(row * 2U + 1U) * d;
            const float *vsptr = kv_scales + size_t(row * 2U + 1U) * groups;
            sum = fmaf(a, sf::e4m3(vptr[j]) * vsptr[gj], sum);
        }
        out[h * d + j] = sum / total;
    }
}

__global__ void fill_iota_kernel(unsigned *ids, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = i;
}

__global__ void round_iq_e4m3_kernel(const float *__restrict__ iq,
                                     float *__restrict__ out,
                                     unsigned m, unsigned heads) {
    const unsigned h = blockIdx.x;
    if (h >= heads) return;
    const unsigned base = h * m;
    const unsigned t = threadIdx.x;
    __shared__ float smax[128];
    float local = 0.0f;
    for (unsigned j = t; j < m; j += blockDim.x)
        local = fmaxf(local, fabsf(iq[base + j]));
    smax[t] = local;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) smax[t] = fmaxf(smax[t], smax[t + s]);
        __syncthreads();
    }
    const float peak = smax[0];
    const float scale = (peak == 0.0f) ? 1.0f : exp2f(ceilf(log2f(fmaxf(peak / 448.0f, 0x1p-126f))));
    for (unsigned j = t; j < m; j += blockDim.x)
        out[base + j] = scale * sf::e4m3(sf::e4m3_encode(iq[base + j] / scale));
}

// ---------------------------------------------------------------------------
// Fast Wave32 NT uint4 planar MXFP4+E8M0 kernels for moe-16..35
// Each uint4 = 16 bytes = 32 nibbles = 1 EXACT E8M0 scale group!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dev_e2m1_2x(unsigned nib) {
    // 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12 (multiply scale by 0.5f once per group!)
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float dev_e8m0_fast(std::uint8_t e) {
    return e == 0U ? 0.0f : __uint_as_float(std::uint32_t(e) << 23U);
}

// Fast Wave32 NT uint4 planar MXFP4+E8M0 GEMV:
// - ZERO LDS shared memory & ZERO __syncthreads() (x is 6-28 KB, fits 100% in L1/L2!)
// - 1 uint4 NT load = 32 nibbles = 1 exact E8M0 scale group
// - Pure register E2M1 decode (fold 0.5f once into group scale)
// - Optional fused accumulate: if out_accum is true, dst[r] += accum_scale * wts[wt_idx] * acc
template <int RPB = 4, bool FusedAccum = false>
__global__ void k_planar_matvec_fast(const std::uint8_t *__restrict__ W,
                                     const std::uint8_t *__restrict__ S,
                                     const float *__restrict__ x,
                                     float *__restrict__ y,
                                     unsigned k, unsigned rows, float clamp,
                                     float accum_scale = 0.0f,
                                     const float *__restrict__ wts = nullptr,
                                     unsigned wt_idx = 0) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;

    const unsigned n_grp = k >> 5; // 32 elements per E8M0 group = 16 bytes = 1 uint4
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1));
    const std::uint8_t *srow = S + size_t(r) * n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);

    float acc = 0.0f;
    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = load_nt_u4(w4 + g);
        const float sc = 0.5f * dev_e8m0_fast(__ldg(srow + g));
        const unsigned xb = g << 3;
        float p = 0.0f;
        auto dot_u32 = [&](std::uint32_t u, unsigned off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            p = fmaf(dev_e2m1_2x(u), a.x, p);
            p = fmaf(dev_e2m1_2x(u >> 4), a.y, p);
            p = fmaf(dev_e2m1_2x(u >> 8), a.z, p);
            p = fmaf(dev_e2m1_2x(u >> 12), a.w, p);
            p = fmaf(dev_e2m1_2x(u >> 16), b.x, p);
            p = fmaf(dev_e2m1_2x(u >> 20), b.y, p);
            p = fmaf(dev_e2m1_2x(u >> 24), b.z, p);
            p = fmaf(dev_e2m1_2x(u >> 28), b.w, p);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(p, sc, acc);
    }
    acc = gguf_nano::warp_sum32(acc);
    if (lane == 0) {
        if constexpr (FusedAccum) {
            y[r] += accum_scale * __ldg(wts + wt_idx) * acc;
        } else {
            y[r] = gguf_nano::apply_sq_clamp(acc, clamp);
        }
    }
}

// ---------------------------------------------------------------------------
// Batched prefill kernels (T > 8, paired with hipblasGemmEx BF16->BF16 WMMA)
// ---------------------------------------------------------------------------
__global__ void f32_to_bf16_batch_kernel(const float *__restrict__ src,
                                         std::uint16_t *__restrict__ dst,
                                         std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = gguf_nano::f32_to_bf16_rne(src[i]);
}

__global__ void bf16_to_f32_clamp_kernel(const std::uint16_t *__restrict__ src,
                                         float *__restrict__ dst,
                                         std::size_t n,
                                         float clamp) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __uint_as_float(unsigned(src[i]) << 16U);
        dst[i] = (clamp >= 0.0f) ? gguf_nano::apply_sq_clamp(v, clamp) : v;
    }
}

__global__ void clamp_relu2_inplace_kernel(float *__restrict__ x, std::size_t n, float clamp) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = gguf_nano::apply_sq_clamp(x[i], clamp);
}

__global__ void init_lanes_from_bf16_batch_kernel(const std::uint16_t *__restrict__ emb_bf16,
                                                  float *__restrict__ lanes,
                                                  unsigned d, unsigned T) {
    const unsigned t = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && j < d) {
        const float v = __uint_as_float(unsigned(emb_bf16[size_t(t) * d + j]) << 16U);
        float *row = lanes + size_t(t) * 3U * d;
        row[j] = v;
        row[d + j] = v;
        row[2U * d + j] = v;
    }
}

__global__ void wide_read_rms_norm_batch_kernel(const float *__restrict__ lanes,
                                                ReadCoeff c,
                                                const float *__restrict__ gain,
                                                float *__restrict__ out,
                                                unsigned n, float eps) {
    __shared__ float work[256];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float *lr = lanes + size_t(row) * 3U * n;
    float *orow = out + size_t(row) * n;
    float ss = 0.0f;
    for (unsigned j = t; j < n; j += 256U) {
        const float v = c.w0 * lr[j] + c.w1 * lr[n + j] + c.w2 * lr[2U * n + j];
        orow[j] = v;
        ss = fmaf(v, v, ss);
    }
    work[t] = ss;
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        __syncthreads();
        if (t < s) work[t] += work[t + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = t; j < n; j += 256U)
        orow[j] = orow[j] * inv * gain[j];
}

__global__ void wide_write_batch_kernel(float *__restrict__ lanes,
                                        WriteCoeff c,
                                        const float *__restrict__ y,
                                        unsigned d, unsigned T) {
    const unsigned t = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && j < d) {
        float *lr = lanes + size_t(t) * 3U * d;
        const float u = y[size_t(t) * d + j];
        lr[j] = fmaf(c.r0, lr[j], c.g0 * u);
        lr[d + j] = fmaf(c.r1, lr[d + j], c.g1 * u);
        lr[2U * d + j] = fmaf(c.r2, lr[2U * d + j], c.g2 * u);
    }
}

__global__ void rms_norm_out_batch_kernel(const float *__restrict__ x,
                                          const float *__restrict__ gain,
                                          const float *__restrict__ bias,
                                          float *__restrict__ out,
                                          unsigned n, float eps) {
    __shared__ float work[256];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float *xr = x + size_t(row) * n;
    float *orow = out + size_t(row) * n;
    float mean = 0.0f;
    if (bias) {
        for (unsigned j = t; j < n; j += 256U) mean += xr[j];
        work[t] = mean;
        for (unsigned s = 128U; s > 0; s >>= 1U) {
            __syncthreads();
            if (t < s) work[t] += work[t + s];
        }
        __syncthreads();
        mean = work[0] / float(n);
        __syncthreads();
    }
    float ss = 0.0f;
    for (unsigned j = t; j < n; j += 256U) {
        const float a = xr[j] - mean;
        ss = fmaf(a, a, ss);
    }
    work[t] = ss;
    for (unsigned s = 128U; s > 0; s >>= 1U) {
        __syncthreads();
        if (t < s) work[t] += work[t + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = t; j < n; j += 256U) {
        const float v = (xr[j] - mean) * inv * gain[j];
        orow[j] = bias ? (v + bias[j]) : v;
    }
}

__global__ void vec_add_into_batch_kernel(float *__restrict__ dst,
                                          const float *__restrict__ a,
                                          const float *__restrict__ b,
                                          std::size_t n) {
    const std::size_t j = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = a[j] + b[j];
}

__global__ void scatter_qkv_batch_kernel(const float *__restrict__ q,
                                         const float *__restrict__ k,
                                         const float *__restrict__ v,
                                         float *__restrict__ qkv,
                                         unsigned T) {
    const unsigned t = blockIdx.y;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= 40U * 704U) return;
    const unsigned h = idx / 704U;
    const unsigned c = idx - h * 704U;
    float *dst = qkv + size_t(t) * (40U * 704U) + idx;
    if (c < 128U) *dst = q[size_t(t) * 5120U + h * 128U + c];
    else if (c < 512U) *dst = k[size_t(t) * 15360U + h * 384U + (c - 128U)];
    else *dst = v[size_t(t) * 7680U + h * 192U + (c - 512U)];
}

// Single-launch batched GDP recurrence (loops t=0..n_tok-1 inside 40 head CTAs).
template <int K, int V, int R, int HIST>
__global__ void recurrence_batch_kernel(float *__restrict__ memory,
                                        float *__restrict__ history,
                                        const float *__restrict__ input,
                                        const float *__restrict__ taps,
                                        const float *__restrict__ beta,
                                        const float *__restrict__ decay,
                                        const float *__restrict__ log_a,
                                        const float *__restrict__ bias,
                                        const float *__restrict__ gate,
                                        const float *__restrict__ gain,
                                        float *__restrict__ out,
                                        unsigned n_tok,
                                        float floor_val, float eps, float qk_eps) {
    constexpr int W = K + (K + V) * R;
    __shared__ float x[W], y[V], inv[R + 1];
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const float a_log_h = log_a[h];
    const float bias_h = bias[h];
    for (unsigned tok = 0; tok < n_tok; ++tok) {
        const float *in_t = input + size_t(tok) * gridDim.x * W;
        const float *beta_t = beta + size_t(tok) * gridDim.x * R;
        const float *decay_t = decay + size_t(tok) * gridDim.x;
        const float *gate_t = gate + size_t(tok) * gridDim.x * V;
        float *out_t = out + size_t(tok) * gridDim.x * V;
        for (int i = j; i < W; i += blockDim.x) {
            const int c = h * W + i;
            float *p = history + c * HIST;
            float a = 0.0f;
            for (int t = 0; t < HIST; ++t) {
                p[t] = (t + 1 < HIST) ? p[t + 1] : in_t[c];
                a = fmaf(p[t], taps[c * HIST + t], a);
            }
            x[i] = a / (1.0f + expf(-a));
        }
        __syncthreads();
        if (j <= R) {
            float ss = qk_eps;
            for (int i = 0; i < K; ++i) ss = fmaf(x[j * K + i], x[j * K + i], ss);
            inv[j] = rsqrtf(ss);
        }
        __syncthreads();
        for (int i = j; i < (1 + R) * K; i += blockDim.x)
            x[i] *= inv[i / K];
        __syncthreads();
        if (j < V) {
            const float dt = decay_t[h] + bias_h;
            const float retain = expf(fmaxf(floor_val, -expf(a_log_h) * (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt))))));
            float *s = memory + (h * V + j) * K;
            for (int i = 0; i < K; ++i) s[i] *= retain;
            for (int r = 0; r < R; ++r) {
                const float *key = x + (r + 1) * K;
                float d = x[(1 + R) * K + r * V + j];
                for (int i = 0; i < K; ++i) d = fmaf(-key[i], s[i], d);
                d /= (1.0f + expf(-beta_t[h * R + r]));
                for (int i = 0; i < K; ++i) s[i] = fmaf(key[i], d, s[i]);
            }
            float a = 0.0f;
            for (int i = 0; i < K; ++i) a = fmaf(x[i], s[i], a);
            const float g = gate_t[h * V + j];
            y[j] = a * rsqrtf(float(K)) * (g / (1.0f + expf(-g)));
        }
        __syncthreads();
        if (j < V) {
            float ss = 0.0f;
            for (int i = 0; i < V; ++i) ss = fmaf(y[i], y[i], ss);
            const int b = h * V + j;
            out_t[b] = y[j] * gain[b] * rsqrtf(ss / float(V) + eps);
        }
        __syncthreads();
    }
}

__global__ void append_e4m3_batch_kernel(const float *__restrict__ src,
                                         std::uint8_t *__restrict__ dst,
                                         float *__restrict__ scales,
                                         unsigned width,
                                         unsigned base_pos,
                                         unsigned row_stride_rows) {
    const unsigned g = blockIdx.x;
    const unsigned tok = blockIdx.y;
    const unsigned base = g * 128U;
    const unsigned cnt = min(128U, width - base);
    const unsigned t = threadIdx.x;
    const unsigned groups = (width + 127U) / 128U;
    const float *sr = src + size_t(tok) * width;
    std::uint8_t *dr = dst + size_t(base_pos + tok) * row_stride_rows * width;
    float *sc = scales + size_t(base_pos + tok) * row_stride_rows * groups;
    __shared__ float smax[128];
    smax[t] = (t < cnt) ? fabsf(sr[base + t]) : 0.0f;
    __syncthreads();
    for (unsigned s = 64U; s > 0; s >>= 1U) {
        if (t < s) smax[t] = fmaxf(smax[t], smax[t + s]);
        __syncthreads();
    }
    const float peak = smax[0];
    const float scale = (peak == 0.0f) ? 1.0f : exp2f(ceilf(log2f(fmaxf(peak / 448.0f, 0x1p-126f))));
    if (t == 0) sc[g] = scale;
    if (t < cnt) dr[base + t] = sf::e4m3_encode(sr[base + t] / scale);
}

// Batched causal DSA attention for total_n <= 2048 (grid = (32 heads, T tokens)).
__global__ void selected_causal_batch_kernel(const std::uint8_t *__restrict__ kv,
                                             const float *__restrict__ kv_scales,
                                             const float *__restrict__ q,
                                             float *__restrict__ out,
                                             unsigned base_pos,
                                             unsigned d) {
    extern __shared__ float scores[];
    const unsigned j = threadIdx.x;
    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    const unsigned n = base_pos + tok + 1U;
    const unsigned groups = (d + 127U) / 128U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const float *qh = q + (size_t(tok) * gridDim.x + h) * d;
    for (unsigned t = j; t < n; t += blockDim.x) {
        const std::uint8_t *kptr = kv + size_t(t * 2U) * d;
        const float *ksptr = kv_scales + size_t(t * 2U) * groups;
        float a = 0.0f;
        for (unsigned i = 0; i < d; ++i)
            a = fmaf(qh[i], sf::e4m3(kptr[i]) * ksptr[i >> 7], a);
        scores[t] = a * inv_sqrt_d;
    }
    __syncthreads();
    if (j < d) {
        float peak = -INFINITY;
        for (unsigned i = 0; i < n; ++i) peak = fmaxf(peak, scores[i]);
        float total = 0.0f, sum = 0.0f;
        const unsigned gj = j >> 7;
        for (unsigned i = 0; i < n; ++i) {
            const float a = expf(scores[i] - peak);
            total += a;
            const std::uint8_t *vptr = kv + size_t(i * 2U + 1U) * d;
            const float *vsptr = kv_scales + size_t(i * 2U + 1U) * groups;
            sum = fmaf(a, sf::e4m3(vptr[j]) * vsptr[gj], sum);
        }
        out[(size_t(tok) * gridDim.x + h) * d + j] = sum / total;
    }
}

__global__ void route_batch_kernel(float *__restrict__ logits,
                                   const float *__restrict__ bias,
                                   unsigned n, unsigned k,
                                   unsigned *__restrict__ ids,
                                   float *__restrict__ weights) {
    const unsigned t = blockIdx.x;
    float *l = logits + size_t(t) * n;
    unsigned *id = ids + size_t(t) * k;
    float *wt = weights + size_t(t) * k;
    float sum = 0.0f, peak = -INFINITY;
    for (unsigned j = 0; j < k; ++j) {
        unsigned best = 0;
        for (unsigned i = 1; i < n; ++i)
            if (l[i] + bias[i] > l[best] + bias[best]) best = i;
        id[j] = best;
        float a = l[best];
        l[best] = -INFINITY;
        a = fminf(a, 0.0f) - log1pf(expf(-fabsf(a)));
        wt[j] = a;
        peak = fmaxf(peak, a);
    }
    for (unsigned j = 0; j < k; ++j) sum += wt[j] = expf(wt[j] - peak);
    for (unsigned j = 0; j < k; ++j) wt[j] /= sum;
}

// Planar MXFP4+E8M0 -> BF16 dequant for grouped-by-expert hipblasGemmEx prefill
__global__ void dequant_planar_mxfp4_to_bf16_kernel(const std::uint8_t *__restrict__ W,
                                                    const std::uint8_t *__restrict__ S,
                                                    std::uint16_t *__restrict__ dst,
                                                    std::size_t n_groups) {
    const std::size_t g = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const float sc = 0.5f * dev_e8m0_fast(S[g]);
    const uint4 wv = *reinterpret_cast<const uint4 *>(W + g * 16U);
    std::uint16_t *o = dst + g * 32U;
    auto emit_u32 = [&](std::uint32_t u, unsigned off) {
        o[off + 0] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u) * sc);
        o[off + 1] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 4) * sc);
        o[off + 2] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 8) * sc);
        o[off + 3] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 12) * sc);
        o[off + 4] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 16) * sc);
        o[off + 5] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 20) * sc);
        o[off + 6] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 24) * sc);
        o[off + 7] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 28) * sc);
    };
    emit_u32(wv.x, 0U);
    emit_u32(wv.y, 8U);
    emit_u32(wv.z, 16U);
    emit_u32(wv.w, 24U);
}

// Compacted ragged MXFP4+E8M0 -> BF16 dequant for grouped-by-expert hipblasGemmEx prefill
__global__ void dequant_compact_w1_to_bf16_kernel(rc::CompactLayerView view,
                                                  unsigned expert_id,
                                                  std::uint16_t *__restrict__ dst) {
    const rc::ExpertMeta m = view.meta[expert_id];
    const unsigned L = view.geom.latent;
    const unsigned n_grp_row = L >> 5;
    const std::size_t total = std::size_t(m.alive_count) * n_grp_row;
    const std::size_t g = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total) return;
    const std::uint8_t s = view.w1_s[m.w1_s_offset + g];
    const float sc = 0.5f * dev_e8m0_fast(s);
    const uint4 wv = *reinterpret_cast<const uint4 *>(view.w1_w + m.w1_w_offset + g * 16U);
    std::uint16_t *o = dst + g * 32U;
    auto emit_u32 = [&](std::uint32_t u, unsigned off) {
        o[off + 0] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u) * sc);
        o[off + 1] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 4) * sc);
        o[off + 2] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 8) * sc);
        o[off + 3] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 12) * sc);
        o[off + 4] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 16) * sc);
        o[off + 5] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 20) * sc);
        o[off + 6] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 24) * sc);
        o[off + 7] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(u >> 28) * sc);
    };
    emit_u32(wv.x, 0U);
    emit_u32(wv.y, 8U);
    emit_u32(wv.z, 16U);
    emit_u32(wv.w, 24U);
}

__global__ void dequant_compact_w2_to_bf16_kernel(rc::CompactLayerView view,
                                                  unsigned expert_id,
                                                  std::uint16_t *__restrict__ dst) {
    const rc::ExpertMeta m = view.meta[expert_id];
    const unsigned L = view.geom.latent;
    const unsigned H = view.geom.hidden;
    const unsigned G = view.geom.group_size;
    const unsigned alive = m.alive_count;
    const unsigned row_bytes = m.padded_count >> 1;
    const unsigned s_stride = H / G;
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(L) * alive;
    if (idx >= total) return;
    const unsigned r = unsigned(idx / alive);
    const unsigned k = unsigned(idx - std::size_t(r) * alive);
    const unsigned orig_k = view.alive_idx[m.alive_offset + k];
    const float sc = 0.5f * dev_e8m0_fast(view.w2_s[m.w2_s_offset + std::size_t(r) * s_stride + (orig_k / G)]);
    const std::uint8_t byte = view.w2_w[m.w2_w_offset + std::size_t(r) * row_bytes + (k >> 1)];
    const unsigned nib = (k & 1U) ? (byte >> 4U) : (byte & 15U);
    dst[idx] = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(nib) * sc);
}

__global__ void gather_bf16_rows_kernel(const float *__restrict__ src,
                                        const unsigned *__restrict__ tok_idx,
                                        std::uint16_t *__restrict__ dst,
                                        unsigned k, unsigned cnt) {
    const unsigned r = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < cnt && j < k)
        dst[size_t(r) * k + j] = gguf_nano::f32_to_bf16_rne(src[size_t(tok_idx[r]) * k + j]);
}

__global__ void scatter_accum_bf16_rows_kernel(const std::uint16_t *__restrict__ src,
                                               const unsigned *__restrict__ tok_idx,
                                               const float *__restrict__ wts,
                                               float *__restrict__ dst,
                                               unsigned width, unsigned cnt, float scale) {
    const unsigned r = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < cnt && j < width) {
        const float v = __uint_as_float(unsigned(src[size_t(r) * width + j]) << 16U);
        dst[size_t(tok_idx[r]) * width + j] += scale * wts[r] * v;
    }
}

// ---------------------------------------------------------------------------
// EP2 Partial-Sum Exchange (6 KiB/layer vs 60 KiB/layer SlotLink!)
// Verifies lockstep + FNV-1a route checksum on every routed layer.
// ---------------------------------------------------------------------------
#ifdef STRIX_ROW_EP2
struct PartialHeader {
    static constexpr std::uint32_t kMagic = 0x31505345U; // "ESP1"
    std::uint32_t magic = kMagic, rank = 0;
    std::uint64_t round = 0, ack_round = pair::kNoRound;
    std::uint32_t routes = 0;
    std::uint32_t crc = 0;
    std::uint32_t reserved = 0;
    std::uint32_t checksum = 0;
};
static_assert(sizeof(PartialHeader) == 40);

class PartialLink {
    dist::Transport &transport_;
    pair::Lockstep rounds_;
    std::size_t width_;
    std::vector<std::byte> tx_, rx_;
    std::uint64_t bytes_ = 0;

    static std::uint32_t seal(const PartialHeader &h) {
        return dist::frame_checksum({reinterpret_cast<const std::uint8_t *>(&h), offsetof(PartialHeader, checksum)});
    }

  public:
    PartialLink(dist::Transport &transport, unsigned rank, std::size_t width)
        : transport_(transport), rounds_(rank), width_(width),
          tx_(sizeof(PartialHeader) + width * sizeof(float)), rx_(tx_.size()) {}

    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_.round(); }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

    void exchange_and_add(std::span<const unsigned> ids, float *local_inout) {
        const std::size_t frame_bytes = sizeof(PartialHeader) + width_ * sizeof(float);
        auto tx_s = std::span<std::byte>(tx_.data(), frame_bytes);
        auto rx_s = std::span<std::byte>(rx_.data(), frame_bytes);
        PartialHeader mine;
        const auto ls = rounds_.header();
        mine.rank = ls.rank;
        mine.round = ls.round;
        mine.ack_round = ls.ack_round;
        mine.routes = dist::frame_checksum({reinterpret_cast<const std::uint8_t *>(ids.data()), ids.size_bytes()});
        auto *payload = tx_.data() + sizeof(PartialHeader);
        std::memcpy(payload, local_inout, width_ * sizeof(float));
        const bool verified = transport_.verifies_delivery();
        if (!verified)
            mine.crc = dist::crc32c(tx_s.subspan(sizeof(PartialHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange(tx_s, rx_s);
        bytes_ += frame_bytes * 2U;

        PartialHeader peer;
        std::memcpy(&peer, rx_.data(), sizeof(peer));
        if (peer.magic != PartialHeader::kMagic || peer.checksum != seal(peer))
            throw pair::ProtocolError("partial sum: damaged frame header");
        const pair::LockstepHeader theirs{peer.round, peer.ack_round, peer.rank};
        rounds_.check(theirs);
        if (peer.routes != mine.routes)
            throw pair::ProtocolError("partial sum: ranks routed different experts in round " +
                                      std::to_string(mine.round));
        if (!verified &&
            peer.crc != dist::crc32c(rx_s.subspan(sizeof(PartialHeader))))
            throw pair::ProtocolError("partial sum: damaged payload");
        rounds_.accept(theirs);

        const float *peer_f = reinterpret_cast<const float *>(rx_.data() + sizeof(PartialHeader));
        for (std::size_t i = 0; i < width_; ++i)
            local_inout[i] += peer_f[i];
    }

    void exchange_and_add_batch(std::span<const unsigned> ids, float *local_inout, std::size_t n_floats) {
        const std::size_t frame_bytes = sizeof(PartialHeader) + n_floats * sizeof(float);
        if (tx_.size() < frame_bytes) {
            tx_.resize(frame_bytes);
            rx_.resize(frame_bytes);
        }
        auto tx_s = std::span<std::byte>(tx_.data(), frame_bytes);
        auto rx_s = std::span<std::byte>(rx_.data(), frame_bytes);
        PartialHeader mine;
        const auto ls = rounds_.header();
        mine.rank = ls.rank;
        mine.round = ls.round;
        mine.ack_round = ls.ack_round;
        mine.routes = dist::frame_checksum({reinterpret_cast<const std::uint8_t *>(ids.data()), ids.size_bytes()});
        auto *payload = tx_.data() + sizeof(PartialHeader);
        std::memcpy(payload, local_inout, n_floats * sizeof(float));
        const bool verified = transport_.verifies_delivery();
        if (!verified)
            mine.crc = dist::crc32c(tx_s.subspan(sizeof(PartialHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange(tx_s, rx_s);
        bytes_ += frame_bytes * 2U;

        PartialHeader peer;
        std::memcpy(&peer, rx_.data(), sizeof(peer));
        if (peer.magic != PartialHeader::kMagic || peer.checksum != seal(peer))
            throw pair::ProtocolError("partial sum batch: damaged frame header");
        const pair::LockstepHeader theirs{peer.round, peer.ack_round, peer.rank};
        rounds_.check(theirs);
        if (peer.routes != mine.routes)
            throw pair::ProtocolError("partial sum batch: ranks routed different experts in round " +
                                      std::to_string(mine.round));
        if (!verified &&
            peer.crc != dist::crc32c(rx_s.subspan(sizeof(PartialHeader))))
            throw pair::ProtocolError("partial sum batch: damaged payload");
        rounds_.accept(theirs);

        const float *peer_f = reinterpret_cast<const float *>(rx_.data() + sizeof(PartialHeader));
        for (std::size_t i = 0; i < n_floats; ++i)
            local_inout[i] += peer_f[i];
    }
};
#endif

// ---------------------------------------------------------------------------
// Per-layer resident GPU weights
// ---------------------------------------------------------------------------
struct FastGDP {
    DenseMat wq, wk, wv, w_beta, w_decay, wo_gate, wo;
    std::unique_ptr<gpu::Buffer<float>> taps, a_log, dt_bias, o_norm;
    std::unique_ptr<gpu::Buffer<float>> memory, history;
};

struct FastDSA {
    DenseMat wq, wk, wv, wo, idx_wk, idx_wq_b, idx_weights;
    std::unique_ptr<gpu::Buffer<float>> idx_k_norm_w, idx_k_norm_b, idx_q_norm_w, idx_q_norm_b;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> kv, idx_keys;
    std::unique_ptr<gpu::Buffer<float>> kv_scales, idx_scales;
    unsigned used = 0;
};

struct FastDenseFFN {
    DenseMat w1, w2;
};

struct FastMoE {
    DenseMat gate, down_proj, up_proj, shared_w1, shared_w2;
    std::unique_ptr<gpu::Buffer<float>> router_biases, routed_norm, shortcut_norm;
    ReadCoeff shortcut_read;
    unsigned slot = 0;
};

struct FastLayer {
    char kind = '-'; // 'M', '*', '-'
    bool has_moe = false;
    ReadCoeff attn_read{};
    WriteCoeff attn_write{};
    ReadCoeff ffn_read{};
    WriteCoeff ffn_write{};
    std::unique_ptr<gpu::Buffer<float>> attn_norm, ffn_norm;
    std::unique_ptr<FastGDP> gdp;
    std::unique_ptr<FastDSA> dsa;
    std::unique_ptr<FastDenseFFN> dense_ffn;
    std::unique_ptr<FastMoE> moe;
};

// Resident planar MXFP4+E8M0 slice for uncompacted layers (256 experts/rank in EP2)
struct PlanarResidentLayer {
    std::unique_ptr<gpu::Buffer<std::uint8_t>> bytes;
    unsigned first_expert = 0;
    unsigned count = 0;
    std::size_t stride = 0;
};

// ---------------------------------------------------------------------------
// Complete GPU-resident runner
// ---------------------------------------------------------------------------
class FlashFastRunner {
    weight::ReferenceCheckpoint w_;
    std::string pattern_;
    DenseFormat dense_fmt_;
    DenseFormat head_fmt_;
    unsigned cap_;
    unsigned rank_;
    unsigned world_;
    unsigned first_expert_;
    unsigned expert_count_;
    hipStream_t stream_ = nullptr;
    bool prof_en_ = false;
    bool use_hip_graphs_ = false;
    std::array<hipGraphExec_t, 92> g_layer_pre_{};
    std::array<hipGraphExec_t, 36> g_moe_post_{};
    hipGraphExec_t g_lm_head_ = nullptr;
    unsigned graphs_captured_ = 0;
    unsigned graphs_replayed_ = 0;
#ifdef STRIX_NANO_USE_HIPBLAS
    hipblasHandle_t blas_ = nullptr;
#endif
    // Lazy prefill scratch (freed after prefill so decode UMA headroom is untouched)
    unsigned pf_cap_ = 0;
    std::uint16_t *d_pf_w_bf16_ = nullptr;    // max dense mat (22528 * 5632 * 2 = 242 MiB)
    std::uint16_t *d_pf_w_bf16_2_ = nullptr;  // optional expert w2 scratch (1536 * 7168 * 2 = 21 MiB)
    std::uint16_t *d_pf_x_bf16_ = nullptr;    // [pf_cap, 22528]
    std::uint16_t *d_pf_c_bf16_ = nullptr;    // [pf_cap, 22528]
    std::uint16_t *d_pf_emb_bf16_ = nullptr;  // [pf_cap, kD]
    float *d_pf_lanes_ = nullptr;             // [pf_cap, 3 * kD]
    float *d_pf_x_norm_ = nullptr;            // [pf_cap, kD]
    float *d_pf_shortcut_ = nullptr;          // [pf_cap, kD]
    float *d_pf_y_ = nullptr;                 // [pf_cap, 22528]
    float *d_pf_tmp_ = nullptr;               // [pf_cap, 22528]
    float *d_pf_q_ = nullptr;                 // [pf_cap, 8192]
    float *d_pf_k_ = nullptr;                 // [pf_cap, 15360]
    float *d_pf_v_ = nullptr;                 // [pf_cap, 7680]
    float *d_pf_qkv_ = nullptr;               // [pf_cap, 40 * 704]
    float *d_pf_beta_ = nullptr;              // [pf_cap, 120]
    float *d_pf_decay_ = nullptr;             // [pf_cap, 40]
    float *d_pf_gate_ = nullptr;              // [pf_cap, 2560]
    float *d_pf_idx_k_ = nullptr;             // [pf_cap, 128]
    float *d_pf_z_ = nullptr;                 // [pf_cap, kLatent]
    float *d_pf_moe_logits_ = nullptr;        // [pf_cap, kExperts]
    unsigned *d_pf_moe_ids_ = nullptr;        // [pf_cap, kTopK]
    float *d_pf_moe_wts_ = nullptr;           // [pf_cap, kTopK]
    float *d_pf_moe_act_ = nullptr;           // [pf_cap, kHidden]
    float *d_pf_moe_out_ = nullptr;           // [pf_cap, kLatent]
    float *d_pf_moe_mixed_ = nullptr;         // [pf_cap, kLatent] (mapped zero-copy EP2)
    float *h_pf_moe_mixed_ = nullptr;
    unsigned *h_pf_moe_ids_ = nullptr;        // [pf_cap, kTopK]
    float *h_pf_moe_wts_ = nullptr;           // [pf_cap, kTopK]
    unsigned *d_pf_tok_idx_ = nullptr;        // [pf_cap]
    float *d_pf_tok_wts_ = nullptr;           // [pf_cap]
    float *d_pf_moe_up_ = nullptr;            // [pf_cap, kD]
    float *d_pf_sh_act_ = nullptr;            // [pf_cap, kHidden]
    float *d_pf_sh_out_ = nullptr;            // [pf_cap, kD]

    // Embeddings (mmap/seek read 11 KiB/token to save 2.75 GiB UMA)
    weight::Slice emb_slice_{};
    std::uint16_t *d_emb_row_ = nullptr;

    // Final readout + LM head
    ReadCoeff final_read_{};
    std::unique_ptr<gpu::Buffer<float>> final_norm_;
    DenseMat output_head_;

    // 92-layer trunk
    std::vector<FastLayer> layers_;

    // Experts: [0, n_compact) compacted, [n_compact, 36) planar resident
    std::vector<std::unique_ptr<ragged_bank::DeviceCompactLayer>> compact_slots_;
    std::vector<std::unique_ptr<PlanarResidentLayer>> planar_slots_;
    unsigned n_compact_ = 0;

    // Persistent GPU activation buffers (zero per-op allocation!)
    float *d_lanes_ = nullptr;       // [3 * D]
    float *d_x_ = nullptr;           // [D]
    float *d_x_norm_ = nullptr;      // [D]
    float *d_y_ = nullptr;           // [max(D, 22528)]
    float *d_tmp_ = nullptr;         // [22528]
    float *d_shortcut_ = nullptr;    // [D]
    float *d_q_ = nullptr;           // [8192]
    float *d_k_ = nullptr;           // [15360]
    float *d_v_ = nullptr;           // [7680]
    float *d_qkv_ = nullptr;         // [40 * 704]
    float *d_beta_ = nullptr;        // [120]
    float *d_decay_ = nullptr;       // [40]
    float *d_gate_ = nullptr;        // [2560]
    float *d_idx_k_ = nullptr;       // [128]
    float *d_idx_q_ = nullptr;       // [1024]
    float *d_idx_qr_ = nullptr;      // [1024]
    float *d_idx_w_ = nullptr;       // [8]
    float *d_scores_ = nullptr;      // [cap]
    unsigned *d_idx_ids_ = nullptr;  // [cap]
    float *d_z_ = nullptr;           // [1536]
    float *d_moe_logits_ = nullptr;  // [512]
    unsigned *d_moe_ids_ = nullptr;  // [10]
    float *d_moe_wts_ = nullptr;     // [10]
    float *d_moe_act_ = nullptr;     // [7168]
    float *d_moe_out_ = nullptr;     // [1536]
    float *d_moe_mixed_ = nullptr;   // [1536] (hipHostMallocMapped for zero-copy EP2!)
    float *h_moe_mixed_ = nullptr;
    unsigned *h_moe_ids_ = nullptr;  // pinned/mapped [10]
    float *d_moe_up_ = nullptr;      // [D]
    float *d_sh_act_ = nullptr;      // [7168]
    float *d_sh_out_ = nullptr;      // [D]
    float *d_hidden_ = nullptr;      // [D]
    float *d_lm_val_ = nullptr;      // [kVocab/4]
    unsigned *d_lm_idx_ = nullptr;   // [kVocab/4]
    unsigned *d_best_id_ = nullptr;

    std::uint64_t dense_bytes_ = 0;
    std::uint64_t expert_orig_bytes_ = 0;
    std::uint64_t expert_res_bytes_ = 0;

    std::unique_ptr<gpu::Buffer<float>> upload_f32(const std::string &name,
                                                   weight::ReferenceCheckpoint::Shape shape,
                                                   std::string_view type = "BF16") {
        auto v = w_.dense(name, shape, type);
        return std::make_unique<gpu::Buffer<float>>(std::span<const float>(v));
    }

    DenseMat upload_mat(const std::string &key, unsigned rows, unsigned cols,
                        DenseFormat fmt_override = DenseFormat::Q8_0, bool use_override = false) {
        const DenseFormat target_fmt = use_override ? fmt_override : dense_fmt_;
        auto &t = w_.require(key + ".weight", {rows, cols}, "BF16");
        const std::size_t n_elem = std::size_t(rows) * cols;
        const std::size_t bf16_bytes = n_elem * 2;
        std::vector<std::uint16_t> raw(n_elem);
        gpu::check(hipSuccess);
        weight::check_read(weight::read_slice(t.payload, std::as_writable_bytes(std::span(raw))));

        DenseMat m;
        m.rows = rows;
        m.cols = cols;
        m.fmt = target_fmt;

        if (target_fmt == DenseFormat::BF16) {
            m.bytes = bf16_bytes;
            gpu::check(hipMalloc(&m.ptr, m.bytes));
            gpu::check(hipMemcpyAsync(m.ptr, raw.data(), m.bytes, hipMemcpyHostToDevice, stream_));
            gpu::check(hipStreamSynchronize(stream_));
        } else if (target_fmt == DenseFormat::IU4) {
            if (cols % 64 != 0)
                throw std::invalid_argument("IU4 requires cols % 64 == 0: " + key);
            std::uint16_t *d_tmp = nullptr;
            gpu::check(hipMalloc(&d_tmp, bf16_bytes));
            gpu::check(hipMemcpyAsync(d_tmp, raw.data(), bf16_bytes, hipMemcpyHostToDevice, stream_));
            const std::size_t n_groups = n_elem / 64;
            const std::size_t packed_bytes = n_elem / 2;
            m.bytes = packed_bytes + n_groups * 2;
            gpu::check(hipMalloc(&m.ptr, m.bytes));
            const unsigned grid = unsigned((n_groups + 255) / 256);
            gguf_nano::bf16_to_iu4_g64_soa_kernel<<<grid, 256, 0, stream_>>>(
                d_tmp,
                m.ptr,
                reinterpret_cast<std::uint16_t *>(m.ptr + packed_bytes),
                n_groups);
            gpu::check(hipStreamSynchronize(stream_));
            gpu::check(hipFree(d_tmp));
        } else {
            if (cols % 32 != 0)
                throw std::invalid_argument("Q8_0 requires cols % 32 == 0: " + key);
            std::uint16_t *d_tmp = nullptr;
            gpu::check(hipMalloc(&d_tmp, bf16_bytes));
            gpu::check(hipMemcpyAsync(d_tmp, raw.data(), bf16_bytes, hipMemcpyHostToDevice, stream_));
            const std::size_t n_blocks = n_elem / 32;
            const std::size_t scale_off = n_elem;
            m.bytes = n_elem + n_blocks * 2;
            gpu::check(hipMalloc(&m.ptr, m.bytes));
            const unsigned grid = unsigned((n_blocks + 255) / 256);
            gguf_nano::bf16_to_q8_0_soa_kernel<<<grid, 256, 0, stream_>>>(
                d_tmp,
                reinterpret_cast<std::int8_t *>(m.ptr),
                reinterpret_cast<std::uint16_t *>(m.ptr + scale_off),
                n_blocks);
            gpu::check(hipStreamSynchronize(stream_));
            gpu::check(hipFree(d_tmp));
        }
        dense_bytes_ += m.bytes;
        return m;
    }

    void gemv(const DenseMat &m, const float *x, float *y, float clamp = -1.0f) {
        if (m.fmt == DenseFormat::IU4) {
            const unsigned grid = (m.rows + 3U) / 4U;
            gguf_nano::matmat_iu4_g64_soa_hip_kernel<4, 1><<<grid, 128, 0, stream_>>>(
                m.ptr, x, y, m.cols, m.rows, clamp);
        } else if (m.fmt == DenseFormat::Q8_0) {
            const unsigned grid = (m.rows + 3U) / 4U;
            gguf_nano::matmat_q8_0_soa_hip_kernel<4, 1><<<grid, 128, 0, stream_>>>(
                m.ptr, x, y, m.cols, m.rows, clamp);
        } else {
            const unsigned grid = (m.rows + 3U) / 4U;
            matvec_bf16_nt_kernel<4><<<grid, 128, 0, stream_>>>(
                reinterpret_cast<const std::uint16_t *>(m.ptr), x, y, m.cols, m.rows, clamp);
        }
    }

    void alloc_scratch() {
        gpu::check(hipMalloc(&d_emb_row_, kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_lanes_, 3U * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_x_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_x_norm_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_y_, 22528U * sizeof(float)));
        gpu::check(hipMalloc(&d_tmp_, 22528U * sizeof(float)));
        gpu::check(hipMalloc(&d_shortcut_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_q_, 8192U * sizeof(float)));
        gpu::check(hipMalloc(&d_k_, 15360U * sizeof(float)));
        gpu::check(hipMalloc(&d_v_, 7680U * sizeof(float)));
        gpu::check(hipMalloc(&d_qkv_, 40U * 704U * sizeof(float)));
        gpu::check(hipMalloc(&d_beta_, 120U * sizeof(float)));
        gpu::check(hipMalloc(&d_decay_, 40U * sizeof(float)));
        gpu::check(hipMalloc(&d_gate_, 2560U * sizeof(float)));
        gpu::check(hipMalloc(&d_idx_k_, 128U * sizeof(float)));
        gpu::check(hipMalloc(&d_idx_q_, 1024U * sizeof(float)));
        gpu::check(hipMalloc(&d_idx_qr_, 1024U * sizeof(float)));
        gpu::check(hipMalloc(&d_idx_w_, 8U * sizeof(float)));
        gpu::check(hipMalloc(&d_scores_, size_t(cap_) * sizeof(float)));
        gpu::check(hipMalloc(&d_idx_ids_, size_t(cap_) * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_z_, kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_logits_, kExperts * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_ids_, kTopK * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_moe_wts_, kTopK * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_act_, kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_out_, kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_up_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_sh_act_, kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_sh_out_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_hidden_, kD * sizeof(float)));
        const unsigned lm_blocks = (kVocab + 3U) / 4U;
        gpu::check(hipMalloc(&d_lm_val_, size_t(lm_blocks) * sizeof(float)));
        gpu::check(hipMalloc(&d_lm_idx_, size_t(lm_blocks) * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_best_id_, sizeof(unsigned)));

        // Coherent host-mapped buffers for tiny EP2 partial-sum exchange (zero hipMemcpy!)
        gpu::check(hipHostMalloc(&h_moe_mixed_, kLatent * sizeof(float), hipHostMallocMapped));
        gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_moe_mixed_), h_moe_mixed_, 0));
        gpu::check(hipHostMalloc(&h_moe_ids_, kTopK * sizeof(unsigned), hipHostMallocMapped));
    }

  public:
    FlashFastRunner(const std::string &root,
                    const std::vector<std::string> &layer_paths,
                    unsigned ragged_layers,
                    DenseFormat dense_fmt,
                    DenseFormat head_fmt,
                    bool use_hip_graphs,
                    unsigned cap,
                    unsigned rank,
                    unsigned world,
                    const std::string &pattern)
        : w_(root + "/consolidated.safetensors.index.json"),
          pattern_(pattern),
          dense_fmt_(dense_fmt),
          head_fmt_(head_fmt),
          cap_(cap),
          rank_(rank),
          world_(world),
          first_expert_(rank * (kExperts / world)),
          expert_count_(kExperts / world),
          prof_en_(std::getenv("STRIX_F422_PROF") != nullptr),
          use_hip_graphs_(use_hip_graphs && !prof_en_) {
        if (layer_paths.size() < 36)
            throw std::invalid_argument("flash_fast: need at least 36 MoE layer files");
        gpu::check(hipStreamCreate(&stream_));
        alloc_scratch();

        const double gib = 1024.0 * 1024.0 * 1024.0;
        const auto t_dense0 = std::chrono::steady_clock::now();

        emb_slice_ = w_.require("tok_embeddings.weight", {kVocab, kD}, "BF16").payload;
        final_norm_ = upload_f32("norm.weight", {kD});
        {
            auto rl = w_.dense("wide_residual_readout.read_logit", {3}, "BF16");
            final_read_ = make_read_coeff(rl.data());
        }
        output_head_ = upload_mat("output", kVocab, kD, head_fmt_, true);

        layers_.resize(92);
        unsigned slot = 0;
        for (unsigned l = 0; l < 92; ++l) {
            if (pattern_[l] == 'E') continue;
            auto &fl = layers_[l];
            fl.kind = pattern_[l];
            fl.has_moe = (l + 1 < 92 && pattern_[l + 1] == 'E');
            const std::string p = "layers." + std::to_string(l) + ".";

            const bool has_attn = (fl.kind == 'M' || fl.kind == '*');
            if (has_attn) {
                fl.attn_norm = upload_f32(p + "attention_norm.weight", {kD});
                {
                    auto rl = w_.dense(p + "attention_connection.reader.read_logit", {3}, "BF16");
                    auto wl = w_.dense(p + "attention_connection.writer.write_logit", {3}, "BF16");
                    auto tl = w_.dense(p + "attention_connection.writer.discount.retention_logit", {3}, "BF16");
                    fl.attn_read = make_read_coeff(rl.data());
                    fl.attn_write = make_write_coeff(wl.data(), tl.data());
                }
            }

            if (fl.kind == 'M') {
                auto g = std::make_unique<FastGDP>();
                const std::string a = p + "attention.";
                g->wq = upload_mat(a + "wq", 40U * 128U, kD);
                g->wk = upload_mat(a + "wk", 40U * 384U, kD);
                g->wv = upload_mat(a + "wv", 40U * 192U, kD);
                // Reorder conv1d taps head-major [40 * 704, 4] once at load time
                std::vector<float> taps(40U * 704U * 4U);
                unsigned off = 0;
                for (auto [name, width] : {std::pair{"q", 128U}, {"k", 384U}, {"v", 192U}}) {
                    auto t = w_.dense(a + name + "_conv1d.weight", {40U * width, 4U}, "BF16");
                    for (unsigned h = 0; h < 40U; ++h)
                        std::copy_n(t.data() + h * width * 4U, width * 4U, taps.data() + (h * 704U + off) * 4U);
                    off += width;
                }
                g->taps = std::make_unique<gpu::Buffer<float>>(std::span<const float>(taps));
                g->w_beta = upload_mat(a + "w_beta", 120U, kD);
                g->w_decay = upload_mat(a + "w_decay", 40U, kD);
                g->a_log = upload_f32(a + "decay.A_log", {40U});
                g->dt_bias = upload_f32(a + "decay.dt_bias", {40U});
                g->wo_gate = upload_mat(a + "wo_gate", 2560U, kD);
                g->o_norm = upload_f32(a + "o_norm.weight", {2560U});
                g->wo = upload_mat(a + "wo", kD, 2560U);
                g->memory = std::make_unique<gpu::Buffer<float>>(size_t(40U) * 128U * 64U);
                g->history = std::make_unique<gpu::Buffer<float>>(size_t(40U) * 704U * 4U);
                g->memory->zero();
                g->history->zero();
                fl.gdp = std::move(g);
            } else if (fl.kind == '*') {
                auto d = std::make_unique<FastDSA>();
                const std::string a = p + "attention.";
                const std::string idx = a + "indexer.";
                d->wq = upload_mat(a + "wq", 8192U, kD);
                d->wk = upload_mat(a + "wk", 256U, kD);
                d->wv = upload_mat(a + "wv", 256U, kD);
                d->wo = upload_mat(a + "wo", kD, 8192U);
                d->idx_k_norm_w = upload_f32(idx + "k_norm.weight", {128U});
                d->idx_k_norm_b = upload_f32(idx + "k_norm.bias", {128U});
                d->idx_wk = upload_mat(idx + "wk", 128U, kD);
                d->idx_q_norm_w = upload_f32(idx + "q_input_norm.weight", {kD});
                d->idx_q_norm_b = upload_f32(idx + "q_input_norm.bias", {kD});
                d->idx_wq_b = upload_mat(idx + "wq_b", 1024U, kD);
                d->idx_weights = upload_mat(idx + "weights_proj", 8U, kD);
                d->kv = std::make_unique<gpu::Buffer<std::uint8_t>>(size_t(cap_) * 2U * 256U);
                d->kv_scales = std::make_unique<gpu::Buffer<float>>(size_t(cap_) * 2U * 2U);
                d->idx_keys = std::make_unique<gpu::Buffer<std::uint8_t>>(size_t(cap_) * 128U);
                d->idx_scales = std::make_unique<gpu::Buffer<float>>(size_t(cap_));
                fl.dsa = std::move(d);
            }

            if (fl.has_moe || fl.kind == '-') {
                fl.ffn_norm = upload_f32(p + "ffn_norm.weight", {kD});
                {
                    auto rl = w_.dense(p + "ffn_connection.reader.read_logit", {3}, "BF16");
                    auto wl = w_.dense(p + "ffn_connection.writer.write_logit", {3}, "BF16");
                    auto tl = w_.dense(p + "ffn_connection.writer.discount.retention_logit", {3}, "BF16");
                    fl.ffn_read = make_read_coeff(rl.data());
                    fl.ffn_write = make_write_coeff(wl.data(), tl.data());
                }
            }

            if (fl.has_moe) {
                auto m = std::make_unique<FastMoE>();
                m->slot = slot++;
                m->shortcut_norm = upload_f32(p + "shortcut_moe_pre_norm.weight", {kD});
                {
                    auto rl = w_.dense(p + "shortcut_moe_reader.read_logit", {3}, "BF16");
                    m->shortcut_read = make_read_coeff(rl.data());
                }
                m->gate = upload_mat(p + "gate", kExperts, kD);
                m->router_biases = upload_f32(p + "router_biases", {kExperts}, "F32");
                m->down_proj = upload_mat(p + "routed_expert_down_proj", kLatent, kD);
                m->routed_norm = upload_f32(p + "routed_expert_norm.weight", {kLatent});
                m->up_proj = upload_mat(p + "routed_expert_up_proj", kD, kLatent);
                m->shared_w1 = upload_mat(p + "shared_experts.w1", kHidden, kD);
                m->shared_w2 = upload_mat(p + "shared_experts.w2", kD, kHidden);
                fl.moe = std::move(m);
            } else if (fl.kind == '-') {
                auto ff = std::make_unique<FastDenseFFN>();
                ff->w1 = upload_mat(p + "ffn.ffn.w1", 22528U, kD);
                ff->w2 = upload_mat(p + "ffn.ffn.w2", kD, 22528U);
                fl.dense_ffn = std::move(ff);
            }
        }
        const double dense_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dense0).count();
        std::fprintf(stderr, "flash-fast rank %u/%u: dense trunk (%s, head %s) loaded %.3f GiB in %.2f s\n",
                     rank_, world_, dense_format_name(dense_fmt_), dense_format_name(head_fmt_),
                     double(dense_bytes_) / gib, dense_sec);

        // Load all 36 main-trunk MoE slots (0..35)
        const auto t_exp0 = std::chrono::steady_clock::now();
        rc::Geometry full_geom{};
        full_geom.hidden = kHidden;
        full_geom.latent = kLatent;
        full_geom.n_experts = kExperts;
        full_geom.group_size = 32;
        full_geom.align_pad = 32;
        const std::size_t stride = full_geom.expert_stride_orig();

        n_compact_ = std::min<unsigned>(ragged_layers, 36U);
        compact_slots_.resize(n_compact_);
        planar_slots_.resize(36U);

        for (unsigned s = 0; s < 36U; ++s) {
            if (s < n_compact_) {
                auto cl = ragged_bank::load_and_compact_slice(full_geom, layer_paths[s], first_expert_, expert_count_, 0);
                expert_orig_bytes_ += cl->orig_bytes;
                expert_res_bytes_ += cl->compact_bytes;
                compact_slots_[s] = std::move(cl);
            } else {
                const std::size_t slice_bytes = std::size_t(expert_count_) * stride;
                std::vector<std::uint8_t> raw(slice_bytes);
                std::ifstream f(layer_paths[s], std::ios::binary);
                if (!f)
                    throw std::runtime_error("flash_fast: cannot open " + layer_paths[s]);
                if (first_expert_ > 0)
                    f.seekg(std::streamoff(std::uint64_t(first_expert_) * stride));
                f.read(reinterpret_cast<char *>(raw.data()), std::streamsize(slice_bytes));
                if (std::size_t(f.gcount()) != slice_bytes)
                    throw std::runtime_error("flash_fast: short read on " + layer_paths[s]);
                f.close();
                auto pl = std::make_unique<PlanarResidentLayer>();
                pl->first_expert = first_expert_;
                pl->count = expert_count_;
                pl->stride = stride;
                pl->bytes = std::make_unique<gpu::Buffer<std::uint8_t>>(std::span<const std::uint8_t>(raw));
                expert_orig_bytes_ += slice_bytes;
                expert_res_bytes_ += slice_bytes;
                planar_slots_[s] = std::move(pl);
            }
        }
        const double exp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
        std::fprintf(stderr,
                     "flash-fast rank %u/%u: experts [%u..%u] loaded %.3f -> %.3f GiB (-%.3f GiB, %u compact + %u planar) in %.2f s\n",
                     rank_, world_, first_expert_, first_expert_ + expert_count_ - 1,
                     double(expert_orig_bytes_) / gib, double(expert_res_bytes_) / gib,
                     double(expert_orig_bytes_ - expert_res_bytes_) / gib,
                     n_compact_, 36U - n_compact_, exp_sec);
    }

    void free_prefill_scratch() {
        auto f = [](auto *&p) { if (p) { (void)hipFree(p); p = nullptr; } };
        f(d_pf_w_bf16_); f(d_pf_w_bf16_2_); f(d_pf_x_bf16_); f(d_pf_c_bf16_); f(d_pf_emb_bf16_);
        f(d_pf_lanes_); f(d_pf_x_norm_); f(d_pf_shortcut_); f(d_pf_y_); f(d_pf_tmp_);
        f(d_pf_q_); f(d_pf_k_); f(d_pf_v_); f(d_pf_qkv_); f(d_pf_beta_); f(d_pf_decay_);
        f(d_pf_gate_); f(d_pf_idx_k_); f(d_pf_z_); f(d_pf_moe_logits_); f(d_pf_moe_ids_);
        f(d_pf_moe_wts_); f(d_pf_moe_act_); f(d_pf_moe_out_); f(d_pf_moe_up_);
        f(d_pf_sh_act_); f(d_pf_sh_out_); f(d_pf_tok_idx_); f(d_pf_tok_wts_);
        if (h_pf_moe_mixed_) { (void)hipHostFree(h_pf_moe_mixed_); h_pf_moe_mixed_ = nullptr; d_pf_moe_mixed_ = nullptr; }
        if (h_pf_moe_ids_) { (void)hipHostFree(h_pf_moe_ids_); h_pf_moe_ids_ = nullptr; }
        if (h_pf_moe_wts_) { (void)hipHostFree(h_pf_moe_wts_); h_pf_moe_wts_ = nullptr; }
        pf_cap_ = 0;
    }

    ~FlashFastRunner() {
        for (auto &g : g_layer_pre_) if (g) (void)hipGraphExecDestroy(g);
        for (auto &g : g_moe_post_) if (g) (void)hipGraphExecDestroy(g);
        if (g_lm_head_) (void)hipGraphExecDestroy(g_lm_head_);
        free_prefill_scratch();
#ifdef STRIX_NANO_USE_HIPBLAS
        if (blas_) (void)hipblasDestroy(blas_);
#endif
        (void)hipFree(d_emb_row_);
        (void)hipFree(d_lanes_);
        (void)hipFree(d_x_);
        (void)hipFree(d_x_norm_);
        (void)hipFree(d_y_);
        (void)hipFree(d_tmp_);
        (void)hipFree(d_shortcut_);
        (void)hipFree(d_q_);
        (void)hipFree(d_k_);
        (void)hipFree(d_v_);
        (void)hipFree(d_qkv_);
        (void)hipFree(d_beta_);
        (void)hipFree(d_decay_);
        (void)hipFree(d_gate_);
        (void)hipFree(d_idx_k_);
        (void)hipFree(d_idx_q_);
        (void)hipFree(d_idx_qr_);
        (void)hipFree(d_idx_w_);
        (void)hipFree(d_scores_);
        (void)hipFree(d_idx_ids_);
        (void)hipFree(d_z_);
        (void)hipFree(d_moe_logits_);
        (void)hipFree(d_moe_ids_);
        (void)hipFree(d_moe_wts_);
        (void)hipFree(d_moe_act_);
        (void)hipFree(d_moe_out_);
        (void)hipFree(d_moe_up_);
        (void)hipFree(d_sh_act_);
        (void)hipFree(d_sh_out_);
        (void)hipFree(d_hidden_);
        (void)hipFree(d_lm_val_);
        (void)hipFree(d_lm_idx_);
        (void)hipFree(d_best_id_);
        (void)hipHostFree(h_moe_mixed_);
        (void)hipHostFree(h_moe_ids_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    double dense_gib() const { return double(dense_bytes_) / (1024.0 * 1024.0 * 1024.0); }
    double head_gib() const { return double(output_head_.bytes) / (1024.0 * 1024.0 * 1024.0); }
    double expert_gib() const { return double(expert_res_bytes_) / (1024.0 * 1024.0 * 1024.0); }
    unsigned graphs_captured() const { return graphs_captured_; }
    unsigned graphs_replayed() const { return graphs_replayed_; }

    template <class EmitFn>
    void capture_and_launch(hipGraphExec_t &slot, EmitFn &&emit) {
        if (!use_hip_graphs_) {
            emit();
            return;
        }
        if (!slot) {
            hipGraph_t g = nullptr;
            gpu::check(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            emit();
            gpu::check(hipStreamEndCapture(stream_, &g));
            gpu::check(hipGraphInstantiate(&slot, g, nullptr, nullptr, 0));
            gpu::check(hipGraphDestroy(g));
            ++graphs_captured_;
        }
        gpu::check(hipGraphLaunch(slot, stream_));
        ++graphs_replayed_;
    }

    void ensure_prefill_scratch(unsigned max_t) {
        if (pf_cap_ >= max_t) return;
        free_prefill_scratch();
#ifdef STRIX_NANO_USE_HIPBLAS
        if (!blas_) {
            if (hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS)
                throw std::runtime_error("flash_fast: hipblasCreate failed");
            if (hipblasSetStream(blas_, stream_) != HIPBLAS_STATUS_SUCCESS)
                throw std::runtime_error("flash_fast: hipblasSetStream failed");
        }
#endif
        const std::size_t T = max_t;
        gpu::check(hipMalloc(&d_pf_w_bf16_, std::size_t(22528U) * kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_w_bf16_2_, std::size_t(kLatent) * kHidden * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_x_bf16_, T * 22528U * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_c_bf16_, T * 22528U * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_emb_bf16_, T * kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_lanes_, T * 3U * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_x_norm_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_shortcut_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_y_, T * 22528U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_tmp_, T * 22528U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_q_, T * 8192U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_k_, T * 15360U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_v_, T * 7680U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_qkv_, T * (40U * 704U) * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_beta_, T * 120U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_decay_, T * 40U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_gate_, T * 2560U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_idx_k_, T * 128U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_z_, T * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_logits_, T * kExperts * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_ids_, T * kTopK * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_pf_moe_wts_, T * kTopK * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_act_, T * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_out_, T * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_up_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_sh_act_, T * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_sh_out_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_tok_idx_, T * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_pf_tok_wts_, T * sizeof(float)));
        gpu::check(hipHostMalloc(&h_pf_moe_mixed_, T * kLatent * sizeof(float), hipHostMallocMapped));
        gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_pf_moe_mixed_), h_pf_moe_mixed_, 0));
        gpu::check(hipHostMalloc(&h_pf_moe_ids_, T * kTopK * sizeof(unsigned), hipHostMallocMapped));
        gpu::check(hipHostMalloc(&h_pf_moe_wts_, T * kTopK * sizeof(float), hipHostMallocMapped));
        pf_cap_ = max_t;
    }

    const std::uint16_t *dequant_dense_to_bf16(const DenseMat &m) {
        if (m.fmt == DenseFormat::BF16)
            return reinterpret_cast<const std::uint16_t *>(m.ptr);
        const std::size_t n_elem = std::size_t(m.rows) * m.cols;
        if (m.fmt == DenseFormat::IU4) {
            const std::size_t n_groups = n_elem / 64U;
            const std::size_t packed_bytes = n_elem / 2U;
            gguf_nano::dequant_iu4_g64_soa_to_bf16_kernel<<<unsigned((n_groups + 255U) / 256U), 256, 0, stream_>>>(
                m.ptr,
                reinterpret_cast<const std::uint16_t *>(m.ptr + packed_bytes),
                d_pf_w_bf16_, n_groups);
        } else {
            const std::size_t n_blocks = n_elem / 32U;
            gguf_nano::dequant_q8_0_soa_to_bf16_kernel<<<unsigned((n_blocks + 255U) / 256U), 256, 0, stream_>>>(
                reinterpret_cast<const std::int8_t *>(m.ptr),
                reinterpret_cast<const std::uint16_t *>(m.ptr + n_elem),
                d_pf_w_bf16_, n_blocks);
        }
        return d_pf_w_bf16_;
    }

    void gemm_bf16_raw(const std::uint16_t *W_bf16, const std::uint16_t *X_bf16,
                       std::uint16_t *Y_bf16, unsigned M, unsigned k, unsigned rows) {
#ifdef STRIX_NANO_USE_HIPBLAS
        const float alpha = 1.0f, beta = 0.0f;
        hipblasStatus_t st = hipblasGemmEx(
            blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, int(rows), int(M), int(k), &alpha,
            W_bf16, HIP_R_16BF, int(k),
            X_bf16, HIP_R_16BF, int(k), &beta,
            Y_bf16, HIP_R_16BF, int(rows),
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        if (st != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("flash_fast: hipblasGemmEx(BF16->BF16) failed: " + std::to_string(int(st)));
#else
        (void)W_bf16; (void)X_bf16; (void)Y_bf16; (void)M; (void)k; (void)rows;
        throw std::runtime_error("flash_fast: built without STRIX_NANO_USE_HIPBLAS");
#endif
    }

    void gemm_dense(const DenseMat &m, const float *x_f32, float *y_f32, unsigned T, float clamp = -1.0f) {
        const std::size_t nx = std::size_t(T) * m.cols;
        const std::size_t ny = std::size_t(T) * m.rows;
        f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(x_f32, d_pf_x_bf16_, nx);
        const std::uint16_t *w_bf16 = dequant_dense_to_bf16(m);
        gemm_bf16_raw(w_bf16, d_pf_x_bf16_, d_pf_c_bf16_, T, m.cols, m.rows);
        bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(d_pf_c_bf16_, y_f32, ny, clamp);
    }

    template <class ExchangeBatchFn>
    void forward_prefill_chunk(std::span<const unsigned> tokens, ExchangeBatchFn &&exchange_batch) {
        const unsigned T = unsigned(tokens.size());
        if (T == 0) return;
        ensure_prefill_scratch(T);

        // 1. Batch-fetch BF16 embedding rows into host staging and upload once
        std::vector<std::uint16_t> emb_host(std::size_t(T) * kD);
        for (unsigned t = 0; t < T; ++t) {
            weight::Slice row_slice;
            auto st = weight::subslice(emb_slice_, {size_t(tokens[t]) * kD * 2U, kD * 2U}, row_slice);
            if (!st) throw std::runtime_error(st.detail);
            weight::check_read(weight::read_slice(row_slice,
                std::as_writable_bytes(std::span(emb_host.data() + size_t(t) * kD, kD))));
        }
        gpu::check(hipMemcpyAsync(d_pf_emb_bf16_, emb_host.data(), emb_host.size() * 2U,
                                  hipMemcpyHostToDevice, stream_));
        init_lanes_from_bf16_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
            d_pf_emb_bf16_, d_pf_lanes_, kD, T);

        std::vector<std::vector<std::pair<unsigned, unsigned>>> exp_bins(expert_count_);
        std::vector<unsigned> h_tok_idx;
        std::vector<float> h_tok_wts;

        for (unsigned l = 0; l < 92; ++l) {
            if (pattern_[l] == 'E') continue;
            auto &fl = layers_[l];

            if (fl.has_moe) {
                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                    d_pf_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_pf_shortcut_, kD, 1e-5f);
            }

            if (fl.kind == 'M' || fl.kind == '*') {
                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                    d_pf_lanes_, fl.attn_read, fl.attn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                if (fl.kind == 'M') {
                    auto &g = *fl.gdp;
                    const std::size_t nx = std::size_t(T) * kD;
                    f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(
                        d_pf_x_norm_, d_pf_x_bf16_, nx);
                    auto proj_x = [&](const DenseMat &w, float *out) {
                        const std::uint16_t *wb = dequant_dense_to_bf16(w);
                        gemm_bf16_raw(wb, d_pf_x_bf16_, d_pf_c_bf16_, T, w.cols, w.rows);
                        const std::size_t ny = std::size_t(T) * w.rows;
                        bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_c_bf16_, out, ny, -1.0f);
                    };
                    proj_x(g.wq, d_pf_q_);
                    proj_x(g.wk, d_pf_k_);
                    proj_x(g.wv, d_pf_v_);
                    proj_x(g.w_beta, d_pf_beta_);
                    proj_x(g.w_decay, d_pf_decay_);
                    proj_x(g.wo_gate, d_pf_gate_);
                    scatter_qkv_batch_kernel<<<dim3((40U * 704U + 255U) / 256U, T), 256, 0, stream_>>>(
                        d_pf_q_, d_pf_k_, d_pf_v_, d_pf_qkv_, T);
                    recurrence_batch_kernel<128, 64, 3, 4><<<40, 256, 0, stream_>>>(
                        g.memory->p, g.history->p, d_pf_qkv_, g.taps->p, d_pf_beta_, d_pf_decay_,
                        g.a_log->p, g.dt_bias->p, d_pf_gate_, g.o_norm->p, d_pf_y_, T,
                        -20.0f, 1e-5f, 1e-6f);
                    gemm_dense(g.wo, d_pf_y_, d_pf_tmp_, T);
                    wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                        d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                } else {
                    auto &d = *fl.dsa;
                    const std::size_t nx = std::size_t(T) * kD;
                    f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(
                        d_pf_x_norm_, d_pf_x_bf16_, nx);
                    auto proj_x = [&](const DenseMat &w, float *out) {
                        const std::uint16_t *wb = dequant_dense_to_bf16(w);
                        gemm_bf16_raw(wb, d_pf_x_bf16_, d_pf_c_bf16_, T, w.cols, w.rows);
                        const std::size_t ny = std::size_t(T) * w.rows;
                        bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_c_bf16_, out, ny, -1.0f);
                    };
                    proj_x(d.idx_wk, d_pf_idx_k_);
                    rms_norm_out_batch_kernel<<<T, 256, 0, stream_>>>(
                        d_pf_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_pf_idx_k_, 128U, 1e-6f);
                    append_e4m3_batch_kernel<<<dim3(1, T), 128, 0, stream_>>>(
                        d_pf_idx_k_, d.idx_keys->p, d.idx_scales->p, 128U, d.used, 1U);
                    proj_x(d.wq, d_pf_q_);
                    proj_x(d.wk, d_pf_k_);
                    proj_x(d.wv, d_pf_v_);
                    append_e4m3_batch_kernel<<<dim3(2, T), 128, 0, stream_>>>(
                        d_pf_k_, d.kv->p, d.kv_scales->p, 256U, d.used, 2U);
                    append_e4m3_batch_kernel<<<dim3(2, T), 128, 0, stream_>>>(
                        d_pf_v_, d.kv->p + 256U, d.kv_scales->p + 2U, 256U, d.used, 2U);
                    const unsigned total_n = d.used + T;
                    if (total_n <= 2048U) {
                        selected_causal_batch_kernel<<<dim3(32, T), 256, size_t(total_n) * sizeof(float), stream_>>>(
                            d.kv->p, d.kv_scales->p, d_pf_q_, d_pf_y_, d.used, 256U);
                    } else {
                        for (unsigned tok = 0; tok < T; ++tok) {
                            const unsigned n = d.used + tok + 1U;
                            const float *xn = d_pf_x_norm_ + size_t(tok) * kD;
                            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                                xn, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
                            gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
                            gemv(d.idx_weights, xn, d_idx_w_);
                            round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
                            gpu::index_scores<<<(n + 255U) / 256U, 256, 0, stream_>>>(
                                d.idx_keys->p, d.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n, 128U, 8U);
                            fill_iota_kernel<<<(n + 255U) / 256U, 256, 0, stream_>>>(d_idx_ids_, n);
                            gpu::check(hipStreamSynchronize(stream_));
                            thrust::stable_sort_by_key(thrust::device, d_scores_, d_scores_ + n, d_idx_ids_,
                                                       thrust::greater<float>());
                            selected_fast_kernel<<<32, 256, size_t(2048U) * sizeof(float), stream_>>>(
                                d.kv->p, d.kv_scales->p, d_idx_ids_,
                                d_pf_q_ + size_t(tok) * 8192U, d_pf_y_ + size_t(tok) * 8192U, 2048U, 256U);
                        }
                    }
                    d.used = total_n;
                    gemm_dense(d.wo, d_pf_y_, d_pf_tmp_, T);
                    wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                        d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                }
            }

            if (fl.has_moe || fl.kind == '-') {
                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                    d_pf_lanes_, fl.ffn_read, fl.ffn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                if (fl.has_moe) {
                    auto &m = *fl.moe;
                    const unsigned slot = m.slot;
                    // Batch down_proj & gate from d_pf_shortcut_
                    const std::size_t nx = std::size_t(T) * kD;
                    f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(
                        d_pf_shortcut_, d_pf_x_bf16_, nx);
                    {
                        const std::uint16_t *wb = dequant_dense_to_bf16(m.down_proj);
                        gemm_bf16_raw(wb, d_pf_x_bf16_, d_pf_c_bf16_, T, m.down_proj.cols, m.down_proj.rows);
                        const std::size_t ny = std::size_t(T) * m.down_proj.rows;
                        bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_c_bf16_, d_pf_z_, ny, -1.0f);
                    }
                    {
                        const std::uint16_t *wb = dequant_dense_to_bf16(m.gate);
                        gemm_bf16_raw(wb, d_pf_x_bf16_, d_pf_c_bf16_, T, m.gate.cols, m.gate.rows);
                        const std::size_t ny = std::size_t(T) * m.gate.rows;
                        bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_c_bf16_, d_pf_moe_logits_, ny, -1.0f);
                    }
                    route_batch_kernel<<<T, 1, 0, stream_>>>(
                        d_pf_moe_logits_, m.router_biases->p, kExperts, kTopK, d_pf_moe_ids_, d_pf_moe_wts_);
                    gpu::check(hipMemsetAsync(d_pf_moe_mixed_, 0, std::size_t(T) * kLatent * sizeof(float), stream_));
                    gpu::check(hipMemcpyAsync(h_pf_moe_ids_, d_pf_moe_ids_, std::size_t(T) * kTopK * sizeof(unsigned),
                                              hipMemcpyDeviceToHost, stream_));
                    gpu::check(hipMemcpyAsync(h_pf_moe_wts_, d_pf_moe_wts_, std::size_t(T) * kTopK * sizeof(float),
                                              hipMemcpyDeviceToHost, stream_));
                    gpu::check(hipStreamSynchronize(stream_));

                    // Group all tokens routed to each local expert ID -> read each expert weight ONCE!
                    for (auto &b : exp_bins) b.clear();
                    for (unsigned t = 0; t < T; ++t) {
                        for (unsigned i = 0; i < kTopK; ++i) {
                            const unsigned gid = h_pf_moe_ids_[size_t(t) * kTopK + i];
                            if (gid >= first_expert_ && gid < first_expert_ + expert_count_)
                                exp_bins[gid - first_expert_].emplace_back(t, i);
                        }
                    }

                    for (unsigned lid = 0; lid < expert_count_; ++lid) {
                        const auto &bin = exp_bins[lid];
                        if (bin.empty()) continue;
                        const unsigned cnt = unsigned(bin.size());
                        if (cnt == 1) {
                            const unsigned t = bin[0].first;
                            const unsigned i = bin[0].second;
                            const float *zt = d_pf_z_ + size_t(t) * kLatent;
                            float *mt = d_pf_moe_mixed_ + size_t(t) * kLatent;
                            if (slot < n_compact_) {
                                compact_slots_[slot]->run_expert(lid, zt, d_moe_act_, d_moe_out_, kClamp, stream_);
                                gpu::accumulate<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
                                    mt, d_moe_out_, kLatent, kRoutedScale, d_pf_moe_wts_ + size_t(t) * kTopK, i);
                            } else {
                                const auto &pl = *planar_slots_[slot];
                                const std::uint8_t *eb = pl.bytes->p + std::size_t(lid) * pl.stride;
                                const std::size_t w1_w_bytes = std::size_t(kHidden) * (kLatent / 2U);
                                const std::size_t w1_s_bytes = std::size_t(kHidden) * (kLatent / 32U);
                                const std::size_t w2_w_bytes = std::size_t(kLatent) * (kHidden / 2U);
                                k_planar_matvec_fast<4, false><<<(kHidden + 3U) / 4U, 128, 0, stream_>>>(
                                    eb, eb + w1_w_bytes, zt, d_moe_act_, kLatent, kHidden, kClamp);
                                k_planar_matvec_fast<4, true><<<(kLatent + 3U) / 4U, 128, 0, stream_>>>(
                                    eb + w1_w_bytes + w1_s_bytes, eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
                                    d_moe_act_, mt, kHidden, kLatent, -1.0f,
                                    kRoutedScale, d_pf_moe_wts_ + size_t(t) * kTopK, i);
                            }
                            continue;
                        }
                        // Batched GEMM over all `cnt` tokens routed to expert `lid`
                        h_tok_idx.resize(cnt);
                        h_tok_wts.resize(cnt);
                        for (unsigned b = 0; b < cnt; ++b) {
                            h_tok_idx[b] = bin[b].first;
                            h_tok_wts[b] = h_pf_moe_wts_[size_t(bin[b].first) * kTopK + bin[b].second];
                        }
                        gpu::check(hipMemcpyAsync(d_pf_tok_idx_, h_tok_idx.data(), cnt * sizeof(unsigned),
                                                  hipMemcpyHostToDevice, stream_));
                        gpu::check(hipMemcpyAsync(d_pf_tok_wts_, h_tok_wts.data(), cnt * sizeof(float),
                                                  hipMemcpyHostToDevice, stream_));
                        gather_bf16_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                            d_pf_z_, d_pf_tok_idx_, d_pf_x_bf16_, kLatent, cnt);
                        if (slot < n_compact_) {
                            const auto &cl = *compact_slots_[slot];
                            const unsigned alive = cl.alive_counts[lid];
                            if (alive == 0) continue;
                            const auto view = cl.view();
                            const std::size_t g1 = std::size_t(alive) * (kLatent / 32U);
                            const std::size_t e2 = std::size_t(kLatent) * alive;
                            dequant_compact_w1_to_bf16_kernel<<<unsigned((g1 + 255U) / 256U), 256, 0, stream_>>>(
                                view, lid, d_pf_w_bf16_);
                            gemm_bf16_raw(d_pf_w_bf16_, d_pf_x_bf16_, d_pf_c_bf16_, cnt, kLatent, alive);
                            const std::size_t n_act = std::size_t(cnt) * alive;
                            bf16_to_f32_clamp_kernel<<<unsigned((n_act + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_c_bf16_, d_pf_moe_act_, n_act, kClamp);
                            f32_to_bf16_batch_kernel<<<unsigned((n_act + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_moe_act_, d_pf_x_bf16_, n_act);
                            dequant_compact_w2_to_bf16_kernel<<<unsigned((e2 + 255U) / 256U), 256, 0, stream_>>>(
                                view, lid, d_pf_w_bf16_2_);
                            gemm_bf16_raw(d_pf_w_bf16_2_, d_pf_x_bf16_, d_pf_c_bf16_, cnt, alive, kLatent);
                            scatter_accum_bf16_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                                d_pf_c_bf16_, d_pf_tok_idx_, d_pf_tok_wts_, d_pf_moe_mixed_, kLatent, cnt, kRoutedScale);
                        } else {
                            const auto &pl = *planar_slots_[slot];
                            const std::uint8_t *eb = pl.bytes->p + std::size_t(lid) * pl.stride;
                            const std::size_t w1_w_bytes = std::size_t(kHidden) * (kLatent / 2U);
                            const std::size_t w1_s_bytes = std::size_t(kHidden) * (kLatent / 32U);
                            const std::size_t w2_w_bytes = std::size_t(kLatent) * (kHidden / 2U);
                            const std::size_t g1 = std::size_t(kHidden) * (kLatent / 32U);
                            const std::size_t g2 = std::size_t(kLatent) * (kHidden / 32U);
                            dequant_planar_mxfp4_to_bf16_kernel<<<unsigned((g1 + 255U) / 256U), 256, 0, stream_>>>(
                                eb, eb + w1_w_bytes, d_pf_w_bf16_, g1);
                            gemm_bf16_raw(d_pf_w_bf16_, d_pf_x_bf16_, d_pf_c_bf16_, cnt, kLatent, kHidden);
                            const std::size_t n_act = std::size_t(cnt) * kHidden;
                            bf16_to_f32_clamp_kernel<<<unsigned((n_act + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_c_bf16_, d_pf_moe_act_, n_act, kClamp);
                            f32_to_bf16_batch_kernel<<<unsigned((n_act + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_moe_act_, d_pf_x_bf16_, n_act);
                            dequant_planar_mxfp4_to_bf16_kernel<<<unsigned((g2 + 255U) / 256U), 256, 0, stream_>>>(
                                eb + w1_w_bytes + w1_s_bytes, eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
                                d_pf_w_bf16_2_, g2);
                            gemm_bf16_raw(d_pf_w_bf16_2_, d_pf_x_bf16_, d_pf_c_bf16_, cnt, kHidden, kLatent);
                            scatter_accum_bf16_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                                d_pf_c_bf16_, d_pf_tok_idx_, d_pf_tok_wts_, d_pf_moe_mixed_, kLatent, cnt, kRoutedScale);
                        }
                    }

                    // Overlap shared_experts (batched GEMM!) with 1 batched EP2 USB4 exchange per MoE layer!
                    if (world_ > 1) {
                        gpu::check(hipStreamSynchronize(stream_));
                        gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                        gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                        exchange_batch(std::span<const unsigned>(h_pf_moe_ids_, std::size_t(T) * kTopK),
                                       h_pf_moe_mixed_, std::size_t(T) * kLatent);
                        std::atomic_thread_fence(std::memory_order_release);
                    } else {
                        gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                        gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                    }

                    rms_norm_out_batch_kernel<<<T, 256, 0, stream_>>>(
                        d_pf_moe_mixed_, m.routed_norm->p, nullptr, d_pf_moe_out_, kLatent, 1e-5f);
                    gemm_dense(m.up_proj, d_pf_moe_out_, d_pf_moe_up_, T);
                    vec_add_into_batch_kernel<<<unsigned((std::size_t(T) * kD + 255U) / 256U), 256, 0, stream_>>>(
                        d_pf_tmp_, d_pf_moe_up_, d_pf_sh_out_, std::size_t(T) * kD);
                    wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                        d_pf_lanes_, fl.ffn_write, d_pf_tmp_, kD, T);
                } else {
                    auto &ff = *fl.dense_ffn;
                    gemm_dense(ff.w1, d_pf_x_norm_, d_pf_y_, T, kClamp);
                    gemm_dense(ff.w2, d_pf_y_, d_pf_tmp_, T);
                    wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                        d_pf_lanes_, fl.ffn_write, d_pf_tmp_, kD, T);
                }
            }
        }

        // Copy last row lanes -> d_lanes_ and compute final d_hidden_
        gpu::check(hipMemcpyAsync(d_lanes_, d_pf_lanes_ + std::size_t(T - 1U) * 3U * kD,
                                  3U * kD * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
            d_lanes_, final_read_, final_norm_->p, d_hidden_, kD, 1e-5f);
        gpu::check(hipStreamSynchronize(stream_));
    }

    // 100% GPU-resident forward pass for one token ID.
    // Calls exchange_partial(ids, h_moe_mixed_) once per MoE layer when EP2 is active.
    struct ProfStats {
        double attn_s = 0, moe_route_s = 0, moe_comp_s = 0, moe_plan_s = 0, moe_ep2_s = 0, moe_post_s = 0, ffn_s = 0, lm_s = 0;
        unsigned tokens = 0, comp_experts = 0, plan_experts = 0;
    };
    ProfStats prof_{};

    void print_prof(const char *tag) const {
        if (!prof_en_ || prof_.tokens == 0) return;
        const double inv = 1000.0 / double(prof_.tokens);
        const double tot = (prof_.attn_s + prof_.moe_route_s + prof_.moe_comp_s + prof_.moe_plan_s +
                            prof_.moe_ep2_s + prof_.moe_post_s + prof_.ffn_s + prof_.lm_s) * inv;
        std::fprintf(stderr,
                     "PROF[%s] (%u tok) total=%.2f ms/tok | attn=%.2f route=%.2f comp=%.2f(%u) plan=%.2f(%u) ep2=%.2f post=%.2f ffn=%.2f lm=%.2f\n",
                     tag, prof_.tokens, tot,
                     prof_.attn_s * inv, prof_.moe_route_s * inv,
                     prof_.moe_comp_s * inv, prof_.comp_experts,
                     prof_.moe_plan_s * inv, prof_.plan_experts,
                     prof_.moe_ep2_s * inv, prof_.moe_post_s * inv,
                     prof_.ffn_s * inv, prof_.lm_s * inv);
    }

    void reset_prof() { prof_ = ProfStats{}; }

    template <class ExchangeFn>
    void forward_token(unsigned token_id, ExchangeFn &&exchange_partial) {
        using PClk = std::chrono::steady_clock;
        auto pnow = []() { return PClk::now(); };
        auto pdiff = [](PClk::time_point a, PClk::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };
        if (prof_en_) prof_.tokens++;
        // 1. Fetch 1 BF16 embedding row (11 KiB) and broadcast into 3 lanes on GPU
        weight::Slice row_slice;
        auto status = weight::subslice(emb_slice_, {size_t(token_id) * kD * 2U, kD * 2U}, row_slice);
        if (!status) throw std::runtime_error(status.detail);
        std::array<std::uint16_t, kD> row_bf16;
        weight::check_read(weight::read_slice(row_slice, std::as_writable_bytes(std::span(row_bf16))));
        gpu::check(hipMemcpyAsync(d_emb_row_, row_bf16.data(), kD * 2U, hipMemcpyHostToDevice, stream_));
        init_lanes_from_bf16_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_emb_row_, d_lanes_, kD);

        for (unsigned l = 0; l < 92; ++l) {
            if (pattern_[l] == 'E') continue;
            auto &fl = layers_[l];

            // Attention half ('M' or '*') + MoE pre-route (capturable into HIP Graph for 'M' layers!)
            const auto pa0 = prof_en_ ? pnow() : PClk::time_point{};
            auto emit_attn = [&]() {
            if (fl.has_moe) {
                wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
                    d_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_shortcut_, kD, 1e-5f);
            }
            if (fl.kind == 'M' || fl.kind == '*') {
            wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
                d_lanes_, fl.attn_read, fl.attn_norm->p, d_x_norm_, kD, 1e-5f);
            if (fl.kind == 'M') {
                auto &g = *fl.gdp;
                if (dense_fmt_ == DenseFormat::IU4) {
                    const unsigned tot_r = 40U * 128U + 40U * 384U + 40U * 192U + 120U + 40U + 2560U;
                    gguf_nano::matmat_iu4_g64_soa_gdp6_hip_kernel<4, 1><<<(tot_r + 3U) / 4U, 128, 0, stream_>>>(
                        g.wq.ptr, d_q_, 40U * 128U,
                        g.wk.ptr, d_k_, 40U * 384U,
                        g.wv.ptr, d_v_, 40U * 192U,
                        g.w_beta.ptr, d_beta_, 120U,
                        g.w_decay.ptr, d_decay_, 40U,
                        g.wo_gate.ptr, d_gate_, 2560U,
                        d_x_norm_, kD);
                    scatter_qkv_kernel<<<(40U * 704U + 255U) / 256U, 256, 0, stream_>>>(d_q_, d_k_, d_v_, d_qkv_);
                } else {
                    gemv(g.wq, d_x_norm_, d_q_);
                    gemv(g.wk, d_x_norm_, d_k_);
                    gemv(g.wv, d_x_norm_, d_v_);
                    scatter_qkv_kernel<<<(40U * 704U + 255U) / 256U, 256, 0, stream_>>>(d_q_, d_k_, d_v_, d_qkv_);
                    gemv(g.w_beta, d_x_norm_, d_beta_);
                    gemv(g.w_decay, d_x_norm_, d_decay_);
                    gemv(g.wo_gate, d_x_norm_, d_gate_);
                }
                gpu::recurrence<128, 64, 3, 4><<<40, 256, 0, stream_>>>(
                    g.memory->p, g.history->p, d_qkv_, g.taps->p, d_beta_, d_decay_,
                    g.a_log->p, g.dt_bias->p, d_gate_, g.o_norm->p, d_y_, -20.0f, 1e-5f, 1e-6f);
                gemv(g.wo, d_y_, d_tmp_);
                wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.attn_write, d_tmp_, kD);
            } else {
                auto &d = *fl.dsa;
                // Indexer keys
                gemv(d.idx_wk, d_x_norm_, d_idx_k_);
                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                    d_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_idx_k_, 128U, 1e-6f);
                append_e4m3_kernel<<<1, 128, 0, stream_>>>(
                    d_idx_k_, d.idx_keys->p + size_t(d.used) * 128U, d.idx_scales->p + d.used, 128U);
                // Main Q, K, V
                gemv(d.wq, d_x_norm_, d_q_);
                gemv(d.wk, d_x_norm_, d_k_);
                gemv(d.wv, d_x_norm_, d_v_);
                append_e4m3_kernel<<<2, 128, 0, stream_>>>(
                    d_k_, d.kv->p + size_t(d.used * 2U) * 256U, d.kv_scales->p + size_t(d.used * 2U) * 2U, 256U);
                append_e4m3_kernel<<<2, 128, 0, stream_>>>(
                    d_v_, d.kv->p + size_t(d.used * 2U + 1U) * 256U, d.kv_scales->p + size_t(d.used * 2U + 1U) * 2U, 256U);
                const unsigned n = d.used + 1U;
                const unsigned *sel_ptr = nullptr;
                unsigned k_sel = n;
                if (n > 2048U) {
                    rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                        d_x_norm_, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
                    gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
                    gemv(d.idx_weights, d_x_norm_, d_idx_w_);
                    round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
                    gpu::index_scores<<<(n + 255U) / 256U, 256, 0, stream_>>>(
                        d.idx_keys->p, d.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n, 128U, 8U);
                    fill_iota_kernel<<<(n + 255U) / 256U, 256, 0, stream_>>>(d_idx_ids_, n);
                    gpu::check(hipStreamSynchronize(stream_));
                    thrust::stable_sort_by_key(thrust::device, d_scores_, d_scores_ + n, d_idx_ids_,
                                               thrust::greater<float>());
                    sel_ptr = d_idx_ids_;
                    k_sel = 2048U;
                }
                selected_fast_kernel<<<32, 256, size_t(k_sel) * sizeof(float), stream_>>>(
                    d.kv->p, d.kv_scales->p, sel_ptr, d_q_, d_y_, k_sel, 256U);
                d.used = n;
                gemv(d.wo, d_y_, d_tmp_);
                wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.attn_write, d_tmp_, kD);
            }
            }
            }; // end emit_attn

            if (fl.kind == 'M' && fl.has_moe) {
                auto &m = *fl.moe;
                capture_and_launch(g_layer_pre_[l], [&]() {
                    emit_attn();
                    wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
                        d_lanes_, fl.ffn_read, fl.ffn_norm->p, d_x_norm_, kD, 1e-5f);
                    gemv(m.down_proj, d_shortcut_, d_z_);
                    gemv(m.gate, d_shortcut_, d_moe_logits_);
                    gpu::route<<<1, 1, 0, stream_>>>(d_moe_logits_, m.router_biases->p, kExperts, kTopK,
                                                     d_moe_ids_, d_moe_wts_);
                    gpu::check(hipMemsetAsync(d_moe_mixed_, 0, kLatent * sizeof(float), stream_));
                });
            } else if (fl.kind == 'M') {
                capture_and_launch(g_layer_pre_[l], [&]() { emit_attn(); });
            } else {
                emit_attn();
            }

            // FFN / MoE half (pure 'M' layers without following 'E' have no FFN)
            if (prof_en_) {
                gpu::check(hipStreamSynchronize(stream_));
                prof_.attn_s += pdiff(pa0, pnow());
            }
            if (fl.has_moe || fl.kind == '-') {
            if (!(fl.kind == 'M' && fl.has_moe)) {
                wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
                    d_lanes_, fl.ffn_read, fl.ffn_norm->p, d_x_norm_, kD, 1e-5f);
            }
            if (fl.has_moe) {
                auto &m = *fl.moe;
                const unsigned slot = m.slot;
                const auto pr0 = prof_en_ ? pnow() : PClk::time_point{};
                // Down-proj & route already captured in g_layer_pre_[l] when fl.kind == 'M'
                if (fl.kind != 'M') {
                    gemv(m.down_proj, d_shortcut_, d_z_);
                    gemv(m.gate, d_shortcut_, d_moe_logits_);
                    gpu::route<<<1, 1, 0, stream_>>>(d_moe_logits_, m.router_biases->p, kExperts, kTopK,
                                                     d_moe_ids_, d_moe_wts_);
                    gpu::check(hipMemsetAsync(d_moe_mixed_, 0, kLatent * sizeof(float), stream_));
                }
                gpu::check(hipMemcpyAsync(h_moe_ids_, d_moe_ids_, kTopK * sizeof(unsigned),
                                          hipMemcpyDeviceToHost, stream_));
                gpu::check(hipStreamSynchronize(stream_));
                if (prof_en_) prof_.moe_route_s += pdiff(pr0, pnow());

                // Execute only the experts owned by this rank
                for (unsigned i = 0; i < kTopK; ++i) {
                    const unsigned gid = h_moe_ids_[i];
                    if (gid < first_expert_ || gid >= first_expert_ + expert_count_) continue;
                    const unsigned lid = gid - first_expert_;
                    const auto pe0 = prof_en_ ? pnow() : PClk::time_point{};
                    if (slot < n_compact_) {
                        compact_slots_[slot]->run_expert(lid, d_z_, d_moe_act_, d_moe_out_, kClamp, stream_);
                        gpu::accumulate<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
                            d_moe_mixed_, d_moe_out_, kLatent, kRoutedScale, d_moe_wts_, i);
                        if (prof_en_) {
                            gpu::check(hipStreamSynchronize(stream_));
                            prof_.moe_comp_s += pdiff(pe0, pnow());
                            prof_.comp_experts++;
                        }
                    } else {
                        const auto &pl = *planar_slots_[slot];
                        const std::uint8_t *eb = pl.bytes->p + std::size_t(lid) * pl.stride;
                        const std::size_t w1_w_bytes = std::size_t(kHidden) * (kLatent / 2U);
                        const std::size_t w1_s_bytes = std::size_t(kHidden) * (kLatent / 32U);
                        const std::size_t w2_w_bytes = std::size_t(kLatent) * (kHidden / 2U);
                        const std::uint8_t *w1_w = eb;
                        const std::uint8_t *w1_s = eb + w1_w_bytes;
                        const std::uint8_t *w2_w = w1_s + w1_s_bytes;
                        const std::uint8_t *w2_s = w2_w + w2_w_bytes;
                        k_planar_matvec_fast<4, false><<<(kHidden + 3U) / 4U, 128, 0, stream_>>>(
                            w1_w, w1_s, d_z_, d_moe_act_, kLatent, kHidden, kClamp);
                        k_planar_matvec_fast<4, true><<<(kLatent + 3U) / 4U, 128, 0, stream_>>>(
                            w2_w, w2_s, d_moe_act_, d_moe_mixed_, kHidden, kLatent, -1.0f,
                            kRoutedScale, d_moe_wts_, i);
                        if (prof_en_) {
                            gpu::check(hipStreamSynchronize(stream_));
                            prof_.moe_plan_s += pdiff(pe0, pnow());
                            prof_.plan_experts++;
                        }
                    }
                }

                // Overlap shared_experts.w1/w2 (independent of peer!) with EP2 USB4 exchange!
                // Note: shared_experts runs on stream_ AFTER d_moe_mixed_ is done.
                // We sync the routed sum first ONLY on a tiny event/sync, OR launch shared on a side stream.
                // Even simpler: compute shared_experts RIGHT BEFORE exchange_partial only if world_==1;
                // when world_>1, d_moe_mixed_ is already computed on stream_ -> sync stream_, launch
                // shared_experts ASYNC on stream_, and while GPU runs shared_experts, CPU runs USB4 exchange!
                if (world_ > 1) {
                    const auto px0 = prof_en_ ? pnow() : PClk::time_point{};
                    gpu::check(hipStreamSynchronize(stream_));
                    // Start shared_experts asynchronously on GPU while CPU exchanges 6 KiB over USB4!
                    gemv(m.shared_w1, d_x_norm_, d_sh_act_, kClamp);
                    gemv(m.shared_w2, d_sh_act_, d_sh_out_);
                    exchange_partial(std::span<const unsigned>(h_moe_ids_, kTopK), h_moe_mixed_);
                    std::atomic_thread_fence(std::memory_order_release);
                    if (prof_en_) prof_.moe_ep2_s += pdiff(px0, pnow());
                } else {
                    gemv(m.shared_w1, d_x_norm_, d_sh_act_, kClamp);
                    gemv(m.shared_w2, d_sh_act_, d_sh_out_);
                }

                // Routed norm -> up_proj + add already-launched shared_experts (HIP-graph captured!)
                const auto pp0 = prof_en_ ? pnow() : PClk::time_point{};
                capture_and_launch(g_moe_post_[slot], [&]() {
                    rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                        d_moe_mixed_, m.routed_norm->p, nullptr, d_moe_out_, kLatent, 1e-5f);
                    gemv(m.up_proj, d_moe_out_, d_moe_up_);
                    vec_add_into_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_tmp_, d_moe_up_, d_sh_out_, kD);
                    wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.ffn_write, d_tmp_, kD);
                });
                if (prof_en_) {
                    gpu::check(hipStreamSynchronize(stream_));
                    prof_.moe_post_s += pdiff(pp0, pnow());
                }
            } else {
                const auto pf0 = prof_en_ ? pnow() : PClk::time_point{};
                auto &ff = *fl.dense_ffn;
                capture_and_launch(g_layer_pre_[l], [&]() {
                    gemv(ff.w1, d_x_norm_, d_y_, kClamp);
                    gemv(ff.w2, d_y_, d_tmp_);
                    wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.ffn_write, d_tmp_, kD);
                });
                if (prof_en_) {
                    gpu::check(hipStreamSynchronize(stream_));
                    prof_.ffn_s += pdiff(pf0, pnow());
                }
            }
            }
        }

        // Final wide-residual readout & RMSNorm
        wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
            d_lanes_, final_read_, final_norm_->p, d_hidden_, kD, 1e-5f);
    }

    // Single-pass GPU LM head argmax -> returns 1 token ID (no 1 MiB logits D2H!)
    unsigned select_next() {
        const auto t0 = prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const unsigned lm_blocks = (kVocab + 3U) / 4U;
        capture_and_launch(g_lm_head_, [&]() {
            if (output_head_.fmt == DenseFormat::IU4) {
                lm_head_argmax_iu4_g64_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, d_hidden_, d_lm_val_, d_lm_idx_, kD, kVocab);
            } else if (output_head_.fmt == DenseFormat::Q8_0) {
                lm_head_argmax_q8_0_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, d_hidden_, d_lm_val_, d_lm_idx_, kD, kVocab);
            } else {
                lm_head_argmax_bf16_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    reinterpret_cast<const std::uint16_t *>(output_head_.ptr), d_hidden_, d_lm_val_, d_lm_idx_, kD, kVocab);
            }
            argmax_reduce_final_kernel<<<1, 256, 0, stream_>>>(d_lm_val_, d_lm_idx_, lm_blocks, d_best_id_);
        });
        unsigned id = 0;
        gpu::check(hipMemcpyAsync(&id, d_best_id_, sizeof(unsigned), hipMemcpyDeviceToHost, stream_));
        gpu::check(hipStreamSynchronize(stream_));
        if (prof_en_) prof_.lm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return id;
    }

    std::uint64_t hidden_digest() {
        std::vector<float> h(kD);
        gpu::check(hipMemcpyAsync(h.data(), d_hidden_, kD * sizeof(float), hipMemcpyDeviceToHost, stream_));
        gpu::check(hipStreamSynchronize(stream_));
        std::uint64_t digest = 14695981039346656037ULL;
        for (auto byte : std::as_bytes(std::span<const float>(h)))
            digest = (digest ^ std::uint64_t(byte)) * 1099511628211ULL;
        return digest;
    }
};

} // namespace strix::nemochonk::flash_fast

#endif // __HIPCC__
