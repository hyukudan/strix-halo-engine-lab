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
#include "flash_w4a16.cuh"
#include "flash_projection_tiles.hpp"
#include "strix/exec/dsa_slot_plan.hpp"
#include "rot_lut_layer.cuh"
#include "moe_core/grouped_mxfp4_dispatch.hpp"
#include "nemochonk/reference.hpp"
#include "ragged_bank.cuh"
#include "strix/exec/gpu_rows.cuh"
#include "strix/exec/verify_state.hpp"
#include "strix/env_flags.hpp"
#include "strix/core/screen_head_iu4_device.cuh"
#include "strix/models/nemochonk/flash_screen_head_bind.hpp"
#include "strix/models/nemochonk/flash_w2_pair_runtime.hpp"
#include "strix/moe/overlap_partition.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "strix/moe/shared_expert_partition.hpp"
#include "hip/core/hw_queue_probe.hpp"
#include "hip/core/nano_mapped_join.cuh"
#include "spec/adaptive_mtp_planner.hpp"
#include "strix/weight/reference_checkpoint.hpp"
#ifdef STRIX_ROW_EP2
#include "strix/dist/communicator.hpp"
#include "strix/dist/frame_checksum.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/int8_g256_wire_hip.hpp"
#include "strix/dist/transport.hpp"
#include "strix/dist/split_allreduce_hip.hpp"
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
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <hip/hip_runtime.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemochonk::flash_fast {

namespace gpu = exec::gpu_rows;
namespace screen = core::screen_head_iu4::device;
namespace rc = moe::ragged;
namespace sf = weight::scalar_float;
} // namespace strix::nemochonk::flash_fast
#include "flash_limits.hpp"
#include "flash_wy_fa.cuh"
namespace strix::nemochonk::flash_fast {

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
                                           unsigned *__restrict__ out_id,
                                           float *__restrict__ out_val = nullptr,
                                           unsigned idx_offset = 0U) {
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
    if (t == 0) {
        *out_id = si[0] + idx_offset;
        if (out_val) *out_val = sv[0];
    }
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

__global__ void bf16_to_f32_row_kernel(const std::uint16_t *__restrict__ src,
                                       float *__restrict__ dst,
                                       unsigned d) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < d) dst[j] = __uint_as_float(unsigned(src[j]) << 16U);
}

// Multi-row LM head argmax for BM = 2..4 (reads output.weight ONCE across all verify rows!)
template <int RPB = 4, int BM = 2>
__global__ void lm_head_argmax_iu4_g64_soa_batch_kernel(const std::uint8_t *__restrict__ W,
                                                        const float *__restrict__ X,
                                                        float *__restrict__ block_val,
                                                        unsigned *__restrict__ block_idx,
                                                        unsigned k, unsigned vocab) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    float best_v[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) best_v[m] = -INFINITY;
    if (r < vocab) {
        const unsigned n_groups = k >> 6;
        const unsigned n32 = k >> 5;
        const size_t packed_total = size_t(vocab) * (k >> 1U);
        const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
        const std::uint16_t *sc =
            reinterpret_cast<const std::uint16_t *>(W + packed_total) + size_t(r) * n_groups;
        float sum[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) sum[m] = 0.0f;
        for (unsigned j = lane; j < n32; j += 32U) {
            const uint4 wv = load_nt_u4(w4 + j);
            const float d = strix::core::onfly::f16_bits_to_f32(__ldg(sc + (j >> 1U)));
            const unsigned xb = j << 3U;
            float4 wa[4], wb[4];
            gguf_nano::decode_i4x8(wv.x, wa[0], wb[0]);
            gguf_nano::decode_i4x8(wv.y, wa[1], wb[1]);
            gguf_nano::decode_i4x8(wv.z, wa[2], wb[2]);
            gguf_nano::decode_i4x8(wv.w, wa[3], wb[3]);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                float g = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned off = xb + (w << 1U);
                    g += gguf_nano::dot_f4_f4(wa[w], __ldg(x4 + off)) +
                         gguf_nano::dot_f4_f4(wb[w], __ldg(x4 + off + 1U));
                }
                sum[m] = fmaf(d, g, sum[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float v = gguf_nano::warp_sum32(sum[m]);
            if (lane == 0) best_v[m] = v;
        }
    }
    __shared__ float sv[BM][RPB];
    __shared__ unsigned si[RPB];
    if (lane == 0) {
        si[wid] = r;
#pragma unroll
        for (int m = 0; m < BM; ++m) sv[m][wid] = best_v[m];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            float bv = sv[m][0];
            unsigned bi = si[0];
#pragma unroll
            for (int i = 1; i < RPB; ++i) {
                if (sv[m][i] > bv || (sv[m][i] == bv && si[i] < bi)) {
                    bv = sv[m][i];
                    bi = si[i];
                }
            }
            block_val[size_t(m) * gridDim.x + blockIdx.x] = bv;
            block_idx[size_t(m) * gridDim.x + blockIdx.x] = bi;
        }
    }
}

__global__ void argmax_reduce_final_batch_kernel(const float *__restrict__ vals,
                                                 const unsigned *__restrict__ idxs,
                                                 unsigned n,
                                                 unsigned *__restrict__ out_ids,
                                                 float *__restrict__ out_vals = nullptr,
                                                 unsigned idx_offset = 0U) {
    const unsigned m = blockIdx.x;
    const float *vm = vals + size_t(m) * n;
    const unsigned *im = idxs + size_t(m) * n;
    __shared__ float sv[256];
    __shared__ unsigned si[256];
    const unsigned t = threadIdx.x;
    float bv = -INFINITY;
    unsigned bi = UINT32_MAX;
    for (unsigned i = t; i < n; i += 256U) {
        const float v = vm[i];
        const unsigned idx = im[i];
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
    if (t == 0) {
        out_ids[m] = si[0] + idx_offset;
        if (out_vals) out_vals[m] = sv[0];
    }
}

// Fast Wave32 NT uint4 planar MXFP4+E8M0 helpers
__device__ __forceinline__ float dev_e2m1_2x(unsigned nib) {
    // 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12 (multiply scale by 0.5f once per group!)
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float dev_e8m0_fast(std::uint8_t e) {
    return e == 0U ? 0.0f : __uint_as_float(std::uint32_t(e) << 23U);
}

// Multi-token planar MXFP4+E8M0 GEMM for MTP verify (reads expert weight uint4 ONCE across CNT tokens!)
template <int RPB = 4, int CNT = 2, bool FusedAccum = false>
__global__ void k_planar_matmat_batch(const std::uint8_t *__restrict__ W,
                                      const std::uint8_t *__restrict__ S,
                                      const float *__restrict__ x, // [CNT, k]
                                      float *__restrict__ y,       // [CNT, rows] or mixed base [T, rows]
                                      unsigned k, unsigned rows, float clamp,
                                      float accum_scale = 0.0f,
                                      const unsigned *__restrict__ tok_idx = nullptr,
                                      const float *__restrict__ tok_wts = nullptr) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;

    const unsigned n_grp = k >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1));
    const std::uint8_t *srow = S + size_t(r) * n_grp;
    float acc[CNT];
#pragma unroll
    for (int c = 0; c < CNT; ++c) acc[c] = 0.0f;

    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = load_nt_u4(w4 + g);
        const float sc = 0.5f * dev_e8m0_fast(__ldg(srow + g));
        const unsigned xb = g << 3;
        float4 wa[4], wb[4];
        auto unpack = [&](std::uint32_t u, int idx) {
            wa[idx] = make_float4(dev_e2m1_2x(u), dev_e2m1_2x(u >> 4), dev_e2m1_2x(u >> 8), dev_e2m1_2x(u >> 12));
            wb[idx] = make_float4(dev_e2m1_2x(u >> 16), dev_e2m1_2x(u >> 20), dev_e2m1_2x(u >> 24), dev_e2m1_2x(u >> 28));
        };
        unpack(wv.x, 0); unpack(wv.y, 1); unpack(wv.z, 2); unpack(wv.w, 3);
#pragma unroll
        for (int c = 0; c < CNT; ++c) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x + size_t(c) * k);
            float p = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const unsigned off = xb + (w << 1U);
                p += gguf_nano::dot_f4_f4(wa[w], __ldg(x4 + off)) +
                     gguf_nano::dot_f4_f4(wb[w], __ldg(x4 + off + 1U));
            }
            acc[c] = fmaf(p, sc, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < CNT; ++c) {
        const float sum = gguf_nano::warp_sum32(acc[c]);
        if (lane == 0) {
            if constexpr (FusedAccum) {
                y[size_t(tok_idx[c]) * rows + r] += accum_scale * tok_wts[c] * sum;
            } else {
                y[size_t(c) * rows + r] = gguf_nano::apply_sq_clamp(sum, clamp);
            }
        }
    }
}

__global__ void gather_f32_rows_kernel(const float *__restrict__ src,
                                       const unsigned *__restrict__ tok_idx,
                                       float *__restrict__ dst,
                                       unsigned k, unsigned cnt) {
    const unsigned r = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < cnt && j < k) dst[size_t(r) * k + j] = src[size_t(tok_idx[r]) * k + j];
}

// Pack q[H,128], k[H,384], v[H,192] into head-major qkv[H,704] on GPU.
__global__ void scatter_qkv_kernel(const float *__restrict__ q,
                                   const float *__restrict__ k,
                                   const float *__restrict__ v,
                                   float *__restrict__ qkv,
                                   unsigned H = 40U) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * 704U) return;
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
    if ((d & 15U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(kv) & 15U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(q) & 15U) == 0U) {
        const float *qh = q + size_t(h) * d;
        for (unsigned t = j; t < n; t += blockDim.x) {
            const unsigned row = ids ? ids[t] : t;
            const std::uint8_t *kptr = kv + size_t(row * 2U) * d;
            const float *ksptr = kv_scales + size_t(row * 2U) * groups;
            float a = 0.0f;
            for (unsigned i = 0; i < d; i += 16U) {
                const float sc = ksptr[i >> 7];
                const uint4 kv16 = *reinterpret_cast<const uint4 *>(kptr + i);
                const unsigned words[4] = {kv16.x, kv16.y, kv16.z, kv16.w};
                #pragma unroll
                for (unsigned w = 0; w < 4U; ++w) {
                    const float4 q4 = *reinterpret_cast<const float4 *>(qh + i + w * 4U);
                    const unsigned u = words[w];
                    a = fmaf(q4.x, sf::e4m3(std::uint8_t(u & 0xFFU)) * sc, a);
                    a = fmaf(q4.y, sf::e4m3(std::uint8_t((u >> 8U) & 0xFFU)) * sc, a);
                    a = fmaf(q4.z, sf::e4m3(std::uint8_t((u >> 16U) & 0xFFU)) * sc, a);
                    a = fmaf(q4.w, sf::e4m3(std::uint8_t(u >> 24U)) * sc, a);
                }
            }
            scores[t] = a * inv_sqrt_d;
        }
    } else {
        for (unsigned t = j; t < n; t += blockDim.x) {
            const unsigned row = ids ? ids[t] : t;
            const std::uint8_t *kptr = kv + size_t(row * 2U) * d;
            const float *ksptr = kv_scales + size_t(row * 2U) * groups;
            float a = 0.0f;
            for (unsigned i = 0; i < d; ++i)
                a = fmaf(q[h * d + i], sf::e4m3(kptr[i]) * ksptr[i >> 7], a);
            scores[t] = a * inv_sqrt_d;
        }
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

__global__ void round_iq_e4m3_batch_kernel(const float *__restrict__ iq,
                                           float *__restrict__ out,
                                           unsigned m, unsigned heads) {
    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    if (h >= heads) return;
    const std::size_t base = (std::size_t(tok) * heads + h) * m;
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

// IEEE-754 float -> descending monotonic uint32 key (larger float => smaller key, NaN => 0xFFFFFFFF)
__device__ __forceinline__ std::uint32_t dsa_float_to_desc_key(float f) {
    if (isnan(f)) return 0xFFFFFFFFU;
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t mask = (u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return ~(u ^ mask);
}

// Tiled batched DSA indexer score kernel: loads/dequantizes BK=16 E4M3 keys once per BQ=8 queries.
// Exact math matches gpu::index_scores: sum_h w[h] * max(dot(q_h, k), 0) / sqrt(128 * 8).
__global__ __launch_bounds__(128) void dsa_index_scores_batch_kernel(
    const std::uint8_t *__restrict__ keys,
    const float *__restrict__ scales,
    const float *__restrict__ q,       // [B, 8, 128]
    const float *__restrict__ w,       // [B, 8]
    float *__restrict__ scores,        // [B, score_stride]
    unsigned base_pos,
    unsigned n_tok,
    unsigned max_n,
    unsigned score_stride) {
    constexpr unsigned BK = 16U;
    constexpr unsigned BQ = 8U;
    constexpr unsigned M = 128U;
    constexpr unsigned HEADS = 8U;

    __shared__ float s_k[BK][M + 1U]; // +1 pad eliminates 16-way LDS bank conflict

    const unsigned tid = threadIdx.x;
    const unsigned kt = blockIdx.x * BK;
    const unsigned q0 = blockIdx.y * BQ;

    // Cooperative load: 128 threads load 16 keys x 128 bytes (16 bytes/thread)
    const unsigned load_k = tid >> 3U;          // 0..15
    const unsigned load_c = (tid & 7U) << 4U;   // 0,16,...,112
    const unsigned gk = kt + load_k;
    if (gk < max_n) {
        const uint4 kv = *reinterpret_cast<const uint4 *>(keys + size_t(gk) * M + load_c);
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
    if (key_pos >= base_pos + tok_i + 1U) {
        scores[size_t(tok_i) * score_stride + key_pos] = -INFINITY;
        return;
    }
    const float *qt = q + size_t(tok_i) * (HEADS * M);
    const float *wt = w + size_t(tok_i) * HEADS;
    float sum = 0.0f;
#pragma unroll
    for (unsigned h = 0; h < HEADS; ++h) {
        const float *qh = qt + h * M;
        float a = 0.0f;
        for (unsigned j = 0; j < M; ++j) {
            a = fmaf(qh[j], s_k[ki][j], a);
        }
        sum = fmaf(wt[h], fmaxf(a, 0.0f), sum);
    }
    scores[size_t(tok_i) * score_stride + key_pos] = sum * 0.03125f; // 1 / sqrt(128 * 8)
}

// 100% GPU 4-pass 8-bit MSB radix select for top-K (K=2048) per query row.
// Deterministic lowest-index tie-breaking on threshold matches thrust::stable_sort_by_key.
template <unsigned K_SEL = 2048U>
__global__ __launch_bounds__(256) void dsa_topk_batch_kernel(
    const float *__restrict__ scores,  // [B, score_stride]
    unsigned *__restrict__ out_ids,    // [B, K_SEL]
    unsigned base_pos,
    unsigned score_stride) {
    const unsigned tok_i = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned n = base_pos + tok_i + 1U;
    const float *sr = scores + size_t(tok_i) * score_stride;
    unsigned *oi = out_ids + size_t(tok_i) * K_SEL;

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
            if ((k & mask) == pref) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFU], 1U);
            }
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
    // (guarantees bit-identical KV traversal order across EP2 ranks so online softmax matches exactly!).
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
                const unsigned up = __shfl_up(v, d, 32);
                if (ln >= unsigned(d)) v += up;
            }
            if (ln == 31U) s_warp[w_id] = v;
            __syncthreads();
            if (w_id == 0U) {
                unsigned ws = (ln < 8U) ? s_warp[ln] : 0U;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const unsigned up = __shfl_up(ws, d, 8);
                    if (ln >= unsigned(d) && ln < 8U) ws += up;
                }
                if (ln < 8U) s_warp[ln] = ws;
            }
            __syncthreads();
            const unsigned w_off = (w_id > 0U) ? s_warp[w_id - 1U] : 0U;
            const unsigned excl = w_off + v - lt;
            if (lt && (written + excl) < K_SEL) {
                oi[written + excl] = idx;
            }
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
                const unsigned up = __shfl_up(v, d, 32);
                if (ln >= unsigned(d)) v += up;
            }
            if (ln == 31U) s_warp[w_id] = v;
            __syncthreads();
            if (w_id == 0U) {
                unsigned ws = (ln < 8U) ? s_warp[ln] : 0U;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const unsigned up = __shfl_up(ws, d, 8);
                    if (ln >= unsigned(d) && ln < 8U) ws += up;
                }
                if (ln < 8U) s_warp[ln] = ws;
            }
            __syncthreads();
            const unsigned w_off = (w_id > 0U) ? s_warp[w_id - 1U] : 0U;
            const unsigned excl = w_off + v - eq;
            if (eq && excl < need) {
                oi[written + excl] = idx;
            }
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

// P2: Device-indexed routed planar MXFP4+E8M0 W1 kernel (grid.y = kTopK, zero host sync).
template <int RPB = 4>
__global__ void k_planar_w1_routed_kernel(const std::uint8_t *__restrict__ base,
                                          std::size_t stride,
                                          const unsigned *__restrict__ routed_ids,
                                          unsigned first_expert,
                                          unsigned expert_count,
                                          const float *__restrict__ x,
                                          float *__restrict__ h_slots,
                                          unsigned k, unsigned rows, float clamp) {
    const unsigned slot = blockIdx.y;
    const unsigned gid = routed_ids[slot];
    if (gid < first_expert || gid >= first_expert + expert_count) return;
    const unsigned lid = gid - first_expert;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;

    const std::uint8_t *W = base + std::size_t(lid) * stride;
    const std::uint8_t *S = W + std::size_t(rows) * (k >> 1);
    const unsigned n_grp = k >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + std::size_t(r) * (k >> 1));
    const std::uint8_t *srow = S + std::size_t(r) * n_grp;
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
        h_slots[std::size_t(slot) * rows + r] = gguf_nano::apply_sq_clamp(acc, clamp);
    }
}

// P2: Device-indexed routed planar MXFP4+E8M0 W2 kernel writing per-slot weighted partial.
template <int RPB = 4>
__global__ void k_planar_w2_routed_kernel(const std::uint8_t *__restrict__ base,
                                          std::size_t stride,
                                          const unsigned *__restrict__ routed_ids,
                                          unsigned first_expert,
                                          unsigned expert_count,
                                          const float *__restrict__ h_slots,
                                          float *__restrict__ y_slots,
                                          unsigned k, unsigned rows,
                                          float accum_scale,
                                          const float *__restrict__ wts) {
    const unsigned slot = blockIdx.y;
    const unsigned gid = routed_ids[slot];
    if (gid < first_expert || gid >= first_expert + expert_count) return;
    const unsigned lid = gid - first_expert;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;

    const std::size_t w1_bytes = std::size_t(k) * (rows >> 1) + std::size_t(k) * (rows >> 5);
    const std::uint8_t *W = base + std::size_t(lid) * stride + w1_bytes;
    const std::uint8_t *S = W + std::size_t(rows) * (k >> 1);
    const unsigned n_grp = k >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + std::size_t(r) * (k >> 1));
    const std::uint8_t *srow = S + std::size_t(r) * n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(h_slots + std::size_t(slot) * k);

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
        y_slots[std::size_t(slot) * rows + r] = accum_scale * __ldg(wts + slot) * acc;
    }
}

// P2: Deterministic lock-free reduction of owned routed slots -> mapped dst[0..L-1].
// Eliminates hipMemsetAsync and avoids atomicAdd on hipHostMallocMapped memory.
__global__ void reduce_routed_slots_kernel(const float *__restrict__ y_slots,
                                           const unsigned *__restrict__ routed_ids,
                                           unsigned first_expert,
                                           unsigned expert_count,
                                           unsigned top_k,
                                           float *__restrict__ dst,
                                           unsigned L) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= L) return;
    float sum = 0.0f;
    for (unsigned i = 0; i < top_k; ++i) {
        const unsigned gid = routed_ids[i];
        if (gid >= first_expert && gid < first_expert + expert_count) {
            sum += y_slots[std::size_t(i) * L + r];
        }
    }
    dst[r] = sum;
}

// ---------------------------------------------------------------------------
// Zero-sync GPU-grouped multi-token MoE dispatch (BM <= 16, kTopK = 10)
// Experts with >8 routed slots are split into multiple groups of <= 8.
// ---------------------------------------------------------------------------
static constexpr unsigned kMaxVerSlots = 16U * kTopK; // 160 (fits in 256-thread block)

__global__ void gpu_group_experts_kernel(const unsigned *__restrict__ routed_ids,
                                         unsigned bm,
                                         unsigned top_k,
                                         unsigned first_expert,
                                         unsigned expert_count,
                                         ragged_bank::MoeExpertGroup *__restrict__ groups,
                                         unsigned *__restrict__ n_groups) {
    const unsigned tid = threadIdx.x;
    const unsigned total = bm * top_k;
    if (blockIdx.x != 0 || total == 0U) {
        if (blockIdx.x == 0 && tid == 0U) *n_groups = 0U;
        return;
    }
    __shared__ unsigned s_lid[kMaxVerSlots];
    __shared__ unsigned s_rank[kMaxVerSlots];
    __shared__ unsigned s_grp_id[kMaxVerSlots];
    __shared__ unsigned s_grp_prefix[kMaxVerSlots];

    // 1. Parallel load & validity check
    if (tid < total) {
        const unsigned gid = routed_ids[tid];
        s_lid[tid] = (gid >= first_expert && gid < first_expert + expert_count)
                         ? (gid - first_expert)
                         : 0xFFFFFFFFU;
    }
    __syncthreads();

    // 2. Parallel rank computation within each expert (deterministic ascending slot order)
    unsigned my_lid = 0xFFFFFFFFU;
    unsigned my_rank = 0U;
    unsigned is_group_head = 0U;
    if (tid < total) {
        my_lid = s_lid[tid];
        if (my_lid != 0xFFFFFFFFU) {
            for (unsigned j = 0U; j < tid; ++j) {
                if (s_lid[j] == my_lid) ++my_rank;
            }
            s_rank[tid] = my_rank;
            is_group_head = ((my_rank & 7U) == 0U) ? 1U : 0U;
        } else {
            s_rank[tid] = 0U;
        }
        s_grp_id[tid] = is_group_head;
    }
    __syncthreads();

    // 3. Parallel prefix sum (Hillis-Steele) over group heads
    for (unsigned offset = 1U; offset < total; offset <<= 1U) {
        unsigned add = (tid < total && tid >= offset) ? s_grp_id[tid - offset] : 0U;
        __syncthreads();
        if (tid < total) {
            s_grp_id[tid] += add;
        }
        __syncthreads();
    }
    if (tid < total) {
        s_grp_prefix[tid] = s_grp_id[tid] - is_group_head;
    }
    if (tid == 0U) {
        *n_groups = s_grp_id[total - 1U];
    }
    __syncthreads();

    // 4. Parallel scatter into expert groups (capped at 8 slots per group)
    if (tid < total && my_lid != 0xFFFFFFFFU) {
        const unsigned head_rank = my_rank & ~7U;
        const unsigned c = my_rank & 7U;
        unsigned g = 0U;
        if (c == 0U) {
            g = s_grp_prefix[tid];
            groups[g].lid = my_lid;
            unsigned cnt = 1U;
            for (unsigned j = tid + 1U; j < total; ++j) {
                if (s_lid[j] == my_lid && (s_rank[j] & ~7U) == head_rank) ++cnt;
            }
            groups[g].cnt = cnt;
        } else {
            for (unsigned j = 0U; j < tid; ++j) {
                if (s_lid[j] == my_lid && s_rank[j] == head_rank) {
                    g = s_grp_prefix[j];
                    break;
                }
            }
        }
        groups[g].tok[c] = tid / top_k;
        groups[g].slot[c] = tid;
    }
}

template <int CNT, bool FusedAccum>
__device__ __forceinline__ void planar_group_body(const std::uint8_t *__restrict__ W,
                                                  const std::uint8_t *__restrict__ S,
                                                  const ragged_bank::MoeExpertGroup &grp,
                                                  const float *__restrict__ x,
                                                  float *__restrict__ y_slots,
                                                  unsigned k, unsigned rows, float clamp,
                                                  float accum_scale,
                                                  const float *__restrict__ wts,
                                                  unsigned r, unsigned lane) {
    const unsigned n_grp = k >> 5;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + std::size_t(r) * (k >> 1));
    const std::uint8_t *srow = S + std::size_t(r) * n_grp;
    float acc[CNT];
#pragma unroll
    for (int c = 0; c < CNT; ++c) acc[c] = 0.0f;

    for (unsigned g = lane; g < n_grp; g += 32U) {
        const uint4 wv = load_nt_u4(w4 + g);
        const float sc = 0.5f * dev_e8m0_fast(__ldg(srow + g));
        const unsigned xb = g << 3;
        auto acc_word = [&](std::uint32_t u, unsigned off) {
            const float4 wa = make_float4(dev_e2m1_2x(u), dev_e2m1_2x(u >> 4), dev_e2m1_2x(u >> 8), dev_e2m1_2x(u >> 12));
            const float4 wb = make_float4(dev_e2m1_2x(u >> 16), dev_e2m1_2x(u >> 20), dev_e2m1_2x(u >> 24), dev_e2m1_2x(u >> 28));
#pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const unsigned x_row = FusedAccum ? grp.slot[c] : grp.tok[c];
                const float4 *x4 = reinterpret_cast<const float4 *>(x + std::size_t(x_row) * k) + off;
                const float p = gguf_nano::dot_f4_f4(wa, __ldg(x4)) + gguf_nano::dot_f4_f4(wb, __ldg(x4 + 1U));
                acc[c] = fmaf(p, sc, acc[c]);
            }
        };
        acc_word(wv.x, xb);
        acc_word(wv.y, xb + 2U);
        acc_word(wv.z, xb + 4U);
        acc_word(wv.w, xb + 6U);
    }
#pragma unroll
    for (int c = 0; c < CNT; ++c) {
        const float sum = gguf_nano::warp_sum32(acc[c]);
        if (lane == 0) {
            if constexpr (FusedAccum) {
                y_slots[std::size_t(grp.slot[c]) * rows + r] = accum_scale * __ldg(wts + grp.slot[c]) * sum;
            } else {
                y_slots[std::size_t(grp.slot[c]) * rows + r] = gguf_nano::apply_sq_clamp(sum, clamp);
            }
        }
    }
}

template <int RPB = 4>
__global__ void k_planar_w1_grouped_kernel(const std::uint8_t *__restrict__ base,
                                           std::size_t stride,
                                           const ragged_bank::MoeExpertGroup *__restrict__ groups,
                                           const unsigned *__restrict__ n_groups,
                                           const float *__restrict__ x,
                                           float *__restrict__ h_slots,
                                           unsigned k, unsigned rows, float clamp) {
    const unsigned ng = *n_groups;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    for (unsigned gid = blockIdx.y; gid < ng; gid += gridDim.y) {
        const auto &grp = groups[gid];
        const std::uint8_t *W = base + std::size_t(grp.lid) * stride;
        const std::uint8_t *S = W + std::size_t(rows) * (k >> 1);
        switch (grp.cnt) {
            case 1U: planar_group_body<1, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            case 2U: planar_group_body<2, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            case 3U: planar_group_body<3, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            case 4U: planar_group_body<4, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            case 5U: planar_group_body<5, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            case 6U: planar_group_body<6, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            case 7U: planar_group_body<7, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
            default: planar_group_body<8, false>(W, S, grp, x, h_slots, k, rows, clamp, 0.0f, nullptr, r, lane); break;
        }
    }
}

template <int RPB = 4>
__global__ void k_planar_w2_grouped_kernel(const std::uint8_t *__restrict__ base,
                                           std::size_t stride,
                                           const ragged_bank::MoeExpertGroup *__restrict__ groups,
                                           const unsigned *__restrict__ n_groups,
                                           const float *__restrict__ h_slots,
                                           float *__restrict__ y_slots,
                                           unsigned k, unsigned rows,
                                           float accum_scale,
                                           const float *__restrict__ wts) {
    const unsigned ng = *n_groups;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const std::size_t w1_bytes = std::size_t(k) * (rows >> 1) + std::size_t(k) * (rows >> 5);
    for (unsigned gid = blockIdx.y; gid < ng; gid += gridDim.y) {
        const auto &grp = groups[gid];
        const std::uint8_t *W = base + std::size_t(grp.lid) * stride + w1_bytes;
        const std::uint8_t *S = W + std::size_t(rows) * (k >> 1);
        switch (grp.cnt) {
            case 1U: planar_group_body<1, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            case 2U: planar_group_body<2, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            case 3U: planar_group_body<3, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            case 4U: planar_group_body<4, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            case 5U: planar_group_body<5, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            case 6U: planar_group_body<6, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            case 7U: planar_group_body<7, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
            default: planar_group_body<8, true>(W, S, grp, h_slots, y_slots, k, rows, -1.0f, accum_scale, wts, r, lane); break;
        }
    }
}

__global__ void reduce_routed_slots_batch_kernel(const float *__restrict__ y_slots,
                                                 const unsigned *__restrict__ routed_ids,
                                                 unsigned first_expert,
                                                 unsigned expert_count,
                                                 unsigned top_k,
                                                 float *__restrict__ dst,
                                                 unsigned L) {
    const unsigned t = blockIdx.y;
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= L) return;
    const unsigned base = t * top_k;
    float sum = 0.0f;
    for (unsigned i = 0; i < top_k; ++i) {
        const unsigned gid = routed_ids[base + i];
        if (gid >= first_expert && gid < first_expert + expert_count) {
            sum += y_slots[std::size_t(base + i) * L + r];
        }
    }
    dst[std::size_t(t) * L + r] = sum;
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
                                         unsigned T,
                                         unsigned H = 40U) {
    const unsigned t = blockIdx.y;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= H * 704U) return;
    const unsigned h = idx / 704U;
    const unsigned c = idx - h * 704U;
    float *dst = qkv + size_t(t) * (H * 704U) + idx;
    if (c < 128U) *dst = q[size_t(t) * (H * 128U) + h * 128U + c];
    else if (c < 512U) *dst = k[size_t(t) * (H * 384U) + h * 384U + (c - 128U)];
    else *dst = v[size_t(t) * (H * 192U) + h * 192U + (c - 512U)];
}

// Single-launch batched GDP recurrence (register-resident state across n_tok).
// 256 threads = 64 V-rows x 4 k-lanes (each thread keeps K/4 = 32 floats in registers!).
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
                                        float floor_val, float eps, float qk_eps,
                                        float *__restrict__ snap_mem = nullptr,
                                        float *__restrict__ snap_hist = nullptr,
                                        exec::VerifyState banks = {~0U}) {
    constexpr int W = K + (K + V) * R;
    static_assert(K == 128 && V == 64, "register-tiled recurrence_batch_kernel expects K=128, V=64");
    constexpr int KL = K / 4; // 32 floats per lane
    __shared__ float x[W], y[V], inv[R + 1], s_hist[W * HIST], s_taps[W * HIST], red[8];
    const int h = blockIdx.x;
    const int slot = blockIdx.y;
    if (slot > 0) {
        memory += size_t(slot) * (size_t(gridDim.x) * V * K);
        history += size_t(slot) * (size_t(gridDim.x) * W * HIST);
        input += size_t(slot) * n_tok * gridDim.x * W;
        beta += size_t(slot) * n_tok * gridDim.x * R;
        decay += size_t(slot) * n_tok * gridDim.x;
        gate += size_t(slot) * n_tok * gridDim.x * V;
        out += size_t(slot) * n_tok * gridDim.x * V;
        if (snap_mem) snap_mem += size_t(slot) * n_tok * (size_t(gridDim.x) * V * K);
        if (snap_hist) snap_hist += size_t(slot) * n_tok * (size_t(gridDim.x) * W * HIST);
    }
    const int j = threadIdx.x;
    const int v_row = j >> 2;
    const int k_lane = j & 3;
    const int k_base = k_lane * KL;
    const float a_log_h = log_a[h];
    const float bias_h = bias[h];
    const float exp_a_log = expf(a_log_h);
    const float inv_sqrt_k = rsqrtf(float(K));

    // Load conv1d history and taps into shared memory once
    for (int i = j; i < W; i += blockDim.x) {
        const int c = h * W + i;
        const float *hp = history + c * HIST;
        const float *tp = taps + c * HIST;
#pragma unroll
        for (int t = 0; t < HIST; ++t) {
            s_hist[i * HIST + t] = hp[t];
            s_taps[i * HIST + t] = tp[t];
        }
    }

    // Load recurrent state s[v_row, k_base..k_base+31] into registers ONCE
    float s_reg[KL];
    float *mem_row = memory + (h * V + v_row) * K + k_base;
#pragma unroll
    for (int i = 0; i < KL; ++i)
        s_reg[i] = mem_row[i];

    const unsigned warp_id = j >> 5;
    const unsigned lane_id = j & 31U;

    for (unsigned tok = 0; tok < n_tok; ++tok) {
        const float *in_t = input + size_t(tok) * gridDim.x * W + h * W;
        const float *beta_t = beta + size_t(tok) * gridDim.x * R + h * R;
        const float decay_val = decay[size_t(tok) * gridDim.x + h];
        const float *gate_t = gate + size_t(tok) * gridDim.x * V + h * V;
        float *out_t = out + size_t(tok) * gridDim.x * V + h * V;

        for (int i = j; i < W; i += blockDim.x) {
            float *p = s_hist + i * HIST;
            const float *tp = s_taps + i * HIST;
            float a = 0.0f;
#pragma unroll
            for (int t = 0; t < HIST; ++t) {
                p[t] = (t + 1 < HIST) ? p[t + 1] : in_t[i];
                a = fmaf(p[t], tp[t], a);
            }
            x[i] = a / (1.0f + expf(-a));
        }
        __syncthreads();

        // Parallel Q/K L2 norms across the first 4 warps (1 warp per vec r=0..R)
        if (warp_id <= R) {
            float ss = 0.0f;
            for (int i = lane_id; i < K; i += 32U) {
                const float v = x[warp_id * K + i];
                ss = fmaf(v, v, ss);
            }
            ss = gguf_nano::warp_sum32(ss);
            if (lane_id == 0) inv[warp_id] = rsqrtf(ss + qk_eps);
        }
        __syncthreads();

        for (int i = j; i < (1 + R) * K; i += blockDim.x)
            x[i] *= inv[i / K];
        __syncthreads();

        const float dt = decay_val + bias_h;
        const float retain = expf(fmaxf(floor_val, -exp_a_log * (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt))))));
#pragma unroll
        for (int i = 0; i < KL; ++i)
            s_reg[i] *= retain;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float *key = x + (r + 1) * K + k_base;
            float d_part = 0.0f;
#pragma unroll
            for (int i = 0; i < KL; ++i)
                d_part = fmaf(-key[i], s_reg[i], d_part);
            d_part += __shfl_xor(d_part, 1, 32);
            d_part += __shfl_xor(d_part, 2, 32);
            const float d = (x[(1 + R) * K + r * V + v_row] + d_part) / (1.0f + expf(-beta_t[r]));
#pragma unroll
            for (int i = 0; i < KL; ++i)
                s_reg[i] = fmaf(key[i], d, s_reg[i]);
        }

        float a_part = 0.0f;
        const float *q = x + k_base;
#pragma unroll
        for (int i = 0; i < KL; ++i)
            a_part = fmaf(q[i], s_reg[i], a_part);
        a_part += __shfl_xor(a_part, 1, 32);
        a_part += __shfl_xor(a_part, 2, 32);
        if (k_lane == 0) {
            const float g = gate_t[v_row];
            y[v_row] = a_part * inv_sqrt_k * (g / (1.0f + expf(-g)));
        }
        __syncthreads();

        // Fast RMSNorm reduction for y[0..63]
        float ss = (j < V) ? (y[j] * y[j]) : 0.0f;
        ss = gguf_nano::warp_sum32(ss);
        if (lane_id == 0) red[warp_id] = ss;
        __syncthreads();
        if (j < V) {
            const float total_ss = red[0] + red[1];
            const float norm_inv = rsqrtf(total_ss / float(V) + eps);
            out_t[j] = y[j] * gain[h * V + j] * norm_inv;
        }
        if (snap_mem && tok + 1U < n_tok) {
            // Multi-slot callers use the default sentinel (contiguous snapshots).
            const unsigned bank = banks.snapshot(tok);
            float *sm_row = snap_mem + size_t(bank) * (size_t(gridDim.x) * V * K) + (h * V + v_row) * K + k_base;
#pragma unroll
            for (int i = 0; i < KL; ++i)
                sm_row[i] = s_reg[i];
            if (snap_hist) {
                float *sh_base = snap_hist + size_t(bank) * (size_t(gridDim.x) * W * HIST);
                for (int i = j; i < W; i += blockDim.x) {
                    const int c = h * W + i;
                    float *hp = sh_base + c * HIST;
#pragma unroll
                    for (int t = 0; t < HIST; ++t)
                        hp[t] = s_hist[i * HIST + t];
                }
            }
        }
        __syncthreads();
    }

    // Write final state and history back to global memory ONCE
#pragma unroll
    for (int i = 0; i < KL; ++i)
        mem_row[i] = s_reg[i];
    for (int i = j; i < W; i += blockDim.x) {
        const int c = h * W + i;
        float *hp = history + c * HIST;
#pragma unroll
        for (int t = 0; t < HIST; ++t)
            hp[t] = s_hist[i * HIST + t];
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

// Tiled MQA FlashAttention causal kernel for total_n <= 2048.
// grid = (T tokens), block = 256 threads (8 warps x 4 Q heads = all 32 Q heads share 1 KV tile in LDS!).
// Dequantizes E4M3 K/V ONCE per tile across all 32 Q heads (32x fewer KV reads & E4M3 decodes!).
template <int HEADS = 32, int D = 256, int TK = 16>
__global__ void selected_causal_batch_kernel(const std::uint8_t *__restrict__ kv,
                                             const float *__restrict__ kv_scales,
                                             const float *__restrict__ q,
                                             float *__restrict__ out,
                                             unsigned base_pos,
                                             unsigned d_unused) {
    (void)d_unused;
    constexpr int WARPS = 8;
    constexpr int HPW = HEADS / WARPS; // 4 heads per warp
    constexpr int GROUPS = D / 128;    // 2 scale groups per row
    constexpr int EPT = D / 32;        // 8 dims per lane

    __shared__ float smem_k[TK][D];
    __shared__ float smem_v[TK][D];

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned tok = blockIdx.x;
    const unsigned n = base_pos + tok + 1U;
    const unsigned d_base = lane * EPT;
    const float inv_sqrt_d = rsqrtf(float(D));

    // Load 4 Q heads into registers for this warp
    const float *q_tok = q + size_t(tok) * HEADS * D;
    float q_reg[HPW][EPT];
    float acc[HPW][EPT];
    float m_reg[HPW];
    float l_reg[HPW];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const unsigned h_idx = wid * HPW + h;
        const float4 *qh4 = reinterpret_cast<const float4 *>(q_tok + h_idx * D + d_base);
        const float4 qa = qh4[0];
        const float4 qb = qh4[1];
        q_reg[h][0] = qa.x; q_reg[h][1] = qa.y; q_reg[h][2] = qa.z; q_reg[h][3] = qa.w;
        q_reg[h][4] = qb.x; q_reg[h][5] = qb.y; q_reg[h][6] = qb.z; q_reg[h][7] = qb.w;
#pragma unroll
        for (int i = 0; i < EPT; ++i) acc[h][i] = 0.0f;
        m_reg[h] = -INFINITY;
        l_reg[h] = 0.0f;
    }

    // Cooperative tile loader: 256 threads load TK=16 rows x D=256 (16 elements per thread = 1 row per 16 threads!)
    const unsigned load_row = tid >> 4;       // 0..15
    const unsigned load_col = (tid & 15U) << 4; // 0,16,32,...,240
    const unsigned load_grp = load_col >> 7;  // 0 or 1

    for (unsigned kt = 0; kt < n; kt += TK) {
        const unsigned t_row = kt + load_row;
        const unsigned tile_len = min(unsigned(TK), n - kt);
        if (t_row < n) {
            const std::uint8_t *kp = kv + size_t(t_row * 2U) * D + load_col;
            const std::uint8_t *vp = kv + size_t(t_row * 2U + 1U) * D + load_col;
            const float ks = kv_scales[size_t(t_row * 2U) * GROUPS + load_grp];
            const float vs = kv_scales[size_t(t_row * 2U + 1U) * GROUPS + load_grp];
            const uint4 ku4 = *reinterpret_cast<const uint4 *>(kp);
            const uint4 vu4 = *reinterpret_cast<const uint4 *>(vp);
            auto unpack_u32 = [&](std::uint32_t word, float sc, float *dst) {
                dst[0] = sf::e4m3(word & 0xFFU) * sc;
                dst[1] = sf::e4m3((word >> 8) & 0xFFU) * sc;
                dst[2] = sf::e4m3((word >> 16) & 0xFFU) * sc;
                dst[3] = sf::e4m3((word >> 24) & 0xFFU) * sc;
            };
            unpack_u32(ku4.x, ks, &smem_k[load_row][load_col + 0]);
            unpack_u32(ku4.y, ks, &smem_k[load_row][load_col + 4]);
            unpack_u32(ku4.z, ks, &smem_k[load_row][load_col + 8]);
            unpack_u32(ku4.w, ks, &smem_k[load_row][load_col + 12]);
            unpack_u32(vu4.x, vs, &smem_v[load_row][load_col + 0]);
            unpack_u32(vu4.y, vs, &smem_v[load_row][load_col + 4]);
            unpack_u32(vu4.z, vs, &smem_v[load_row][load_col + 8]);
            unpack_u32(vu4.w, vs, &smem_v[load_row][load_col + 12]);
        }
        __syncthreads();

        // All 4 heads per warp reuse the exact same smem_k[k] and smem_v[k] loaded into registers once!
        for (unsigned k = 0; k < tile_len; ++k) {
            const float4 *k4p = reinterpret_cast<const float4 *>(&smem_k[k][d_base]);
            const float4 ka = k4p[0];
            const float4 kb = k4p[1];
            const float4 *v4p = reinterpret_cast<const float4 *>(&smem_v[k][d_base]);
            const float4 va = v4p[0];
            const float4 vb = v4p[1];

#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                float dot = q_reg[h][0] * ka.x + q_reg[h][1] * ka.y + q_reg[h][2] * ka.z + q_reg[h][3] * ka.w +
                            q_reg[h][4] * kb.x + q_reg[h][5] * kb.y + q_reg[h][6] * kb.z + q_reg[h][7] * kb.w;
                dot = gguf_nano::warp_sum32(dot) * inv_sqrt_d;
                const float m_new = fmaxf(m_reg[h], dot);
                const float alpha = expf(m_reg[h] - m_new);
                const float beta = expf(dot - m_new);
                l_reg[h] = l_reg[h] * alpha + beta;
                m_reg[h] = m_new;
                acc[h][0] = fmaf(beta, va.x, acc[h][0] * alpha);
                acc[h][1] = fmaf(beta, va.y, acc[h][1] * alpha);
                acc[h][2] = fmaf(beta, va.z, acc[h][2] * alpha);
                acc[h][3] = fmaf(beta, va.w, acc[h][3] * alpha);
                acc[h][4] = fmaf(beta, vb.x, acc[h][4] * alpha);
                acc[h][5] = fmaf(beta, vb.y, acc[h][5] * alpha);
                acc[h][6] = fmaf(beta, vb.z, acc[h][6] * alpha);
                acc[h][7] = fmaf(beta, vb.w, acc[h][7] * alpha);
            }
        }
        __syncthreads();
    }

    float *o_tok = out + size_t(tok) * HEADS * D;
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const unsigned h_idx = wid * HPW + h;
        const float inv_l = 1.0f / l_reg[h];
        float4 *oh4 = reinterpret_cast<float4 *>(o_tok + h_idx * D + d_base);
        oh4[0] = make_float4(acc[h][0] * inv_l, acc[h][1] * inv_l, acc[h][2] * inv_l, acc[h][3] * inv_l);
        oh4[1] = make_float4(acc[h][4] * inv_l, acc[h][5] * inv_l, acc[h][6] * inv_l, acc[h][7] * inv_l);
    }
}

// Tiled gathered MQA FlashAttention kernel for total_n > 2048.
// Reads and dequantizes each selected E4M3 KV row ONCE into LDS for all 32 Q heads (32x less BW!).
template <int HEADS = 32, int D = 256, int TK = 16>
__global__ void selected_gathered_batch_kernel(const std::uint8_t *__restrict__ kv,
                                               const float *__restrict__ kv_scales,
                                               const unsigned *__restrict__ ids, // [B, k_sel]
                                               const float *__restrict__ q,      // [B, HEADS, D]
                                               float *__restrict__ out,          // [B, HEADS, D]
                                               unsigned k_sel) {
    constexpr int WARPS = 8;
    constexpr int HPW = HEADS / WARPS; // 4 heads per warp
    constexpr int GROUPS = D / 128;    // 2 scale groups per row
    constexpr int EPT = D / 32;        // 8 dims per lane

    __shared__ float smem_k[TK][D];
    __shared__ float smem_v[TK][D];

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned tok = blockIdx.x;
    const unsigned d_base = lane * EPT;
    const float inv_sqrt_d = rsqrtf(float(D));
    const unsigned *ids_tok = ids + size_t(tok) * k_sel;

    const float *q_tok = q + size_t(tok) * HEADS * D;
    float q_reg[HPW][EPT];
    float acc[HPW][EPT];
    float m_reg[HPW];
    float l_reg[HPW];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const unsigned h_idx = wid * HPW + h;
        const float4 *qh4 = reinterpret_cast<const float4 *>(q_tok + h_idx * D + d_base);
        const float4 qa = qh4[0];
        const float4 qb = qh4[1];
        q_reg[h][0] = qa.x; q_reg[h][1] = qa.y; q_reg[h][2] = qa.z; q_reg[h][3] = qa.w;
        q_reg[h][4] = qb.x; q_reg[h][5] = qb.y; q_reg[h][6] = qb.z; q_reg[h][7] = qb.w;
#pragma unroll
        for (int i = 0; i < EPT; ++i) acc[h][i] = 0.0f;
        m_reg[h] = -INFINITY;
        l_reg[h] = 0.0f;
    }

    const unsigned load_row = tid >> 4;
    const unsigned load_col = (tid & 15U) << 4;
    const unsigned load_grp = load_col >> 7;

    for (unsigned kt = 0; kt < k_sel; kt += TK) {
        const unsigned tile_len = min(unsigned(TK), k_sel - kt);
        if (load_row < tile_len) {
            const unsigned t_row = ids_tok[kt + load_row];
            const std::uint8_t *kp = kv + size_t(t_row * 2U) * D + load_col;
            const std::uint8_t *vp = kv + size_t(t_row * 2U + 1U) * D + load_col;
            const float ks = kv_scales[size_t(t_row * 2U) * GROUPS + load_grp];
            const float vs = kv_scales[size_t(t_row * 2U + 1U) * GROUPS + load_grp];
            const uint4 ku4 = *reinterpret_cast<const uint4 *>(kp);
            const uint4 vu4 = *reinterpret_cast<const uint4 *>(vp);
            auto unpack_u32 = [&](std::uint32_t word, float sc, float *dst) {
                dst[0] = sf::e4m3(word & 0xFFU) * sc;
                dst[1] = sf::e4m3((word >> 8) & 0xFFU) * sc;
                dst[2] = sf::e4m3((word >> 16) & 0xFFU) * sc;
                dst[3] = sf::e4m3((word >> 24) & 0xFFU) * sc;
            };
            unpack_u32(ku4.x, ks, &smem_k[load_row][load_col + 0]);
            unpack_u32(ku4.y, ks, &smem_k[load_row][load_col + 4]);
            unpack_u32(ku4.z, ks, &smem_k[load_row][load_col + 8]);
            unpack_u32(ku4.w, ks, &smem_k[load_row][load_col + 12]);
            unpack_u32(vu4.x, vs, &smem_v[load_row][load_col + 0]);
            unpack_u32(vu4.y, vs, &smem_v[load_row][load_col + 4]);
            unpack_u32(vu4.z, vs, &smem_v[load_row][load_col + 8]);
            unpack_u32(vu4.w, vs, &smem_v[load_row][load_col + 12]);
        }
        __syncthreads();

        for (unsigned k = 0; k < tile_len; ++k) {
            const float4 *k4p = reinterpret_cast<const float4 *>(&smem_k[k][d_base]);
            const float4 ka = k4p[0];
            const float4 kb = k4p[1];
            const float4 *v4p = reinterpret_cast<const float4 *>(&smem_v[k][d_base]);
            const float4 va = v4p[0];
            const float4 vb = v4p[1];
#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                float dot = q_reg[h][0] * ka.x + q_reg[h][1] * ka.y + q_reg[h][2] * ka.z + q_reg[h][3] * ka.w +
                            q_reg[h][4] * kb.x + q_reg[h][5] * kb.y + q_reg[h][6] * kb.z + q_reg[h][7] * kb.w;
                dot = gguf_nano::warp_sum32(dot) * inv_sqrt_d;
                const float m_new = fmaxf(m_reg[h], dot);
                const float alpha = expf(m_reg[h] - m_new);
                const float beta = expf(dot - m_new);
                l_reg[h] = l_reg[h] * alpha + beta;
                m_reg[h] = m_new;
                acc[h][0] = fmaf(beta, va.x, acc[h][0] * alpha);
                acc[h][1] = fmaf(beta, va.y, acc[h][1] * alpha);
                acc[h][2] = fmaf(beta, va.z, acc[h][2] * alpha);
                acc[h][3] = fmaf(beta, va.w, acc[h][3] * alpha);
                acc[h][4] = fmaf(beta, vb.x, acc[h][4] * alpha);
                acc[h][5] = fmaf(beta, vb.y, acc[h][5] * alpha);
                acc[h][6] = fmaf(beta, vb.z, acc[h][6] * alpha);
                acc[h][7] = fmaf(beta, vb.w, acc[h][7] * alpha);
            }
        }
        __syncthreads();
    }

    float *o_tok = out + size_t(tok) * HEADS * D;
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const unsigned h_idx = wid * HPW + h;
        const float inv_l = 1.0f / l_reg[h];
        float4 *oh4 = reinterpret_cast<float4 *>(o_tok + h_idx * D + d_base);
        oh4[0] = make_float4(acc[h][0] * inv_l, acc[h][1] * inv_l, acc[h][2] * inv_l, acc[h][3] * inv_l);
        oh4[1] = make_float4(acc[h][4] * inv_l, acc[h][5] * inv_l, acc[h][6] * inv_l, acc[h][7] * inv_l);
    }
}

// Planar MXFP4+E8M0 -> BF16 dequant: 1 thread per uint32_t (8 nibbles -> 1 coalesced uint4 store).
// Launch with grid = (n_groups * 4 + 255) / 256, block = 256.
__global__ void dequant_planar_mxfp4_to_bf16_kernel(const std::uint8_t *__restrict__ W,
                                                    const std::uint8_t *__restrict__ S,
                                                    std::uint16_t *__restrict__ dst,
                                                    std::size_t n_groups) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_groups * 4U) return;
    const std::size_t g = i >> 2U;
    const float sc = 0.5f * dev_e8m0_fast(S[g]);
    const std::uint32_t w = reinterpret_cast<const std::uint32_t *>(W)[i];
    auto q2b = [&](unsigned shift) -> std::uint32_t {
        const float v0 = dev_e2m1_2x(w >> shift) * sc;
        const float v1 = dev_e2m1_2x(w >> (shift + 4U)) * sc;
        return std::uint32_t(gguf_nano::f32_to_bf16_rne(v0)) |
               (std::uint32_t(gguf_nano::f32_to_bf16_rne(v1)) << 16U);
    };
    reinterpret_cast<uint4 *>(dst)[i] = make_uint4(q2b(0U), q2b(8U), q2b(16U), q2b(24U));
}

// Compacted ragged MXFP4+E8M0 -> BF16 dequant (W1): 1 thread per uint32_t -> coalesced uint4 store.
// Launch with grid = (alive_count * (L/32) * 4 + 255) / 256, block = 256.
__global__ void dequant_compact_w1_to_bf16_kernel(rc::CompactLayerView view,
                                                  unsigned expert_id,
                                                  std::uint16_t *__restrict__ dst) {
    const rc::ExpertMeta m = view.meta[expert_id];
    const unsigned L = view.geom.latent;
    const unsigned n_grp_row = L >> 5;
    const std::size_t total_u32 = std::size_t(m.alive_count) * n_grp_row * 4U;
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_u32) return;
    const std::size_t g = i >> 2U;
    const float sc = 0.5f * dev_e8m0_fast(view.w1_s[m.w1_s_offset + g]);
    const std::uint32_t w = reinterpret_cast<const std::uint32_t *>(view.w1_w + m.w1_w_offset)[i];
    auto q2b = [&](unsigned shift) -> std::uint32_t {
        const float v0 = dev_e2m1_2x(w >> shift) * sc;
        const float v1 = dev_e2m1_2x(w >> (shift + 4U)) * sc;
        return std::uint32_t(gguf_nano::f32_to_bf16_rne(v0)) |
               (std::uint32_t(gguf_nano::f32_to_bf16_rne(v1)) << 16U);
    };
    reinterpret_cast<uint4 *>(dst)[i] = make_uint4(q2b(0U), q2b(8U), q2b(16U), q2b(24U));
}

// Compacted ragged W2 -> BF16 dequant: 2D grid (ceil(alive/8/256), L) — eliminates div/mod and writes uint2/uint4.
__global__ void dequant_compact_w2_to_bf16_kernel(rc::CompactLayerView view,
                                                  unsigned expert_id,
                                                  std::uint16_t *__restrict__ dst) {
    const rc::ExpertMeta m = view.meta[expert_id];
    const unsigned r = blockIdx.y;
    const unsigned L = view.geom.latent;
    if (r >= L) return;
    const unsigned H = view.geom.hidden;
    const unsigned G = view.geom.group_size;
    const unsigned alive = m.alive_count;
    const unsigned k0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2U;
    if (k0 >= alive) return;
    const unsigned row_bytes = m.padded_count >> 1;
    const unsigned s_stride = H / G;
    const std::uint8_t byte = view.w2_w[m.w2_w_offset + std::size_t(r) * row_bytes + (k0 >> 1)];
    const std::uint8_t *s_row = view.w2_s + m.w2_s_offset + std::size_t(r) * s_stride;
    const unsigned orig0 = view.alive_idx[m.alive_offset + k0];
    const float sc0 = 0.5f * dev_e8m0_fast(s_row[orig0 / G]);
    const std::uint16_t b0 = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(byte & 15U) * sc0);
    std::uint16_t *o = dst + std::size_t(r) * alive + k0;
    if (k0 + 1U < alive) {
        const unsigned orig1 = view.alive_idx[m.alive_offset + k0 + 1U];
        const float sc1 = 0.5f * dev_e8m0_fast(s_row[orig1 / G]);
        const std::uint16_t b1 = gguf_nano::f32_to_bf16_rne(dev_e2m1_2x(byte >> 4U) * sc1);
        if ((std::size_t(r) * alive + k0) % 2U == 0U) {
            *reinterpret_cast<std::uint32_t *>(o) = std::uint32_t(b0) | (std::uint32_t(b1) << 16U);
        } else {
            o[0] = b0;
            o[1] = b1;
        }
    } else {
        o[0] = b0;
    }
}

// In-place BF16 clamped squared-ReLU (eliminates redundant bf16->f32->bf16 round-trip in MoE prefill!).
__global__ void bf16_clamp_relu2_inplace_kernel(std::uint16_t *__restrict__ buf,
                                                 std::size_t n, float clamp) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __uint_as_float(unsigned(buf[idx]) << 16U);
    if (clamp >= 0.0f) {
        v = fmaxf(v, 0.0f);
        if (clamp > 0.0f) v = clamp * tanhf(v / clamp);
        v *= v;
    }
    buf[idx] = gguf_nano::f32_to_bf16_rne(v);
}

// Fused unpack from single concatenated GDP6 BF16 GEMM output [T, 30880] ->
// d_pf_qkv_ [T, 40*704], d_pf_beta_ [T, 120], d_pf_decay_ [T, 40], d_pf_gate_ [T, 2560].
// Eliminates 6 bf16_to_f32 launches + scatter_qkv_batch_kernel + intermediate q/k/v R/W!
__global__ void unpack_gdp6_bf16_batch_kernel(const std::uint16_t *__restrict__ c,
                                              float *__restrict__ qkv,
                                              float *__restrict__ beta,
                                              float *__restrict__ decay,
                                              float *__restrict__ gate,
                                              unsigned T,
                                              unsigned H = 40U) {
    const unsigned t = blockIdx.y;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned kQ = H * 128U, kK = H * 384U, kV = H * 192U, kB = H * 3U, kDec = H, kG = H * 64U;
    const unsigned kTot = kQ + kK + kV + kB + kDec + kG;
    if (t >= T || idx >= kTot) return;
    const std::uint16_t *row = c + std::size_t(t) * kTot;
    const float v = __uint_as_float(unsigned(row[idx]) << 16U);
    if (idx < kQ) {
        const unsigned h = idx >> 7U;
        const unsigned ch = idx & 127U;
        qkv[std::size_t(t) * (H * 704U) + h * 704U + ch] = v;
    } else if (idx < kQ + kK) {
        const unsigned j = idx - kQ;
        const unsigned h = j / 384U;
        const unsigned ch = j - h * 384U;
        qkv[std::size_t(t) * (H * 704U) + h * 704U + 128U + ch] = v;
    } else if (idx < kQ + kK + kV) {
        const unsigned j = idx - (kQ + kK);
        const unsigned h = j / 192U;
        const unsigned ch = j - h * 192U;
        qkv[std::size_t(t) * (H * 704U) + h * 704U + 512U + ch] = v;
    } else if (idx < kQ + kK + kV + kB) {
        beta[std::size_t(t) * kB + (idx - (kQ + kK + kV))] = v;
    } else if (idx < kQ + kK + kV + kB + kDec) {
        decay[std::size_t(t) * kDec + (idx - (kQ + kK + kV + kB))] = v;
    } else {
        gate[std::size_t(t) * kG + (idx - (kQ + kK + kV + kB + kDec))] = v;
    }
}

// GPU BF16 pack/unpack for commutative EP2 prefill wire (eliminates CPU loop over mapped memory!)
__global__ void pf_ep2_pack_bf16_kernel(const float *__restrict__ src,
                                        std::uint16_t *__restrict__ dst,
                                        std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    std::uint32_t u = __float_as_uint(src[i]);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    dst[i] = std::uint16_t(u >> 16U);
}

__global__ void pf_ep2_sum_bf16_kernel(const std::uint16_t *__restrict__ local_bf16,
                                       const std::uint16_t *__restrict__ peer_bf16,
                                       float *__restrict__ dst,
                                       std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __uint_as_float(std::uint32_t(local_bf16[i]) << 16U);
    const float b = __uint_as_float(std::uint32_t(peer_bf16[i]) << 16U);
    dst[i] = a + b;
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
    pair::int8_g256_wire::WireFormat batch_wire_ = pair::int8_g256_wire::WireFormat::bf16;

    static std::uint32_t seal(const PartialHeader &h) {
        return dist::frame_checksum({reinterpret_cast<const std::uint8_t *>(&h), offsetof(PartialHeader, checksum)});
    }

  public:
    PartialLink(dist::Transport &transport, unsigned rank, std::size_t width)
        : transport_(transport), rounds_(rank), width_(width),
          tx_(sizeof(PartialHeader) + width * sizeof(float)), rx_(tx_.size()) {}

    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_.round(); }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    void set_batch_wire(pair::int8_g256_wire::WireFormat fmt) noexcept { batch_wire_ = fmt; }
    [[nodiscard]] pair::int8_g256_wire::WireFormat batch_wire() const noexcept { return batch_wire_; }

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
        transport_.exchange_eager(tx_s, rx_s, frame_bytes);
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
        // Use negotiated decode wire (default BF16, opt-in INT8_G256, or FP32) for TP2/EP2 batches (>= 1024 floats).
        namespace wire = pair::int8_g256_wire;
        const auto fmt = wire::resolve_decode_wire(batch_wire_, n_floats, 1024U);
        const std::size_t payload_bytes = wire::wire_payload_bytes(fmt, n_floats);
        const std::size_t frame_bytes = sizeof(PartialHeader) + payload_bytes;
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
        if (fmt == wire::WireFormat::int8_g256) {
            wire::pack_ref(local_inout, n_floats, reinterpret_cast<std::uint32_t *>(payload));
        } else if (fmt == wire::WireFormat::bf16) {
            auto *dst = reinterpret_cast<std::uint16_t *>(payload);
            for (std::size_t i = 0; i < n_floats; ++i) {
                std::uint32_t u = 0;
                std::memcpy(&u, &local_inout[i], sizeof(u));
                u += 0x7FFFU + ((u >> 16U) & 1U);
                const std::uint16_t b = std::uint16_t(u >> 16U);
                dst[i] = b;
                // Quantize local copy identically so rank 0 & rank 1 compute exact commutative bf16(r0)+bf16(r1)!
                const std::uint32_t bu = std::uint32_t(b) << 16U;
                std::memcpy(&local_inout[i], &bu, sizeof(float));
            }
        } else {
            std::memcpy(payload, local_inout, payload_bytes);
        }
        const bool verified = transport_.verifies_delivery();
        if (!verified)
            mine.crc = dist::crc32c(tx_s.subspan(sizeof(PartialHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange_eager(tx_s, rx_s, frame_bytes);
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

        if (fmt == wire::WireFormat::int8_g256) {
            wire::sum_ref(reinterpret_cast<const std::uint32_t *>(tx_.data() + sizeof(PartialHeader)),
                          reinterpret_cast<const std::uint32_t *>(rx_.data() + sizeof(PartialHeader)),
                          n_floats, local_inout);
        } else if (fmt == wire::WireFormat::bf16) {
            const auto *peer_bf = reinterpret_cast<const std::uint16_t *>(rx_.data() + sizeof(PartialHeader));
            for (std::size_t i = 0; i < n_floats; ++i) {
                const std::uint32_t u = std::uint32_t(peer_bf[i]) << 16U;
                float fv = 0.0f;
                std::memcpy(&fv, &u, sizeof(fv));
                local_inout[i] += fv;
            }
        } else {
            const float *peer_f = reinterpret_cast<const float *>(rx_.data() + sizeof(PartialHeader));
            for (std::size_t i = 0; i < n_floats; ++i)
                local_inout[i] += peer_f[i];
        }
    }

    // Zero-copy BF16 wire exchange: GPU already packed tx_bf16 and will unpack+sum rx_bf16.
    void exchange_bf16_raw(std::span<const unsigned> ids, const std::uint16_t *tx_bf16,
                           std::uint16_t *rx_bf16, std::size_t n_elems) {
        const std::size_t payload_bytes = n_elems * sizeof(std::uint16_t);
        const std::size_t frame_bytes = sizeof(PartialHeader) + payload_bytes;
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
        std::memcpy(tx_.data() + sizeof(PartialHeader), tx_bf16, payload_bytes);
        const bool verified = transport_.verifies_delivery();
        if (!verified)
            mine.crc = dist::crc32c(tx_s.subspan(sizeof(PartialHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange_eager(tx_s, rx_s, frame_bytes);
        bytes_ += frame_bytes * 2U;

        PartialHeader peer;
        std::memcpy(&peer, rx_.data(), sizeof(peer));
        if (peer.magic != PartialHeader::kMagic || peer.checksum != seal(peer))
            throw pair::ProtocolError("partial sum bf16: damaged frame header");
        const pair::LockstepHeader theirs{peer.round, peer.ack_round, peer.rank};
        rounds_.check(theirs);
        if (peer.routes != mine.routes)
            throw pair::ProtocolError("partial sum bf16: ranks routed different experts in round " +
                                      std::to_string(mine.round));
        if (!verified &&
            peer.crc != dist::crc32c(rx_s.subspan(sizeof(PartialHeader))))
            throw pair::ProtocolError("partial sum bf16: damaged payload");
        rounds_.accept(theirs);
        std::memcpy(rx_bf16, rx_.data() + sizeof(PartialHeader), payload_bytes);
    }

    // Tiny TP2 LM-head argmax all-reduce: 8 bytes/row (float val + unsigned global id).
    void exchange_argmax_batch(unsigned *ids, float *vals, unsigned n) {
        struct ArgmaxPair { float val; unsigned id; };
        exchange_winners<ArgmaxPair>(n, [&](unsigned i) { return ArgmaxPair{vals[i], ids[i]}; },
            [&](unsigned i, ArgmaxPair p) {
                if (p.val > vals[i] || (p.val == vals[i] && p.id < ids[i])) {
                    vals[i] = p.val;
                    ids[i] = p.id;
                }
            });
    }

    using ShardWinner = core::screen_head_iu4::ShardWinner;
    void exchange_screen_batch(ShardWinner *winners, unsigned n) {
        exchange_winners<ShardWinner>(n, [&](unsigned i) { return winners[i]; },
            [&](unsigned i, ShardWinner peer) { winners[i] = winners[i].merge(peer); });
    }

    template<class ArgmaxPair, class Pack, class Merge>
    void exchange_winners(unsigned n, Pack pack, Merge merge) {
        const std::size_t payload_bytes = std::size_t(n) * sizeof(ArgmaxPair);
        const std::size_t frame_bytes = sizeof(PartialHeader) + payload_bytes;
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
        mine.routes = n;
        auto *out_pairs = reinterpret_cast<ArgmaxPair *>(tx_.data() + sizeof(PartialHeader));
        for (unsigned i = 0; i < n; ++i) out_pairs[i] = pack(i);
        const bool verified = transport_.verifies_delivery();
        if (!verified)
            mine.crc = dist::crc32c(tx_s.subspan(sizeof(PartialHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange_eager(tx_s, rx_s, frame_bytes);
        bytes_ += frame_bytes * 2U;

        PartialHeader peer;
        std::memcpy(&peer, rx_.data(), sizeof(peer));
        if (peer.magic != PartialHeader::kMagic || peer.checksum != seal(peer))
            throw pair::ProtocolError("argmax: damaged frame header");
        const pair::LockstepHeader theirs{peer.round, peer.ack_round, peer.rank};
        rounds_.check(theirs);
        if (peer.routes != mine.routes)
            throw pair::ProtocolError("argmax: row count mismatch");
        if (!verified &&
            peer.crc != dist::crc32c(rx_s.subspan(sizeof(PartialHeader))))
            throw pair::ProtocolError("argmax: damaged payload");
        rounds_.accept(theirs);

        const auto *in_pairs = reinterpret_cast<const ArgmaxPair *>(rx_.data() + sizeof(PartialHeader));
        for (unsigned i = 0; i < n; ++i) merge(i, in_pairs[i]);
    }

    // Fixed-size 8-byte peer config handshake (runs once after open_pair so rank0/rank1
    // placement mismatches fail fast instead of deadlocking mid-forward).
    std::uint64_t exchange_config_word(std::uint64_t local_word) {
        constexpr std::size_t payload_bytes = sizeof(std::uint64_t);
        const std::size_t frame_bytes = sizeof(PartialHeader) + payload_bytes;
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
        mine.routes = 0x43464731U; // "CFG1"
        std::memcpy(tx_.data() + sizeof(PartialHeader), &local_word, payload_bytes);
        const bool verified = transport_.verifies_delivery();
        if (!verified)
            mine.crc = dist::crc32c(tx_s.subspan(sizeof(PartialHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange_eager(tx_s, rx_s, frame_bytes);
        bytes_ += frame_bytes * 2U;

        PartialHeader peer;
        std::memcpy(&peer, rx_.data(), sizeof(peer));
        if (peer.magic != PartialHeader::kMagic || peer.checksum != seal(peer))
            throw pair::ProtocolError("config handshake: damaged frame header");
        const pair::LockstepHeader theirs{peer.round, peer.ack_round, peer.rank};
        rounds_.check(theirs);
        if (peer.routes != mine.routes)
            throw pair::ProtocolError("config handshake: protocol tag mismatch");
        if (!verified &&
            peer.crc != dist::crc32c(rx_s.subspan(sizeof(PartialHeader))))
            throw pair::ProtocolError("config handshake: damaged payload");
        rounds_.accept(theirs);

        std::uint64_t peer_word = 0ULL;
        std::memcpy(&peer_word, rx_.data() + sizeof(PartialHeader), payload_bytes);
        return peer_word;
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
    // Contiguous banks share a single live index across all GDP layers.
    std::size_t mem_stride = 0, hist_stride = 0;
    float *live_memory(exec::VerifyState state) const { return state.current(memory->p, mem_stride); }
    float *live_history(exec::VerifyState state) const { return state.current(history->p, hist_stride); }
    // Multi-slot contiguous buffers [C, ...] (allocated only when concurrency > 1)
    std::unique_ptr<gpu::Buffer<float>> slot_mem, slot_hist;
    std::unique_ptr<gpu::Buffer<float>> slot_snap_mem, slot_snap_hist;
};

struct SlotDSAKV {
    std::unique_ptr<gpu::Buffer<std::uint8_t>> kv, idx_keys;
    std::unique_ptr<gpu::Buffer<float>> kv_scales, idx_scales;
    unsigned used = 0;
};

struct FastDSA {
    DenseMat wq, wk, wv, wo, idx_wk, idx_wq_b, idx_weights;
    std::unique_ptr<gpu::Buffer<float>> idx_k_norm_w, idx_k_norm_b, idx_q_norm_w, idx_q_norm_b;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> kv, idx_keys;
    std::unique_ptr<gpu::Buffer<float>> kv_scales, idx_scales;
    unsigned used = 0;
    std::vector<SlotDSAKV> slots;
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
namespace w2_pair = flash_w2_pair_sparse;

struct PlanarResidentLayer {
    w2_pair::Runtime pairs;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> bytes;
    unsigned first_expert = 0;
    unsigned count = 0;
    std::size_t stride = 0;
};

// Resident MTP drafter: mtp_layers.0.* + moe-36.bin (2.79 GiB/rank in EP2)
struct FastMTP {
    std::unique_ptr<gpu::Buffer<float>> norm_e, norm_h, norm_out;
    DenseMat eh_linear; // [kD, 2*kD]
    std::unique_ptr<gpu::Buffer<float>> attn_norm, ffn_norm;
    std::unique_ptr<FastDSA> dsa;
    std::unique_ptr<FastMoE> moe;
    std::unique_ptr<PlanarResidentLayer> experts;
    float *d_emb_f32 = nullptr;  // [kD]
    float *d_eh = nullptr;       // [2*kD]
    float *d_fused = nullptr;    // [kD]
    float *d_h_out[4]{};         // up to 4 chained draft hidden states
    bool adaptive_planner_en = false; // opt-in (default OFF)
    strix::spec::AdaptiveMtpPlanner adaptive_planner{};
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
    // Hybrid TP2+EP2 shard geometry (identical to full model when world_ == 1)
    unsigned gdp_heads_ = 40U;
    unsigned gdp_h_off_ = 0U;
    unsigned gdp_g_dim_ = 2560U;
    unsigned dsa_q_heads_ = 32U;
    unsigned dsa_q_h_off_ = 0U;
    unsigned dsa_q_dim_ = 8192U;
    unsigned tp_dense_dim_ = 22528U;
    unsigned tp_dense_off_ = 0U;
    unsigned tp_sh_dim_ = 7168U;
    unsigned tp_sh_off_ = 0U;
    strix::moe::SharedExpertPartition sh_part_{};
    hipStream_t stream_ = nullptr;
    hipStream_t stream_sh_ = nullptr;
    hipStream_t stream_comm_ = nullptr;
    hipEvent_t ev_ffn_norm_ = nullptr;
    hipEvent_t ev_sh_done_ = nullptr;
    hipEvent_t ev_ep_pack_ = nullptr;
    hipEvent_t ev_ar_comp_ = nullptr;
    hipEvent_t ev_ar_done_ = nullptr;
    hipEvent_t ev_moe_ids_ = nullptr;
#ifdef STRIX_ROW_EP2
    dist::DeviceExchange *direct_ = nullptr;
    std::uint64_t direct_req_ = 0;
#endif
    bool w4a16_en_ = true;
    bool wy_en_ = true;
    bool gdp_split2_en_ = false;
    bool wmma_decode_en_ = false;
    bool dsa_wmma_en_ = true;
    bool dsa_sel_wmma_en_ = false;
    bool batch_idx_en_ = true;
    bool plan_iu4a4_en_ = false;
    bool compact_w4a16_en_ = true;
    bool gpu_grouped_moe_en_ = false;
    bool replicate_shared_en_ = false;
    bool sh_overlap_en_ = false;
    bool pf_ar_overlap_en_ = true;
    bool decode_ar_overlap_en_ = false;
    bool pf_2s_ar_en_ = false;
    bool logged_pf_no_direct_ = false;
    unsigned w4a16_waves_ = 0U;
    bool ep2_int8_wire_en_ = true;
    pair::int8_g256_wire::WireFormat decode_wire_fmt_ = pair::int8_g256_wire::WireFormat::bf16;
    bool mapped_join_en_ = true;
    bool dev_reduce_bufs_ = false;
    bool prof_en_ = false;
    bool pf_prof_en_ = false;
public:
    // Optional embedding-row splice for multimodal prefill (empty on text-only runs).
    struct EmbedOverride {
        std::size_t prompt_pos = 0;  // 0-based prompt token index for row 0
        std::uint32_t rows = 0;
        const std::uint16_t* bf16 = nullptr;  // [rows][kD], must stay valid until prefill completes
    };
private:
    std::vector<EmbedOverride> embed_overrides_{};
    std::size_t embed_cursor_ = 0;
    bool mtp_prof_en_ = false;
    bool use_hip_graphs_ = false;
    strix::hip::core::nano_mapped_join::MappedJoinFrame mapped_join_;
    std::function<void(std::span<const unsigned>, const std::uint16_t *, std::uint16_t *, std::size_t)> bf16_exchange_fn_;
    // Graphs embed live and snapshot addresses. Cache each bank separately.
    exec::VerifyState gdp_state_{};
    using LayerGraphs = std::array<hipGraphExec_t, 92>;
    std::array<LayerGraphs, 4> g_layer_pre_{};
    std::array<hipGraphExec_t, 36> g_moe_pre_{};
    std::array<hipGraphExec_t, 36> g_moe_post_{};
    std::array<std::array<LayerGraphs, 3>, 4> g_ver_pre_{};         // BM=2,3,4
    std::array<std::array<hipGraphExec_t, 92>, 3> g_ver_gdp_post_ar_{}; // BM=2,3,4 (world > 1)
    std::array<std::array<hipGraphExec_t, 92>, 3> g_ver_sh_{}; // BM=2,3,4
    std::array<std::array<hipGraphExec_t, 36>, 3> g_ver_moe_pre_{};     // BM=2,3,4
    std::array<std::array<hipGraphExec_t, 36>, 3> g_ver_routed_{};     // BM=2,3,4
    std::array<std::array<hipGraphExec_t, 36>, 3> g_ver_post_{};        // BM=2,3,4
    std::array<std::array<hipGraphExec_t, 92>, 5> g_ms_attn_{};     // BM=2,3,4,6,8
    std::array<std::array<hipGraphExec_t, 36>, 5> g_ms_moe_pre_{};  // BM=2,3,4,6,8
    std::array<std::array<hipGraphExec_t, 36>, 5> g_ms_moe_post_{}; // BM=2,3,4,6,8
    // BM<=8 uses fused/HIP-graph fast paths via ms_bm_slot() and g_ms_*_.
    // BM=16 uses tiled projections, per-token lm_head fallback, and
    // gpu_group_experts_kernel splitting experts into groups of <= 8 slots.
public:
    static constexpr unsigned max_supported_bm() noexcept { return 16U; }
private:
    static int ms_bm_slot(unsigned BM) {
        switch (BM) {
            case 2U: return 0;
            case 3U: return 1;
            case 4U: return 2;
            case 6U: return 3;
            case 8U: return 4;
            default: return -1;
        }
    }
    hipGraphExec_t g_lm_head_ = nullptr;
    hipGraphExec_t g_mtp_pre_ = nullptr;
    hipGraphExec_t g_mtp_post_ = nullptr;
    hipGraphExec_t g_mtp_lm_[4]{};
    unsigned graphs_captured_ = 0;
    unsigned graphs_replayed_ = 0;
    struct MtpProf {
        double draft_s = 0, draft_dsa_sel_s = 0;
        double ver_s = 0, ver_gdp_s = 0, ver_dsa_s = 0, ver_dsa_sel_s = 0;
        double ver_comp_s = 0, ver_plan_s = 0, ver_ep2_s = 0, ver_lm_s = 0;
        unsigned drafts = 0, draft_dsa_gt2k = 0;
        unsigned vers = 0, dsa_sel_calls = 0, dsa_sel_gt2k = 0, comp_ex = 0, plan_ex = 0;
    } mtp_prof_{};
#ifdef STRIX_NANO_USE_HIPBLAS
    hipblasHandle_t blas_ = nullptr;
#endif
    // Lazy prefill scratch (freed after prefill so decode UMA headroom is untouched)
    unsigned pf_cap_ = 0;
    std::uint16_t *d_pf_w_bf16_ = nullptr;    // max dense mat (22528 * 5632 * 2 = 242 MiB)
    std::uint16_t *d_pf_w_bf16_2_ = nullptr;  // optional expert w2 scratch (1536 * 7168 * 2 = 21 MiB)
    std::uint16_t *d_pf_x_bf16_ = nullptr;    // [pf_cap, 22528]
    std::uint16_t *d_pf_c_bf16_ = nullptr;    // [pf_cap, 22528]
    _Float16 *d_pf_x16_ = nullptr;            // [pf_cap, 22528] FP16 x16 tiles (W4A16)
    _Float16 *d_pf_x16_sh_ = nullptr;         // [pf_cap, kHidden] private to stream_sh_
    _Float16 *d_wmma_decode_x16_ = nullptr;   // [max_supported_bm, max_cols] scratch for WMMA decode
    std::size_t wmma_decode_x16_cap_ = 0;
    _Float16 *d_pf_moe_z_x16_ = nullptr;      // [pf_cap, kLatent]
    _Float16 *d_pf_moe_h_x16_ = nullptr;      // [pf_cap, kHidden]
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
    float *d_pf_idx_q_ = nullptr;             // [pf_cap, 1024]
    float *d_pf_idx_qr_ = nullptr;            // [pf_cap, 1024]
    float *d_pf_idx_w_ = nullptr;             // [pf_cap, 8]
    float *d_pf_idx_scores_ = nullptr;        // [64, pf_idx_score_cap_]
    unsigned *d_pf_idx_ids_ = nullptr;        // [64, 2048]
    unsigned pf_idx_score_cap_ = 0;
    static constexpr unsigned kIdxChunk = 64U;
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
    unsigned *d_pf_tok_idx_ = nullptr;        // [pf_cap * kTopK]
    float *d_pf_tok_wts_ = nullptr;           // [pf_cap * kTopK]
    unsigned *h_pf_tok_idx_ = nullptr;        // pinned [pf_cap * kTopK]
    float *h_pf_tok_wts_ = nullptr;           // pinned [pf_cap * kTopK]
    strix::moe_core::grouped_mxfp4::Workspace pf_grouped_moe_{};
    std::uint16_t *d_pf_ep_tx_bf16_ = nullptr; // mapped pinned [pf_cap, kLatent]
    std::uint16_t *h_pf_ep_tx_bf16_ = nullptr;
    std::uint16_t *d_pf_ep_rx_bf16_ = nullptr; // mapped pinned [pf_cap, kLatent]
    std::uint16_t *h_pf_ep_rx_bf16_ = nullptr;
    float *d_pf_moe_up_ = nullptr;            // [pf_cap, kD]
    float *d_pf_sh_act_ = nullptr;            // [pf_cap, kHidden]
    float *d_pf_sh_out_ = nullptr;            // [pf_cap, kD]
    flash_wy_fa::GdpWyWorkspace wy_ws_{};
    flash_wy_fa::DsaSelectedWmmaWorkspace dsa_sel_wmma_ws_{};

    // Embeddings (mmap/seek read 11 KiB/token to save 2.75 GiB UMA)
    weight::Slice emb_slice_{};
    std::uint16_t *d_emb_row_ = nullptr;

    // Final readout + LM head (TP2-sharded across ranks when world > 1)
    ReadCoeff final_read_{};
    std::unique_ptr<gpu::Buffer<float>> final_norm_;
    DenseMat output_head_;
    // Serialized on stream_. Use the shared padded sort runs and finite guards.
    template<unsigned Rows>
    struct ScreenState {
        gpu::Buffer<screen::Index<FlashScreenHead::width, Rows>> index{1};
        gpu::Buffer<screen::Workspace<FlashScreenHead::width, Rows>> scratch{1};
        gpu::Buffer<screen::Winner> winners{core::screen_head_iu4::max_rows};
    };
    std::unique_ptr<ScreenState<screen::vocab>> screen_;
    std::unique_ptr<ScreenState<screen::vocab / 2>> shard_screen_;
    using ShardWinner = core::screen_head_iu4::ShardWinner;
    std::function<void(ShardWinner *, unsigned)> screen_reduce_fn_;

    bool screening() const { return screen_ || (shard_screen_ && screen_reduce_fn_); }

    void init_screen(bool quick) {
        using Head = FlashScreenHead;
        const auto &w = output_head_;
        if (w.fmt != DenseFormat::IU4 || !w.ptr || w.rows != head_rows_ || w.cols != kD ||
            !Head::admits_device(quick, world_, head_row_off_, w.rows, w.cols, w.bytes) ||
            strix::envcfg::choice("STRIX_FLASH_SCREEN_HEAD_IU4", {"0", "1"}, 0) != 1)
            return;
        const Head::Shard shard{head_row_off_, head_rows_};
        const auto bytes = shard.code_bytes(Head::width);
        const auto *scales = reinterpret_cast<const std::uint16_t *>(w.ptr + bytes);
        auto build = [&]<class State>(std::unique_ptr<State> &state) {
            state = std::make_unique<State>();
            gpu::check(screen::build_index(state->index.p, {w.ptr, scales}, bytes,
                                           shard.scale_count(Head::width), stream_, true));
        };
        if (world_ == 2) build(shard_screen_);
        else build(screen_);
    }

    bool try_screen(const float *hidden, unsigned rows, unsigned *ids, hipGraphExec_t *graph = nullptr) {
        if (!screening() || !screen::admits(rows, {})) return false;
        if (shard_screen_) return screen_batch(*shard_screen_, hidden, rows, ids, graph);
        return screen_batch(*screen_, hidden, rows, ids, graph);
    }

    template<unsigned Rows>
    bool screen_batch(ScreenState<Rows> &state, const float *hidden, unsigned rows,
                      unsigned *ids, hipGraphExec_t *graph) {
        auto emit = [&]() {
            gpu::check(screen::launch(state.index.p, state.scratch.p, hidden, rows,
                                      state.winners.p, stream_, {}, true));
        };
        if (graph) capture_and_launch(*graph, emit);
        else emit();
        // These callers already consume IDs on the host. Never publish a rejection sentinel.
        std::array<screen::Winner, core::screen_head_iu4::max_rows> results;
        gpu::check(hipMemcpyAsync(results.data(), state.winners.p, rows * sizeof(screen::Winner),
                                  hipMemcpyDeviceToHost, stream_));
        gpu::check(hipStreamSynchronize(stream_));
        std::array<ShardWinner, core::screen_head_iu4::max_rows> winners;
        for (unsigned i = 0; i < rows; ++i)
            winners[i] = ShardWinner::local({head_row_off_, Rows}, results[i].id, results[i].score);
        if constexpr (Rows != screen::vocab) screen_reduce_fn_(winners.data(), rows);
        for (unsigned i = 0; i < rows; ++i)
            if (winners[i].rejected) return false;
        for (unsigned i = 0; i < rows; ++i) ids[i] = winners[i].id;
        return true;
    }
    unsigned head_row_off_ = 0;
    unsigned head_rows_ = kVocab;
    std::function<void(unsigned *, float *, unsigned)> argmax_reduce_fn_;
    std::function<void(float *, std::size_t)> tp_reduce_fn_;
    std::function<void(std::span<const unsigned>, float *, std::size_t)> tp_moe_sh_reduce_fn_;

    // 92-layer trunk
    std::vector<FastLayer> layers_;

    // Experts: [0, n_compact) compacted, [n_compact, 36) planar resident
    // Optional opt-in rot-lut slots (active only when explicitly loaded via load_rot_lut_experts).
    std::vector<std::unique_ptr<ragged_bank::DeviceCompactLayer>> compact_slots_;
    std::vector<std::unique_ptr<PlanarResidentLayer>> planar_slots_;
    std::vector<std::unique_ptr<rot_lut::device::RotLutResidentLayer>> rot_lut_slots_;
    unsigned n_compact_ = 0;

public:
    void load_rot_lut_experts(const std::vector<std::string> &layer_paths, unsigned max_top_k = kTopK) {
        if (layer_paths.size() < 36U)
            throw std::invalid_argument("flash_fast: load_rot_lut_experts requires 36 layer files");
        rot_lut_slots_.resize(36U);
        std::size_t total_bytes = 0;
        for (unsigned s = 0; s < 36U; ++s) {
            auto rl = std::make_unique<rot_lut::device::RotLutResidentLayer>();
            rl->load_from_file(layer_paths[s], first_expert_, expert_count_, max_top_k);
            total_bytes += rl->total_bytes();
            rot_lut_slots_[s] = std::move(rl);
        }
        std::fprintf(stderr, "flash-fast rank %u/%u: loaded 36 opt-in rot-lut expert layers (%.3f GiB)\n",
                     rank_, world_, double(total_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
private:

    // Optional MTP drafter + BM<=8 verify/multi-slot buffers
    std::unique_ptr<FastMTP> mtp_;
    unsigned ver_max_bm_ = 0; // Shared scratch can grow independently of single GDP snapshots.
    unsigned single_verify_bm_ = 0;
    unsigned slot_count_ = 0;
    unsigned slot_rows_ = 0;
    float *d_slot_hidden_ = nullptr;          // [C, kD]
    float *d_slot_mtp_emb_ = nullptr;         // [C, kD]
    float *d_slot_mtp_eh_ = nullptr;          // [C, 2*kD]
    float *d_slot_mtp_fused_ = nullptr;       // [C, kD]
    float *d_slot_mtp_h_[2]{};                // [2][C, kD]
    std::array<unsigned, 92> saved_dsa_used_{};
    std::array<std::array<unsigned, 16>, 92> saved_slot_dsa_used_{};
    bool has_pf_last_h_ = false;
    std::uint16_t *d_ver_emb_bf16_ = nullptr; // [4, kD]
    float *d_ver_lanes_ = nullptr;            // [4, 3*kD]
    float *d_ver_x_norm_ = nullptr;           // [4, kD]
    float *d_ver_shortcut_ = nullptr;         // [4, kD]
    float *d_ver_y_ = nullptr;                // [4, 22528]
    float *d_ver_tmp_ = nullptr;              // [4, 22528]
    float *d_ver_q_ = nullptr;                // [4, 8192]
    float *d_ver_k_ = nullptr;                // [4, 15360]
    float *d_ver_v_ = nullptr;                // [4, 7680]
    float *d_ver_qkv_ = nullptr;              // [4, 40*704]
    float *d_ver_beta_ = nullptr;             // [4, 120]
    float *d_ver_decay_ = nullptr;            // [4, 40]
    float *d_ver_gate_ = nullptr;             // [4, 2560]
    float *d_ver_index_ = nullptr;  // [B, cap + 1024 + 1024 + 8]
    unsigned *d_ver_idx_ids_ = nullptr; // [B, 2048]
    float *d_ver_idx_k_ = nullptr;            // [4, 128]
    float *d_ver_z_ = nullptr;                // [4, kLatent]
    float *d_ver_z_gather_ = nullptr;         // [4, kLatent]
    float *d_ver_logits_ = nullptr;           // [4, kExperts]
    unsigned *d_ver_ids_ = nullptr;           // [4, kTopK]
    float *d_ver_wts_ = nullptr;              // [4, kTopK]
    float *d_ver_moe_act_ = nullptr;          // [4, kHidden]
    float *d_ver_moe_act_slots_ = nullptr;    // [BM*kTopK, kHidden]
    float *d_ver_moe_y_slots_ = nullptr;      // [BM*kTopK, kLatent]
    ragged_bank::MoeExpertGroup *d_ver_groups_ = nullptr; // [BM*kTopK]
    unsigned *d_ver_grp_n_ = nullptr;         // [1]
    float *d_ver_moe_out_ = nullptr;          // [4, kLatent]
    float *d_ver_moe_up_ = nullptr;           // [4, kD]
    float *d_ver_sh_act_ = nullptr;           // [4, kHidden]
    float *d_ver_sh_out_ = nullptr;           // [4, kD]
    float *d_ver_hidden_ = nullptr;           // [4, kD]
    unsigned *d_ver_tok_idx_ = nullptr;       // [4]
    float *d_ver_tok_wts_ = nullptr;          // [4]
    float *d_ver_lm_val_ = nullptr;           // [4 * kVocab/4]
    unsigned *d_ver_lm_idx_ = nullptr;        // [4 * kVocab/4]
    unsigned *d_ver_best_ids_ = nullptr;      // [4]
    float *d_ver_best_vals_ = nullptr;        // [4]
    float *d_ver_moe_mixed_ = nullptr;        // [4, kLatent + kD] mapped (fused [moe_mixed | sh_out] when world > 1)
    float *h_ver_moe_mixed_ = nullptr;
    float *d_ver_tp_tmp_ = nullptr;           // [4, kD] mapped
    float *h_ver_tp_tmp_ = nullptr;
    unsigned *h_ver_ids_ = nullptr;           // [4, kTopK] mapped
    float *h_ver_wts_ = nullptr;              // [4, kTopK] mapped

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
    float *d_moe_act_ = nullptr;     // [kTopK, 7168] for P2 parallel routed dispatch
    float *d_moe_slots_ = nullptr;   // [kTopK, 1536] for P2 lock-free deterministic reduction
    float *d_moe_out_ = nullptr;     // [1536]
    float *d_ep_moe_sh_ = nullptr;   // [1536 + kD] mapped: [moe_mixed | sh_out] fused EP2+TP2!
    float *h_ep_moe_sh_ = nullptr;
    float *d_tp_tmp_ = nullptr;      // [kD] mapped for zero-copy TP2 all-reduce
    float *h_tp_tmp_ = nullptr;
    float *d_moe_mixed_ = nullptr;   // alias -> d_ep_moe_sh_
    float *h_moe_mixed_ = nullptr;   // alias -> h_ep_moe_sh_
    unsigned *h_moe_ids_ = nullptr;  // pinned/mapped [10]
    float *d_moe_up_ = nullptr;      // [D]
    float *d_sh_act_ = nullptr;      // [tp_sh_dim_]
    float *d_sh_out_ = nullptr;      // alias -> d_ep_moe_sh_ + kLatent (sharded) or d_sh_out_dev_ (replicated)
    float *d_sh_out_dev_ = nullptr;  // [kD] device-local shared output when !shared_needs_ar()
    float *d_hidden_ = nullptr;      // [D]
    float *d_lm_val_ = nullptr;      // [kVocab/4]
    unsigned *d_lm_idx_ = nullptr;   // [kVocab/4]
    unsigned *d_best_id_ = nullptr;
    float *d_best_val_ = nullptr;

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
                        DenseFormat fmt_override = DenseFormat::Q8_0, bool use_override = false,
                        unsigned row_off = 0, unsigned row_cnt = 0) {
        const DenseFormat target_fmt = use_override ? fmt_override : dense_fmt_;
        auto &t = w_.require(key + ".weight", {rows, cols}, "BF16");
        const unsigned out_rows = (row_cnt > 0) ? row_cnt : rows;
        const std::size_t n_elem = std::size_t(out_rows) * cols;
        const std::size_t bf16_bytes = n_elem * 2;
        std::vector<std::uint16_t> raw(n_elem);
        gpu::check(hipSuccess);
        weight::Slice src_slice = t.payload;
        if (row_off != 0 || out_rows != rows) {
            auto st = weight::subslice(t.payload, {std::size_t(row_off) * cols * 2U, bf16_bytes}, src_slice);
            if (!st) throw std::runtime_error(st.detail);
        }
        weight::check_read(weight::read_slice(src_slice, std::as_writable_bytes(std::span(raw))));

        return upload_raw_bf16(key, raw, out_rows, cols, target_fmt);
    }

    // Column-sharded upload for row-parallel TP2 projections (dense.w2, shared.w2, gdp.wo, dsa.wo).
    DenseMat upload_mat_cols(const std::string &key, unsigned rows, unsigned cols,
                             unsigned col_off, unsigned col_cnt) {
        if (col_off == 0U && col_cnt == cols) return upload_mat(key, rows, cols);
        auto &t = w_.require(key + ".weight", {rows, cols}, "BF16");
        const std::size_t full_elems = std::size_t(rows) * cols;
        std::vector<std::uint16_t> full_raw(full_elems);
        weight::check_read(weight::read_slice(t.payload, std::as_writable_bytes(std::span(full_raw))));
        std::vector<std::uint16_t> raw(std::size_t(rows) * col_cnt);
        for (unsigned r = 0; r < rows; ++r) {
            std::copy_n(full_raw.data() + std::size_t(r) * cols + col_off,
                        col_cnt,
                        raw.data() + std::size_t(r) * col_cnt);
        }
        return upload_raw_bf16(key, raw, rows, col_cnt, dense_fmt_);
    }

    DenseMat upload_raw_bf16(const std::string &key, const std::vector<std::uint16_t> &raw,
                             unsigned out_rows, unsigned cols, DenseFormat target_fmt) {
        const std::size_t n_elem = std::size_t(out_rows) * cols;
        const std::size_t bf16_bytes = n_elem * 2;
        DenseMat m;
        m.rows = out_rows;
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

    void gemv(const DenseMat &m, const float *x, float *y, float clamp = -1.0f, hipStream_t st = nullptr) {
        const hipStream_t s = st ? st : stream_;
        if (m.fmt == DenseFormat::IU4) {
            const unsigned grid = (m.rows + 3U) / 4U;
            gguf_nano::matmat_iu4_g64_soa_hip_kernel<4, 1><<<grid, 128, 0, s>>>(
                m.ptr, x, y, m.cols, m.rows, clamp);
        } else if (m.fmt == DenseFormat::Q8_0) {
            const unsigned grid = (m.rows + 3U) / 4U;
            gguf_nano::matmat_q8_0_soa_hip_kernel<4, 1><<<grid, 128, 0, s>>>(
                m.ptr, x, y, m.cols, m.rows, clamp);
        } else {
            const unsigned grid = (m.rows + 3U) / 4U;
            matvec_bf16_nt_kernel<4><<<grid, 128, 0, s>>>(
                reinterpret_cast<const std::uint16_t *>(m.ptr), x, y, m.cols, m.rows, clamp);
        }
    }

    // Launches replicated shared_w1/w2 on low-priority stream_sh_ AFTER stream_ has already drained
    // (post-pack completion flag), so x_norm is ready with zero ev_ffn_norm_ sync and zero pack contention.
    void launch_shared_post_sync_single(const FastMoE &m, const float *x_norm, float *sh_act, float *sh_out) {
        gemv(m.shared_w1, x_norm, sh_act, kClamp, stream_sh_);
        gemv(m.shared_w2, sh_act, sh_out, -1.0f, stream_sh_);
        gpu::check(hipEventRecord(ev_sh_done_, stream_sh_));
    }

    void launch_shared_post_sync_bm(const FastMoE &m, const float *x_norm, float *sh_act, float *sh_out, unsigned BM) {
        bm_gemv(m.shared_w1, x_norm, sh_act, BM, kClamp, stream_sh_);
        bm_gemv(m.shared_w2, sh_act, sh_out, BM, -1.0f, stream_sh_);
        gpu::check(hipEventRecord(ev_sh_done_, stream_sh_));
    }

    void alloc_scratch() {
        gpu::check(hipMalloc(&d_emb_row_, kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_lanes_, 3U * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_x_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_x_norm_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_y_, tp_dense_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_tmp_, tp_dense_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_shortcut_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_q_, std::max(dsa_q_dim_, gdp_heads_ * 128U) * sizeof(float)));
        gpu::check(hipMalloc(&d_k_, gdp_heads_ * 384U * sizeof(float)));
        gpu::check(hipMalloc(&d_v_, gdp_heads_ * 192U * sizeof(float)));
        gpu::check(hipMalloc(&d_qkv_, gdp_heads_ * 704U * sizeof(float)));
        gpu::check(hipMalloc(&d_beta_, gdp_heads_ * 3U * sizeof(float)));
        gpu::check(hipMalloc(&d_decay_, gdp_heads_ * sizeof(float)));
        gpu::check(hipMalloc(&d_gate_, gdp_g_dim_ * sizeof(float)));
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
        gpu::check(hipMalloc(&d_moe_act_, std::size_t(kTopK) * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_slots_, std::size_t(kTopK) * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_out_, kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_moe_up_, kD * sizeof(float)));
        gpu::check(hipMalloc(&d_sh_act_, tp_sh_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_hidden_, kD * sizeof(float)));
        const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
        gpu::check(hipMalloc(&d_lm_val_, size_t(lm_blocks) * sizeof(float)));
        gpu::check(hipMalloc(&d_lm_idx_, size_t(lm_blocks) * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_best_id_, sizeof(unsigned)));
        gpu::check(hipMalloc(&d_best_val_, sizeof(float)));

        // Keep hot reduction buffers in L2-cached device memory when mapped_join_ handles wire packing/summing;
        // fall back to coherent mapped aliases only when STRIX_F422_MAPPED_JOIN=0.
        dev_reduce_bufs_ = mapped_join_en_;
        if (dev_reduce_bufs_) {
            gpu::check(hipMalloc(&d_ep_moe_sh_, (kLatent + kD) * sizeof(float)));
            gpu::check(hipHostMalloc(&h_ep_moe_sh_, (kLatent + kD) * sizeof(float), hipHostMallocDefault));
            gpu::check(hipMalloc(&d_tp_tmp_, kD * sizeof(float)));
            gpu::check(hipHostMalloc(&h_tp_tmp_, kD * sizeof(float), hipHostMallocDefault));
        } else {
            gpu::check(hipHostMalloc(&h_ep_moe_sh_, (kLatent + kD) * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ep_moe_sh_), h_ep_moe_sh_, 0));
            gpu::check(hipHostMalloc(&h_tp_tmp_, kD * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_tp_tmp_), h_tp_tmp_, 0));
        }
        h_moe_mixed_ = h_ep_moe_sh_;
        d_moe_mixed_ = d_ep_moe_sh_;
        if (shared_needs_ar()) {
            d_sh_out_ = d_ep_moe_sh_ + kLatent;
        } else {
            gpu::check(hipMalloc(&d_sh_out_dev_, kD * sizeof(float)));
            d_sh_out_ = d_sh_out_dev_;
        }
        gpu::check(hipHostMalloc(&h_moe_ids_, kTopK * sizeof(unsigned), hipHostMallocMapped | hipHostMallocCoherent));
        if (wmma_decode_en_) {
            const std::size_t max_cols = std::max({std::size_t(tp_dense_dim_), std::size_t(tp_sh_dim_), std::size_t(2U * kD)});
            wmma_decode_x16_cap_ = std::size_t(max_supported_bm()) * max_cols;
            gpu::check(hipMalloc(&d_wmma_decode_x16_, wmma_decode_x16_cap_ * sizeof(_Float16)));
        }
        if (dsa_sel_wmma_en_ && (dsa_q_heads_ == 16U || dsa_q_heads_ == 32U)) {
            constexpr unsigned kMaxSplits = 32U;
            gpu::check(hipMalloc(&dsa_sel_wmma_ws_.part_m,
                                 flash_wy_fa::dsa_sel_wmma_m_elems(kMaxSplits, dsa_q_heads_) * sizeof(float)));
            gpu::check(hipMalloc(&dsa_sel_wmma_ws_.part_l,
                                 flash_wy_fa::dsa_sel_wmma_l_elems(kMaxSplits, dsa_q_heads_) * sizeof(float)));
            gpu::check(hipMalloc(&dsa_sel_wmma_ws_.part_o,
                                 flash_wy_fa::dsa_sel_wmma_o_elems(kMaxSplits, dsa_q_heads_, 256U) * sizeof(float)));
            dsa_sel_wmma_ws_.max_splits = kMaxSplits;
        }
    }

    template <class Cache>
    void launch_index_batch(const Cache &d, const float *qr, const float *weights,
                            float *scores, unsigned *ids, const float *q, float *y,
                            unsigned base_pos, unsigned b_sz, unsigned stride) {
        const unsigned max_n = base_pos + b_sz;
        const dim3 sc_grid((max_n + 15U) / 16U, (b_sz + 7U) / 8U);
        dsa_index_scores_batch_kernel<<<sc_grid, 128, 0, stream_>>>(
            d.idx_keys->p, d.idx_scales->p,
            qr, weights, scores, base_pos, b_sz, max_n, stride);
        dsa_topk_batch_kernel<2048U><<<b_sz, 256, 0, stream_>>>(
            scores, ids, base_pos, stride);
        constexpr unsigned kSel = 2048U;
        if (dsa_q_heads_ == 16U) {
            if (dsa_sel_wmma_en_ && kSel >= 64U) {
                flash_wy_fa::enqueue_dsa_selected_wmma_batch<16>(
                    d.kv->p, d.kv_scales->p, ids, q, y, b_sz, kSel, stream_);
            } else {
                selected_gathered_batch_kernel<16, 256, 16><<<b_sz, 256, 0, stream_>>>(
                    d.kv->p, d.kv_scales->p, ids, q, y, kSel);
            }
        } else {
            if (dsa_sel_wmma_en_ && kSel >= 64U && dsa_q_heads_ == 32U) {
                flash_wy_fa::enqueue_dsa_selected_wmma_batch<32>(
                    d.kv->p, d.kv_scales->p, ids, q, y, b_sz, kSel, stream_);
            } else {
                selected_gathered_batch_kernel<32, 256, 16><<<b_sz, 256, 0, stream_>>>(
                    d.kv->p, d.kv_scales->p, ids, q, y, kSel);
            }
        }
    }

    bool can_batch_index(unsigned used, unsigned rows) const {
        return batch_idx_en_ && rows > 1U && used >= 2048U &&
               (dsa_q_heads_ == 16U || dsa_q_heads_ == 32U);
    }

    template <class Layer, class Cache>
    void verify_index_batch(const Layer &layer, const Cache &cache, unsigned row, unsigned BM) {
        const float *xn = d_ver_x_norm_ + size_t(row) * kD;
        float *iq = d_ver_index_;
        float *qr = iq + size_t(BM) * 1024U;
        float *weights = qr + size_t(BM) * 1024U;
        float *scores = weights + size_t(BM) * 8U;
        rms_norm_out_batch_kernel<<<BM, 256, 0, stream_>>>(
            xn, layer.idx_q_norm_w->p, layer.idx_q_norm_b->p, d_ver_tmp_, kD, 1e-6f);
        bm_gemv(layer.idx_wq_b, d_ver_tmp_, iq, BM);
        bm_gemv(layer.idx_weights, xn, weights, BM);
        round_iq_e4m3_batch_kernel<<<dim3(8U, BM), 128, 0, stream_>>>(iq, qr, 128U, 8U);
        launch_index_batch(cache, qr, weights, scores, d_ver_idx_ids_,
                           d_ver_q_ + size_t(row) * dsa_q_dim_, d_ver_y_ + size_t(row) * dsa_q_dim_,
                           cache.used, BM, cap_);
    }

    void launch_dsa_selected_attn(const std::uint8_t *kv,
                                  const float *kv_scales,
                                  const unsigned *ids,
                                  const float *q,
                                  float *out,
                                  unsigned n,
                                  hipStream_t stream) {
        if (dsa_sel_wmma_en_ && n >= 64U && dsa_sel_wmma_ws_.max_splits > 0U) {
            constexpr unsigned kSplits = 32U;
            if (dsa_q_heads_ == 16U) {
                flash_wy_fa::enqueue_dsa_selected_wmma_splitk<16>(
                    kv, kv_scales, ids, q, out, n, kSplits, dsa_sel_wmma_ws_, stream);
                return;
            }
            if (dsa_q_heads_ == 32U) {
                flash_wy_fa::enqueue_dsa_selected_wmma_splitk<32>(
                    kv, kv_scales, ids, q, out, n, kSplits, dsa_sel_wmma_ws_, stream);
                return;
            }
        }
        selected_fast_kernel<<<dsa_q_heads_, 256, size_t(n) * sizeof(float), stream>>>(
            kv, kv_scales, ids, q, out, n, 256U);
    }

    static bool parse_strict_bool_env(const char *name, bool default_val) {
        const char *raw = strix::envcfg::text(name);
        if (raw == nullptr || raw[0] == '\0') return default_val;
        if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "on") == 0) return true;
        if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0) return false;
        throw std::invalid_argument(std::string(name) + "=" + raw +
                                    ": expected 0|1|false|true|off|on");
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
                    const std::string &pattern,
                    unsigned mtp_drafts = 0, bool allow_iu4_screen = false)
        : w_(root + "/consolidated.safetensors.index.json"),
          pattern_(pattern),
          dense_fmt_(dense_fmt),
          head_fmt_(head_fmt),
          cap_(cap),
          rank_(rank),
          world_(world),
          first_expert_(rank * (kExperts / world)),
          expert_count_(kExperts / world),
          w4a16_en_(strix::envcfg::integer("STRIX_F422_W4A16", 1) != 0),
          wy_en_(strix::envcfg::integer("STRIX_F422_WY", 1) != 0),
          wmma_decode_en_(parse_strict_bool_env("STRIX_F422_WMMA_DECODE", false)),
          dsa_wmma_en_(strix::envcfg::integer("STRIX_F422_DSA_WMMA", 1) != 0),
          dsa_sel_wmma_en_(parse_strict_bool_env("STRIX_F422_DSA_SEL_WMMA", false)),
          batch_idx_en_(strix::envcfg::integer("STRIX_F422_BATCH_IDX", 1) != 0),
          plan_iu4a4_en_(strix::envcfg::integer("STRIX_F422_PLAN_IU4A4", 0) != 0),
          compact_w4a16_en_(strix::envcfg::integer("STRIX_F422_COMPACT_W4A16", 1) != 0),
          gpu_grouped_moe_en_(strix::envcfg::flag("STRIX_F422_GPU_GROUPED_MOE", false, strix::EnvFlagMatch::exact)),
          replicate_shared_en_(strix::envcfg::flag("STRIX_F422_REPLICATE_SHARED", false, strix::EnvFlagMatch::exact)),
          sh_overlap_en_(strix::envcfg::integer("STRIX_F422_SH_OVERLAP", 0) != 0),
          pf_ar_overlap_en_(strix::envcfg::integer("STRIX_F422_PF_AR_OVERLAP", 1) != 0),
          decode_ar_overlap_en_(parse_strict_bool_env("STRIX_F422_DECODE_AR_OVERLAP", false)),
          pf_2s_ar_en_(strix::envcfg::integer("STRIX_F422_2STREAM_AR", 0) != 0),
          w4a16_waves_([&]() {
              const int v = strix::envcfg::integer("STRIX_F422_W4A16_WAVES", 0);
              return (v == 8 || v == 16) ? unsigned(v) : 0U;
          }()),
          ep2_int8_wire_en_([&]() {
              const char *e = strix::envcfg::text("STRIX_F422_EP2_WIRE");
              return e == nullptr || std::strcmp(e, "bf16") != 0;
          }()),
          decode_wire_fmt_(
              pair::int8_g256_wire::decode_compact_wire_mode(pair::int8_g256_wire::WireFormat::bf16)),
          mapped_join_en_([&]() {
              const char *raw = strix::envcfg::text("STRIX_F422_MAPPED_JOIN");
              if (raw == nullptr || raw[0] == '\0') return true;
              if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "on") == 0) return true;
              if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0) return false;
              throw std::invalid_argument(std::string("STRIX_F422_MAPPED_JOIN=") + raw +
                                          ": expected 0|1|false|true|off|on");
          }()),
          prof_en_(strix::envcfg::text("STRIX_F422_PROF") != nullptr),
          pf_prof_en_(strix::envcfg::text("STRIX_F422_PF_PROF") != nullptr),
          mtp_prof_en_(strix::envcfg::text("STRIX_F422_MTP_PROF") != nullptr),
          use_hip_graphs_(use_hip_graphs && !prof_en_) {
        if (layer_paths.size() < 36)
            throw std::invalid_argument("flash_fast: need at least 36 MoE layer files");
        int least_prio = 0, greatest_prio = 0;
        if (hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == hipSuccess && greatest_prio < least_prio) {
            gpu::check(hipStreamCreateWithPriority(&stream_, hipStreamNonBlocking, greatest_prio));
            gpu::check(hipStreamCreateWithPriority(&stream_sh_, hipStreamNonBlocking, least_prio));
            gpu::check(hipStreamCreateWithPriority(&stream_comm_, hipStreamNonBlocking, greatest_prio));
        } else {
            gpu::check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
            gpu::check(hipStreamCreateWithFlags(&stream_sh_, hipStreamNonBlocking));
            gpu::check(hipStreamCreateWithFlags(&stream_comm_, hipStreamNonBlocking));
        }
        if (const char *probe_env = strix::envcfg::lookup_unrecorded("STRIX_F422_PROBE_HW_QUEUES");
            probe_env != nullptr && probe_env[0] == '1' && probe_env[1] == '\0') {
            const hipStream_t probe_streams[3] = {stream_, stream_sh_, stream_comm_};
            const auto report = strix::hip::core::probe_streams_concurrent(probe_streams, 3U);
            std::cerr << "[flash_fast] " << report.summary() << "\n";
        }
        gpu::check(hipEventCreateWithFlags(&ev_ffn_norm_, hipEventDisableTiming));
        gpu::check(hipEventCreateWithFlags(&ev_sh_done_, hipEventDisableTiming));
        gpu::check(hipEventCreateWithFlags(&ev_ep_pack_, hipEventDisableTiming));
        gpu::check(hipEventCreateWithFlags(&ev_ar_comp_, hipEventDisableTiming));
        gpu::check(hipEventCreateWithFlags(&ev_ar_done_, hipEventDisableTiming));
        gpu::check(hipEventCreateWithFlags(&ev_moe_ids_, hipEventDisableTiming));
        if (kVocab % world_ != 0)
            throw std::invalid_argument("flash_fast: kVocab must be divisible by ep_world");
        if (40U % world_ != 0 || 32U % world_ != 0 || 22528U % world_ != 0 || kHidden % world_ != 0)
            throw std::invalid_argument("flash_fast: TP dimensions must be divisible by ep_world");
        gdp_heads_ = 40U / world_;
        gdp_split2_en_ = parse_strict_bool_env("STRIX_F422_GDP_SPLIT2", gdp_heads_ == 20U);
        gdp_h_off_ = rank_ * gdp_heads_;
        gdp_g_dim_ = gdp_heads_ * 64U;
        dsa_q_heads_ = 32U / world_;
        // Keep the published WMMA override explicit pending default qualification.
        if (dsa_sel_wmma_en_ && dsa_q_heads_ != 16U && dsa_q_heads_ != 32U) {
            std::cerr << "STRIX_F422_DSA_SEL_WMMA=1 effective=0 fallback=selected_fast"
                         " requires 16 or 32 local heads, got " << dsa_q_heads_ << "\n";
            dsa_sel_wmma_en_ = false;
        } else if (dsa_sel_wmma_en_) {
            std::cerr << "STRIX_F422_DSA_SEL_WMMA=1 effective=1 local_heads=" << dsa_q_heads_
                      << " min_selected=64\n";
        }
        dsa_q_h_off_ = rank_ * dsa_q_heads_;
        dsa_q_dim_ = dsa_q_heads_ * 256U;
        tp_dense_dim_ = 22528U / world_;
        tp_dense_off_ = rank_ * tp_dense_dim_;
        sh_part_ = strix::moe::plan_shared_expert_partition(kHidden, rank_, world_, replicate_shared_en_);
        tp_sh_dim_ = sh_part_.local_dim;
        tp_sh_off_ = sh_part_.offset;
        head_rows_ = kVocab / world_;
        head_row_off_ = rank_ * head_rows_;
        alloc_scratch();

        const double gib = 1024.0 * 1024.0 * 1024.0;
        const auto t_dense0 = std::chrono::steady_clock::now();

        emb_slice_ = w_.require("tok_embeddings.weight", {kVocab, kD}, "BF16").payload;
        final_norm_ = upload_f32("norm.weight", {kD});
        {
            auto rl = w_.dense("wide_residual_readout.read_logit", {3}, "BF16");
            final_read_ = make_read_coeff(rl.data());
        }
        output_head_ = upload_mat("output", kVocab, kD, head_fmt_, true, head_row_off_, head_rows_);
        init_screen(allow_iu4_screen);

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
                g->wq = upload_mat(a + "wq", 40U * 128U, kD, dense_fmt_, false, gdp_h_off_ * 128U, gdp_heads_ * 128U);
                g->wk = upload_mat(a + "wk", 40U * 384U, kD, dense_fmt_, false, gdp_h_off_ * 384U, gdp_heads_ * 384U);
                g->wv = upload_mat(a + "wv", 40U * 192U, kD, dense_fmt_, false, gdp_h_off_ * 192U, gdp_heads_ * 192U);
                // Reorder local-head conv1d taps head-major [gdp_heads_ * 704, 4] once at load time
                std::vector<float> taps(std::size_t(gdp_heads_) * 704U * 4U);
                unsigned off = 0;
                for (auto [name, width] : {std::pair{"q", 128U}, {"k", 384U}, {"v", 192U}}) {
                    auto t = w_.dense(a + name + "_conv1d.weight", {40U * width, 4U}, "BF16");
                    for (unsigned lh = 0; lh < gdp_heads_; ++lh) {
                        const unsigned h = gdp_h_off_ + lh;
                        std::copy_n(t.data() + std::size_t(h) * width * 4U, width * 4U,
                                    taps.data() + (std::size_t(lh) * 704U + off) * 4U);
                    }
                    off += width;
                }
                g->taps = std::make_unique<gpu::Buffer<float>>(std::span<const float>(taps));
                g->w_beta = upload_mat(a + "w_beta", 120U, kD, dense_fmt_, false, gdp_h_off_ * 3U, gdp_heads_ * 3U);
                g->w_decay = upload_mat(a + "w_decay", 40U, kD, dense_fmt_, false, gdp_h_off_, gdp_heads_);
                {
                    auto al = w_.dense(a + "decay.A_log", {40U}, "BF16");
                    g->a_log = std::make_unique<gpu::Buffer<float>>(std::span<const float>(al.data() + gdp_h_off_, gdp_heads_));
                    auto dt = w_.dense(a + "decay.dt_bias", {40U}, "BF16");
                    g->dt_bias = std::make_unique<gpu::Buffer<float>>(std::span<const float>(dt.data() + gdp_h_off_, gdp_heads_));
                    auto on = w_.dense(a + "o_norm.weight", {2560U}, "BF16");
                    g->o_norm = std::make_unique<gpu::Buffer<float>>(std::span<const float>(on.data() + gdp_h_off_ * 64U, gdp_g_dim_));
                }
                g->wo_gate = upload_mat(a + "wo_gate", 2560U, kD, dense_fmt_, false, gdp_h_off_ * 64U, gdp_g_dim_);
                g->wo = upload_mat_cols(a + "wo", kD, 2560U, gdp_h_off_ * 64U, gdp_g_dim_);
                const unsigned banks = std::min(mtp_drafts, 3U) + 1U;
                g->mem_stride = size_t(gdp_heads_) * 128U * 64U;
                g->hist_stride = size_t(gdp_heads_) * 704U * 4U;
                g->memory = std::make_unique<gpu::Buffer<float>>(banks * g->mem_stride);
                g->history = std::make_unique<gpu::Buffer<float>>(banks * g->hist_stride);
                g->memory->zero();
                g->history->zero();
                fl.gdp = std::move(g);
            } else if (fl.kind == '*') {
                auto d = std::make_unique<FastDSA>();
                const std::string a = p + "attention.";
                const std::string idx = a + "indexer.";
                d->wq = upload_mat(a + "wq", 8192U, kD, dense_fmt_, false, dsa_q_h_off_ * 256U, dsa_q_dim_);
                d->wk = upload_mat(a + "wk", 256U, kD);
                d->wv = upload_mat(a + "wv", 256U, kD);
                d->wo = upload_mat_cols(a + "wo", kD, 8192U, dsa_q_h_off_ * 256U, dsa_q_dim_);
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
                m->shared_w1 = upload_mat(p + "shared_experts.w1", kHidden, kD, dense_fmt_, false, tp_sh_off_, tp_sh_dim_);
                m->shared_w2 = upload_mat_cols(p + "shared_experts.w2", kD, kHidden, tp_sh_off_, tp_sh_dim_);
                fl.moe = std::move(m);
            } else if (fl.kind == '-') {
                auto ff = std::make_unique<FastDenseFFN>();
                ff->w1 = upload_mat(p + "ffn.ffn.w1", 22528U, kD, dense_fmt_, false, tp_dense_off_, tp_dense_dim_);
                ff->w2 = upload_mat_cols(p + "ffn.ffn.w2", kD, 22528U, tp_dense_off_, tp_dense_dim_);
                fl.dense_ffn = std::move(ff);
            }
        }
        const double dense_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dense0).count();
        std::fprintf(stderr, "flash-fast rank %u/%u: dense trunk (%s, head %s, shared %s) loaded %.3f GiB in %.2f s\n",
                     rank_, world_, dense_format_name(dense_fmt_), dense_format_name(head_fmt_),
                     strix::moe::shared_expert_placement_name(sh_part_.placement),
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

        if (mtp_drafts > 0) {
            if (layer_paths.size() < 37)
                throw std::invalid_argument("flash_fast: MTP requires moe-36.bin in experts descriptor/dir");
            init_mtp(layer_paths[36], std::min(mtp_drafts, 3U) + 1U, full_geom);
        }

        // Allocate optional planes only after the incumbent and drafter are resident.
        if (envcfg::flash_w2_pair_sparse() && kHidden == w2_pair::H && kLatent == w2_pair::D &&
            kTopK == w2_pair::top_k && kExperts == w2_pair::E) {
            const auto prepare = [&](PlanarResidentLayer &pl) {
                if (!pl.pairs.prepare_shard(pl.first_expert, pl.count, pl.stride, pl.bytes->p))
                    return false;
                expert_res_bytes_ += pl.count * w2_pair::Binding::expert_bytes;
                return true;
            };
            unsigned ready = 0;
            for (auto &pl : planar_slots_) {
                if (!pl) continue;
                if (!prepare(*pl)) break;
                ++ready;
            }
            const bool draft = mtp_ && ready == planar_slots_.size() - n_compact_ && prepare(*mtp_->experts);
            std::fprintf(stderr, "flash-fast rank %u: W2 pair resident layers %u, MTP %u\n",
                         rank_, ready, unsigned(draft));
        }
    }

    // Single-token only. Both producers write scaled, weighted slots for the same reduction.
    void decode_planar_w2(const PlanarResidentLayer &pl) {
        const auto view = pl.pairs.view(1, first_expert_);
        hipError_t status = hipSuccess;
        if (view.experts == expert_count_ &&
            w2_pair::try_launch_routed(view, first_expert_, d_moe_ids_, kTopK, d_moe_act_,
                                       d_moe_slots_, d_moe_wts_, kRoutedScale, stream_, status)) {
            gpu::check(status);
            return;
        }
        k_planar_w2_routed_kernel<4><<<dim3((kLatent + 3U) / 4U, kTopK), 128, 0, stream_>>>(
            pl.bytes->p, pl.stride, d_moe_ids_, first_expert_, expert_count_,
            d_moe_act_, d_moe_slots_, kHidden, kLatent, kRoutedScale, d_moe_wts_);
    }

    void verify_planar_w2(const PlanarResidentLayer &pl, unsigned rows, unsigned max_groups) {
        if (rows == 2U) {
            const auto view = pl.pairs.view(rows, first_expert_);
            hipError_t status = hipSuccess;
            if (view.experts == expert_count_ &&
                w2_pair::try_launch_routed<2>(view, first_expert_, d_ver_ids_, kTopK,
                                              d_ver_moe_act_slots_, d_ver_moe_y_slots_, d_ver_wts_,
                                              kRoutedScale, stream_, status)) {
                gpu::check(status);
                return;
            }
        }
        k_planar_w2_grouped_kernel<4><<<dim3((kLatent + 3U) / 4U, max_groups), 128, 0, stream_>>>(
            pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
            d_ver_moe_act_slots_, d_ver_moe_y_slots_, kHidden, kLatent, kRoutedScale, d_ver_wts_);
    }

    void init_mtp(const std::string &moe36_path, unsigned max_bm, const rc::Geometry &full_geom) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint64_t dense_before = dense_bytes_;
        auto mtp = std::make_unique<FastMTP>();
        mtp->norm_e = upload_f32("mtp_norm_e.weight", {kD});
        mtp->norm_h = upload_f32("mtp_norm_h.weight", {kD});
        mtp->norm_out = upload_f32("mtp_norm.weight", {kD});
        mtp->eh_linear = upload_mat("mtp_linear", kD, 2U * kD);

        const std::string p = "mtp_layers.0.";
        const std::string a = p + "attention.";
        const std::string idx = a + "indexer.";
        mtp->attn_norm = upload_f32(p + "attention_norm.weight", {kD});
        mtp->ffn_norm = upload_f32(p + "ffn_norm.weight", {kD});

        auto d = std::make_unique<FastDSA>();
        d->wq = upload_mat(a + "wq", 8192U, kD, dense_fmt_, false, dsa_q_h_off_ * 256U, dsa_q_dim_);
        d->wk = upload_mat(a + "wk", 256U, kD);
        d->wv = upload_mat(a + "wv", 256U, kD);
        d->wo = upload_mat_cols(a + "wo", kD, 8192U, dsa_q_h_off_ * 256U, dsa_q_dim_);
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
        mtp->dsa = std::move(d);

        auto m = std::make_unique<FastMoE>();
        m->slot = 36U;
        m->gate = upload_mat(p + "gate", kExperts, kD);
        m->router_biases = upload_f32(p + "router_biases", {kExperts}, "F32");
        m->down_proj = upload_mat(p + "routed_expert_down_proj", kLatent, kD);
        m->routed_norm = upload_f32(p + "routed_expert_norm.weight", {kLatent});
        m->up_proj = upload_mat(p + "routed_expert_up_proj", kD, kLatent);
        m->shared_w1 = upload_mat(p + "shared_experts.w1", kHidden, kD, dense_fmt_, false, tp_sh_off_, tp_sh_dim_);
        m->shared_w2 = upload_mat_cols(p + "shared_experts.w2", kD, kHidden, tp_sh_off_, tp_sh_dim_);
        mtp->moe = std::move(m);

        const std::size_t stride = full_geom.expert_stride_orig();
        const std::size_t slice_bytes = std::size_t(expert_count_) * stride;
        std::vector<std::uint8_t> raw(slice_bytes);
        std::ifstream f(moe36_path, std::ios::binary);
        if (!f) throw std::runtime_error("flash_fast: cannot open MTP experts " + moe36_path);
        if (first_expert_ > 0) f.seekg(std::streamoff(std::uint64_t(first_expert_) * stride));
        f.read(reinterpret_cast<char *>(raw.data()), std::streamsize(slice_bytes));
        if (std::size_t(f.gcount()) != slice_bytes)
            throw std::runtime_error("flash_fast: short read on MTP experts " + moe36_path);
        auto pl = std::make_unique<PlanarResidentLayer>();
        pl->first_expert = first_expert_;
        pl->count = expert_count_;
        pl->stride = stride;
        pl->bytes = std::make_unique<gpu::Buffer<std::uint8_t>>(std::span<const std::uint8_t>(raw));
        mtp->experts = std::move(pl);

        gpu::check(hipMalloc(&mtp->d_emb_f32, kD * sizeof(float)));
        gpu::check(hipMalloc(&mtp->d_eh, 2U * kD * sizeof(float)));
        gpu::check(hipMalloc(&mtp->d_fused, kD * sizeof(float)));
        for (int i = 0; i < 4; ++i)
            gpu::check(hipMalloc(&mtp->d_h_out[i], kD * sizeof(float)));
        mtp_ = std::move(mtp);

        // Allocate BM<=max_bm verify scratch (GDP banks are resident)
        single_verify_bm_ = max_bm;
        ver_max_bm_ = max_bm;
        const std::size_t B = max_bm;
        gpu::check(hipMalloc(&d_ver_emb_bf16_, B * kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_ver_lanes_, B * 3U * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_x_norm_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_shortcut_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_y_, B * tp_dense_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_tmp_, B * std::max(tp_dense_dim_, kD) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_q_, B * std::max(dsa_q_dim_, gdp_heads_ * 128U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_k_, B * gdp_heads_ * 384U * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_v_, B * gdp_heads_ * 192U * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_qkv_, B * (gdp_heads_ * 704U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_beta_, B * (gdp_heads_ * 3U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_decay_, B * gdp_heads_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_gate_, B * gdp_g_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_index_, B * (size_t(cap_) + 2056U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_idx_ids_, B * 2048U * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_idx_k_, B * 128U * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_z_, B * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_z_gather_, B * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_logits_, B * kExperts * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_ids_, B * kTopK * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_wts_, B * kTopK * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_act_, B * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_act_slots_, B * kTopK * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_y_slots_, B * kTopK * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_groups_, B * kTopK * sizeof(ragged_bank::MoeExpertGroup)));
        gpu::check(hipMalloc(&d_ver_grp_n_, sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_moe_out_, B * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_up_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_sh_act_, B * tp_sh_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_sh_out_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_hidden_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_tok_idx_, B * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_tok_wts_, B * sizeof(float)));
        const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
        gpu::check(hipMalloc(&d_ver_lm_val_, B * size_t(lm_blocks) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_lm_idx_, B * size_t(lm_blocks) * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_best_ids_, B * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_best_vals_, B * sizeof(float)));
        if (dev_reduce_bufs_) {
            gpu::check(hipMalloc(&d_ver_moe_mixed_, B * (kLatent + kD) * sizeof(float)));
            gpu::check(hipHostMalloc(&h_ver_moe_mixed_, B * (kLatent + kD) * sizeof(float), hipHostMallocDefault));
            gpu::check(hipMalloc(&d_ver_tp_tmp_, B * kD * sizeof(float)));
            gpu::check(hipHostMalloc(&h_ver_tp_tmp_, B * kD * sizeof(float), hipHostMallocDefault));
        } else {
            gpu::check(hipHostMalloc(&h_ver_moe_mixed_, B * (kLatent + kD) * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ver_moe_mixed_), h_ver_moe_mixed_, 0));
            gpu::check(hipHostMalloc(&h_ver_tp_tmp_, B * kD * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ver_tp_tmp_), h_ver_tp_tmp_, 0));
        }
        gpu::check(hipHostMalloc(&h_ver_ids_, B * kTopK * sizeof(unsigned), hipHostMallocMapped | hipHostMallocCoherent));
        gpu::check(hipHostMalloc(&h_ver_wts_, B * kTopK * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));

        const double gib = 1024.0 * 1024.0 * 1024.0;
        const double mtp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "flash-fast rank %u/%u: MTP loaded (dense %.3f GiB + moe-36 %.3f GiB, max_bm=%u) in %.2f s\n",
                     rank_, world_, double(dense_bytes_ - dense_before) / gib,
                     double(slice_bytes) / gib, max_bm, mtp_sec);
    }

    void free_prefill_scratch() {
        auto f = [](auto *&p) { if (p) { (void)hipFree(p); p = nullptr; } };
        f(d_pf_w_bf16_); f(d_pf_w_bf16_2_); f(d_pf_x_bf16_); f(d_pf_c_bf16_); f(d_pf_emb_bf16_);
        f(d_pf_x16_); f(d_pf_x16_sh_); f(d_pf_moe_z_x16_); f(d_pf_moe_h_x16_);
        f(d_pf_lanes_); f(d_pf_x_norm_); f(d_pf_shortcut_); f(d_pf_y_); f(d_pf_tmp_);
        f(d_pf_q_); f(d_pf_k_); f(d_pf_v_); f(d_pf_qkv_); f(d_pf_beta_); f(d_pf_decay_);
        f(d_pf_gate_); f(d_pf_idx_k_); f(d_pf_idx_q_); f(d_pf_idx_qr_); f(d_pf_idx_w_);
        f(d_pf_idx_scores_); f(d_pf_idx_ids_); pf_idx_score_cap_ = 0;
        f(d_pf_z_); f(d_pf_moe_logits_); f(d_pf_moe_ids_);
        f(d_pf_moe_wts_); f(d_pf_moe_act_); f(d_pf_moe_out_); f(d_pf_moe_up_);
        f(d_pf_sh_act_); f(d_pf_sh_out_); f(d_pf_tok_idx_); f(d_pf_tok_wts_);
        f(wy_ws_.q_dec); f(wy_ws_.k_end); f(wy_ws_.w_mat); f(wy_ws_.a_mat); f(wy_ws_.p_mat); f(wy_ws_.gamma_end);
        wy_ws_.max_chunks = 0;
        if (d_pf_moe_mixed_) { (void)hipFree(d_pf_moe_mixed_); d_pf_moe_mixed_ = nullptr; }
        if (h_pf_moe_mixed_) { (void)hipHostFree(h_pf_moe_mixed_); h_pf_moe_mixed_ = nullptr; }
        if (h_pf_moe_ids_) { (void)hipHostFree(h_pf_moe_ids_); h_pf_moe_ids_ = nullptr; }
        if (h_pf_moe_wts_) { (void)hipHostFree(h_pf_moe_wts_); h_pf_moe_wts_ = nullptr; }
        if (h_pf_tok_idx_) { (void)hipHostFree(h_pf_tok_idx_); h_pf_tok_idx_ = nullptr; }
        if (h_pf_tok_wts_) { (void)hipHostFree(h_pf_tok_wts_); h_pf_tok_wts_ = nullptr; }
        if (h_pf_ep_tx_bf16_) { (void)hipHostFree(h_pf_ep_tx_bf16_); h_pf_ep_tx_bf16_ = nullptr; d_pf_ep_tx_bf16_ = nullptr; }
        if (h_pf_ep_rx_bf16_) { (void)hipHostFree(h_pf_ep_rx_bf16_); h_pf_ep_rx_bf16_ = nullptr; d_pf_ep_rx_bf16_ = nullptr; }
        strix::moe_core::grouped_mxfp4::free_workspace(pf_grouped_moe_);
        pf_cap_ = 0;
    }

    ~FlashFastRunner() {
        for (auto &bank : g_layer_pre_) for (auto &g : bank) if (g) (void)hipGraphExecDestroy(g);
        for (auto &g : g_moe_pre_) if (g) (void)hipGraphExecDestroy(g);
        for (auto &g : g_moe_post_) if (g) (void)hipGraphExecDestroy(g);
        for (auto &bank : g_ver_pre_) for (auto &arr : bank) for (auto &g : arr) if (g) (void)hipGraphExecDestroy(g);
        for (auto &arr : g_ver_gdp_post_ar_) for (auto &g : arr) if (g) (void)hipGraphExecDestroy(g);
        for (auto &arr : g_ver_sh_) for (auto &g : arr) if (g) (void)hipGraphExecDestroy(g);
        for (auto &arr : g_ver_moe_pre_) for (auto &g : arr) if (g) (void)hipGraphExecDestroy(g);
        for (auto &arr : g_ver_routed_) for (auto &g : arr) if (g) (void)hipGraphExecDestroy(g);
        for (auto &arr : g_ver_post_) for (auto &g : arr) if (g) (void)hipGraphExecDestroy(g);
        clear_slot_graphs();
        if (g_lm_head_) (void)hipGraphExecDestroy(g_lm_head_);
        if (g_mtp_pre_) (void)hipGraphExecDestroy(g_mtp_pre_);
        if (g_mtp_post_) (void)hipGraphExecDestroy(g_mtp_post_);
        for (auto &g : g_mtp_lm_) if (g) (void)hipGraphExecDestroy(g);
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
        (void)hipFree(d_moe_slots_);
        (void)hipFree(d_moe_out_);
        (void)hipFree(d_moe_up_);
        (void)hipFree(d_sh_act_);
        if (d_sh_out_dev_) (void)hipFree(d_sh_out_dev_);
        (void)hipFree(d_hidden_);
        (void)hipFree(d_lm_val_);
        (void)hipFree(d_lm_idx_);
        (void)hipFree(d_best_id_);
        (void)hipFree(d_best_val_);
        if (d_wmma_decode_x16_) (void)hipFree(d_wmma_decode_x16_);
        if (dsa_sel_wmma_ws_.part_m) (void)hipFree(dsa_sel_wmma_ws_.part_m);
        if (dsa_sel_wmma_ws_.part_l) (void)hipFree(dsa_sel_wmma_ws_.part_l);
        if (dsa_sel_wmma_ws_.part_o) (void)hipFree(dsa_sel_wmma_ws_.part_o);
        if (dev_reduce_bufs_) {
            if (d_ep_moe_sh_) (void)hipFree(d_ep_moe_sh_);
            if (d_tp_tmp_) (void)hipFree(d_tp_tmp_);
        }
        (void)hipHostFree(h_ep_moe_sh_);
        (void)hipHostFree(h_tp_tmp_);
        (void)hipHostFree(h_moe_ids_);
        if (mtp_) {
            (void)hipFree(mtp_->d_emb_f32);
            (void)hipFree(mtp_->d_eh);
            (void)hipFree(mtp_->d_fused);
            for (int i = 0; i < 4; ++i) (void)hipFree(mtp_->d_h_out[i]);
            mtp_.reset();
        }
        if (ver_max_bm_ > 0) {
            auto f = [](auto *&p) { if (p) { (void)hipFree(p); p = nullptr; } };
            f(d_ver_emb_bf16_); f(d_ver_lanes_); f(d_ver_x_norm_); f(d_ver_shortcut_);
            f(d_ver_y_); f(d_ver_tmp_); f(d_ver_q_); f(d_ver_k_); f(d_ver_v_); f(d_ver_qkv_);
            f(d_ver_beta_); f(d_ver_decay_); f(d_ver_gate_); f(d_ver_idx_k_);
            f(d_ver_index_); f(d_ver_idx_ids_); f(d_ver_z_);
            f(d_ver_z_gather_); f(d_ver_logits_); f(d_ver_ids_); f(d_ver_wts_);
            f(d_ver_moe_act_); f(d_ver_moe_act_slots_); f(d_ver_moe_y_slots_);
            f(d_ver_groups_); f(d_ver_grp_n_);
            f(d_ver_moe_out_); f(d_ver_moe_up_); f(d_ver_sh_act_);
            f(d_ver_sh_out_); f(d_ver_hidden_); f(d_ver_tok_idx_); f(d_ver_tok_wts_);
            f(d_ver_lm_val_); f(d_ver_lm_idx_); f(d_ver_best_ids_); f(d_ver_best_vals_);
            if (dev_reduce_bufs_) {
                f(d_ver_moe_mixed_);
                f(d_ver_tp_tmp_);
            }
            if (h_ver_moe_mixed_) (void)hipHostFree(h_ver_moe_mixed_);
            if (h_ver_tp_tmp_) (void)hipHostFree(h_ver_tp_tmp_);
            if (h_ver_ids_) (void)hipHostFree(h_ver_ids_);
            if (h_ver_wts_) (void)hipHostFree(h_ver_wts_);
        }
        release_slot_buffers();
        if (ev_ffn_norm_) (void)hipEventDestroy(ev_ffn_norm_);
        if (ev_sh_done_) (void)hipEventDestroy(ev_sh_done_);
        if (ev_ep_pack_) (void)hipEventDestroy(ev_ep_pack_);
        if (ev_ar_comp_) (void)hipEventDestroy(ev_ar_comp_);
        if (ev_ar_done_) (void)hipEventDestroy(ev_ar_done_);
        if (ev_moe_ids_) (void)hipEventDestroy(ev_moe_ids_);
        if (stream_comm_) (void)hipStreamDestroy(stream_comm_);
        if (stream_sh_) (void)hipStreamDestroy(stream_sh_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    bool has_shard_screen() const { return bool(shard_screen_); }
    void set_screen_reduce(std::function<void(ShardWinner *, unsigned)> fn) {
        screen_reduce_fn_ = std::move(fn);
    }

    void set_argmax_reduce(std::function<void(unsigned *, float *, unsigned)> fn) {
        argmax_reduce_fn_ = std::move(fn);
    }
    void set_tp_reduce(std::function<void(float *, std::size_t)> fn) {
        tp_reduce_fn_ = std::move(fn);
    }
    void set_tp_moe_sh_reduce(std::function<void(std::span<const unsigned>, float *, std::size_t)> fn) {
        tp_moe_sh_reduce_fn_ = std::move(fn);
    }
    void set_bf16_exchange(
        std::function<void(std::span<const unsigned>, const std::uint16_t *, std::uint16_t *, std::size_t)> fn) {
        bf16_exchange_fn_ = std::move(fn);
    }
    [[nodiscard]] pair::int8_g256_wire::WireFormat decode_wire_format() const noexcept {
        return decode_wire_fmt_;
    }
    void set_decode_wire_format(pair::int8_g256_wire::WireFormat fmt) noexcept {
        decode_wire_fmt_ = fmt;
    }
    [[nodiscard]] pair::int8_g256_wire::WireFormat resolve_decode_wire_pair(
        const float *d_buf1, std::size_t n1, const float *d_buf2, std::size_t n2) const noexcept {
        namespace wire = pair::int8_g256_wire;
        const auto fmt = wire::resolve_decode_wire(decode_wire_fmt_, n1 + n2, 1024U);
        if (fmt == wire::WireFormat::int8_g256 &&
            !strix::hip::core::nano_mapped_join::can_use_int8_g256_pair(d_buf1, n1, d_buf2, n2)) {
            return wire::WireFormat::bf16;
        }
        return fmt;
    }
    template <class OnTxReady>
    bool mapped_decode_reduce_pair_with_overlap(std::span<const unsigned> r_ids,
                                                float *d_buf1, std::size_t n1,
                                                float *d_buf2, std::size_t n2,
                                                OnTxReady &&on_tx_ready) {
        namespace wire = pair::int8_g256_wire;
        const std::size_t total = n1 + n2;
        if (!mapped_join_en_ || !bf16_exchange_fn_ || total < 1024U) return false;
        const auto fmt = resolve_decode_wire_pair(d_buf1, n1, d_buf2, n2);
        if (fmt == wire::WireFormat::fp32) return false;
        const std::size_t wire_u16 = wire::wire_payload_bytes(fmt, total) / sizeof(std::uint16_t);
        if (wire_u16 > mapped_join_.capacity()) {
            // Drain async launch_sum_* consumers before ensure() frees old TX/RX frames.
            gpu::check(hipStreamSynchronize(stream_));
            if (stream_comm_) gpu::check(hipStreamSynchronize(stream_comm_));
            mapped_join_.ensure(wire_u16);
        }
        if (fmt == wire::WireFormat::int8_g256) {
            strix::hip::core::nano_mapped_join::launch_pack_int8_g256_pair(
                stream_, d_buf1, n1, d_buf2, n2, mapped_join_.tx_gpu());
        } else {
            strix::hip::core::nano_mapped_join::launch_pack_bf16_pair(
                stream_, d_buf1, n1, d_buf2, n2, mapped_join_.tx_gpu());
        }
        // Replace blocking hipStreamSynchronize ioctl/futex with stream-ordered mapped flag + bounded CPU spin.
        if (mapped_join_.signal_tx_ready(stream_) == hipSuccess) {
            gpu::check(mapped_join_.wait_tx_ready(stream_));
        } else {
            (void)hipGetLastError();
            gpu::check(hipStreamSynchronize(stream_));
        }
        // Launch overlapped GPU work (e.g. replicated shared_w1/w2) AFTER pack finished and BEFORE USB4 exchange.
        on_tx_ready();
        bf16_exchange_fn_(r_ids, mapped_join_.tx_cpu(), mapped_join_.rx_cpu(), wire_u16);
        std::atomic_thread_fence(std::memory_order_release);
        if (fmt == wire::WireFormat::int8_g256) {
            strix::hip::core::nano_mapped_join::launch_sum_int8_g256_pair(
                stream_, mapped_join_.tx_gpu(), mapped_join_.rx_gpu(), d_buf1, n1, d_buf2, n2);
        } else {
            strix::hip::core::nano_mapped_join::launch_sum_bf16_pair(
                stream_, mapped_join_.tx_gpu(), mapped_join_.rx_gpu(), d_buf1, n1, d_buf2, n2);
        }
        return true;
    }
    bool mapped_decode_reduce_pair(std::span<const unsigned> r_ids,
                                   float *d_buf1, std::size_t n1,
                                   float *d_buf2, std::size_t n2) {
        return mapped_decode_reduce_pair_with_overlap(r_ids, d_buf1, n1, d_buf2, n2, []() {});
    }
    template <class OnReady, class HostReduce>
    void fallback_host_reduce(float *d_buf, float *h_buf, std::size_t n, OnReady &&on_ready, HostReduce &&host_reduce) {
        if (dev_reduce_bufs_) {
            gpu::check(hipMemcpyAsync(h_buf, d_buf, n * sizeof(float), hipMemcpyDeviceToHost, stream_));
        }
        gpu::check(hipStreamSynchronize(stream_));
        on_ready();
        host_reduce();
        if (dev_reduce_bufs_) {
            gpu::check(hipMemcpyAsync(d_buf, h_buf, n * sizeof(float), hipMemcpyHostToDevice, stream_));
        } else {
            std::atomic_thread_fence(std::memory_order_release);
        }
    }
    struct DecodeArState {
        bool active = false;
        bool use_mapped = false;
        bool signaled = false;
        pair::int8_g256_wire::WireFormat wire_fmt = pair::int8_g256_wire::WireFormat::bf16;
        float *d_buf = nullptr;
        float *h_buf = nullptr;
        std::size_t n = 0U;
        std::size_t wire_u16 = 0U;
    };
    DecodeArState decode_ar_start(float *d_buf, float *h_buf, std::size_t n) {
        namespace wire = pair::int8_g256_wire;
        DecodeArState st{};
        if (world_ <= 1 || stream_comm_ == nullptr || n == 0U) return st;
        st.active = true;
        st.d_buf = d_buf;
        st.h_buf = h_buf;
        st.n = n;
        st.wire_fmt = resolve_decode_wire_pair(d_buf, n, nullptr, 0U);
        st.use_mapped = mapped_join_en_ && bf16_exchange_fn_ && n >= 1024U &&
                        st.wire_fmt != wire::WireFormat::fp32;
        if (st.use_mapped) {
            st.wire_u16 = wire::wire_payload_bytes(st.wire_fmt, n) / sizeof(std::uint16_t);
            if (st.wire_u16 > mapped_join_.capacity()) {
                gpu::check(hipStreamSynchronize(stream_));
                gpu::check(hipStreamSynchronize(stream_comm_));
                mapped_join_.ensure(st.wire_u16);
            }
        }
        gpu::check(hipEventRecord(ev_ar_comp_, stream_));
        gpu::check(hipStreamWaitEvent(stream_comm_, ev_ar_comp_, 0));
        if (st.use_mapped) {
            if (st.wire_fmt == wire::WireFormat::int8_g256) {
                strix::hip::core::nano_mapped_join::launch_pack_int8_g256_pair(
                    stream_comm_, d_buf, n, nullptr, 0U, mapped_join_.tx_gpu());
            } else {
                strix::hip::core::nano_mapped_join::launch_pack_bf16_pair(
                    stream_comm_, d_buf, n, nullptr, 0U, mapped_join_.tx_gpu());
            }
            if (mapped_join_.signal_tx_ready(stream_comm_) == hipSuccess) {
                st.signaled = true;
            } else {
                (void)hipGetLastError();
            }
        } else if (dev_reduce_bufs_) {
            gpu::check(hipMemcpyAsync(h_buf, d_buf, n * sizeof(float), hipMemcpyDeviceToHost, stream_comm_));
        }
        return st;
    }
    void decode_ar_finish(const DecodeArState &st) {
        namespace wire = pair::int8_g256_wire;
        if (!st.active) return;
        if (st.signaled) {
            gpu::check(mapped_join_.wait_tx_ready(stream_comm_));
        } else {
            gpu::check(hipStreamSynchronize(stream_comm_));
        }
        if (st.use_mapped) {
            bf16_exchange_fn_(std::span<const unsigned>{}, mapped_join_.tx_cpu(), mapped_join_.rx_cpu(), st.wire_u16);
            std::atomic_thread_fence(std::memory_order_release);
            if (st.wire_fmt == wire::WireFormat::int8_g256) {
                strix::hip::core::nano_mapped_join::launch_sum_int8_g256_pair(
                    stream_comm_, mapped_join_.tx_gpu(), mapped_join_.rx_gpu(), st.d_buf, st.n, nullptr, 0U);
            } else {
                strix::hip::core::nano_mapped_join::launch_sum_bf16_pair(
                    stream_comm_, mapped_join_.tx_gpu(), mapped_join_.rx_gpu(), st.d_buf, st.n, nullptr, 0U);
            }
        } else {
            if (tp_reduce_fn_) tp_reduce_fn_(st.h_buf, st.n);
            if (dev_reduce_bufs_) {
                gpu::check(hipMemcpyAsync(st.d_buf, st.h_buf, st.n * sizeof(float), hipMemcpyHostToDevice, stream_comm_));
            } else {
                std::atomic_thread_fence(std::memory_order_release);
            }
        }
        gpu::check(hipEventRecord(ev_ar_done_, stream_comm_));
        gpu::check(hipStreamWaitEvent(stream_, ev_ar_done_, 0));
    }
#ifdef STRIX_ROW_EP2
    void set_direct_exchange(dist::DeviceExchange *direct) { direct_ = direct; }
#endif

    double dense_gib() const { return double(dense_bytes_) / (1024.0 * 1024.0 * 1024.0); }
    double head_gib() const { return double(output_head_.bytes) / (1024.0 * 1024.0 * 1024.0); }
    double expert_gib() const { return double(expert_res_bytes_) / (1024.0 * 1024.0 * 1024.0); }
    [[nodiscard]] bool shared_needs_ar() const noexcept { return sh_part_.needs_allreduce; }
    [[nodiscard]] bool shared_replicated() const noexcept { return sh_part_.is_replicated(); }
    [[nodiscard]] std::uint64_t shared_expert_config_word() const noexcept {
        return strix::moe::shared_expert_config_word(sh_part_);
    }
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
        if (!prefill_rows_fit(max_t, cap_))
            throw std::out_of_range("flash_fast: prefill scratch exceeds chunk or context limit");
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
        // Sized for fused GDP 6-projection GEMM: gdp_heads_ * 772 rows (30880 @ H=40, 15440 @ H=20)
        const std::size_t max_pf_rows = std::max(std::size_t(gdp_heads_) * 772U, std::size_t(tp_sh_dim_));
        const std::size_t max_pf_x = std::max(std::size_t(tp_dense_dim_), std::size_t(tp_sh_dim_));
        gpu::check(hipMalloc(&d_pf_w_bf16_, max_pf_rows * kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_w_bf16_2_, std::size_t(kLatent) * kHidden * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_x_bf16_, T * max_pf_x * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_c_bf16_, T * max_pf_rows * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_x16_, T * max_pf_x * sizeof(_Float16)));
        gpu::check(hipMalloc(&d_pf_x16_sh_, T * std::max(tp_sh_dim_, kD) * sizeof(_Float16)));
        gpu::check(hipMalloc(&d_pf_moe_z_x16_, T * kLatent * sizeof(_Float16)));
        gpu::check(hipMalloc(&d_pf_moe_h_x16_, T * kHidden * sizeof(_Float16)));
        gpu::check(hipMalloc(&d_pf_emb_bf16_, T * kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_pf_lanes_, T * 3U * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_x_norm_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_shortcut_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_y_, T * tp_dense_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_tmp_, T * tp_dense_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_q_, T * std::max(dsa_q_dim_, gdp_heads_ * 128U) * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_k_, T * gdp_heads_ * 384U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_v_, T * gdp_heads_ * 192U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_qkv_, T * (gdp_heads_ * 704U) * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_beta_, T * (gdp_heads_ * 3U) * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_decay_, T * gdp_heads_ * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_gate_, T * gdp_g_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_idx_k_, T * 128U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_idx_q_, T * 1024U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_idx_qr_, T * 1024U * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_idx_w_, T * 8U * sizeof(float)));
        if (cap_ > 2048U) {
            pf_idx_score_cap_ = (cap_ + 255U) & ~255U;
            gpu::check(hipMalloc(&d_pf_idx_scores_, std::size_t(kIdxChunk) * pf_idx_score_cap_ * sizeof(float)));
        }
        gpu::check(hipMalloc(&d_pf_idx_ids_, std::size_t(kIdxChunk) * 2048U * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_pf_z_, T * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_logits_, T * kExperts * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_ids_, T * kTopK * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_pf_moe_wts_, T * kTopK * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_act_, T * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_out_, T * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_moe_up_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_sh_act_, T * tp_sh_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_sh_out_, T * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_pf_tok_idx_, T * kTopK * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_pf_tok_wts_, T * kTopK * sizeof(float)));
        {
            const unsigned max_ch = (max_t + 15U) / 16U;
            const unsigned H = gdp_heads_;
            gpu::check(hipMalloc(&wy_ws_.q_dec, flash_wy_fa::wy_q_dec_elems(H, max_ch) * sizeof(_Float16)));
            gpu::check(hipMalloc(&wy_ws_.k_end, flash_wy_fa::wy_k_end_elems(H, max_ch) * sizeof(_Float16)));
            gpu::check(hipMalloc(&wy_ws_.w_mat, flash_wy_fa::wy_w_elems(H, max_ch) * sizeof(_Float16)));
            gpu::check(hipMalloc(&wy_ws_.a_mat, flash_wy_fa::wy_a_elems(H, max_ch) * sizeof(_Float16)));
            gpu::check(hipMalloc(&wy_ws_.p_mat, flash_wy_fa::wy_p_elems(H, max_ch) * sizeof(_Float16)));
            gpu::check(hipMalloc(&wy_ws_.gamma_end, flash_wy_fa::wy_g_elems(H, max_ch) * sizeof(float)));
            wy_ws_.max_chunks = max_ch;
        }
        gpu::check(hipHostMalloc(&h_pf_tok_idx_, T * kTopK * sizeof(unsigned), hipHostMallocDefault));
        gpu::check(hipHostMalloc(&h_pf_tok_wts_, T * kTopK * sizeof(float), hipHostMallocDefault));
        gpu::check(hipHostMalloc(&h_pf_ep_tx_bf16_, T * kD * sizeof(std::uint16_t), hipHostMallocMapped | hipHostMallocCoherent));
        gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_pf_ep_tx_bf16_), h_pf_ep_tx_bf16_, 0));
        gpu::check(hipHostMalloc(&h_pf_ep_rx_bf16_, T * kD * sizeof(std::uint16_t), hipHostMallocMapped | hipHostMallocCoherent));
        gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_pf_ep_rx_bf16_), h_pf_ep_rx_bf16_, 0));
        gpu::check(hipMalloc(&d_pf_moe_mixed_, T * kLatent * sizeof(float)));
        gpu::check(hipHostMalloc(&h_pf_moe_mixed_, T * kLatent * sizeof(float), hipHostMallocDefault));
        gpu::check(hipHostMalloc(&h_pf_moe_ids_, T * kTopK * sizeof(unsigned), hipHostMallocMapped | hipHostMallocCoherent));
        gpu::check(hipHostMalloc(&h_pf_moe_wts_, T * kTopK * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
        if (gpu_grouped_moe_en_) {
            gpu::check(strix::moe_core::grouped_mxfp4::allocate_workspace<kExperts, kTopK>(
                pf_grouped_moe_, max_t, kLatent, kHidden));
        }
        pf_cap_ = max_t;
    }

    const std::uint16_t *dequant_dense_to_bf16(const DenseMat &m, std::uint16_t *dst_override = nullptr) {
        if (m.fmt == DenseFormat::BF16 && !dst_override)
            return reinterpret_cast<const std::uint16_t *>(m.ptr);
        std::uint16_t *dst = dst_override ? dst_override : d_pf_w_bf16_;
        const std::size_t n_elem = std::size_t(m.rows) * m.cols;
        if (m.fmt == DenseFormat::BF16) {
            gpu::check(hipMemcpyAsync(dst, m.ptr, n_elem * 2U, hipMemcpyDeviceToDevice, stream_));
        } else if (m.fmt == DenseFormat::IU4) {
            const std::size_t n_groups = n_elem / 64U;
            const std::size_t packed_bytes = n_elem / 2U;
            gguf_nano::dequant_iu4_g64_soa_to_bf16_kernel<<<unsigned((n_groups * 8U + 255U) / 256U), 256, 0, stream_>>>(
                m.ptr,
                reinterpret_cast<const std::uint16_t *>(m.ptr + packed_bytes),
                dst, n_groups);
        } else {
            const std::size_t n_blocks = n_elem / 32U;
            ::strix::hip::core::dequant_q8_0_soa_to_bf16_kernel<<<unsigned((n_blocks + 255U) / 256U), 256, 0, stream_>>>(
                reinterpret_cast<const std::int8_t *>(m.ptr),
                reinterpret_cast<const std::uint16_t *>(m.ptr + n_elem),
                dst, n_blocks);
        }
        return dst;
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

    void gemm_dense_w4a16(const DenseMat &m, const float *x_f32, float *y_f32, unsigned T,
                          float clamp, _Float16 *x16_buf, hipStream_t stream, bool reuse_x16 = false) {
        if (!reuse_x16) {
            flash_w4a16::enqueue_f32_to_x16(x_f32, x16_buf, T, m.cols, stream);
        }
        const std::uint8_t *w = m.ptr;
        const auto *s = reinterpret_cast<const std::uint16_t *>(m.ptr + std::size_t(m.rows) * m.cols / 2U);
        flash_w4a16::RmIu4View v{w, s, nullptr, y_f32, m.cols, m.rows, m.rows, T, m.rows, 0U, 0U};
        flash_w4a16::enqueue_rm_iu4_x16(v, x16_buf, stream, clamp, w4a16_waves_);
    }

    void gemm_dense(const DenseMat &m, const float *x_f32, float *y_f32, unsigned T, float clamp = -1.0f,
                    bool x_already_bf16 = false) {
        if (w4a16_en_ && m.fmt == DenseFormat::IU4 && (m.cols % 128U) == 0U && (m.rows % 16U) == 0U) {
            gemm_dense_w4a16(m, x_f32, y_f32, T, clamp, d_pf_x16_, stream_);
            return;
        }
        if (m.fmt == DenseFormat::IU4 && (m.rows % 16U) != 0U) {
            gguf_nano::dispatch_matmat_iu4_g64_soa_hip(m.ptr, x_f32, y_f32, T, m.cols, m.rows, clamp, stream_);
            return;
        }
        const std::size_t nx = std::size_t(T) * m.cols;
        const std::size_t ny = std::size_t(T) * m.rows;
        if (!x_already_bf16) {
            f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(x_f32, d_pf_x_bf16_, nx);
        }
        const std::uint16_t *w_bf16 = dequant_dense_to_bf16(m);
        gemm_bf16_raw(w_bf16, d_pf_x_bf16_, d_pf_c_bf16_, T, m.cols, m.rows);
        bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(d_pf_c_bf16_, y_f32, ny, clamp);
    }

    std::size_t prefill_wire_bytes(std::size_t n_elems) const {
#ifdef STRIX_ROW_EP2
        if (ep2_int8_wire_en_ && ((n_elems % 256U) == 0U))
            return std::size_t(dist::int8_g256_floats(static_cast<unsigned>(n_elems))) * sizeof(float);
#endif
        return n_elems * sizeof(std::uint16_t);
    }

    struct TpArState {
        bool active = false;
        bool use_direct = false;
        bool use_int8 = false;
#ifdef STRIX_ROW_EP2
        using Identity = std::function<dist::ExchangeIdentity()>;
        std::optional<dist::SplitAllReduce<dist::DeviceExchange, hipStream_t, Identity>> split;
#endif
        hipStream_t comm_stream = nullptr;
        float *d_buf = nullptr;
        std::size_t n_elems = 0;
        std::size_t payload_bytes = 0;
        unsigned ep_groups = 0;
        std::uint64_t route_hash = 0;
        std::span<const unsigned> route_ids{};
    };

    TpArState tp_allreduce_prefill_start(float *d_buf, std::size_t n_elems, unsigned layer_id,
                                         bool expect_more, std::size_t next_bytes_hint,
                                         bool use_comm_stream = false,
                                         std::span<const unsigned> route_ids = {}) {
        TpArState st{};
        if (world_ <= 1 || n_elems == 0) return st;
        st.active = true;
        st.d_buf = d_buf;
        st.n_elems = n_elems;
#ifndef STRIX_ROW_EP2
        (void)layer_id;
        (void)expect_more;
        (void)next_bytes_hint;
        (void)use_comm_stream;
#endif
        st.comm_stream = stream_;
        st.route_ids = route_ids;
#ifdef STRIX_ROW_EP2
        st.route_hash = dist::frame_checksum(
            {reinterpret_cast<const std::uint8_t *>(route_ids.data()), route_ids.size_bytes()});
#else
        (void)route_ids;
#endif
        if (n_elems < 1024U) return st;
#ifdef STRIX_ROW_EP2
        const std::size_t direct_cap = direct_ ? direct_->capacity() : 0U;
        st.use_direct = (direct_ != nullptr && direct_cap > 0U);
        if (st.use_direct && use_comm_stream && pf_2s_ar_en_ && stream_comm_ != nullptr) {
            // Order stream_comm_ after stream_'s producer kernels for d_buf, then run
            // pack + ALL direct chunks + sum asynchronously on stream_comm_.
            st.comm_stream = stream_comm_;
            gpu::check(hipEventRecord(ev_ar_comp_, stream_));
            gpu::check(hipStreamWaitEvent(stream_comm_, ev_ar_comp_, 0));
        }
        st.use_int8 = ep2_int8_wire_en_ && ((n_elems % 256U) == 0U);
        st.ep_groups = static_cast<unsigned>(n_elems / 256U);
        st.payload_bytes = st.use_int8
            ? std::size_t(dist::int8_g256_floats(static_cast<unsigned>(n_elems))) * sizeof(float)
            : n_elems * sizeof(std::uint16_t);
        if (st.use_int8) {
            dist::launch_pack_int8_g256(st.comm_stream, d_buf, reinterpret_cast<float *>(d_pf_ep_tx_bf16_), st.ep_groups);
        } else {
            pf_ep2_pack_bf16_kernel<<<unsigned((n_elems + 255U) / 256U), 256, 0, st.comm_stream>>>(
                d_buf, d_pf_ep_tx_bf16_, n_elems);
        }
        if (st.use_direct) {
            const auto *tx_bytes = reinterpret_cast<const std::byte *>(d_pf_ep_tx_bf16_);
            auto *rx_bytes = reinterpret_cast<std::byte *>(d_pf_ep_rx_bf16_);
            const auto max_chunk = dist::ring_max_chunk_bytes(direct_cap);
            const auto next = expect_more ? (next_bytes_hint ? next_bytes_hint : st.payload_bytes) : 0U;
            // TP follows the same equal split. The smaller routed EP payload uses full chunks.
            TpArState::Identity identity = [this, hash = st.route_hash, layer_id] {
                return dist::ExchangeIdentity{hash, direct_req_++, 0x46343254U, layer_id};
            };
            st.split.emplace(dist::make_split_allreduce(
                direct_, st.comm_stream, tx_bytes, rx_bytes, st.payload_bytes, max_chunk,
                next, std::move(identity), next == st.payload_bytes));
            st.split->start();
            if (st.comm_stream != stream_) {
                // The explicit two-stream route can queue the whole transfer immediately.
                while (st.split->has_more()) st.split->advance();
                st.split->finish();
            }
        }
#else
        st.use_int8 = false;
        st.payload_bytes = n_elems * sizeof(std::uint16_t);
        pf_ep2_pack_bf16_kernel<<<unsigned((n_elems + 255U) / 256U), 256, 0, stream_>>>(
            d_buf, d_pf_ep_tx_bf16_, n_elems);
        st.use_direct = false;
#endif
        return st;
    }

    template <class ExchangeBatchFn>
    void tp_allreduce_prefill_finish(TpArState &st, ExchangeBatchFn &&exchange_batch) {
        if (!st.active) return;
        const hipStream_t ar_stream = st.comm_stream ? st.comm_stream : stream_;
        if (st.n_elems >= 1024U) {
            if (st.use_direct) {
#ifdef STRIX_ROW_EP2
                if (!st.split->is_done()) {
                    while (st.split->has_more()) st.split->advance();
                    st.split->finish();
                }
#endif
            } else {
                gpu::check(hipStreamSynchronize(stream_));
                const std::size_t wire_u16 = st.payload_bytes / sizeof(std::uint16_t);
                exchange_batch(st.route_ids,
                               reinterpret_cast<float *>(h_pf_ep_tx_bf16_),
                               wire_u16 | (std::size_t(1) << 63));
            }
#ifdef STRIX_ROW_EP2
            if (st.use_int8) {
                dist::launch_sum_mapped_int8_g256(
                    ar_stream,
                    reinterpret_cast<const float *>(d_pf_ep_tx_bf16_),
                    reinterpret_cast<const float *>(d_pf_ep_rx_bf16_),
                    st.d_buf, st.ep_groups);
            } else {
                pf_ep2_sum_bf16_kernel<<<unsigned((st.n_elems + 255U) / 256U), 256, 0, ar_stream>>>(
                    d_pf_ep_tx_bf16_, d_pf_ep_rx_bf16_, st.d_buf, st.n_elems);
            }
#else
            pf_ep2_sum_bf16_kernel<<<unsigned((st.n_elems + 255U) / 256U), 256, 0, ar_stream>>>(
                d_pf_ep_tx_bf16_, d_pf_ep_rx_bf16_, st.d_buf, st.n_elems);
#endif
            if (ar_stream != stream_) {
                gpu::check(hipEventRecord(ev_ar_done_, ar_stream));
                gpu::check(hipStreamWaitEvent(stream_, ev_ar_done_, 0));
            }
        } else {
            gpu::check(hipMemcpyAsync(h_pf_moe_mixed_, st.d_buf, st.n_elems * sizeof(float),
                                      hipMemcpyDeviceToHost, stream_));
            gpu::check(hipStreamSynchronize(stream_));
            exchange_batch(st.route_ids, h_pf_moe_mixed_, st.n_elems);
            gpu::check(hipMemcpyAsync(st.d_buf, h_pf_moe_mixed_, st.n_elems * sizeof(float),
                                      hipMemcpyHostToDevice, stream_));
        }
    }

    template <class ExchangeBatchFn>
    void tp_allreduce_prefill(float *d_buf, std::size_t n_elems, unsigned layer_id,
                              ExchangeBatchFn &&exchange_batch, bool expect_more = false,
                              std::size_t next_bytes_hint = 0U,
                              std::span<const unsigned> route_ids = {}) {
        auto st = tp_allreduce_prefill_start(d_buf, n_elems, layer_id, expect_more, next_bytes_hint,
                                             false, route_ids);
        tp_allreduce_prefill_finish(st, exchange_batch);
    }

    void set_embed_override(std::vector<EmbedOverride> overrides) {
        embed_overrides_ = std::move(overrides);
    }
    void reset_embed_cursor() noexcept { embed_cursor_ = 0; }
    void clear_embed_overrides() noexcept {
        embed_overrides_.clear();
        embed_cursor_ = 0;
    }
    const std::uint16_t* find_embed_override(std::size_t prompt_pos) const noexcept {
        for (const auto& ov : embed_overrides_) {
            if (ov.bf16 && prompt_pos >= ov.prompt_pos && prompt_pos - ov.prompt_pos < ov.rows)
                return ov.bf16 + (prompt_pos - ov.prompt_pos) * kD;
        }
        return nullptr;
    }

    template <class ExchangeBatchFn>
    void forward_prefill_chunk(std::span<const unsigned> tokens, ExchangeBatchFn &&exchange_batch) {
        if (tokens.empty()) return;
        if (tokens.size() > max_prefill_chunk)
            throw std::out_of_range("flash_fast: prefill chunk exceeds 8192 rows");
        const unsigned T = unsigned(tokens.size());
        for (const auto &layer : layers_)
            if (layer.dsa) require_kv_room(layer.dsa->used, T);
        if (mtp_ && mtp_->dsa)
            require_kv_room(mtp_->dsa->used, has_pf_last_h_ ? T : T - 1U);
        ensure_prefill_scratch(T);

        using PFClk = std::chrono::steady_clock;
        auto pfnow = []() { return PFClk::now(); };
        auto pfdiff = [](PFClk::time_point a, PFClk::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };
        auto pfsync = [&]() {
            if (pf_prof_en_) gpu::check(hipStreamSynchronize(stream_));
        };
        double pf_emb = 0, pf_gdp_gemm = 0, pf_gdp_rec = 0, pf_dsa_gemm = 0, pf_dsa_attn = 0, pf_tp_wire = 0;
        double pf_moe_route = 0, pf_moe_comp = 0, pf_moe_plan = 0, pf_moe_ep2 = 0, pf_moe_post = 0, pf_ffn = 0;
        unsigned pf_comp_cnt = 0, pf_plan_cnt = 0;
        const std::size_t tp_wire_bytes = prefill_wire_bytes(std::size_t(T) * kD);
        const std::size_t ep_wire_bytes = prefill_wire_bytes(std::size_t(T) * kLatent);
        if (!prefill_buffers_fit(T, pf_cap_, std::size_t(pf_cap_) * kD * sizeof(std::uint16_t),
                                 tp_wire_bytes, ep_wire_bytes))
            throw std::out_of_range("flash_fast: prefill scratch or mapped exchange capacity exceeded");
#ifdef STRIX_ROW_EP2
        const bool direct_ready = (world_ > 1 && direct_ != nullptr && direct_->capacity() > 0U);
#else
        const bool direct_ready = false;
#endif
        if (world_ > 1 && pf_ar_overlap_en_ && !direct_ready && !logged_pf_no_direct_) {
            logged_pf_no_direct_ = true;
            std::fprintf(stderr,
                         "flash_fast: prefill AR overlap skipped (direct_ready=false; check usb4gpu vs usb4auto)\n");
        }
        const auto pf_t_total0 = pf_prof_en_ ? pfnow() : PFClk::time_point{};

        // 1. Batch-fetch BF16 embedding rows into host staging and upload once
        const auto pf_te0 = pf_prof_en_ ? pfnow() : PFClk::time_point{};
        std::vector<std::uint16_t> emb_host(std::size_t(T) * kD);
        for (unsigned t = 0; t < T; ++t) {
            if (const std::uint16_t* ov = embed_overrides_.empty() ? nullptr : find_embed_override(embed_cursor_ + t)) {
                std::memcpy(emb_host.data() + std::size_t(t) * kD, ov, std::size_t(kD) * 2U);
                continue;
            }
            weight::Slice row_slice;
            auto st = weight::subslice(emb_slice_, {size_t(tokens[t]) * kD * 2U, kD * 2U}, row_slice);
            if (!st) throw std::runtime_error(st.detail);
            weight::check_read(weight::read_slice(row_slice,
                std::as_writable_bytes(std::span(emb_host.data() + size_t(t) * kD, kD))));
        }
        embed_cursor_ += T;
        gpu::check(hipMemcpyAsync(d_pf_emb_bf16_, emb_host.data(), emb_host.size() * 2U,
                                  hipMemcpyHostToDevice, stream_));
        init_lanes_from_bf16_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
            d_pf_emb_bf16_, d_pf_lanes_, kD, T);
        pfsync();
        if (pf_prof_en_) pf_emb += pfdiff(pf_te0, pfnow());

        std::vector<std::vector<std::pair<unsigned, unsigned>>> exp_bins(expert_count_);

        for (unsigned l = 0; l < 92; ++l) {
            if (pattern_[l] == 'E') continue;
            auto &fl = layers_[l];
            bool has_next_layer = false;
            for (unsigned nl = l + 1U; nl < 92U; ++nl) {
                if (pattern_[nl] != 'E') { has_next_layer = true; break; }
            }
            const bool do_ar_overlap = pf_ar_overlap_en_ && direct_ready && !sh_overlap_en_ &&
                                       fl.has_moe && (std::size_t(T) * kD >= 1024U) &&
                                       (std::size_t(T) * kLatent > 8U * kLatent);
            TpArState attn_ar{};

            if (fl.has_moe) {
                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                    d_pf_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_pf_shortcut_, kD, 1e-5f);
            }

            if (fl.kind == 'M' || fl.kind == '*') {
                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                    d_pf_lanes_, fl.attn_read, fl.attn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                if (fl.kind == 'M') {
                    const auto t0_gg = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    auto &g = *fl.gdp;
                    if (w4a16_en_ && g.wq.fmt == DenseFormat::IU4 && g.wk.fmt == DenseFormat::IU4 &&
                        g.wv.fmt == DenseFormat::IU4 && g.w_beta.fmt == DenseFormat::IU4 &&
                        g.w_decay.fmt == DenseFormat::IU4 && g.wo_gate.fmt == DenseFormat::IU4) {
                        flash_w4a16::enqueue_f32_to_x16(d_pf_x_norm_, d_pf_x16_, T, kD, stream_);
                        auto sc_of = [](const DenseMat &m) {
                            return reinterpret_cast<const std::uint16_t *>(m.ptr + std::size_t(m.rows) * m.cols / 2U);
                        };
                        flash_w4a16::Gdp6View gv{
                            {g.wq.ptr, g.wk.ptr, g.wv.ptr, g.w_beta.ptr, g.w_decay.ptr, g.wo_gate.ptr},
                            {sc_of(g.wq), sc_of(g.wk), sc_of(g.wv), sc_of(g.w_beta), sc_of(g.w_decay), sc_of(g.wo_gate)},
                            d_pf_qkv_, d_pf_beta_, d_pf_decay_, d_pf_gate_, kD, T, 0U, gdp_heads_};
                        flash_w4a16::enqueue_gdp6_iu4_x16(gv, d_pf_x16_, stream_, w4a16_waves_);
                    } else {
                        const std::size_t nx = std::size_t(T) * kD;
                        f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_x_norm_, d_pf_x_bf16_, nx);
                        std::size_t row_off = 0;
                        dequant_dense_to_bf16(g.wq, d_pf_w_bf16_ + row_off * kD); row_off += g.wq.rows;
                        dequant_dense_to_bf16(g.wk, d_pf_w_bf16_ + row_off * kD); row_off += g.wk.rows;
                        dequant_dense_to_bf16(g.wv, d_pf_w_bf16_ + row_off * kD); row_off += g.wv.rows;
                        dequant_dense_to_bf16(g.w_beta, d_pf_w_bf16_ + row_off * kD); row_off += g.w_beta.rows;
                        dequant_dense_to_bf16(g.w_decay, d_pf_w_bf16_ + row_off * kD); row_off += g.w_decay.rows;
                        dequant_dense_to_bf16(g.wo_gate, d_pf_w_bf16_ + row_off * kD); row_off += g.wo_gate.rows;
                        gemm_bf16_raw(d_pf_w_bf16_, d_pf_x_bf16_, d_pf_c_bf16_, T, kD, unsigned(row_off));
                        unpack_gdp6_bf16_batch_kernel<<<dim3((unsigned(row_off) + 255U) / 256U, T), 256, 0, stream_>>>(
                            d_pf_c_bf16_, d_pf_qkv_, d_pf_beta_, d_pf_decay_, d_pf_gate_, T, gdp_heads_);
                    }
                    pfsync();
                    const auto t0_gr = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_gdp_gemm += pfdiff(t0_gg, t0_gr);
                    if (wy_en_ && T >= 16U) {
                        const unsigned n_chunks = (T + 15U) / 16U;
                        flash_wy_fa::gdp_wy_prep_kernel<<<dim3(gdp_heads_, n_chunks), 256, 0, stream_>>>(
                            g.live_history(gdp_state_), d_pf_qkv_, g.taps->p, d_pf_beta_, d_pf_decay_,
                            g.a_log->p, g.dt_bias->p, T, -20.0f, 1e-6f, wy_ws_);
                        if (gdp_split2_en_) {
                            flash_wy_fa::enqueue_gdp_wy_scan_split2(
                                g.live_memory(gdp_state_), g.live_history(gdp_state_), d_pf_qkv_, d_pf_gate_, g.o_norm->p, d_pf_y_,
                                gdp_heads_, T, n_chunks, 1e-5f, wy_ws_, stream_);
                        } else {
                            flash_wy_fa::gdp_wy_scan_kernel<<<gdp_heads_, 256, 0, stream_>>>(
                                g.live_memory(gdp_state_), g.live_history(gdp_state_), d_pf_qkv_, d_pf_gate_, g.o_norm->p, d_pf_y_,
                                T, n_chunks, 1e-5f, wy_ws_);
                        }
                    } else {
                        recurrence_batch_kernel<128, 64, 3, 4><<<gdp_heads_, 256, 0, stream_>>>(
                            g.live_memory(gdp_state_), g.live_history(gdp_state_), d_pf_qkv_, g.taps->p, d_pf_beta_, d_pf_decay_,
                            g.a_log->p, g.dt_bias->p, d_pf_gate_, g.o_norm->p, d_pf_y_, T,
                            -20.0f, 1e-5f, 1e-6f);
                    }
                    pfsync();
                    const auto t0_go = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_gdp_rec += pfdiff(t0_gr, t0_go);
                    gemm_dense(g.wo, d_pf_y_, d_pf_tmp_, T);
                    pfsync();
                    const auto t0_gw = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_gdp_gemm += pfdiff(t0_go, t0_gw);
                    if (do_ar_overlap) {
                        // Next exchange in overlapped order is shared.w2 TP2 AR (sharded) or MoE EP2 (replicated).
                        const std::size_t attn_next_b = shared_needs_ar() ? tp_wire_bytes : ep_wire_bytes;
                        attn_ar = tp_allreduce_prefill_start(d_pf_tmp_, std::size_t(T) * kD, l, true, attn_next_b, true);
                    } else {
                        if (world_ > 1) {
                            const std::size_t next_b = fl.has_moe ? ep_wire_bytes : (has_next_layer ? tp_wire_bytes : 0U);
                            tp_allreduce_prefill(d_pf_tmp_, std::size_t(T) * kD, l, exchange_batch,
                                                 fl.has_moe || has_next_layer, next_b);
                        }
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                            d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                        pfsync();
                        if (pf_prof_en_) pf_tp_wire += pfdiff(t0_gw, pfnow());
                    }
                } else {
                    const auto t0_dg = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    auto &d = *fl.dsa;
                    const bool dsa_w4 = w4a16_en_ && d.idx_wk.fmt == DenseFormat::IU4 && d.wq.fmt == DenseFormat::IU4 &&
                                        d.wk.fmt == DenseFormat::IU4 && d.wv.fmt == DenseFormat::IU4;
                    if (dsa_w4) {
                        flash_w4a16::enqueue_f32_to_x16(d_pf_x_norm_, d_pf_x16_, T, kD, stream_);
                    } else {
                        const std::size_t nx = std::size_t(T) * kD;
                        f32_to_bf16_batch_kernel<<<unsigned((nx + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_x_norm_, d_pf_x_bf16_, nx);
                    }
                    auto proj_x = [&](const DenseMat &w, float *out) {
                        if (dsa_w4) {
                            gemm_dense_w4a16(w, d_pf_x_norm_, out, T, -1.0f, d_pf_x16_, stream_, true);
                        } else {
                            const std::uint16_t *wb = dequant_dense_to_bf16(w);
                            gemm_bf16_raw(wb, d_pf_x_bf16_, d_pf_c_bf16_, T, w.cols, w.rows);
                            const std::size_t ny = std::size_t(T) * w.rows;
                            bf16_to_f32_clamp_kernel<<<unsigned((ny + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_c_bf16_, out, ny, -1.0f);
                        }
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
                    pfsync();
                    const auto t0_da = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_dsa_gemm += pfdiff(t0_dg, t0_da);
                    const unsigned total_n = d.used + T;
                    auto launch_dsa_causal = [&](float *q_ptr, float *y_ptr, unsigned base_p, unsigned cnt_t) {
                        if (dsa_wmma_en_ && cnt_t >= 16U) {
                            if (dsa_q_heads_ == 16U) {
                                flash_wy_fa::dsa_mqa_wmma_fa_kernel<16, 256, 16, 16><<<dim3((cnt_t + 15U) / 16U, 2U), 256, 0, stream_>>>(
                                    d.kv->p, d.kv_scales->p, q_ptr, y_ptr, base_p, cnt_t);
                            } else {
                                flash_wy_fa::dsa_mqa_wmma_fa_kernel<32, 256, 16, 16><<<dim3((cnt_t + 15U) / 16U, 4U), 256, 0, stream_>>>(
                                    d.kv->p, d.kv_scales->p, q_ptr, y_ptr, base_p, cnt_t);
                            }
                        } else {
                            if (dsa_q_heads_ == 16U) {
                                selected_causal_batch_kernel<16, 256, 16><<<cnt_t, 256, 0, stream_>>>(
                                    d.kv->p, d.kv_scales->p, q_ptr, y_ptr, base_p, 256U);
                            } else {
                                selected_causal_batch_kernel<32, 256, 16><<<cnt_t, 256, 0, stream_>>>(
                                    d.kv->p, d.kv_scales->p, q_ptr, y_ptr, base_p, 256U);
                            }
                        }
                    };
                    if (total_n <= 2048U) {
                        launch_dsa_causal(d_pf_q_, d_pf_y_, d.used, T);
                    } else if (batch_idx_en_) {
                        // Split prefix tokens where total_pos <= 2048 (exact causal FA) from tail tokens requiring top-2048.
                        const unsigned t_split = (d.used < 2048U) ? (2048U - d.used) : 0U;
                        if (t_split > 0U) {
                            launch_dsa_causal(d_pf_q_, d_pf_y_, d.used, t_split);
                        }
                        const unsigned t_sel = T - t_split;
                        if (t_sel > 0U) {
                            // 1. Batched indexer q_norm, wq_b, weights_proj, and E4M3 Q rounding
                            const float *xn_sel = d_pf_x_norm_ + size_t(t_split) * kD;
                            rms_norm_out_batch_kernel<<<t_sel, 256, 0, stream_>>>(
                                xn_sel, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_pf_tmp_, kD, 1e-6f);
                            gemm_dense(d.idx_wq_b, d_pf_tmp_, d_pf_idx_q_, t_sel);
                            gemm_dense(d.idx_weights, xn_sel, d_pf_idx_w_, t_sel);
                            round_iq_e4m3_batch_kernel<<<dim3(8U, t_sel), 128, 0, stream_>>>(
                                d_pf_idx_q_, d_pf_idx_qr_, 128U, 8U);

                            // 2. Chunked batched scores + GPU 4-pass radix top-2048 + gathered MQA attention
                            for (unsigned off = 0U; off < t_sel; off += kIdxChunk) {
                                const unsigned b_sz = std::min(kIdxChunk, t_sel - off);
                                const unsigned base_pos = d.used + t_split + off;
                                launch_index_batch(d, d_pf_idx_qr_ + size_t(off) * 1024U,
                                    d_pf_idx_w_ + size_t(off) * 8U, d_pf_idx_scores_, d_pf_idx_ids_,
                                    d_pf_q_ + size_t(t_split + off) * dsa_q_dim_,
                                    d_pf_y_ + size_t(t_split + off) * dsa_q_dim_,
                                    base_pos, b_sz, pf_idx_score_cap_);
                            }
                        }
                    } else {
                        for (unsigned tok = 0; tok < T; ++tok) {
                            const unsigned n = d.used + tok + 1U;
                            const float *xn = d_pf_x_norm_ + size_t(tok) * kD;
                            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                                xn, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
                            gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
                            gemv(d.idx_weights, xn, d_idx_w_);
                            round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
                            gpu::index_scores_8x128<128><<<(n + 127U) / 128U, 128, 0, stream_>>>(
                                d.idx_keys->p, d.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n);
                            dsa_topk_batch_kernel<2048U><<<1, 256, 0, stream_>>>(d_scores_, d_idx_ids_, n - 1U, n);
                            launch_dsa_selected_attn(
                                d.kv->p, d.kv_scales->p, d_idx_ids_,
                                d_pf_q_ + size_t(tok) * dsa_q_dim_, d_pf_y_ + size_t(tok) * dsa_q_dim_, 2048U, stream_);
                        }
                    }
                    pfsync();
                    const auto t0_do = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_dsa_attn += pfdiff(t0_da, t0_do);
                    d.used = total_n;
                    gemm_dense(d.wo, d_pf_y_, d_pf_tmp_, T);
                    pfsync();
                    const auto t0_dw = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_dsa_gemm += pfdiff(t0_do, t0_dw);
                    if (do_ar_overlap) {
                        const std::size_t attn_next_b = shared_needs_ar() ? tp_wire_bytes : ep_wire_bytes;
                        attn_ar = tp_allreduce_prefill_start(d_pf_tmp_, std::size_t(T) * kD, l, true, attn_next_b, true);
                    } else {
                        if (world_ > 1) {
                            const std::size_t next_b = fl.has_moe ? ep_wire_bytes : (has_next_layer ? tp_wire_bytes : 0U);
                            tp_allreduce_prefill(d_pf_tmp_, std::size_t(T) * kD, l, exchange_batch,
                                                 fl.has_moe || has_next_layer, next_b);
                        }
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                            d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                        pfsync();
                        if (pf_prof_en_) pf_tp_wire += pfdiff(t0_dw, pfnow());
                    }
                }
            }

            if (fl.has_moe || fl.kind == '-') {
                if (!do_ar_overlap) {
                    wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                        d_pf_lanes_, fl.ffn_read, fl.ffn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                }
                if (fl.has_moe) {
                    const auto t0_mr = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    auto &m = *fl.moe;
                    const unsigned slot = m.slot;
                    // Fork shared_experts immediately on non-blocking stream_sh_ so it overlaps
                    // with routing + routed experts + EP2 USB4 exchange (zero scratch conflict under W4A16!).
                    const bool sh_async = !do_ar_overlap && sh_overlap_en_ && w4a16_en_ &&
                                          m.shared_w1.fmt == DenseFormat::IU4 &&
                                          m.shared_w2.fmt == DenseFormat::IU4;
                    if (sh_async) {
                        gpu::check(hipEventRecord(ev_ffn_norm_, stream_));
                        gpu::check(hipStreamWaitEvent(stream_sh_, ev_ffn_norm_, 0));
                        gemm_dense_w4a16(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp, d_pf_x16_sh_, stream_sh_);
                        gemm_dense_w4a16(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T, -1.0f, d_pf_x16_sh_, stream_sh_);
                        gpu::check(hipEventRecord(ev_sh_done_, stream_sh_));
                    }
                    // Batch down_proj & gate from d_pf_shortcut_
                    if (w4a16_en_ && m.down_proj.fmt == DenseFormat::IU4 && m.gate.fmt == DenseFormat::IU4) {
                        flash_w4a16::enqueue_f32_to_x16(d_pf_shortcut_, d_pf_x16_, T, kD, stream_);
                        gemm_dense_w4a16(m.down_proj, d_pf_shortcut_, d_pf_z_, T, -1.0f, d_pf_x16_, stream_, true);
                        gemm_dense_w4a16(m.gate, d_pf_shortcut_, d_pf_moe_logits_, T, -1.0f, d_pf_x16_, stream_, true);
                    } else {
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
                    }
                    gguf_nano::route_fast_batch_kernel<<<T, 32, 0, stream_>>>(
                        d_pf_moe_logits_, m.router_biases->p, kExperts, kTopK, d_pf_moe_ids_, d_pf_moe_wts_);
                    const bool use_gpu_grouped =
                        gpu_grouped_moe_en_ && w4a16_en_ &&
                        (compact_w4a16_en_ || slot >= n_compact_) &&
                        !(plan_iu4a4_en_ && slot >= n_compact_);
                    PFClk::time_point t0_me{};
                    if (use_gpu_grouped) {
                        if (world_ > 1) {
                            gpu::check(hipMemcpyAsync(h_pf_moe_ids_, d_pf_moe_ids_,
                                                      std::size_t(T) * kTopK * sizeof(unsigned),
                                                      hipMemcpyDeviceToHost, stream_));
                            gpu::check(hipEventRecord(ev_moe_ids_, stream_));
                        }
                        pfsync();
                        if (pf_prof_en_) pf_moe_route += pfdiff(t0_mr, pfnow());
                        t0_me = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                        if (pf_prof_en_) {
                            if (slot < n_compact_) pf_comp_cnt++; else pf_plan_cnt++;
                        }
                        gpu::check(strix::moe_core::grouped_mxfp4::enqueue_f32_to_f16_rows(
                            d_pf_z_, pf_grouped_moe_.d_z_f16, T, kLatent, stream_));

                        auto run_grouped_range = [&](unsigned begin_gid, unsigned end_gid, bool accum_init) {
                            const strix::moe_core::expert_rows::OwnerRange range{begin_gid, end_gid};
                            if (slot < n_compact_) {
                                const auto view = compact_slots_[slot]->view();
                                gpu::check(strix::moe_core::grouped_mxfp4::enqueue_compact_range<kExperts, kTopK>(
                                    pf_grouped_moe_, d_pf_moe_ids_, d_pf_moe_wts_, pf_grouped_moe_.d_z_f16,
                                    d_pf_moe_mixed_, T, range, first_expert_, view,
                                    kClamp, kRoutedScale, accum_init, stream_));
                            } else {
                                const auto &pl = *planar_slots_[slot];
                                const strix::moe_core::grouped_mxfp4::PlanarLayerView pview{
                                    pl.bytes->p, pl.stride, kLatent, kHidden, expert_count_, first_expert_};
                                gpu::check(strix::moe_core::grouped_mxfp4::enqueue_planar_range<kExperts, kTopK>(
                                    pf_grouped_moe_, d_pf_moe_ids_, d_pf_moe_wts_, pf_grouped_moe_.d_z_f16,
                                    d_pf_moe_mixed_, T, range, first_expert_, pview,
                                    kClamp, kRoutedScale, accum_init, stream_));
                            }
                        };

                        auto run_grouped_with_ar = [&](TpArState &ar, unsigned begin_gid, unsigned end_gid, bool accum_init) {
                            bool accum = accum_init;
#ifdef STRIX_ROW_EP2
                            if (ar.split && ar.split->has_more()) {
                                auto &split = *ar.split;
                                const std::size_t n_chunks = split.chunk_count();
                                const unsigned total_e = end_gid - begin_gid;
                                unsigned cur = begin_gid;
                                while (split.has_more()) {
                                    const std::size_t next_idx = split.current_chunk() + 1U;
                                    const unsigned target =
                                        begin_gid + unsigned((std::uint64_t(total_e) * next_idx) / n_chunks);
                                    if (target > cur) {
                                        run_grouped_range(cur, target, accum);
                                        accum = true;
                                        cur = target;
                                    }
                                    split.advance();
                                }
                                begin_gid = cur;
                            }
#else
                            (void)ar;
#endif
                            if (begin_gid < end_gid) {
                                run_grouped_range(begin_gid, end_gid, accum);
                            } else if (!accum) {
                                gpu::check(hipMemsetAsync(d_pf_moe_mixed_, 0,
                                                          std::size_t(T) * kLatent * sizeof(float), stream_));
                            }
                        };

                        if (do_ar_overlap) {
                            if (!shared_needs_ar()) {
                                // Replicated shared expert: overlap attn_ar with ALL routed experts,
                                // eliminate sh_ar, and overlap replicated shared_w1/w2 with EP2 below!
                                run_grouped_with_ar(attn_ar, first_expert_, first_expert_ + expert_count_, false);
                                tp_allreduce_prefill_finish(attn_ar, exchange_batch);
                                wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                                    d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                                    d_pf_lanes_, fl.ffn_read, fl.ffn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                                gpu::check(hipEventSynchronize(ev_moe_ids_));
                            } else {
                                const unsigned mid_gid = first_expert_ + expert_count_ / 2U;
                                run_grouped_with_ar(attn_ar, first_expert_, mid_gid, false);
                                tp_allreduce_prefill_finish(attn_ar, exchange_batch);
                                wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                                    d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                                    d_pf_lanes_, fl.ffn_read, fl.ffn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                                gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                                gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                                gpu::check(hipEventSynchronize(ev_moe_ids_));
                                auto sh_ar = tp_allreduce_prefill_start(
                                    d_pf_sh_out_, std::size_t(T) * kD, l, true, ep_wire_bytes, true,
                                    std::span<const unsigned>(h_pf_moe_ids_, std::size_t(T) * kTopK));
                                run_grouped_with_ar(sh_ar, mid_gid, first_expert_ + expert_count_, true);
                                tp_allreduce_prefill_finish(sh_ar, exchange_batch);
                            }
                        } else {
                            run_grouped_range(first_expert_, first_expert_ + expert_count_, false);
                            if (world_ > 1) {
                                gpu::check(hipEventSynchronize(ev_moe_ids_));
                            }
                        }
                    } else {
                    gpu::check(hipMemsetAsync(d_pf_moe_mixed_, 0, std::size_t(T) * kLatent * sizeof(float), stream_));
                    gpu::check(hipMemcpyAsync(h_pf_moe_ids_, d_pf_moe_ids_, std::size_t(T) * kTopK * sizeof(unsigned),
                                              hipMemcpyDeviceToHost, stream_));
                    gpu::check(hipMemcpyAsync(h_pf_moe_wts_, d_pf_moe_wts_, std::size_t(T) * kTopK * sizeof(float),
                                              hipMemcpyDeviceToHost, stream_));
                    gpu::check(hipStreamSynchronize(stream_));
                    if (pf_prof_en_) pf_moe_route += pfdiff(t0_mr, pfnow());

                    // Group all tokens routed to each local expert ID -> read each expert weight ONCE!
                    for (auto &b : exp_bins) b.clear();
                    for (unsigned t = 0; t < T; ++t) {
                        for (unsigned i = 0; i < kTopK; ++i) {
                            const unsigned gid = h_pf_moe_ids_[size_t(t) * kTopK + i];
                            if (gid >= first_expert_ && gid < first_expert_ + expert_count_)
                                exp_bins[gid - first_expert_].emplace_back(t, i);
                        }
                    }

                    // Pack ALL batched expert token indices & weights into pinned buffers -> 1 single H2D upload per layer!
                    std::vector<unsigned> exp_off(expert_count_, 0U);
                    std::size_t packed_n = 0;
                    for (unsigned lid = 0; lid < expert_count_; ++lid) {
                        const auto &bin = exp_bins[lid];
                        if (bin.size() < 2U) continue;
                        exp_off[lid] = unsigned(packed_n);
                        for (const auto &[t, i] : bin) {
                            h_pf_tok_idx_[packed_n] = t;
                            h_pf_tok_wts_[packed_n] = h_pf_moe_wts_[size_t(t) * kTopK + i];
                            ++packed_n;
                        }
                    }
                    if (packed_n > 0) {
                        gpu::check(hipMemcpyAsync(d_pf_tok_idx_, h_pf_tok_idx_, packed_n * sizeof(unsigned),
                                                  hipMemcpyHostToDevice, stream_));
                        gpu::check(hipMemcpyAsync(d_pf_tok_wts_, h_pf_tok_wts_, packed_n * sizeof(float),
                                                  hipMemcpyHostToDevice, stream_));
                    }

                    t0_me = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    auto run_expert_range = [&](unsigned lid_begin, unsigned lid_end) {
                    for (unsigned lid = lid_begin; lid < lid_end; ++lid) {
                        const auto &bin = exp_bins[lid];
                        if (bin.empty()) continue;
                        if (pf_prof_en_) {
                            if (slot < n_compact_) pf_comp_cnt++; else pf_plan_cnt++;
                        }
                        const unsigned cnt = unsigned(bin.size());
                        if (cnt == 1) {
                            const unsigned t = bin[0].first;
                            const unsigned i = bin[0].second;
                            const float *zt = d_pf_z_ + size_t(t) * kLatent;
                            float *mt = d_pf_moe_mixed_ + size_t(t) * kLatent;
                            if (slot < n_compact_) {
                                compact_slots_[slot]->run_expert_accum(
                                    lid, zt, d_moe_act_, mt, kClamp, kRoutedScale,
                                    d_pf_moe_wts_ + size_t(t) * kTopK, i, stream_);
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
                        if (cnt <= 8U) {
                            const unsigned *ti_ptr = d_pf_tok_idx_ + exp_off[lid];
                            const float *tw_ptr = d_pf_tok_wts_ + exp_off[lid];
                            float *z_gather = reinterpret_cast<float *>(d_pf_x_bf16_);
                            gather_f32_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                                d_pf_z_, ti_ptr, z_gather, kLatent, cnt);
                            auto dispatch_small = [&](auto cnt_tag) {
                                constexpr int C = decltype(cnt_tag)::value;
                                if (slot < n_compact_) {
                                    compact_slots_[slot]->run_expert_batch_accum<C>(
                                        lid, z_gather, d_pf_moe_act_, d_pf_moe_mixed_,
                                        kClamp, kRoutedScale, ti_ptr, tw_ptr, stream_);
                                } else {
                                    const auto &pl = *planar_slots_[slot];
                                    const std::uint8_t *eb = pl.bytes->p + std::size_t(lid) * pl.stride;
                                    const std::size_t w1_w_bytes = std::size_t(kHidden) * (kLatent / 2U);
                                    const std::size_t w1_s_bytes = std::size_t(kHidden) * (kLatent / 32U);
                                    const std::size_t w2_w_bytes = std::size_t(kLatent) * (kHidden / 2U);
                                    k_planar_matmat_batch<4, C, false><<<(kHidden + 3U) / 4U, 128, 0, stream_>>>(
                                        eb, eb + w1_w_bytes, z_gather, d_pf_moe_act_, kLatent, kHidden, kClamp);
                                    k_planar_matmat_batch<4, C, true><<<(kLatent + 3U) / 4U, 128, 0, stream_>>>(
                                        eb + w1_w_bytes + w1_s_bytes, eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
                                        d_pf_moe_act_, d_pf_moe_mixed_, kHidden, kLatent, -1.0f,
                                        kRoutedScale, ti_ptr, tw_ptr);
                                }
                            };
                            switch (cnt) {
                                case 2U: dispatch_small(std::integral_constant<int, 2>{}); break;
                                case 3U: dispatch_small(std::integral_constant<int, 3>{}); break;
                                case 4U: dispatch_small(std::integral_constant<int, 4>{}); break;
                                case 5U: dispatch_small(std::integral_constant<int, 5>{}); break;
                                case 6U: dispatch_small(std::integral_constant<int, 6>{}); break;
                                case 7U: dispatch_small(std::integral_constant<int, 7>{}); break;
                                default: dispatch_small(std::integral_constant<int, 8>{}); break;
                            }
                            continue;
                        }
                        // Batched GEMM over all `cnt` tokens routed to expert `lid`
                        const unsigned *ti_ptr = d_pf_tok_idx_ + exp_off[lid];
                        const float *tw_ptr = d_pf_tok_wts_ + exp_off[lid];
                        if (w4a16_en_ && (compact_w4a16_en_ || slot >= n_compact_)) {
                            if (!(plan_iu4a4_en_ && slot >= n_compact_ && cnt >= 64U)) {
                                flash_w4a16::enqueue_gather_f32_to_x16(d_pf_z_, ti_ptr, d_pf_moe_z_x16_, cnt, kLatent, stream_);
                            }
                            if (slot < n_compact_) {
                                const auto &cl = *compact_slots_[slot];
                                const unsigned alive = cl.alive_counts[lid];
                                if (alive == 0) continue;
                                flash_w4a16::enqueue_compact_moe_w1_w2_x16(
                                    cl.view(), lid, alive, d_pf_moe_z_x16_, d_pf_moe_h_x16_, d_pf_moe_mixed_,
                                    ti_ptr, tw_ptr, cnt, kLatent, kClamp, kRoutedScale, stream_);
                            } else {
                                const auto &pl = *planar_slots_[slot];
                                const std::uint8_t *eb = pl.bytes->p + std::size_t(lid) * pl.stride;
                                const std::size_t w1_w_bytes = std::size_t(kHidden) * (kLatent / 2U);
                                const std::size_t w1_s_bytes = std::size_t(kHidden) * (kLatent / 32U);
                                const std::size_t w2_w_bytes = std::size_t(kLatent) * (kHidden / 2U);
                                if (plan_iu4a4_en_ && cnt >= 64U) {
                                    float *z_gather = reinterpret_cast<float *>(d_pf_x_bf16_);
                                    gather_f32_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                                        d_pf_z_, ti_ptr, z_gather, kLatent, cnt);
                                    flash_w4a16::enqueue_planar_moe_w1_w2_iu4a4(
                                        eb, eb + w1_w_bytes,
                                        eb + w1_w_bytes + w1_s_bytes, eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
                                        z_gather, d_pf_moe_act_, d_pf_moe_mixed_,
                                        reinterpret_cast<std::uint8_t *>(d_pf_w_bf16_),
                                        ti_ptr, tw_ptr, cnt, kLatent, kHidden, kClamp, kRoutedScale, stream_);
                                } else {
                                    flash_w4a16::enqueue_planar_moe_w1_w2_x16(
                                        eb, eb + w1_w_bytes,
                                        eb + w1_w_bytes + w1_s_bytes, eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
                                        d_pf_moe_z_x16_, d_pf_moe_h_x16_, d_pf_moe_mixed_,
                                        ti_ptr, tw_ptr, cnt, kLatent, kHidden, kClamp, kRoutedScale, stream_);
                                }
                            }
                            continue;
                        }
                        gather_bf16_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                            d_pf_z_, ti_ptr, d_pf_x_bf16_, kLatent, cnt);
                        if (slot < n_compact_) {
                            const auto &cl = *compact_slots_[slot];
                            const unsigned alive = cl.alive_counts[lid];
                            if (alive == 0) continue;
                            const auto view = cl.view();
                            const std::size_t g1_u32 = std::size_t(alive) * (kLatent / 32U) * 4U;
                            dequant_compact_w1_to_bf16_kernel<<<unsigned((g1_u32 + 255U) / 256U), 256, 0, stream_>>>(
                                view, lid, d_pf_w_bf16_);
                            gemm_bf16_raw(d_pf_w_bf16_, d_pf_x_bf16_, d_pf_c_bf16_, cnt, kLatent, alive);
                            const std::size_t n_act = std::size_t(cnt) * alive;
                            bf16_clamp_relu2_inplace_kernel<<<unsigned((n_act + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_c_bf16_, n_act, kClamp);
                            const unsigned w2_pairs = (alive + 1U) >> 1U;
                            dequant_compact_w2_to_bf16_kernel<<<dim3((w2_pairs + 255U) / 256U, kLatent), 256, 0, stream_>>>(
                                view, lid, d_pf_w_bf16_2_);
                            gemm_bf16_raw(d_pf_w_bf16_2_, d_pf_c_bf16_, d_pf_x_bf16_, cnt, alive, kLatent);
                            scatter_accum_bf16_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                                d_pf_x_bf16_, ti_ptr, tw_ptr, d_pf_moe_mixed_, kLatent, cnt, kRoutedScale);
                        } else {
                            const auto &pl = *planar_slots_[slot];
                            const std::uint8_t *eb = pl.bytes->p + std::size_t(lid) * pl.stride;
                            const std::size_t w1_w_bytes = std::size_t(kHidden) * (kLatent / 2U);
                            const std::size_t w1_s_bytes = std::size_t(kHidden) * (kLatent / 32U);
                            const std::size_t w2_w_bytes = std::size_t(kLatent) * (kHidden / 2U);
                            const std::size_t g1 = std::size_t(kHidden) * (kLatent / 32U);
                            const std::size_t g2 = std::size_t(kLatent) * (kHidden / 32U);
                            dequant_planar_mxfp4_to_bf16_kernel<<<unsigned((g1 * 4U + 255U) / 256U), 256, 0, stream_>>>(
                                eb, eb + w1_w_bytes, d_pf_w_bf16_, g1);
                            gemm_bf16_raw(d_pf_w_bf16_, d_pf_x_bf16_, d_pf_c_bf16_, cnt, kLatent, kHidden);
                            const std::size_t n_act = std::size_t(cnt) * kHidden;
                            bf16_clamp_relu2_inplace_kernel<<<unsigned((n_act + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_c_bf16_, n_act, kClamp);
                            dequant_planar_mxfp4_to_bf16_kernel<<<unsigned((g2 * 4U + 255U) / 256U), 256, 0, stream_>>>(
                                eb + w1_w_bytes + w1_s_bytes, eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
                                d_pf_w_bf16_2_, g2);
                            gemm_bf16_raw(d_pf_w_bf16_2_, d_pf_c_bf16_, d_pf_x_bf16_, cnt, kHidden, kLatent);
                            scatter_accum_bf16_rows_kernel<<<dim3((kLatent + 255U) / 256U, cnt), 256, 0, stream_>>>(
                                d_pf_x_bf16_, ti_ptr, tw_ptr, d_pf_moe_mixed_, kLatent, cnt, kRoutedScale);
                        }
                    }
                    };

                    // Rank-local bins determine only where we pause compute. The wire plan
                    // alone determines the number, order and sizes of exchanges on both ranks.
                    auto run_with_ar = [&](TpArState &ar, unsigned begin, unsigned end, std::size_t count) {
#ifdef STRIX_ROW_EP2
                        if (ar.split && ar.split->has_more()) {
                            auto &split = *ar.split;
                            std::size_t done = 0;
                            unsigned lid = begin;
                            while (split.has_more()) {
                                const auto target = count * (split.current_chunk() + 1U) / split.chunk_count();
                                const unsigned first = lid;
                                while (lid < end && done < target)
                                    done += exp_bins[lid++].size();
                                run_expert_range(first, lid);
                                split.advance();
                            }
                            begin = lid;
                        }
#else
                        (void)ar;
                        (void)count;
#endif
                        run_expert_range(begin, end);
                    };

                    if (do_ar_overlap) {
                        std::size_t total_assign = 0;
                        for (unsigned lid = 0; lid < expert_count_; ++lid) total_assign += exp_bins[lid].size();
                        static const bool cost_overlap_en =
                            strix::envcfg::flag("STRIX_F422_COST_OVERLAP", true, strix::EnvFlagMatch::exact);
                        unsigned lid_split = 0;
                        std::size_t acc_assign = 0;
                        std::array<std::uint64_t, kExperts> expert_costs{};
                        strix::moe::TwoWayCostSplit cost_split{};
                        if (cost_overlap_en) {
                            const strix::moe::ExpertCostModel cost_model{
                                64U, 32768U, 8U, 16U, flash_w4a16::smallm_tiles_enabled()};
                            const auto *cl = (slot < n_compact_) ? compact_slots_[slot].get() : nullptr;
                            for (unsigned lid = 0; lid < expert_count_; ++lid) {
                                const unsigned active_h = cl ? cl->alive_counts[lid] : kHidden;
                                expert_costs[lid] = strix::moe::estimate_expert_cost(
                                    unsigned(exp_bins[lid].size()), active_h, cost_model);
                            }
                            cost_split = strix::moe::partition_two_way_cost(
                                std::span<const std::uint64_t>(expert_costs.data(), expert_count_));
                            lid_split = cost_split.split_index;
                            for (unsigned lid = 0; lid < lid_split; ++lid) acc_assign += exp_bins[lid].size();
                        } else {
                            const std::size_t half_assign = total_assign / 2U;
                            while (lid_split < expert_count_ && acc_assign < half_assign) {
                                acc_assign += exp_bins[lid_split].size();
                                ++lid_split;
                            }
                        }
                        auto run_with_ar_cost = [&](TpArState &ar, unsigned begin, unsigned end, std::uint64_t range_cost) {
#ifdef STRIX_ROW_EP2
                            if (ar.split && ar.split->has_more()) {
                                auto &split = *ar.split;
                                std::uint64_t done = 0;
                                unsigned lid = begin;
                                while (split.has_more()) {
                                    const std::uint64_t target = strix::moe::cost_chunk_target(
                                        range_cost, split.current_chunk(), split.chunk_count());
                                    const unsigned first = lid;
                                    while (lid < end && done < target) done += expert_costs[lid++];
                                    run_expert_range(first, lid);
                                    split.advance();
                                }
                                begin = lid;
                            }
#else
                            (void)ar;
                            (void)range_cost;
#endif
                            run_expert_range(begin, end);
                        };
                        if (!shared_needs_ar()) {
                            // Replicated shared expert: overlap attn_ar with ALL routed experts,
                            // eliminate sh_ar, and overlap replicated shared_w1/w2 with EP2 below!
                            if (cost_overlap_en) run_with_ar_cost(attn_ar, 0U, expert_count_, cost_split.total_cost);
                            else run_with_ar(attn_ar, 0U, expert_count_, total_assign);
                            tp_allreduce_prefill_finish(attn_ar, exchange_batch);
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                                d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                            wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                                d_pf_lanes_, fl.ffn_read, fl.ffn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                        } else {
                            // 1. Run first half of routed experts behind in-flight attention TP2 AR
                            if (cost_overlap_en) run_with_ar_cost(attn_ar, 0U, lid_split, cost_split.left_cost);
                            else run_with_ar(attn_ar, 0U, lid_split, acc_assign);
                            // 2. Finish attention TP2 AR + write post-attention residual into d_pf_lanes_
                            tp_allreduce_prefill_finish(attn_ar, exchange_batch);
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                                d_pf_lanes_, fl.attn_write, d_pf_tmp_, kD, T);
                            // 3. FFN RMSNorm + shared_experts (now reading finalized post-attention state)
                            wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                                d_pf_lanes_, fl.ffn_read, fl.ffn_norm->p, d_pf_x_norm_, kD, 1e-5f);
                            gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                            gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                            // 4. Start shared-expert TP2 AR (next exchange: MoE partial ep_wire_bytes)
                            auto sh_ar = tp_allreduce_prefill_start(
                                d_pf_sh_out_, std::size_t(T) * kD, l, true, ep_wire_bytes, true,
                                std::span<const unsigned>(h_pf_moe_ids_, std::size_t(T) * kTopK));
                            // 5. Run second half of routed experts behind in-flight shared TP2 AR
                            if (cost_overlap_en) run_with_ar_cost(sh_ar, lid_split, expert_count_, cost_split.right_cost);
                            else run_with_ar(sh_ar, lid_split, expert_count_, total_assign - acc_assign);
                            // 6. Finish shared-expert TP2 AR before MoE partial exchange
                            tp_allreduce_prefill_finish(sh_ar, exchange_batch);
                        }
                    } else {
                        run_expert_range(0U, expert_count_);
                    }
                    }

                    // Overlap shared_experts (batched GEMM!) with 1 batched EP2 USB4 exchange per MoE layer!
                    pfsync();
                    const auto t0_ep = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) {
                        if (slot < n_compact_) pf_moe_comp += pfdiff(t0_me, t0_ep);
                        else pf_moe_plan += pfdiff(t0_me, t0_ep);
                    }
                    const bool sh_pre_launched = sh_async || (do_ar_overlap && shared_needs_ar());
                    if (world_ > 1) {
                        const std::size_t n_ep = std::size_t(T) * kLatent;
                        if (n_ep > 8U * kLatent) {
                            hipStream_t ep_stream = stream_;
#ifdef STRIX_ROW_EP2
                            const std::size_t direct_cap = direct_ ? direct_->capacity() : 0U;
                            const bool use_direct = (direct_ != nullptr && direct_cap > 0U);
                            const bool ep_2s = use_direct && !sh_pre_launched &&
                                               pf_2s_ar_en_ && stream_comm_ != nullptr;
                            if (ep_2s) {
                                ep_stream = stream_comm_;
                                gpu::check(hipEventRecord(ev_ar_comp_, stream_));
                                gpu::check(hipStreamWaitEvent(stream_comm_, ev_ar_comp_, 0));
                            }
                            const bool use_int8 = ep2_int8_wire_en_ && ((n_ep % 256U) == 0U);
                            const unsigned ep_groups = static_cast<unsigned>(n_ep / 256U);
                            const std::size_t payload_bytes = use_int8
                                ? std::size_t(dist::int8_g256_floats(static_cast<unsigned>(n_ep))) * sizeof(float)
                                : n_ep * sizeof(std::uint16_t);
                            if (use_int8) {
                                dist::launch_pack_int8_g256(
                                    ep_stream, d_pf_moe_mixed_, reinterpret_cast<float *>(d_pf_ep_tx_bf16_), ep_groups);
                            } else {
                                pf_ep2_pack_bf16_kernel<<<unsigned((n_ep + 255U) / 256U), 256, 0, ep_stream>>>(
                                    d_pf_moe_mixed_, d_pf_ep_tx_bf16_, n_ep);
                            }
#else
                            const bool use_int8 = false;
                            const std::size_t payload_bytes = n_ep * sizeof(std::uint16_t);
                            pf_ep2_pack_bf16_kernel<<<unsigned((n_ep + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_moe_mixed_, d_pf_ep_tx_bf16_, n_ep);
                            const std::size_t direct_cap = 0U;
                            const bool use_direct = false;
#endif
                            if (use_direct) {
#ifdef STRIX_ROW_EP2
                                const auto *tx_bytes = reinterpret_cast<const std::byte *>(d_pf_ep_tx_bf16_);
                                auto *rx_bytes = reinterpret_cast<std::byte *>(d_pf_ep_rx_bf16_);
                                // Align chunk size to 4 KiB (and <= direct_cap) for optimal multi-ring splitting.
                                const std::size_t max_chunk = (direct_cap >= 4096U) ? (direct_cap & ~std::size_t(4095U)) : direct_cap;
                                bool sh_launched = sh_pre_launched;
                                const bool has_ep_next = (shared_needs_ar() && !do_ar_overlap) ? true : has_next_layer;
                                const std::uint64_t route_hash = dist::frame_checksum(
                                    {reinterpret_cast<const std::uint8_t *>(h_pf_moe_ids_),
                                     std::size_t(T) * kTopK * sizeof(unsigned)});
                                for (std::size_t off = 0; off < payload_bytes; off += max_chunk) {
                                    const std::size_t len = std::min(max_chunk, payload_bytes - off);
                                    const std::size_t next_off = off + max_chunk;
                                    if (next_off < payload_bytes) {
                                        direct_->expect_next(std::min(max_chunk, payload_bytes - next_off), 0U);
                                    } else if (has_ep_next) {
                                        // Next exchange is shared.w2 TP2 AR (sharded non-overlapped) or next layer's TP2 AR.
                                        direct_->expect_next(
                                            dist::validate_next_ep_hint(tp_wire_bytes, max_chunk, true), 0U);
                                    }
                                    const dist::ExchangeIdentity eid{route_hash, direct_req_++, 0x46343232U, l};
                                    direct_->start(ep_stream, tx_bytes + off, len, eid);
                                    if (ep_2s) {
                                        direct_->finish(ep_stream, rx_bytes + off);
                                    }
                                    if (!sh_launched) {
                                        gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                                        gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                                        sh_launched = true;
                                    }
                                    if (!ep_2s) {
                                        direct_->finish(ep_stream, rx_bytes + off);
                                    }
                                }
#endif
                            } else {
                                // Record completion of wire pack BEFORE launching shared_w1/w2 so CPU
                                // exchange_batch starts as soon as pack finishes while shared_w1/w2
                                // executes concurrently on the GPU!
                                gpu::check(hipEventRecord(ev_ep_pack_, stream_));
                                if (!sh_pre_launched) {
                                    gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                                    gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                                }
                                gpu::check(hipEventSynchronize(ev_ep_pack_));
                                const std::size_t wire_u16 = payload_bytes / sizeof(std::uint16_t);
                                exchange_batch(std::span<const unsigned>(h_pf_moe_ids_, std::size_t(T) * kTopK),
                                               reinterpret_cast<float *>(h_pf_ep_tx_bf16_), wire_u16 | (std::size_t(1) << 63));
                            }
#ifdef STRIX_ROW_EP2
                            if (use_int8) {
                                dist::launch_sum_mapped_int8_g256(
                                    ep_stream,
                                    reinterpret_cast<const float *>(d_pf_ep_tx_bf16_),
                                    reinterpret_cast<const float *>(d_pf_ep_rx_bf16_),
                                    d_pf_moe_mixed_, ep_groups);
                            } else {
                                pf_ep2_sum_bf16_kernel<<<unsigned((n_ep + 255U) / 256U), 256, 0, ep_stream>>>(
                                    d_pf_ep_tx_bf16_, d_pf_ep_rx_bf16_, d_pf_moe_mixed_, n_ep);
                            }
#else
                            pf_ep2_sum_bf16_kernel<<<unsigned((n_ep + 255U) / 256U), 256, 0, stream_>>>(
                                d_pf_ep_tx_bf16_, d_pf_ep_rx_bf16_, d_pf_moe_mixed_, n_ep);
#endif
                            if (ep_stream != stream_) {
                                gpu::check(hipEventRecord(ev_ar_done_, ep_stream));
                                gpu::check(hipStreamWaitEvent(stream_, ev_ar_done_, 0));
                            }
                        } else {
                            gpu::check(hipMemcpyAsync(h_pf_moe_mixed_, d_pf_moe_mixed_, n_ep * sizeof(float),
                                                      hipMemcpyDeviceToHost, stream_));
                            gpu::check(hipStreamSynchronize(stream_));
                            if (!sh_pre_launched) {
                                gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                                gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                            }
                            exchange_batch(std::span<const unsigned>(h_pf_moe_ids_, std::size_t(T) * kTopK),
                                           h_pf_moe_mixed_, n_ep);
                            gpu::check(hipMemcpyAsync(d_pf_moe_mixed_, h_pf_moe_mixed_, n_ep * sizeof(float),
                                                      hipMemcpyHostToDevice, stream_));
                        }
                    } else if (!sh_pre_launched) {
                        gemm_dense(m.shared_w1, d_pf_x_norm_, d_pf_sh_act_, T, kClamp);
                        gemm_dense(m.shared_w2, d_pf_sh_act_, d_pf_sh_out_, T);
                    }
                    if (sh_async) {
                        gpu::check(hipStreamWaitEvent(stream_, ev_sh_done_, 0));
                    }
                    pfsync();
                    const auto t0_mp = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_moe_ep2 += pfdiff(t0_ep, t0_mp);

                    rms_norm_out_batch_kernel<<<T, 256, 0, stream_>>>(
                        d_pf_moe_mixed_, m.routed_norm->p, nullptr, d_pf_moe_out_, kLatent, 1e-5f);
                    gemm_dense(m.up_proj, d_pf_moe_out_, d_pf_moe_up_, T);
                    if (shared_needs_ar() && !do_ar_overlap) {
                        pfsync();
                        const auto t0_sw = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                        if (pf_prof_en_) pf_moe_post += pfdiff(t0_mp, t0_sw);
                        tp_allreduce_prefill(d_pf_sh_out_, std::size_t(T) * kD, l, exchange_batch,
                                             has_next_layer, has_next_layer ? tp_wire_bytes : 0U,
                                             std::span<const unsigned>(h_pf_moe_ids_, std::size_t(T) * kTopK));
                        pfsync();
                        const auto t0_sw1 = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                        if (pf_prof_en_) pf_tp_wire += pfdiff(t0_sw, t0_sw1);
                        vec_add_into_batch_kernel<<<unsigned((std::size_t(T) * kD + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_tmp_, d_pf_moe_up_, d_pf_sh_out_, std::size_t(T) * kD);
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                            d_pf_lanes_, fl.ffn_write, d_pf_tmp_, kD, T);
                        pfsync();
                        if (pf_prof_en_) pf_moe_post += pfdiff(t0_sw1, pfnow());
                    } else {
                        vec_add_into_batch_kernel<<<unsigned((std::size_t(T) * kD + 255U) / 256U), 256, 0, stream_>>>(
                            d_pf_tmp_, d_pf_moe_up_, d_pf_sh_out_, std::size_t(T) * kD);
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                            d_pf_lanes_, fl.ffn_write, d_pf_tmp_, kD, T);
                        pfsync();
                        if (pf_prof_en_) pf_moe_post += pfdiff(t0_mp, pfnow());
                    }
                } else {
                    const auto t0_ff = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    auto &ff = *fl.dense_ffn;
                    gemm_dense(ff.w1, d_pf_x_norm_, d_pf_y_, T, kClamp);
                    gemm_dense(ff.w2, d_pf_y_, d_pf_tmp_, T);
                    pfsync();
                    const auto t0_fw = pf_prof_en_ ? pfnow() : PFClk::time_point{};
                    if (pf_prof_en_) pf_ffn += pfdiff(t0_ff, t0_fw);
                    if (world_ > 1) {
                        tp_allreduce_prefill(d_pf_tmp_, std::size_t(T) * kD, l, exchange_batch,
                                             has_next_layer, has_next_layer ? tp_wire_bytes : 0U);
                    }
                    wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, T), 256, 0, stream_>>>(
                        d_pf_lanes_, fl.ffn_write, d_pf_tmp_, kD, T);
                    pfsync();
                    if (pf_prof_en_) pf_tp_wire += pfdiff(t0_fw, pfnow());
                }
            }
        }

        // Copy last row lanes -> d_lanes_ and compute final d_hidden_
        // If MTP is active, populate MTP DSA KV cache from all prompt tokens in this chunk.
        if (mtp_ && mtp_->dsa) {
            auto &md = *mtp_->dsa;
            if (has_pf_last_h_) {
                warm_mtp_kv_single(d_hidden_, tokens[0]);
            }
            if (T > 1U) {
                const unsigned M = T - 1U;
                wide_read_rms_norm_batch_kernel<<<T, 256, 0, stream_>>>(
                    d_pf_lanes_, final_read_, final_norm_->p, d_pf_shortcut_, kD, 1e-5f);
                const std::size_t n_emb = std::size_t(M) * kD;
                bf16_to_f32_clamp_kernel<<<unsigned((n_emb + 255U) / 256U), 256, 0, stream_>>>(
                    d_pf_emb_bf16_ + kD, d_pf_moe_up_, n_emb, -1.0f);
                // Batch MTP warm norms (2 launches + 2 batched D2D copies instead of 2*M single-token launches).
                // In-place rms_norm_out_batch_kernel is exact: each block reduces its row before writing it.
                rms_norm_out_batch_kernel<<<M, 256, 0, stream_>>>(
                    d_pf_moe_up_, mtp_->norm_e->p, nullptr, d_pf_moe_up_, kD, 1e-5f);
                rms_norm_out_batch_kernel<<<M, 256, 0, stream_>>>(
                    d_pf_shortcut_, mtp_->norm_h->p, nullptr, d_pf_shortcut_, kD, 1e-5f);
                const std::size_t row_bytes = std::size_t(kD) * sizeof(float);
                gpu::check(hipMemcpy2DAsync(d_pf_y_, 2U * row_bytes, d_pf_moe_up_, row_bytes,
                                            row_bytes, M, hipMemcpyDeviceToDevice, stream_));
                gpu::check(hipMemcpy2DAsync(d_pf_y_ + kD, 2U * row_bytes, d_pf_shortcut_, row_bytes,
                                            row_bytes, M, hipMemcpyDeviceToDevice, stream_));
                gemm_dense(mtp_->eh_linear, d_pf_y_, d_pf_tmp_, M);
                rms_norm_out_batch_kernel<<<M, 256, 0, stream_>>>(
                    d_pf_tmp_, mtp_->attn_norm->p, nullptr, d_pf_x_norm_, kD, 1e-5f);
                gemm_dense(md.idx_wk, d_pf_x_norm_, d_pf_idx_k_, M);
                rms_norm_out_batch_kernel<<<M, 256, 0, stream_>>>(
                    d_pf_idx_k_, md.idx_k_norm_w->p, md.idx_k_norm_b->p, d_pf_idx_k_, 128U, 1e-6f);
                append_e4m3_batch_kernel<<<dim3(1, M), 128, 0, stream_>>>(
                    d_pf_idx_k_, md.idx_keys->p, md.idx_scales->p, 128U, md.used, 1U);
                gemm_dense(md.wk, d_pf_x_norm_, d_pf_k_, M);
                gemm_dense(md.wv, d_pf_x_norm_, d_pf_v_, M);
                append_e4m3_batch_kernel<<<dim3(2, M), 128, 0, stream_>>>(
                    d_pf_k_, md.kv->p, md.kv_scales->p, 256U, md.used, 2U);
                append_e4m3_batch_kernel<<<dim3(2, M), 128, 0, stream_>>>(
                    d_pf_v_, md.kv->p + 256U, md.kv_scales->p + 2U, 256U, md.used, 2U);
                md.used += M;
            }
            has_pf_last_h_ = true;
        }
        gpu::check(hipMemcpyAsync(d_lanes_, d_pf_lanes_ + std::size_t(T - 1U) * 3U * kD,
                                  3U * kD * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
            d_lanes_, final_read_, final_norm_->p, d_hidden_, kD, 1e-5f);
        gpu::check(hipStreamSynchronize(stream_));
#ifdef STRIX_ROW_EP2
        if (direct_) {
            direct_->quiesce(stream_);
            const auto err = direct_->failure();
            if (!err.empty()) throw std::runtime_error("usb4-gpu direct exchange failed: " + err);
        }
#endif
        if (pf_prof_en_) {
            const double tot_s = pfdiff(pf_t_total0, pfnow());
            std::fprintf(stderr,
                         "PF_PROF[T=%u] total=%.3fs (%.1f tok/s) | emb=%.3f gdp_gemm=%.3f gdp_rec=%.3f dsa_gemm=%.3f dsa_attn=%.3f tp_wire=%.3f | moe_route=%.3f comp=%.3f(%u) plan=%.3f(%u) ep2+sh=%.3f post=%.3f ffn=%.3f\n",
                         T, tot_s, tot_s > 0 ? double(T) / tot_s : 0.0,
                         pf_emb, pf_gdp_gemm, pf_gdp_rec, pf_dsa_gemm, pf_dsa_attn, pf_tp_wire,
                         pf_moe_route, pf_moe_comp, pf_comp_cnt, pf_moe_plan, pf_plan_cnt,
                         pf_moe_ep2, pf_moe_post, pf_ffn);
        }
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
        std::array<std::uint16_t, kD> row_bf16;
        if (const std::uint16_t* ov = embed_overrides_.empty() ? nullptr : find_embed_override(embed_cursor_)) {
            std::memcpy(row_bf16.data(), ov, std::size_t(kD) * 2U);
        } else {
            weight::Slice row_slice;
            auto status = weight::subslice(emb_slice_, {size_t(token_id) * kD * 2U, kD * 2U}, row_slice);
            if (!status) throw std::runtime_error(status.detail);
            weight::check_read(weight::read_slice(row_slice, std::as_writable_bytes(std::span(row_bf16))));
        }
        embed_cursor_ += 1;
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
                    const unsigned tot_r = gdp_heads_ * 772U;
                    gguf_nano::matmat_iu4_g64_soa_gdp6_hip_kernel<8, 1><<<(tot_r + 7U) / 8U, 256, 0, stream_>>>(
                        g.wq.ptr, d_q_, gdp_heads_ * 128U,
                        g.wk.ptr, d_k_, gdp_heads_ * 384U,
                        g.wv.ptr, d_v_, gdp_heads_ * 192U,
                        g.w_beta.ptr, d_beta_, gdp_heads_ * 3U,
                        g.w_decay.ptr, d_decay_, gdp_heads_,
                        g.wo_gate.ptr, d_gate_, gdp_g_dim_,
                        d_x_norm_, kD);
                    scatter_qkv_kernel<<<(gdp_heads_ * 704U + 255U) / 256U, 256, 0, stream_>>>(d_q_, d_k_, d_v_, d_qkv_, gdp_heads_);
                } else {
                    gemv(g.wq, d_x_norm_, d_q_);
                    gemv(g.wk, d_x_norm_, d_k_);
                    gemv(g.wv, d_x_norm_, d_v_);
                    scatter_qkv_kernel<<<(gdp_heads_ * 704U + 255U) / 256U, 256, 0, stream_>>>(d_q_, d_k_, d_v_, d_qkv_, gdp_heads_);
                    gemv(g.w_beta, d_x_norm_, d_beta_);
                    gemv(g.w_decay, d_x_norm_, d_decay_);
                    gemv(g.wo_gate, d_x_norm_, d_gate_);
                }
                recurrence_batch_kernel<128, 64, 3, 4><<<gdp_heads_, 256, 0, stream_>>>(
                    g.live_memory(gdp_state_), g.live_history(gdp_state_), d_qkv_, g.taps->p, d_beta_, d_decay_,
                    g.a_log->p, g.dt_bias->p, d_gate_, g.o_norm->p, d_y_, 1U, -20.0f, 1e-5f, 1e-6f);
                gemv(g.wo, d_y_, world_ > 1 ? d_tp_tmp_ : d_tmp_);
                if (world_ <= 1) {
                    wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.attn_write, d_tmp_, kD);
                }
            } else {
                auto &d = *fl.dsa;
                // Indexer keys + Main Q, K, V (fused 4-matrix IU4 kernel when dense_fmt == IU4)
                if (dense_fmt_ == DenseFormat::IU4) {
                    const unsigned tot_r = 128U + dsa_q_dim_ + 256U + 256U;
                    gguf_nano::matmat_iu4_g64_soa_attn4_hip_kernel<8, 1><<<(tot_r + 7U) / 8U, 256, 0, stream_>>>(
                        d.idx_wk.ptr, d_idx_k_, 128U,
                        d.wq.ptr, d_q_, dsa_q_dim_,
                        d.wk.ptr, d_k_, 256U,
                        d.wv.ptr, d_v_, 256U,
                        d_x_norm_, kD);
                } else {
                    gemv(d.idx_wk, d_x_norm_, d_idx_k_);
                    gemv(d.wq, d_x_norm_, d_q_);
                    gemv(d.wk, d_x_norm_, d_k_);
                    gemv(d.wv, d_x_norm_, d_v_);
                }
                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                    d_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_idx_k_, 128U, 1e-6f);
                append_e4m3_kernel<<<1, 128, 0, stream_>>>(
                    d_idx_k_, d.idx_keys->p + size_t(d.used) * 128U, d.idx_scales->p + d.used, 128U);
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
                    gpu::index_scores_8x128<128><<<(n + 127U) / 128U, 128, 0, stream_>>>(
                        d.idx_keys->p, d.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n);
                    dsa_topk_batch_kernel<2048U><<<1, 256, 0, stream_>>>(
                        d_scores_, d_idx_ids_, d.used, n);
                    sel_ptr = d_idx_ids_;
                    k_sel = 2048U;
                }
                launch_dsa_selected_attn(
                    d.kv->p, d.kv_scales->p, sel_ptr, d_q_, d_y_, k_sel, stream_);
                d.used = n;
                gemv(d.wo, d_y_, world_ > 1 ? d_tp_tmp_ : d_tmp_);
                if (world_ <= 1) {
                    wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.attn_write, d_tmp_, kD);
                }
            }
            }
            }; // end emit_attn

            if (fl.kind == 'M') {
                capture_and_launch(g_layer_pre_[gdp_state_.live][l], [&]() { emit_attn(); });
            } else {
                emit_attn();
            }
            DecodeArState pending_ar{};
            if (can_overlap_decode(decode_ar_overlap_en_, world_, stream_comm_ != nullptr, fl.kind, fl.has_moe)) {
                pending_ar = decode_ar_start(d_tp_tmp_, h_tp_tmp_, kD);
            } else if (world_ > 1 && (fl.kind == 'M' || fl.kind == '*')) {
                if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_tp_tmp_, kD, nullptr, 0U)) {
                    fallback_host_reduce(d_tp_tmp_, h_tp_tmp_, kD, []() {}, [&]() {
                        if (tp_reduce_fn_) tp_reduce_fn_(h_tp_tmp_, kD);
                    });
                }
                wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.attn_write, d_tp_tmp_, kD);
            }

            // FFN / MoE half (pure 'M' layers without following 'E' have no FFN)
            if (prof_en_) {
                gpu::check(hipStreamSynchronize(stream_));
                prof_.attn_s += pdiff(pa0, pnow());
            }
            if (fl.has_moe || fl.kind == '-') {
            if (fl.has_moe) {
                auto &m = *fl.moe;
                const unsigned slot = m.slot;
                const auto pr0 = prof_en_ ? pnow() : PClk::time_point{};
                // Overlap eligibility is fixed per runner and layer, including graph replay.
                // Only routing reads the saved shortcut. Join before touching attention lanes.
                auto emit_norm = [&]() {
                    if (pending_ar.active)
                        wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.attn_write, d_tp_tmp_, kD);
                    wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
                        d_lanes_, fl.ffn_read, fl.ffn_norm->p, d_x_norm_, kD, 1e-5f);
                };
                auto emit_shared = [&]() {
                    if (shared_needs_ar() || world_ <= 1) {
                        gemv(m.shared_w1, d_x_norm_, d_sh_act_, kClamp);
                        gemv(m.shared_w2, d_sh_act_, d_sh_out_);
                    }
                };
                capture_and_launch(g_moe_pre_[slot], [&]() {
                    if (!pending_ar.active) emit_norm();
                    if (dense_fmt_ == DenseFormat::IU4) {
                        const unsigned tot_r = kLatent + kExperts;
                        gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 1><<<(tot_r + 7U) / 8U, 256, 0, stream_>>>(
                            m.down_proj.ptr, d_z_, kLatent,
                            m.gate.ptr, d_moe_logits_, kExperts,
                            d_shortcut_, kD);
                    } else {
                        gemv(m.down_proj, d_shortcut_, d_z_);
                        gemv(m.gate, d_shortcut_, d_moe_logits_);
                    }
                    gguf_nano::route_fast_batch_kernel<<<1, 32, 0, stream_>>>(
                        d_moe_logits_, m.router_biases->p, kExperts, kTopK, d_moe_ids_, d_moe_wts_);
                    if (slot < rot_lut_slots_.size() && rot_lut_slots_[slot]) {
                        rot_lut_slots_[slot]->run_routed_slots(
                            d_moe_ids_, kTopK, d_z_, d_moe_act_, d_moe_slots_,
                            kClamp, kRoutedScale, d_moe_wts_, stream_);
                    } else if (slot < n_compact_) {
                        compact_slots_[slot]->run_routed_slots(
                            d_moe_ids_, first_expert_, kTopK, d_z_, d_moe_act_, d_moe_slots_,
                            kClamp, kRoutedScale, d_moe_wts_, stream_);
                    } else {
                        const auto &pl = *planar_slots_[slot];
                        k_planar_w1_routed_kernel<4><<<dim3((kHidden + 3U) / 4U, kTopK), 128, 0, stream_>>>(
                            pl.bytes->p, pl.stride, d_moe_ids_, first_expert_, expert_count_,
                            d_z_, d_moe_act_, kLatent, kHidden, kClamp);
                        decode_planar_w2(pl);
                    }
                    reduce_routed_slots_kernel<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
                        d_moe_slots_, d_moe_ids_, first_expert_, expert_count_, kTopK, d_moe_mixed_, kLatent);
                    if (!pending_ar.active) emit_shared();
                    if (world_ > 1) {
                        gpu::check(hipMemcpyAsync(h_moe_ids_, d_moe_ids_, kTopK * sizeof(unsigned),
                                                  hipMemcpyDeviceToHost, stream_));
                    }
                });
                if (pending_ar.active) {
                    decode_ar_finish(pending_ar);
                    emit_norm();
                    emit_shared();
                }
                if (prof_en_) {
                    gpu::check(hipStreamSynchronize(stream_));
                    prof_.moe_route_s += pdiff(pr0, pnow());
                }

                // EP2 exchange: [moe_mixed(1536) | sh_out(5632)] when sharded, or [moe_mixed(1536)] only
                // with replicated shared_w1/w2 overlapped on stream_sh_!
                if (world_ > 1) {
                    const auto px0 = prof_en_ ? pnow() : PClk::time_point{};
                    const auto route_span = std::span<const unsigned>(h_moe_ids_, kTopK);
                    const std::size_t sh_n = shared_needs_ar() ? std::size_t(kD) : 0U;
                    float *sh_buf = shared_needs_ar() ? d_sh_out_ : nullptr;
                    auto launch_rep_sh = [&]() {
                        if (!shared_needs_ar()) {
                            launch_shared_post_sync_single(m, d_x_norm_, d_sh_act_, d_sh_out_);
                        }
                    };
                    if (!mapped_decode_reduce_pair_with_overlap(
                            route_span, d_moe_mixed_, kLatent, sh_buf, sh_n, launch_rep_sh)) {
                        fallback_host_reduce(d_ep_moe_sh_, h_ep_moe_sh_, kLatent + sh_n, launch_rep_sh, [&]() {
                            if (tp_moe_sh_reduce_fn_) {
                                tp_moe_sh_reduce_fn_(route_span, h_ep_moe_sh_, kLatent + sh_n);
                            } else {
                                exchange_partial(route_span, h_moe_mixed_);
                            }
                        });
                    }
                    if (!shared_needs_ar()) {
                        gpu::check(hipStreamWaitEvent(stream_, ev_sh_done_, 0));
                    }
                    if (prof_en_) prof_.moe_ep2_s += pdiff(px0, pnow());
                }

                // Routed norm -> up_proj + add shared_experts (HIP-graph captured!)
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
                capture_and_launch(g_layer_pre_[0][l], [&]() {
                    wide_read_rms_norm_kernel<<<1, 256, 0, stream_>>>(
                        d_lanes_, fl.ffn_read, fl.ffn_norm->p, d_x_norm_, kD, 1e-5f);
                    gemv(ff.w1, d_x_norm_, d_y_, kClamp);
                    gemv(ff.w2, d_y_, world_ > 1 ? d_tp_tmp_ : d_tmp_);
                    if (world_ <= 1) {
                        wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.ffn_write, d_tmp_, kD);
                    }
                });
                if (world_ > 1) {
                    if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_tp_tmp_, kD, nullptr, 0U)) {
                        fallback_host_reduce(d_tp_tmp_, h_tp_tmp_, kD, []() {}, [&]() {
                            if (tp_reduce_fn_) tp_reduce_fn_(h_tp_tmp_, kD);
                        });
                    }
                    wide_write_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_, fl.ffn_write, d_tp_tmp_, kD);
                }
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

    // Single-pass GPU LM head argmax -> returns global token ID (TP2-sharded when world > 1)
    unsigned select_next() {
        const auto t0 = prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
        if (screening()) {
            unsigned screened;
            if (!try_screen(d_hidden_, 1, &screened, &g_lm_head_))
                screened = select_from(d_hidden_, false);
            if (prof_en_) prof_.lm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return screened;
        }
        capture_and_launch(g_lm_head_, [&]() {
            if (output_head_.fmt == DenseFormat::IU4) {
                lm_head_argmax_iu4_g64_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, d_hidden_, d_lm_val_, d_lm_idx_, kD, head_rows_);
            } else if (output_head_.fmt == DenseFormat::Q8_0) {
                lm_head_argmax_q8_0_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, d_hidden_, d_lm_val_, d_lm_idx_, kD, head_rows_);
            } else {
                lm_head_argmax_bf16_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    reinterpret_cast<const std::uint16_t *>(output_head_.ptr), d_hidden_, d_lm_val_, d_lm_idx_, kD, head_rows_);
            }
            argmax_reduce_final_kernel<<<1, 256, 0, stream_>>>(
                d_lm_val_, d_lm_idx_, lm_blocks, d_best_id_, d_best_val_, head_row_off_);
        });
        unsigned id = 0;
        float val = -INFINITY;
        gpu::check(hipMemcpyAsync(&id, d_best_id_, sizeof(unsigned), hipMemcpyDeviceToHost, stream_));
        if (world_ > 1 && argmax_reduce_fn_)
            gpu::check(hipMemcpyAsync(&val, d_best_val_, sizeof(float), hipMemcpyDeviceToHost, stream_));
        gpu::check(hipStreamSynchronize(stream_));
        if (world_ > 1 && argmax_reduce_fn_) argmax_reduce_fn_(&id, &val, 1U);
        if (prof_en_) prof_.lm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return id;
    }

    unsigned select_from(const float *h_ptr, bool allow_screen = true) {
        unsigned screened;
        if (allow_screen && try_screen(h_ptr, 1, &screened)) return screened;
        const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
        if (output_head_.fmt == DenseFormat::IU4) {
            lm_head_argmax_iu4_g64_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                output_head_.ptr, h_ptr, d_lm_val_, d_lm_idx_, kD, head_rows_);
        } else if (output_head_.fmt == DenseFormat::Q8_0) {
            lm_head_argmax_q8_0_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                output_head_.ptr, h_ptr, d_lm_val_, d_lm_idx_, kD, head_rows_);
        } else {
            lm_head_argmax_bf16_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                reinterpret_cast<const std::uint16_t *>(output_head_.ptr), h_ptr, d_lm_val_, d_lm_idx_, kD, head_rows_);
        }
        argmax_reduce_final_kernel<<<1, 256, 0, stream_>>>(
            d_lm_val_, d_lm_idx_, lm_blocks, d_best_id_, d_best_val_, head_row_off_);
        unsigned id = 0;
        float val = -INFINITY;
        gpu::check(hipMemcpyAsync(&id, d_best_id_, sizeof(unsigned), hipMemcpyDeviceToHost, stream_));
        if (world_ > 1 && argmax_reduce_fn_)
            gpu::check(hipMemcpyAsync(&val, d_best_val_, sizeof(float), hipMemcpyDeviceToHost, stream_));
        gpu::check(hipStreamSynchronize(stream_));
        if (world_ > 1 && argmax_reduce_fn_) argmax_reduce_fn_(&id, &val, 1U);
        return id;
    }

    // -----------------------------------------------------------------------
    // MTP speculative drafting & exact BM=1..4 target verification
    // -----------------------------------------------------------------------
    bool has_mtp() const { return mtp_ != nullptr; }
    unsigned mtp_used() const { return mtp_ ? mtp_->dsa->used : 0U; }
    void set_mtp_used(unsigned u) { if (mtp_) mtp_->dsa->used = u; }

    // Attention-only MTP KV cache warm for a single (h_prev, token_id) pair at mtp_->dsa->used.
    void warm_mtp_kv_single(const float *h_prev, unsigned token_id) {
        if (!mtp_ || !mtp_->dsa) return;
        auto &mtp = *mtp_;
        auto &d = *mtp.dsa;
        require_kv_room(d.used, 1U);
        weight::Slice row_slice;
        auto st = weight::subslice(emb_slice_, {size_t(token_id) * kD * 2U, kD * 2U}, row_slice);
        if (!st) throw std::runtime_error(st.detail);
        std::array<std::uint16_t, kD> row_bf16;
        weight::check_read(weight::read_slice(row_slice, std::as_writable_bytes(std::span(row_bf16))));
        gpu::check(hipMemcpyAsync(d_emb_row_, row_bf16.data(), kD * 2U, hipMemcpyHostToDevice, stream_));
        bf16_to_f32_row_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_emb_row_, mtp.d_emb_f32, kD);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_emb_f32, mtp.norm_e->p, nullptr, mtp.d_eh, kD, 1e-5f);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(h_prev, mtp.norm_h->p, nullptr, mtp.d_eh + kD, kD, 1e-5f);
        gemv(mtp.eh_linear, mtp.d_eh, mtp.d_fused);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_fused, mtp.attn_norm->p, nullptr, d_x_norm_, kD, 1e-5f);
        gemv(d.idx_wk, d_x_norm_, d_idx_k_);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_idx_k_, 128U, 1e-6f);
        append_e4m3_kernel<<<1, 128, 0, stream_>>>(d_idx_k_, d.idx_keys->p + size_t(d.used) * 128U, d.idx_scales->p + d.used, 128U);
        gemv(d.wk, d_x_norm_, d_k_);
        gemv(d.wv, d_x_norm_, d_v_);
        append_e4m3_kernel<<<2, 128, 0, stream_>>>(d_k_, d.kv->p + size_t(d.used * 2U) * 256U, d.kv_scales->p + size_t(d.used * 2U) * 2U, 256U);
        append_e4m3_kernel<<<2, 128, 0, stream_>>>(d_v_, d.kv->p + size_t(d.used * 2U + 1U) * 256U, d.kv_scales->p + size_t(d.used * 2U + 1U) * 2U, 256U);
        d.used += 1U;
    }

    void warm_mtp_kv_from_ver_hidden(unsigned ver_row, unsigned token_id, unsigned pos) {
        if (!mtp_ || !mtp_->dsa) return;
        if (ver_row >= single_verify_bm_)
            throw std::out_of_range("warm_mtp_kv_from_ver_hidden: invalid row");
        require_kv_room(pos, 1U);
        mtp_->dsa->used = pos;
        warm_mtp_kv_single(d_ver_hidden_ + std::size_t(ver_row) * kD, token_id);
    }

    void warm_mtp_kv_slot_from_ver_hidden(unsigned c, unsigned ver_row, unsigned token_id, unsigned pos) {
        if (!mtp_ || !mtp_->dsa || c >= mtp_->dsa->slots.size()) return;
        auto &mtp = *mtp_;
        auto &d = *mtp.dsa;
        auto &skv = d.slots[c];
        if (pos >= cap_)
            throw std::out_of_range("warm_mtp_kv_slot_from_ver_hidden: MTP KV cache capacity exceeded");
        weight::Slice row_slice;
        auto st = weight::subslice(emb_slice_, {size_t(token_id) * kD * 2U, kD * 2U}, row_slice);
        if (!st) throw std::runtime_error(st.detail);
        std::array<std::uint16_t, kD> row_bf16;
        weight::check_read(weight::read_slice(row_slice, std::as_writable_bytes(std::span(row_bf16))));
        gpu::check(hipMemcpyAsync(d_emb_row_, row_bf16.data(), kD * 2U, hipMemcpyHostToDevice, stream_));
        bf16_to_f32_row_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_emb_row_, mtp.d_emb_f32, kD);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_emb_f32, mtp.norm_e->p, nullptr, mtp.d_eh, kD, 1e-5f);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_ver_hidden_ + std::size_t(ver_row) * kD, mtp.norm_h->p, nullptr, mtp.d_eh + kD, kD, 1e-5f);
        gemv(mtp.eh_linear, mtp.d_eh, mtp.d_fused);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_fused, mtp.attn_norm->p, nullptr, d_x_norm_, kD, 1e-5f);
        gemv(d.idx_wk, d_x_norm_, d_idx_k_);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_idx_k_, 128U, 1e-6f);
        append_e4m3_kernel<<<1, 128, 0, stream_>>>(d_idx_k_, skv.idx_keys->p + size_t(pos) * 128U, skv.idx_scales->p + pos, 128U);
        gemv(d.wk, d_x_norm_, d_k_);
        gemv(d.wv, d_x_norm_, d_v_);
        append_e4m3_kernel<<<2, 128, 0, stream_>>>(d_k_, skv.kv->p + size_t(pos * 2U) * 256U, skv.kv_scales->p + size_t(pos * 2U) * 2U, 256U);
        append_e4m3_kernel<<<2, 128, 0, stream_>>>(d_v_, skv.kv->p + size_t(pos * 2U + 1U) * 256U, skv.kv_scales->p + size_t(pos * 2U + 1U) * 2U, 256U);
        skv.used = pos + 1U;
    }

    void reset_single_state() {
        has_pf_last_h_ = false;
        embed_cursor_ = 0;
        const std::size_t mem_n = std::size_t(gdp_heads_) * 128U * 64U;
        const std::size_t hist_n = std::size_t(gdp_heads_) * 704U * 4U;
        for (unsigned l = 0; l < 92; ++l) {
            auto &fl = layers_[l];
            if (fl.kind == 'M' && fl.gdp) {
                gpu::check(hipMemsetAsync(fl.gdp->live_memory(gdp_state_), 0, mem_n * sizeof(float), stream_));
                gpu::check(hipMemsetAsync(fl.gdp->live_history(gdp_state_), 0, hist_n * sizeof(float), stream_));
            } else if (fl.kind == '*' && fl.dsa) {
                fl.dsa->used = 0U;
            }
        }
        if (mtp_ && mtp_->dsa) mtp_->dsa->used = 0U;
        gpu::check(hipStreamSynchronize(stream_));
    }
    const float *hidden_ptr() const { return d_hidden_; }
    float *mtp_h_ptr(unsigned idx) { return mtp_->d_h_out[idx]; }
    std::uint16_t *pf_ep_rx_bf16_ptr() const { return h_pf_ep_rx_bf16_; }
    void print_mtp_prof() const {
        if (!mtp_prof_en_ || (mtp_prof_.drafts == 0 && mtp_prof_.vers == 0)) return;
        const double id = mtp_prof_.drafts ? 1000.0 / double(mtp_prof_.drafts) : 0.0;
        const double iv = mtp_prof_.vers ? 1000.0 / double(mtp_prof_.vers) : 0.0;
        std::fprintf(stderr,
                     "MTP_PROF draft=%.2f ms/d (%u, sel=%.2f gt2k=%u) | verify=%.2f ms/v (%u) [gdp=%.2f dsa=%.2f sel=%.2f(%u/%u) comp=%.2f(%u) plan=%.2f(%u) ep2=%.2f lm=%.2f]\n",
                     mtp_prof_.draft_s * id, mtp_prof_.drafts,
                     mtp_prof_.draft_dsa_sel_s * id, mtp_prof_.draft_dsa_gt2k,
                     mtp_prof_.ver_s * iv, mtp_prof_.vers,
                     mtp_prof_.ver_gdp_s * iv, mtp_prof_.ver_dsa_s * iv,
                     mtp_prof_.ver_dsa_sel_s * iv, mtp_prof_.dsa_sel_gt2k, mtp_prof_.dsa_sel_calls,
                     mtp_prof_.ver_comp_s * iv, mtp_prof_.comp_ex,
                     mtp_prof_.ver_plan_s * iv, mtp_prof_.plan_ex,
                     mtp_prof_.ver_ep2_s * iv, mtp_prof_.ver_lm_s * iv);
    }

    void bm_gemv(const DenseMat &m, const float *x, float *y, unsigned BM, float clamp = -1.0f, hipStream_t st = nullptr) {
        const hipStream_t s = st ? st : stream_;
        if (BM == 1U) {
            gemv(m, x, y, clamp, s);
            return;
        }
        if (m.fmt == DenseFormat::IU4) {
            if (wmma_decode_en_ && flash_w4a16::use_wmma_decode(BM) &&
                (m.cols % 128U) == 0U && (m.rows % 16U) == 0U) {
                const std::size_t need = std::size_t(BM) * m.cols;
                if (need > wmma_decode_x16_cap_)
                    throw std::runtime_error("flash_fast: d_wmma_decode_x16_ scratch too small for BM=" +
                                             std::to_string(BM) + " cols=" + std::to_string(m.cols));
                const std::uint8_t *w = m.ptr;
                const auto *sc = reinterpret_cast<const std::uint16_t *>(m.ptr + std::size_t(m.rows) * m.cols / 2U);
                flash_w4a16::RmIu4View v{w, sc, x, y, m.cols, m.rows, m.rows, BM, m.rows, 0U, 0U};
                flash_w4a16::enqueue_rm_iu4_decode_wmma(v, d_wmma_decode_x16_, s, clamp);
                return;
            }
            gguf_nano::dispatch_matmat_iu4_g64_soa_hip(m.ptr, x, y, BM, m.cols, m.rows, clamp, s);
            return;
        }
        if (m.fmt == DenseFormat::Q8_0 && batch_q8_projection(BM, m.cols, m.rows)) {
            gguf_nano::dispatch_matmat_q8_0_soa_hip(m.ptr, x, y, BM, m.cols, m.rows, clamp, s);
            return;
        }
        for (unsigned r = 0; r < BM; ++r)
            gemv(m, x + size_t(r) * m.cols, y + size_t(r) * m.rows, clamp, s);
    }

    template <class ExchangeFn>
    unsigned draft_next(const float *h_prev, unsigned token_id, float *h_out, ExchangeFn &&exchange_partial) {
        if (!mtp_ || !mtp_->dsa)
            throw std::logic_error("draft_next: MTP unavailable");
        require_kv_room(mtp_->dsa->used, 1U);
        const auto mt0 = mtp_prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto dp0 = std::chrono::steady_clock::now();
        auto &mtp = *mtp_;
        auto &d = *mtp.dsa;
        auto &m = *mtp.moe;

        // 1. Fetch embedding BF16 row -> F32
        weight::Slice row_slice;
        auto st = weight::subslice(emb_slice_, {size_t(token_id) * kD * 2U, kD * 2U}, row_slice);
        if (!st) throw std::runtime_error(st.detail);
        std::array<std::uint16_t, kD> row_bf16;
        weight::check_read(weight::read_slice(row_slice, std::as_writable_bytes(std::span(row_bf16))));
        gpu::check(hipMemcpyAsync(d_emb_row_, row_bf16.data(), kD * 2U, hipMemcpyHostToDevice, stream_));
        if (h_prev == d_hidden_) {
            capture_and_launch(g_mtp_pre_, [&]() {
                bf16_to_f32_row_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_emb_row_, mtp.d_emb_f32, kD);
                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_emb_f32, mtp.norm_e->p, nullptr, mtp.d_eh, kD, 1e-5f);
                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_hidden_, mtp.norm_h->p, nullptr, mtp.d_eh + kD, kD, 1e-5f);
                gemv(mtp.eh_linear, mtp.d_eh, mtp.d_fused);
                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_fused, mtp.attn_norm->p, nullptr, d_x_norm_, kD, 1e-5f);
            });
        } else {
            bf16_to_f32_row_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_emb_row_, mtp.d_emb_f32, kD);
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_emb_f32, mtp.norm_e->p, nullptr, mtp.d_eh, kD, 1e-5f);
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(h_prev, mtp.norm_h->p, nullptr, mtp.d_eh + kD, kD, 1e-5f);
            gemv(mtp.eh_linear, mtp.d_eh, mtp.d_fused);
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_fused, mtp.attn_norm->p, nullptr, d_x_norm_, kD, 1e-5f);
        }
        gemv(d.idx_wk, d_x_norm_, d_idx_k_);
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_idx_k_, 128U, 1e-6f);
        append_e4m3_kernel<<<1, 128, 0, stream_>>>(d_idx_k_, d.idx_keys->p + size_t(d.used) * 128U, d.idx_scales->p + d.used, 128U);
        gemv(d.wq, d_x_norm_, d_q_);
        gemv(d.wk, d_x_norm_, d_k_);
        gemv(d.wv, d_x_norm_, d_v_);
        append_e4m3_kernel<<<2, 128, 0, stream_>>>(d_k_, d.kv->p + size_t(d.used * 2U) * 256U, d.kv_scales->p + size_t(d.used * 2U) * 2U, 256U);
        append_e4m3_kernel<<<2, 128, 0, stream_>>>(d_v_, d.kv->p + size_t(d.used * 2U + 1U) * 256U, d.kv_scales->p + size_t(d.used * 2U + 1U) * 2U, 256U);
        const unsigned n = d.used + 1U;
        const unsigned *sel_ptr = nullptr;
        unsigned k_sel = n;
        const auto ds0 = mtp_prof_en_ ? (gpu::check(hipStreamSynchronize(stream_)), std::chrono::steady_clock::now())
                                      : std::chrono::steady_clock::time_point{};
        if (n > 2048U) {
            if (mtp_prof_en_) mtp_prof_.draft_dsa_gt2k++;
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_x_norm_, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
            gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
            gemv(d.idx_weights, d_x_norm_, d_idx_w_);
            round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
            gpu::index_scores_8x128<128><<<(n + 127U) / 128U, 128, 0, stream_>>>(
                d.idx_keys->p, d.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n);
            dsa_topk_batch_kernel<2048U><<<1, 256, 0, stream_>>>(d_scores_, d_idx_ids_, n - 1U, n);
            sel_ptr = d_idx_ids_;
            k_sel = 2048U;
        }
        launch_dsa_selected_attn(d.kv->p, d.kv_scales->p, sel_ptr, d_q_, d_y_, k_sel, stream_);
        if (mtp_prof_en_) {
            gpu::check(hipStreamSynchronize(stream_));
            mtp_prof_.draft_dsa_sel_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ds0).count();
        }
        d.used = n;
        if (world_ > 1) {
            gemv(d.wo, d_y_, d_tp_tmp_);
            if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_tp_tmp_, kD, nullptr, 0U)) {
                fallback_host_reduce(d_tp_tmp_, h_tp_tmp_, kD, []() {}, [&]() {
                    if (tp_reduce_fn_) tp_reduce_fn_(h_tp_tmp_, kD);
                });
            }
            vec_add_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(mtp.d_fused, d_tp_tmp_, kD);
        } else {
            gemv(d.wo, d_y_, d_tmp_);
            vec_add_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(mtp.d_fused, d_tmp_, kD);
        }

        // 4. MoE (slot 36, NO shortcut -> router/down_proj take d_x_norm_ directly!)
        // P2: GPU-dispatched grid.y=kTopK planar experts + deterministic reduce + shared_w1/w2!
        const auto &pl = *mtp.experts;
        rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_fused, mtp.ffn_norm->p, nullptr, d_x_norm_, kD, 1e-5f);
        gemv(m.down_proj, d_x_norm_, d_z_);
        gemv(m.gate, d_x_norm_, d_moe_logits_);
        gguf_nano::route_fast_batch_kernel<<<1, 32, 0, stream_>>>(
            d_moe_logits_, m.router_biases->p, kExperts, kTopK, d_moe_ids_, d_moe_wts_);
        k_planar_w1_routed_kernel<4><<<dim3((kHidden + 3U) / 4U, kTopK), 128, 0, stream_>>>(
            pl.bytes->p, pl.stride, d_moe_ids_, first_expert_, expert_count_,
            d_z_, d_moe_act_, kLatent, kHidden, kClamp);
        decode_planar_w2(pl);
        reduce_routed_slots_kernel<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
            d_moe_slots_, d_moe_ids_, first_expert_, expert_count_, kTopK, d_moe_mixed_, kLatent);
        if (shared_needs_ar() || world_ <= 1) {
            gemv(m.shared_w1, d_x_norm_, d_sh_act_, kClamp);
            gemv(m.shared_w2, d_sh_act_, d_sh_out_);
        }
        if (world_ > 1) {
            gpu::check(hipMemcpyAsync(h_moe_ids_, d_moe_ids_, kTopK * sizeof(unsigned), hipMemcpyDeviceToHost, stream_));
            const auto route_span = std::span<const unsigned>(h_moe_ids_, kTopK);
            const std::size_t sh_n = shared_needs_ar() ? std::size_t(kD) : 0U;
            float *sh_buf = shared_needs_ar() ? d_sh_out_ : nullptr;
            auto launch_rep_sh = [&]() {
                if (!shared_needs_ar()) {
                    launch_shared_post_sync_single(m, d_x_norm_, d_sh_act_, d_sh_out_);
                }
            };
            if (!mapped_decode_reduce_pair_with_overlap(
                    route_span, d_moe_mixed_, kLatent, sh_buf, sh_n, launch_rep_sh)) {
                fallback_host_reduce(d_ep_moe_sh_, h_ep_moe_sh_, kLatent + sh_n, launch_rep_sh, [&]() {
                    if (tp_moe_sh_reduce_fn_) {
                        tp_moe_sh_reduce_fn_(route_span, h_ep_moe_sh_, kLatent + sh_n);
                    } else {
                        exchange_partial(route_span, h_moe_mixed_);
                    }
                });
            }
            if (!shared_needs_ar()) {
                gpu::check(hipStreamWaitEvent(stream_, ev_sh_done_, 0));
            }
        }
        auto emit_mtp_post = [&]() {
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(d_moe_mixed_, m.routed_norm->p, nullptr, d_moe_out_, kLatent, 1e-5f);
            gemv(m.up_proj, d_moe_out_, d_moe_up_);
            vec_add_into_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_tmp_, d_moe_up_, d_sh_out_, kD);
            vec_add_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(mtp.d_fused, d_tmp_, kD);
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(mtp.d_fused, mtp.norm_out->p, nullptr, h_out, kD, 1e-5f);
        };
        int h_slot = -1;
        for (int s = 0; s < 4; ++s) if (h_out == mtp.d_h_out[s]) h_slot = s;
        if (h_slot == 0)
            capture_and_launch(g_mtp_post_, emit_mtp_post);
        else
            emit_mtp_post();
        unsigned draft_id = 0;
        if (screening()) {
            auto *graph = h_slot >= 0 && h_slot < 4 ? &g_mtp_lm_[h_slot] : nullptr;
            if (!try_screen(h_out, 1, &draft_id, graph)) draft_id = select_from(h_out, false);
        } else if (h_slot >= 0 && h_slot < 4 && output_head_.fmt == DenseFormat::IU4) {
            const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
            capture_and_launch(g_mtp_lm_[h_slot], [&]() {
                lm_head_argmax_iu4_g64_soa_kernel<4><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, h_out, d_lm_val_, d_lm_idx_, kD, head_rows_);
                argmax_reduce_final_kernel<<<1, 256, 0, stream_>>>(
                    d_lm_val_, d_lm_idx_, lm_blocks, d_best_id_, d_best_val_, head_row_off_);
            });
            float draft_val = -INFINITY;
            gpu::check(hipMemcpyAsync(&draft_id, d_best_id_, sizeof(unsigned), hipMemcpyDeviceToHost, stream_));
            if (world_ > 1 && argmax_reduce_fn_)
                gpu::check(hipMemcpyAsync(&draft_val, d_best_val_, sizeof(float), hipMemcpyDeviceToHost, stream_));
            gpu::check(hipStreamSynchronize(stream_));
            if (world_ > 1 && argmax_reduce_fn_) argmax_reduce_fn_(&draft_id, &draft_val, 1U);
        } else {
            draft_id = select_from(h_out);
        }
        if (mtp_prof_en_) {
            mtp_prof_.draft_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
            mtp_prof_.drafts++;
        }
        return draft_id;
    }

    template <class ExchangeBatchFn>
    std::array<unsigned, 4> verify_batch(std::span<const unsigned> tokens, ExchangeBatchFn &&exchange_batch) {
        const auto vt0 = mtp_prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::array<unsigned, 4> truth{};
        if (tokens.empty() || tokens.size() > single_verify_bm_ || tokens.size() > truth.size())
            throw std::invalid_argument("verify_batch: invalid BM");
        const unsigned BM = unsigned(tokens.size());
        for (const auto &fl : layers_)
            if (fl.kind == '*' && fl.dsa)
                require_kv_room(fl.dsa->used, BM);
        if (mtp_prof_en_) mtp_prof_.vers++;

        // Save DSA cursor for rollback
        for (unsigned l = 0; l < 92; ++l)
            if (layers_[l].kind == '*' && layers_[l].dsa)
                saved_dsa_used_[l] = layers_[l].dsa->used;

        // 1. Fetch BM embedding rows -> d_ver_lanes_
        std::vector<std::uint16_t> emb_host(std::size_t(BM) * kD);
        for (unsigned t = 0; t < BM; ++t) {
            weight::Slice row_slice;
            auto st = weight::subslice(emb_slice_, {size_t(tokens[t]) * kD * 2U, kD * 2U}, row_slice);
            if (!st) throw std::runtime_error(st.detail);
            weight::check_read(weight::read_slice(row_slice,
                std::as_writable_bytes(std::span(emb_host.data() + size_t(t) * kD, kD))));
        }
        gpu::check(hipMemcpyAsync(d_ver_emb_bf16_, emb_host.data(), emb_host.size() * 2U,
                                  hipMemcpyHostToDevice, stream_));
        init_lanes_from_bf16_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
            d_ver_emb_bf16_, d_ver_lanes_, kD, BM);

        for (unsigned l = 0; l < 92; ++l) {
            if (pattern_[l] == 'E') continue;
            auto &fl = layers_[l];
            const bool overlap_attn_ar = can_overlap_decode(
                decode_ar_overlap_en_, world_, stream_comm_ != nullptr, fl.kind, fl.has_moe);
            bool moe_routed_done = false;
            auto emit_ver_routed_only = [&]() {
                auto &m = *fl.moe;
                const unsigned slot = m.slot;
                const unsigned max_groups = std::min<unsigned>(BM * kTopK, 16U);
                if (dense_fmt_ == DenseFormat::IU4 && BM >= 2U && BM <= 4U) {
                    const unsigned tot_r = kLatent + kExperts;
                    const unsigned grid = (tot_r + 7U) / 8U;
                    if (BM == 2U)
                        gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 2><<<grid, 256, 0, stream_>>>(
                            m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                    else if (BM == 3U)
                        gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 3><<<grid, 256, 0, stream_>>>(
                            m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                    else
                        gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 4><<<grid, 256, 0, stream_>>>(
                            m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                } else {
                    bm_gemv(m.down_proj, d_ver_shortcut_, d_ver_z_, BM);
                    bm_gemv(m.gate, d_ver_shortcut_, d_ver_logits_, BM);
                }
                gguf_nano::route_fast_batch_kernel<<<BM, 32, 0, stream_>>>(
                    d_ver_logits_, m.router_biases->p, kExperts, kTopK, d_ver_ids_, d_ver_wts_);
                gpu_group_experts_kernel<<<1, 256, 0, stream_>>>(
                    d_ver_ids_, BM, kTopK, first_expert_, expert_count_, d_ver_groups_, d_ver_grp_n_);
                if (slot < n_compact_) {
                    compact_slots_[slot]->run_grouped_slots(
                        d_ver_groups_, d_ver_grp_n_, max_groups,
                        d_ver_z_, d_ver_moe_act_slots_, d_ver_moe_y_slots_,
                        kClamp, kRoutedScale, d_ver_wts_, stream_);
                } else {
                    const auto &pl = *planar_slots_[slot];
                    k_planar_w1_grouped_kernel<4><<<dim3((kHidden + 3U) / 4U, max_groups), 128, 0, stream_>>>(
                        pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
                        d_ver_z_, d_ver_moe_act_slots_, kLatent, kHidden, kClamp);
                    verify_planar_w2(pl, BM, max_groups);
                }
                reduce_routed_slots_batch_kernel<<<dim3((kLatent + 255U) / 256U, BM), 256, 0, stream_>>>(
                    d_ver_moe_y_slots_, d_ver_ids_, first_expert_, expert_count_, kTopK, d_ver_moe_mixed_, kLatent);
                gpu::check(hipMemcpyAsync(h_ver_ids_, d_ver_ids_, std::size_t(BM) * kTopK * sizeof(unsigned),
                                          hipMemcpyDeviceToHost, stream_));
            };
            auto launch_ver_routed = [&]() {
                if (BM >= 2U && BM <= 4U)
                    capture_and_launch(g_ver_routed_[BM - 2U][fl.moe->slot], emit_ver_routed_only);
                else
                    emit_ver_routed_only();
            };
            if (fl.kind == 'M' || fl.kind == '*') {
                if (fl.kind == 'M') {
                    const auto vg0 = mtp_prof_en_ ? (gpu::check(hipStreamSynchronize(stream_)), std::chrono::steady_clock::now())
                                                  : std::chrono::steady_clock::time_point{};
                    auto &g = *fl.gdp;
                    auto emit_ver_gdp = [&]() {
                        if (fl.has_moe) {
                            wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                                d_ver_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_ver_shortcut_, kD, 1e-5f);
                        }
                        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_lanes_, fl.attn_read, fl.attn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                        if (dense_fmt_ == DenseFormat::IU4 && BM >= 2U && BM <= 4U) {
                            const unsigned tot_r = gdp_heads_ * 772U;
                            const unsigned grid = (tot_r + 7U) / 8U;
                            if (BM == 2U)
                                gguf_nano::matmat_iu4_g64_soa_gdp6_hip_kernel<8, 2><<<grid, 256, 0, stream_>>>(
                                    g.wq.ptr, d_ver_q_, gdp_heads_ * 128U, g.wk.ptr, d_ver_k_, gdp_heads_ * 384U,
                                    g.wv.ptr, d_ver_v_, gdp_heads_ * 192U, g.w_beta.ptr, d_ver_beta_, gdp_heads_ * 3U,
                                    g.w_decay.ptr, d_ver_decay_, gdp_heads_, g.wo_gate.ptr, d_ver_gate_, gdp_g_dim_,
                                    d_ver_x_norm_, kD);
                            else if (BM == 3U)
                                gguf_nano::matmat_iu4_g64_soa_gdp6_hip_kernel<8, 3><<<grid, 256, 0, stream_>>>(
                                    g.wq.ptr, d_ver_q_, gdp_heads_ * 128U, g.wk.ptr, d_ver_k_, gdp_heads_ * 384U,
                                    g.wv.ptr, d_ver_v_, gdp_heads_ * 192U, g.w_beta.ptr, d_ver_beta_, gdp_heads_ * 3U,
                                    g.w_decay.ptr, d_ver_decay_, gdp_heads_, g.wo_gate.ptr, d_ver_gate_, gdp_g_dim_,
                                    d_ver_x_norm_, kD);
                            else
                                gguf_nano::matmat_iu4_g64_soa_gdp6_hip_kernel<8, 4><<<grid, 256, 0, stream_>>>(
                                    g.wq.ptr, d_ver_q_, gdp_heads_ * 128U, g.wk.ptr, d_ver_k_, gdp_heads_ * 384U,
                                    g.wv.ptr, d_ver_v_, gdp_heads_ * 192U, g.w_beta.ptr, d_ver_beta_, gdp_heads_ * 3U,
                                    g.w_decay.ptr, d_ver_decay_, gdp_heads_, g.wo_gate.ptr, d_ver_gate_, gdp_g_dim_,
                                    d_ver_x_norm_, kD);
                        } else {
                            bm_gemv(g.wq, d_ver_x_norm_, d_ver_q_, BM);
                            bm_gemv(g.wk, d_ver_x_norm_, d_ver_k_, BM);
                            bm_gemv(g.wv, d_ver_x_norm_, d_ver_v_, BM);
                            bm_gemv(g.w_beta, d_ver_x_norm_, d_ver_beta_, BM);
                            bm_gemv(g.w_decay, d_ver_x_norm_, d_ver_decay_, BM);
                            bm_gemv(g.wo_gate, d_ver_x_norm_, d_ver_gate_, BM);
                        }
                        scatter_qkv_batch_kernel<<<dim3((gdp_heads_ * 704U + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_q_, d_ver_k_, d_ver_v_, d_ver_qkv_, BM, gdp_heads_);
                        recurrence_batch_kernel<128, 64, 3, 4><<<gdp_heads_, 256, 0, stream_>>>(
                            g.live_memory(gdp_state_), g.live_history(gdp_state_), d_ver_qkv_, g.taps->p,
                            d_ver_beta_, d_ver_decay_, g.a_log->p, g.dt_bias->p,
                            d_ver_gate_, g.o_norm->p, d_ver_y_, BM, -20.0f, 1e-5f, 1e-6f,
                            g.memory->p, g.history->p, gdp_state_);
                        bm_gemv(g.wo, d_ver_y_, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, BM);
                        if (world_ <= 1) {
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.attn_write, d_ver_tmp_, kD, BM);
                            if (fl.has_moe) {
                                auto &m = *fl.moe;
                                wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                                    d_ver_lanes_, fl.ffn_read, fl.ffn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                                bm_gemv(m.down_proj, d_ver_shortcut_, d_ver_z_, BM);
                                bm_gemv(m.gate, d_ver_shortcut_, d_ver_logits_, BM);
                                gguf_nano::route_fast_batch_kernel<<<BM, 32, 0, stream_>>>(
                                    d_ver_logits_, m.router_biases->p, kExperts, kTopK, d_ver_ids_, d_ver_wts_);
                            }
                        }
                    };
                    if (BM >= 2U && BM <= 4U)
                        capture_and_launch(g_ver_pre_[gdp_state_.live][BM - 2U][l], emit_ver_gdp);
                    else
                        emit_ver_gdp();
                    if (world_ > 1) {
                        if (overlap_attn_ar) {
                            const auto attn_ar = decode_ar_start(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD);
                            launch_ver_routed();
                            decode_ar_finish(attn_ar);
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.attn_write, d_ver_tp_tmp_, kD, BM);
                            moe_routed_done = true;
                        } else {
                            if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_ver_tp_tmp_, std::size_t(BM) * kD, nullptr, 0U)) {
                                fallback_host_reduce(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD, []() {}, [&]() {
                                    if (tp_reduce_fn_) tp_reduce_fn_(h_ver_tp_tmp_, std::size_t(BM) * kD);
                                });
                            }
                            auto emit_ver_gdp_post_ar = [&]() {
                                wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                    d_ver_lanes_, fl.attn_write, d_ver_tp_tmp_, kD, BM);
                                if (fl.has_moe) {
                                    auto &m = *fl.moe;
                                    wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                                        d_ver_lanes_, fl.ffn_read, fl.ffn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                                    if (dense_fmt_ == DenseFormat::IU4 && BM >= 2U && BM <= 4U) {
                                        const unsigned tot_r = kLatent + kExperts;
                                        const unsigned grid = (tot_r + 7U) / 8U;
                                        if (BM == 2U)
                                            gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 2><<<grid, 256, 0, stream_>>>(
                                                m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                                        else if (BM == 3U)
                                            gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 3><<<grid, 256, 0, stream_>>>(
                                                m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                                        else
                                            gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 4><<<grid, 256, 0, stream_>>>(
                                                m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                                    } else {
                                        bm_gemv(m.down_proj, d_ver_shortcut_, d_ver_z_, BM);
                                        bm_gemv(m.gate, d_ver_shortcut_, d_ver_logits_, BM);
                                    }
                                    gguf_nano::route_fast_batch_kernel<<<BM, 32, 0, stream_>>>(
                                        d_ver_logits_, m.router_biases->p, kExperts, kTopK, d_ver_ids_, d_ver_wts_);
                                }
                            };
                            if (BM >= 2U && BM <= 4U)
                                capture_and_launch(g_ver_gdp_post_ar_[BM - 2U][l], emit_ver_gdp_post_ar);
                            else
                                emit_ver_gdp_post_ar();
                        }
                    }
                    if (mtp_prof_en_) {
                        gpu::check(hipStreamSynchronize(stream_));
                        mtp_prof_.ver_gdp_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vg0).count();
                    }
                } else {
                    const auto vd0 = mtp_prof_en_ ? (gpu::check(hipStreamSynchronize(stream_)), std::chrono::steady_clock::now())
                                                  : std::chrono::steady_clock::time_point{};
                    if (fl.has_moe) {
                        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_ver_shortcut_, kD, 1e-5f);
                    }
                    wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                        d_ver_lanes_, fl.attn_read, fl.attn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                    auto &d = *fl.dsa;
                    if (dense_fmt_ == DenseFormat::IU4 && BM >= 2U && BM <= 4U) {
                        const unsigned tot_r = 128U + dsa_q_dim_ + 256U + 256U;
                        const unsigned grid = (tot_r + 7U) / 8U;
                        if (BM == 2U)
                            gguf_nano::matmat_iu4_g64_soa_attn4_hip_kernel<8, 2><<<grid, 256, 0, stream_>>>(
                                d.idx_wk.ptr, d_ver_idx_k_, 128U, d.wq.ptr, d_ver_q_, dsa_q_dim_,
                                d.wk.ptr, d_ver_k_, 256U, d.wv.ptr, d_ver_v_, 256U, d_ver_x_norm_, kD);
                        else if (BM == 3U)
                            gguf_nano::matmat_iu4_g64_soa_attn4_hip_kernel<8, 3><<<grid, 256, 0, stream_>>>(
                                d.idx_wk.ptr, d_ver_idx_k_, 128U, d.wq.ptr, d_ver_q_, dsa_q_dim_,
                                d.wk.ptr, d_ver_k_, 256U, d.wv.ptr, d_ver_v_, 256U, d_ver_x_norm_, kD);
                        else
                            gguf_nano::matmat_iu4_g64_soa_attn4_hip_kernel<8, 4><<<grid, 256, 0, stream_>>>(
                                d.idx_wk.ptr, d_ver_idx_k_, 128U, d.wq.ptr, d_ver_q_, dsa_q_dim_,
                                d.wk.ptr, d_ver_k_, 256U, d.wv.ptr, d_ver_v_, 256U, d_ver_x_norm_, kD);
                    } else {
                        bm_gemv(d.idx_wk, d_ver_x_norm_, d_ver_idx_k_, BM);
                        bm_gemv(d.wq, d_ver_x_norm_, d_ver_q_, BM);
                        bm_gemv(d.wk, d_ver_x_norm_, d_ver_k_, BM);
                        bm_gemv(d.wv, d_ver_x_norm_, d_ver_v_, BM);
                    }
                    rms_norm_out_batch_kernel<<<BM, 256, 0, stream_>>>(
                        d_ver_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_ver_idx_k_, 128U, 1e-6f);
                    append_e4m3_batch_kernel<<<dim3(1, BM), 128, 0, stream_>>>(
                        d_ver_idx_k_, d.idx_keys->p, d.idx_scales->p, 128U, d.used, 1U);
                    append_e4m3_batch_kernel<<<dim3(2, BM), 128, 0, stream_>>>(
                        d_ver_k_, d.kv->p, d.kv_scales->p, 256U, d.used, 2U);
                    append_e4m3_batch_kernel<<<dim3(2, BM), 128, 0, stream_>>>(
                        d_ver_v_, d.kv->p + 256U, d.kv_scales->p + 2U, 256U, d.used, 2U);
                    const auto vds0 = mtp_prof_en_ ? (gpu::check(hipStreamSynchronize(stream_)), std::chrono::steady_clock::now())
                                                   : std::chrono::steady_clock::time_point{};
                    if (can_batch_index(d.used, BM)) {
                        if (mtp_prof_en_) {
                            mtp_prof_.dsa_sel_calls += BM;
                            mtp_prof_.dsa_sel_gt2k += BM;
                        }
                        verify_index_batch(d, d, 0U, BM);
                    } else for (unsigned t = 0; t < BM; ++t) {
                        const unsigned n = d.used + t + 1U;
                        const unsigned *sel_ptr = nullptr;
                        unsigned k_sel = n;
                        if (mtp_prof_en_) {
                            mtp_prof_.dsa_sel_calls++;
                            if (n > 2048U) mtp_prof_.dsa_sel_gt2k++;
                        }
                        if (n > 2048U) {
                            const float *xn = d_ver_x_norm_ + size_t(t) * kD;
                            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                                xn, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
                            gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
                            gemv(d.idx_weights, xn, d_idx_w_);
                            round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
                            gpu::index_scores_8x128<128><<<(n + 127U) / 128U, 128, 0, stream_>>>(
                                d.idx_keys->p, d.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n);
                            dsa_topk_batch_kernel<2048U><<<1, 256, 0, stream_>>>(d_scores_, d_idx_ids_, n - 1U, n);
                            sel_ptr = d_idx_ids_;
                            k_sel = 2048U;
                        }
                        launch_dsa_selected_attn(
                            d.kv->p, d.kv_scales->p, sel_ptr,
                            d_ver_q_ + size_t(t) * dsa_q_dim_, d_ver_y_ + size_t(t) * dsa_q_dim_, k_sel, stream_);
                    }
                    if (mtp_prof_en_) {
                        gpu::check(hipStreamSynchronize(stream_));
                        mtp_prof_.ver_dsa_sel_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vds0).count();
                    }
                    d.used += BM;
                    if (world_ > 1) {
                        bm_gemv(d.wo, d_ver_y_, d_ver_tp_tmp_, BM);
                        if (overlap_attn_ar) {
                            const auto attn_ar = decode_ar_start(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD);
                            launch_ver_routed();
                            decode_ar_finish(attn_ar);
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.attn_write, d_ver_tp_tmp_, kD, BM);
                            moe_routed_done = true;
                        } else {
                            if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_ver_tp_tmp_, std::size_t(BM) * kD, nullptr, 0U)) {
                                fallback_host_reduce(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD, []() {}, [&]() {
                                    if (tp_reduce_fn_) tp_reduce_fn_(h_ver_tp_tmp_, std::size_t(BM) * kD);
                                });
                            }
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.attn_write, d_ver_tp_tmp_, kD, BM);
                        }
                    } else {
                        bm_gemv(d.wo, d_ver_y_, d_ver_tmp_, BM);
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_lanes_, fl.attn_write, d_ver_tmp_, kD, BM);
                    }
                    if (mtp_prof_en_) {
                        gpu::check(hipStreamSynchronize(stream_));
                        mtp_prof_.ver_dsa_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vd0).count();
                    }
                }
            }
            if (fl.has_moe || fl.kind == '-') {
                if (!moe_routed_done && !(fl.kind == 'M' && fl.has_moe)) {
                    wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                        d_ver_lanes_, fl.ffn_read, fl.ffn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                }
                if (fl.has_moe) {
                    auto &m = *fl.moe;
                    const unsigned slot = m.slot;
                    const unsigned max_groups = std::min<unsigned>(BM * kTopK, 16U);
                    const auto ve0 = mtp_prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (moe_routed_done) {
                        auto emit_ver_sh = [&]() {
                            wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                                d_ver_lanes_, fl.ffn_read, fl.ffn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                            if (shared_needs_ar()) {
                                float *d_ver_sh_out_fused = d_ver_moe_mixed_ + std::size_t(BM) * kLatent;
                                bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, BM, kClamp);
                                bm_gemv(m.shared_w2, d_ver_sh_act_, d_ver_sh_out_fused, BM);
                            }
                        };
                        if (BM >= 2U && BM <= 4U)
                            capture_and_launch(g_ver_sh_[BM - 2U][l], emit_ver_sh);
                        else
                            emit_ver_sh();
                    } else {
                        auto emit_ver_moe_pre = [&]() {
                            if (fl.kind != 'M') {
                                bm_gemv(m.down_proj, d_ver_shortcut_, d_ver_z_, BM);
                                bm_gemv(m.gate, d_ver_shortcut_, d_ver_logits_, BM);
                                gguf_nano::route_fast_batch_kernel<<<BM, 32, 0, stream_>>>(
                                    d_ver_logits_, m.router_biases->p, kExperts, kTopK, d_ver_ids_, d_ver_wts_);
                            }
                            gpu_group_experts_kernel<<<1, 256, 0, stream_>>>(
                                d_ver_ids_, BM, kTopK, first_expert_, expert_count_, d_ver_groups_, d_ver_grp_n_);
                            if (slot < n_compact_) {
                                compact_slots_[slot]->run_grouped_slots(
                                    d_ver_groups_, d_ver_grp_n_, max_groups,
                                    d_ver_z_, d_ver_moe_act_slots_, d_ver_moe_y_slots_,
                                    kClamp, kRoutedScale, d_ver_wts_, stream_);
                            } else {
                                const auto &pl = *planar_slots_[slot];
                                k_planar_w1_grouped_kernel<4><<<dim3((kHidden + 3U) / 4U, max_groups), 128, 0, stream_>>>(
                                    pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
                                    d_ver_z_, d_ver_moe_act_slots_, kLatent, kHidden, kClamp);
                                verify_planar_w2(pl, BM, max_groups);
                            }
                            reduce_routed_slots_batch_kernel<<<dim3((kLatent + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_moe_y_slots_, d_ver_ids_, first_expert_, expert_count_, kTopK, d_ver_moe_mixed_, kLatent);
                            if (shared_needs_ar()) {
                                float *d_ver_sh_out_fused = d_ver_moe_mixed_ + std::size_t(BM) * kLatent;
                                bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, BM, kClamp);
                                bm_gemv(m.shared_w2, d_ver_sh_act_, d_ver_sh_out_fused, BM);
                            } else if (world_ <= 1) {
                                bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, BM, kClamp);
                                bm_gemv(m.shared_w2, d_ver_sh_act_, d_ver_sh_out_, BM);
                            }
                            if (world_ > 1) {
                                gpu::check(hipMemcpyAsync(h_ver_ids_, d_ver_ids_, std::size_t(BM) * kTopK * sizeof(unsigned),
                                                          hipMemcpyDeviceToHost, stream_));
                            }
                        };
                        if (BM >= 2U && BM <= 4U)
                            capture_and_launch(g_ver_moe_pre_[BM - 2U][slot], emit_ver_moe_pre);
                        else
                            emit_ver_moe_pre();
                    }
                    if (mtp_prof_en_) {
                        gpu::check(hipStreamSynchronize(stream_));
                        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ve0).count();
                        if (slot < n_compact_) { mtp_prof_.ver_comp_s += dt; mtp_prof_.comp_ex++; }
                        else { mtp_prof_.ver_plan_s += dt; mtp_prof_.plan_ex++; }
                    }

                    const auto vx0 = mtp_prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (world_ > 1) {
                        const auto route_span = std::span<const unsigned>(h_ver_ids_, std::size_t(BM) * kTopK);
                        const std::size_t sh_n = shared_needs_ar() ? (std::size_t(BM) * kD) : 0U;
                        float *sh_buf = shared_needs_ar() ? (d_ver_moe_mixed_ + std::size_t(BM) * kLatent) : nullptr;
                        auto launch_rep_sh = [&]() {
                            if (!shared_needs_ar()) {
                                launch_shared_post_sync_bm(m, d_ver_x_norm_, d_ver_sh_act_, d_ver_sh_out_, BM);
                            }
                        };
                        if (!mapped_decode_reduce_pair_with_overlap(
                                route_span, d_ver_moe_mixed_, std::size_t(BM) * kLatent, sh_buf, sh_n, launch_rep_sh)) {
                            fallback_host_reduce(d_ver_moe_mixed_, h_ver_moe_mixed_, std::size_t(BM) * kLatent + sh_n, launch_rep_sh, [&]() {
                                if (tp_moe_sh_reduce_fn_) {
                                    tp_moe_sh_reduce_fn_(route_span, h_ver_moe_mixed_, std::size_t(BM) * kLatent + sh_n);
                                } else {
                                    exchange_batch(route_span, h_ver_moe_mixed_, std::size_t(BM) * kLatent);
                                    if (shared_needs_ar() && tp_reduce_fn_)
                                        tp_reduce_fn_(h_ver_moe_mixed_ + std::size_t(BM) * kLatent, std::size_t(BM) * kD);
                                }
                            });
                        }
                        if (!shared_needs_ar()) {
                            gpu::check(hipStreamWaitEvent(stream_, ev_sh_done_, 0));
                        }
                    }
                    if (mtp_prof_en_) mtp_prof_.ver_ep2_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vx0).count();

                    const float *ver_sh_out_ptr = shared_needs_ar() ? (d_ver_moe_mixed_ + std::size_t(BM) * kLatent) : d_ver_sh_out_;
                    auto emit_ver_post = [&]() {
                        rms_norm_out_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_moe_mixed_, m.routed_norm->p, nullptr, d_ver_moe_out_, kLatent, 1e-5f);
                        bm_gemv(m.up_proj, d_ver_moe_out_, d_ver_moe_up_, BM);
                        vec_add_into_batch_kernel<<<unsigned((std::size_t(BM) * kD + 255U) / 256U), 256, 0, stream_>>>(
                            d_ver_tmp_, d_ver_moe_up_, ver_sh_out_ptr, std::size_t(BM) * kD);
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_lanes_, fl.ffn_write, d_ver_tmp_, kD, BM);
                    };
                    if (BM >= 2U && BM <= 4U)
                        capture_and_launch(g_ver_post_[BM - 2U][slot], emit_ver_post);
                    else
                        emit_ver_post();
                } else {
                    auto &ff = *fl.dense_ffn;
                    auto emit_ver_ffn = [&]() {
                        bm_gemv(ff.w1, d_ver_x_norm_, d_ver_y_, BM, kClamp);
                        bm_gemv(ff.w2, d_ver_y_, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, BM);
                        if (world_ <= 1) {
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.ffn_write, d_ver_tmp_, kD, BM);
                        }
                    };
                    if (BM >= 2U && BM <= 4U)
                        capture_and_launch(g_ver_pre_[0][BM - 2U][l], emit_ver_ffn);
                    else
                        emit_ver_ffn();
                    if (world_ > 1) {
                        if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_ver_tp_tmp_, std::size_t(BM) * kD, nullptr, 0U)) {
                            fallback_host_reduce(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD, []() {}, [&]() {
                                if (tp_reduce_fn_) tp_reduce_fn_(h_ver_tp_tmp_, std::size_t(BM) * kD);
                            });
                        }
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_lanes_, fl.ffn_write, d_ver_tp_tmp_, kD, BM);
                    }
                }
            }
        }

        // Final wide readout for all BM rows
        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
            d_ver_lanes_, final_read_, final_norm_->p, d_ver_hidden_, kD, 1e-5f);

        // Single-pass batched LM head argmax across all BM rows (TP2-sharded when world > 1)
        const auto vlm0 = mtp_prof_en_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        launch_lm_head_batch(d_ver_hidden_, BM, truth.data());
        if (mtp_prof_en_) {
            const auto now = std::chrono::steady_clock::now();
            mtp_prof_.ver_lm_s += std::chrono::duration<double>(now - vlm0).count();
            mtp_prof_.ver_s += std::chrono::duration<double>(now - vt0).count();
        }
        return truth;
    }

    void rollback_verify(unsigned kept, unsigned total, unsigned accepted_idx) {
        if (!kept || kept > total || total > single_verify_bm_ || accepted_idx >= kept)
            throw std::invalid_argument("rollback_verify: invalid kept, total or accepted index");
        gpu::check(hipMemcpyAsync(d_hidden_, d_ver_hidden_ + size_t(accepted_idx) * kD,
                                  kD * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        if (kept < total) {
            // All GDP layers change memory and history together. Hidden row
            // selection above is independent of the retained recurrent prefix.
            gdp_state_.commit(kept, total);
            for (unsigned l = 0; l < 92; ++l) {
                auto &fl = layers_[l];
                if (fl.kind == '*' && fl.dsa)
                    fl.dsa->used = saved_dsa_used_[l] + kept;
            }
        }
    }

  private:
    void require_kv_room(unsigned used, unsigned rows) const {
        if (used > cap_ || rows > cap_ - used)
            throw std::out_of_range("flash_fast: KV cache capacity exceeded");
    }

    void clear_slot_graphs() {
        auto clear = [](auto &graphs) {
            for (auto &arr : graphs)
                for (auto &g : arr)
                    if (g) {
                        (void)hipGraphExecDestroy(g);
                        g = nullptr;
                    }
        };
        clear(g_ms_attn_);
        clear(g_ms_moe_pre_);
        clear(g_ms_moe_post_);
    }

    void release_slot_buffers() {
        auto release = [](float *&p) {
            if (p) (void)hipFree(p);
            p = nullptr;
        };
        release(d_slot_hidden_);
        release(d_slot_mtp_emb_);
        release(d_slot_mtp_eh_);
        release(d_slot_mtp_fused_);
        for (auto &p : d_slot_mtp_h_) release(p);
    }

    void ensure_ver_scratch(unsigned max_bm) {
        if (max_bm <= ver_max_bm_) return;
        if (ver_max_bm_ > 0) {
            auto f = [](auto *&p) { if (p) { (void)hipFree(p); p = nullptr; } };
            f(d_ver_emb_bf16_); f(d_ver_lanes_); f(d_ver_x_norm_); f(d_ver_shortcut_);
            f(d_ver_y_); f(d_ver_tmp_); f(d_ver_q_); f(d_ver_k_); f(d_ver_v_); f(d_ver_qkv_);
            f(d_ver_beta_); f(d_ver_decay_); f(d_ver_gate_); f(d_ver_idx_k_);
            f(d_ver_index_); f(d_ver_idx_ids_); f(d_ver_z_);
            f(d_ver_z_gather_); f(d_ver_logits_); f(d_ver_ids_); f(d_ver_wts_);
            f(d_ver_moe_act_); f(d_ver_moe_act_slots_); f(d_ver_moe_y_slots_);
            f(d_ver_groups_); f(d_ver_grp_n_);
            f(d_ver_moe_out_); f(d_ver_moe_up_); f(d_ver_sh_act_);
            f(d_ver_sh_out_); f(d_ver_hidden_); f(d_ver_tok_idx_); f(d_ver_tok_wts_);
            f(d_ver_lm_val_); f(d_ver_lm_idx_); f(d_ver_best_ids_); f(d_ver_best_vals_);
            if (dev_reduce_bufs_) {
                f(d_ver_moe_mixed_);
                f(d_ver_tp_tmp_);
            }
            if (h_ver_moe_mixed_) { (void)hipHostFree(h_ver_moe_mixed_); h_ver_moe_mixed_ = nullptr; d_ver_moe_mixed_ = nullptr; }
            if (h_ver_tp_tmp_) { (void)hipHostFree(h_ver_tp_tmp_); h_ver_tp_tmp_ = nullptr; d_ver_tp_tmp_ = nullptr; }
            if (h_ver_ids_) { (void)hipHostFree(h_ver_ids_); h_ver_ids_ = nullptr; }
            if (h_ver_wts_) { (void)hipHostFree(h_ver_wts_); h_ver_wts_ = nullptr; }
            for (auto &bank : g_ver_pre_) for (auto &arr : bank) for (auto &g : arr) if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
            for (auto &arr : g_ver_gdp_post_ar_) for (auto &g : arr) if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
            for (auto &arr : g_ver_sh_) for (auto &g : arr) if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
            for (auto &arr : g_ver_moe_pre_) for (auto &g : arr) if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
            for (auto &arr : g_ver_routed_) for (auto &g : arr) if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
            for (auto &arr : g_ver_post_) for (auto &g : arr) if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
        }
        ver_max_bm_ = max_bm;
        const std::size_t B = max_bm;
        gpu::check(hipMalloc(&d_ver_emb_bf16_, B * kD * sizeof(std::uint16_t)));
        gpu::check(hipMalloc(&d_ver_lanes_, B * 3U * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_x_norm_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_shortcut_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_y_, B * tp_dense_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_tmp_, B * std::max(tp_dense_dim_, kD) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_q_, B * std::max(dsa_q_dim_, gdp_heads_ * 128U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_k_, B * gdp_heads_ * 384U * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_v_, B * gdp_heads_ * 192U * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_qkv_, B * (gdp_heads_ * 704U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_beta_, B * (gdp_heads_ * 3U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_decay_, B * gdp_heads_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_gate_, B * gdp_g_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_index_, B * (size_t(cap_) + 2056U) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_idx_ids_, B * 2048U * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_idx_k_, B * 128U * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_z_, B * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_z_gather_, B * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_logits_, B * kExperts * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_ids_, B * kTopK * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_wts_, B * kTopK * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_act_, B * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_act_slots_, B * kTopK * kHidden * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_y_slots_, B * kTopK * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_groups_, B * kTopK * sizeof(ragged_bank::MoeExpertGroup)));
        gpu::check(hipMalloc(&d_ver_grp_n_, sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_moe_out_, B * kLatent * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_moe_up_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_sh_act_, B * tp_sh_dim_ * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_sh_out_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_hidden_, B * kD * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_tok_idx_, B * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_tok_wts_, B * sizeof(float)));
        const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
        gpu::check(hipMalloc(&d_ver_lm_val_, B * size_t(lm_blocks) * sizeof(float)));
        gpu::check(hipMalloc(&d_ver_lm_idx_, B * size_t(lm_blocks) * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_best_ids_, B * sizeof(unsigned)));
        gpu::check(hipMalloc(&d_ver_best_vals_, B * sizeof(float)));
        if (dev_reduce_bufs_) {
            gpu::check(hipMalloc(&d_ver_moe_mixed_, B * (kLatent + kD) * sizeof(float)));
            gpu::check(hipHostMalloc(&h_ver_moe_mixed_, B * (kLatent + kD) * sizeof(float), hipHostMallocDefault));
            gpu::check(hipMalloc(&d_ver_tp_tmp_, B * kD * sizeof(float)));
            gpu::check(hipHostMalloc(&h_ver_tp_tmp_, B * kD * sizeof(float), hipHostMallocDefault));
        } else {
            gpu::check(hipHostMalloc(&h_ver_moe_mixed_, B * (kLatent + kD) * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ver_moe_mixed_), h_ver_moe_mixed_, 0));
            gpu::check(hipHostMalloc(&h_ver_tp_tmp_, B * kD * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
            gpu::check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ver_tp_tmp_), h_ver_tp_tmp_, 0));
        }
        gpu::check(hipHostMalloc(&h_ver_ids_, B * kTopK * sizeof(unsigned), hipHostMallocMapped | hipHostMallocCoherent));
        gpu::check(hipHostMalloc(&h_ver_wts_, B * kTopK * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
    }

  public:
    void init_multislot(unsigned C, unsigned per_slot_bm, bool with_mtp) {
        if (C != 2U && C != 4U && C != 8U && C != 16U)
            throw std::invalid_argument("init_multislot: C must be 2, 4, 8, or 16");
        if (!per_slot_bm || per_slot_bm > max_supported_bm() / C)
            throw std::invalid_argument("init_multislot: invalid per-slot width");
        if (with_mtp && (!mtp_ || !mtp_->dsa))
            throw std::invalid_argument("init_multislot: MTP unavailable");
        const unsigned max_bm = C * per_slot_bm;
        // A graph captures the slot layout and GDP addresses, even at unchanged BM.
        if (slot_count_) gpu::check(hipStreamSynchronize(stream_));
        slot_count_ = slot_rows_ = 0;
        clear_slot_graphs();
        release_slot_buffers();
        if (!with_mtp && mtp_ && mtp_->dsa) mtp_->dsa->slots.clear();
        ensure_ver_scratch(max_bm);
        gpu::check(hipMalloc(&d_slot_hidden_, std::size_t(C) * kD * sizeof(float)));
        if (with_mtp) {
            gpu::check(hipMalloc(&d_slot_mtp_emb_, std::size_t(C) * kD * sizeof(float)));
            gpu::check(hipMalloc(&d_slot_mtp_eh_, std::size_t(C) * 2U * kD * sizeof(float)));
            gpu::check(hipMalloc(&d_slot_mtp_fused_, std::size_t(C) * kD * sizeof(float)));
            for (int s = 0; s < 2; ++s)
                gpu::check(hipMalloc(&d_slot_mtp_h_[s], std::size_t(C) * kD * sizeof(float)));
        }
        const std::size_t mem_n = std::size_t(gdp_heads_) * 128U * 64U;
        const std::size_t hist_n = std::size_t(gdp_heads_) * 704U * 4U;
        std::size_t alloc_bytes = 0;
        for (unsigned l = 0; l < 92; ++l) {
            auto &fl = layers_[l];
            if (fl.kind == 'M' && fl.gdp) {
                fl.gdp->slot_mem = std::make_unique<gpu::Buffer<float>>(std::size_t(C) * mem_n);
                fl.gdp->slot_hist = std::make_unique<gpu::Buffer<float>>(std::size_t(C) * hist_n);
                alloc_bytes += std::size_t(C) * (mem_n + hist_n) * sizeof(float);
                fl.gdp->slot_snap_mem.reset();
                fl.gdp->slot_snap_hist.reset();
                if (per_slot_bm > 1U) {
                    fl.gdp->slot_snap_mem = std::make_unique<gpu::Buffer<float>>(std::size_t(max_bm) * mem_n);
                    fl.gdp->slot_snap_hist = std::make_unique<gpu::Buffer<float>>(std::size_t(max_bm) * hist_n);
                    alloc_bytes += std::size_t(max_bm) * (mem_n + hist_n) * sizeof(float);
                }
            } else if (fl.kind == '*' && fl.dsa) {
                fl.dsa->slots.resize(C);
                for (unsigned c = 0; c < C; ++c) {
                    auto &skv = fl.dsa->slots[c];
                    skv.kv = std::make_unique<gpu::Buffer<std::uint8_t>>(std::size_t(cap_) * 2U * 256U);
                    skv.kv_scales = std::make_unique<gpu::Buffer<float>>(std::size_t(cap_) * 2U * 2U);
                    skv.idx_keys = std::make_unique<gpu::Buffer<std::uint8_t>>(std::size_t(cap_) * 128U);
                    skv.idx_scales = std::make_unique<gpu::Buffer<float>>(std::size_t(cap_));
                    skv.used = 0;
                    alloc_bytes += std::size_t(cap_) * (512U + 16U + 128U + 4U);
                }
            }
        }
        if (with_mtp && mtp_ && mtp_->dsa) {
            mtp_->dsa->slots.resize(C);
            for (unsigned c = 0; c < C; ++c) {
                auto &skv = mtp_->dsa->slots[c];
                skv.kv = std::make_unique<gpu::Buffer<std::uint8_t>>(std::size_t(cap_) * 2U * 256U);
                skv.kv_scales = std::make_unique<gpu::Buffer<float>>(std::size_t(cap_) * 2U * 2U);
                skv.idx_keys = std::make_unique<gpu::Buffer<std::uint8_t>>(std::size_t(cap_) * 128U);
                skv.idx_scales = std::make_unique<gpu::Buffer<float>>(std::size_t(cap_));
                skv.used = 0;
                alloc_bytes += std::size_t(cap_) * (512U + 16U + 128U + 4U);
            }
        }
        slot_count_ = C;
        slot_rows_ = per_slot_bm;
        std::fprintf(stderr, "flash-fast rank %u/%u: multislot C=%u (per_slot_bm=%u, max_bm=%u, mtp=%d) allocated %.3f GiB\n",
                     rank_, world_, C, per_slot_bm, max_bm, with_mtp ? 1 : 0,
                     double(alloc_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    void copy_single_state_to_slot(unsigned c) {
        if (c >= slot_count_) throw std::out_of_range("copy_single_state_to_slot: invalid slot");
        const std::size_t mem_n = std::size_t(gdp_heads_) * 128U * 64U;
        const std::size_t hist_n = std::size_t(gdp_heads_) * 704U * 4U;
        gpu::check(hipMemcpyAsync(d_slot_hidden_ + std::size_t(c) * kD, d_hidden_,
                                  kD * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        for (unsigned l = 0; l < 92; ++l) {
            auto &fl = layers_[l];
            if (fl.kind == 'M' && fl.gdp) {
                gpu::check(hipMemcpyAsync(fl.gdp->slot_mem->p + std::size_t(c) * mem_n, fl.gdp->live_memory(gdp_state_),
                                          mem_n * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                gpu::check(hipMemcpyAsync(fl.gdp->slot_hist->p + std::size_t(c) * hist_n, fl.gdp->live_history(gdp_state_),
                                          hist_n * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            } else if (fl.kind == '*' && fl.dsa) {
                const unsigned u = fl.dsa->used;
                auto &skv = fl.dsa->slots[c];
                skv.used = u;
                if (u > 0) {
                    gpu::check(hipMemcpyAsync(skv.kv->p, fl.dsa->kv->p,
                                              std::size_t(u) * 2U * 256U, hipMemcpyDeviceToDevice, stream_));
                    gpu::check(hipMemcpyAsync(skv.kv_scales->p, fl.dsa->kv_scales->p,
                                              std::size_t(u) * 4U * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                    gpu::check(hipMemcpyAsync(skv.idx_keys->p, fl.dsa->idx_keys->p,
                                              std::size_t(u) * 128U, hipMemcpyDeviceToDevice, stream_));
                    gpu::check(hipMemcpyAsync(skv.idx_scales->p, fl.dsa->idx_scales->p,
                                              std::size_t(u) * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                }
            }
        }
        if (mtp_ && mtp_->dsa && c < mtp_->dsa->slots.size()) {
            const unsigned u = mtp_->dsa->used;
            auto &skv = mtp_->dsa->slots[c];
            skv.used = u;
            if (u > 0) {
                gpu::check(hipMemcpyAsync(skv.kv->p, mtp_->dsa->kv->p,
                                          std::size_t(u) * 2U * 256U, hipMemcpyDeviceToDevice, stream_));
                gpu::check(hipMemcpyAsync(skv.kv_scales->p, mtp_->dsa->kv_scales->p,
                                          std::size_t(u) * 4U * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                gpu::check(hipMemcpyAsync(skv.idx_keys->p, mtp_->dsa->idx_keys->p,
                                          std::size_t(u) * 128U, hipMemcpyDeviceToDevice, stream_));
                gpu::check(hipMemcpyAsync(skv.idx_scales->p, mtp_->dsa->idx_scales->p,
                                          std::size_t(u) * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            }
        }
        gpu::check(hipStreamSynchronize(stream_));
    }

    void copy_single_state_to_slots(unsigned C) {
        for (unsigned c = 0; c < C; ++c) copy_single_state_to_slot(c);
    }

    const float *slot_hidden_ptr() const { return d_slot_hidden_; }
    float *slot_mtp_h_ptr(unsigned step) const { return d_slot_mtp_h_[step]; }
    unsigned slot_mtp_used(unsigned c) const {
        return (mtp_ && mtp_->dsa && c < mtp_->dsa->slots.size()) ? mtp_->dsa->slots[c].used : 0U;
    }
    void set_slot_mtp_used(unsigned c, unsigned u) {
        if (mtp_ && mtp_->dsa && c < mtp_->dsa->slots.size()) mtp_->dsa->slots[c].used = u;
    }

    void launch_lm_head_batch(const float *hidden_ptr, unsigned BM, unsigned *out_ids) {
        const unsigned lm_blocks = (head_rows_ + 3U) / 4U;
        if (BM <= ver_max_bm_ && try_screen(hidden_ptr, BM, out_ids)) return;
        if (output_head_.fmt == DenseFormat::IU4 && BM <= ver_max_bm_ &&
            (BM == 2U || BM == 3U || BM == 4U || BM == 6U || BM == 8U || BM == 16U)) {
            if (BM == 2U)
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 2><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr, d_ver_lm_val_, d_ver_lm_idx_, kD, head_rows_);
            else if (BM == 3U)
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 3><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr, d_ver_lm_val_, d_ver_lm_idx_, kD, head_rows_);
            else if (BM == 4U)
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 4><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr, d_ver_lm_val_, d_ver_lm_idx_, kD, head_rows_);
            else if (BM == 6U)
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 6><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr, d_ver_lm_val_, d_ver_lm_idx_, kD, head_rows_);
            else if (BM == 8U)
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 8><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr, d_ver_lm_val_, d_ver_lm_idx_, kD, head_rows_);
            else { // BM == 16U: 2x BM=8 launches into [0..7] and [8..15], 1 reduce + 1 sync
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 8><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr, d_ver_lm_val_, d_ver_lm_idx_, kD, head_rows_);
                lm_head_argmax_iu4_g64_soa_batch_kernel<4, 8><<<lm_blocks, 128, 0, stream_>>>(
                    output_head_.ptr, hidden_ptr + std::size_t(8U) * kD,
                    d_ver_lm_val_ + std::size_t(8U) * lm_blocks,
                    d_ver_lm_idx_ + std::size_t(8U) * lm_blocks,
                    kD, head_rows_);
            }
            argmax_reduce_final_batch_kernel<<<BM, 256, 0, stream_>>>(
                d_ver_lm_val_, d_ver_lm_idx_, lm_blocks, d_ver_best_ids_, d_ver_best_vals_, head_row_off_);
            std::array<float, 16> tvals{};
            gpu::check(hipMemcpyAsync(out_ids, d_ver_best_ids_, BM * sizeof(unsigned),
                                      hipMemcpyDeviceToHost, stream_));
            if (world_ > 1 && argmax_reduce_fn_)
                gpu::check(hipMemcpyAsync(tvals.data(), d_ver_best_vals_, BM * sizeof(float),
                                          hipMemcpyDeviceToHost, stream_));
            gpu::check(hipStreamSynchronize(stream_));
            if (world_ > 1 && argmax_reduce_fn_) argmax_reduce_fn_(out_ids, tvals.data(), BM);
        } else {
            for (unsigned t = 0; t < BM; ++t)
                out_ids[t] = select_from(hidden_ptr + std::size_t(t) * kD, false);
        }
    }

    template <class ExchangeBatchFn>
    void draft_slots_batch(unsigned C, const float *h_prev_slots, std::span<const unsigned> token_ids,
                           float *h_out_slots, unsigned *out_drafts, ExchangeBatchFn &&exchange_batch) {
        if (!C || C != slot_count_ || token_ids.size() != C || !d_slot_mtp_emb_)
            throw std::invalid_argument("draft_slots_batch: invalid slot configuration");
        const auto dp0 = std::chrono::steady_clock::now();
        auto &mtp = *mtp_;
        auto &d = *mtp.dsa;
        auto &m = *mtp.moe;
        std::vector<std::uint16_t> emb_host(std::size_t(C) * kD);
        for (unsigned c = 0; c < C; ++c) {
            weight::Slice row_slice;
            auto st = weight::subslice(emb_slice_, {size_t(token_ids[c]) * kD * 2U, kD * 2U}, row_slice);
            if (!st) throw std::runtime_error(st.detail);
            weight::check_read(weight::read_slice(row_slice,
                std::as_writable_bytes(std::span(emb_host.data() + size_t(c) * kD, kD))));
        }
        gpu::check(hipMemcpyAsync(d_ver_emb_bf16_, emb_host.data(), emb_host.size() * 2U,
                                  hipMemcpyHostToDevice, stream_));
        for (unsigned c = 0; c < C; ++c) {
            bf16_to_f32_row_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(
                d_ver_emb_bf16_ + std::size_t(c) * kD, d_slot_mtp_emb_ + std::size_t(c) * kD, kD);
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                d_slot_mtp_emb_ + std::size_t(c) * kD, mtp.norm_e->p, nullptr,
                d_slot_mtp_eh_ + std::size_t(c) * 2U * kD, kD, 1e-5f);
            rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                h_prev_slots + std::size_t(c) * kD, mtp.norm_h->p, nullptr,
                d_slot_mtp_eh_ + std::size_t(c) * 2U * kD + kD, kD, 1e-5f);
        }
        bm_gemv(mtp.eh_linear, d_slot_mtp_eh_, d_slot_mtp_fused_, C);
        rms_norm_out_batch_kernel<<<C, 256, 0, stream_>>>(
            d_slot_mtp_fused_, mtp.attn_norm->p, nullptr, d_ver_x_norm_, kD, 1e-5f);

        bm_gemv(d.idx_wk, d_ver_x_norm_, d_ver_idx_k_, C);
        rms_norm_out_batch_kernel<<<C, 256, 0, stream_>>>(
            d_ver_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_ver_idx_k_, 128U, 1e-6f);
        bm_gemv(d.wq, d_ver_x_norm_, d_ver_q_, C);
        bm_gemv(d.wk, d_ver_x_norm_, d_ver_k_, C);
        bm_gemv(d.wv, d_ver_x_norm_, d_ver_v_, C);
        for (unsigned c = 0; c < C; ++c) {
            auto &skv = d.slots[c];
            if (skv.used >= cap_)
                throw std::out_of_range("draft_slots_batch: MTP KV cache capacity exceeded");
            append_e4m3_kernel<<<1, 128, 0, stream_>>>(
                d_ver_idx_k_ + std::size_t(c) * 128U,
                skv.idx_keys->p + std::size_t(skv.used) * 128U, skv.idx_scales->p + skv.used, 128U);
            append_e4m3_kernel<<<2, 128, 0, stream_>>>(
                d_ver_k_ + std::size_t(c) * 256U,
                skv.kv->p + std::size_t(skv.used * 2U) * 256U, skv.kv_scales->p + std::size_t(skv.used * 2U) * 2U, 256U);
            append_e4m3_kernel<<<2, 128, 0, stream_>>>(
                d_ver_v_ + std::size_t(c) * 256U,
                skv.kv->p + std::size_t(skv.used * 2U + 1U) * 256U, skv.kv_scales->p + std::size_t(skv.used * 2U + 1U) * 2U, 256U);
            const unsigned n = skv.used + 1U;
            const unsigned *sel_ptr = nullptr;
            unsigned k_sel = n;
            if (n > 2048U) {
                const float *xn = d_ver_x_norm_ + std::size_t(c) * kD;
                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                    xn, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
                gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
                gemv(d.idx_weights, xn, d_idx_w_);
                round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
                gpu::index_scores_8x128<128><<<(n + 127U) / 128U, 128, 0, stream_>>>(
                    skv.idx_keys->p, skv.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n);
                dsa_topk_batch_kernel<2048U><<<1, 256, 0, stream_>>>(d_scores_, d_idx_ids_, n - 1U, n);
                sel_ptr = d_idx_ids_;
                k_sel = 2048U;
            }
            launch_dsa_selected_attn(
                skv.kv->p, skv.kv_scales->p, sel_ptr,
                d_ver_q_ + std::size_t(c) * dsa_q_dim_, d_ver_y_ + std::size_t(c) * dsa_q_dim_, k_sel, stream_);
            skv.used = n;
        }
        if (world_ > 1) {
            bm_gemv(d.wo, d_ver_y_, d_ver_tp_tmp_, C);
            if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_ver_tp_tmp_, std::size_t(C) * kD, nullptr, 0U)) {
                fallback_host_reduce(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(C) * kD, []() {}, [&]() {
                    if (tp_reduce_fn_) tp_reduce_fn_(h_ver_tp_tmp_, std::size_t(C) * kD);
                });
            }
            vec_add_kernel<<<unsigned((std::size_t(C) * kD + 255U) / 256U), 256, 0, stream_>>>(
                d_slot_mtp_fused_, d_ver_tp_tmp_, unsigned(std::size_t(C) * kD));
        } else {
            bm_gemv(d.wo, d_ver_y_, d_ver_tmp_, C);
            vec_add_kernel<<<unsigned((std::size_t(C) * kD + 255U) / 256U), 256, 0, stream_>>>(
                d_slot_mtp_fused_, d_ver_tmp_, unsigned(std::size_t(C) * kD));
        }

        const auto &pl = *mtp.experts;
        const unsigned max_groups = std::min<unsigned>(C * kTopK, 16U);
        rms_norm_out_batch_kernel<<<C, 256, 0, stream_>>>(
            d_slot_mtp_fused_, mtp.ffn_norm->p, nullptr, d_ver_x_norm_, kD, 1e-5f);
        bm_gemv(m.down_proj, d_ver_x_norm_, d_ver_z_, C);
        bm_gemv(m.gate, d_ver_x_norm_, d_ver_logits_, C);
        gguf_nano::route_fast_batch_kernel<<<C, 32, 0, stream_>>>(
            d_ver_logits_, m.router_biases->p, kExperts, kTopK, d_ver_ids_, d_ver_wts_);
        gpu_group_experts_kernel<<<1, 256, 0, stream_>>>(
            d_ver_ids_, C, kTopK, first_expert_, expert_count_, d_ver_groups_, d_ver_grp_n_);
        k_planar_w1_grouped_kernel<4><<<dim3((kHidden + 3U) / 4U, max_groups), 128, 0, stream_>>>(
            pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
            d_ver_z_, d_ver_moe_act_slots_, kLatent, kHidden, kClamp);
        k_planar_w2_grouped_kernel<4><<<dim3((kLatent + 3U) / 4U, max_groups), 128, 0, stream_>>>(
            pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
            d_ver_moe_act_slots_, d_ver_moe_y_slots_, kHidden, kLatent, kRoutedScale, d_ver_wts_);
        reduce_routed_slots_batch_kernel<<<dim3((kLatent + 255U) / 256U, C), 256, 0, stream_>>>(
            d_ver_moe_y_slots_, d_ver_ids_, first_expert_, expert_count_, kTopK, d_ver_moe_mixed_, kLatent);
        if (world_ > 1) {
            if (shared_needs_ar()) {
                float *d_sh_fused = d_ver_moe_mixed_ + std::size_t(C) * kLatent;
                bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, C, kClamp);
                bm_gemv(m.shared_w2, d_ver_sh_act_, d_sh_fused, C);
            }
            gpu::check(hipMemcpyAsync(h_ver_ids_, d_ver_ids_, std::size_t(C) * kTopK * sizeof(unsigned),
                                      hipMemcpyDeviceToHost, stream_));
            const auto route_span = std::span<const unsigned>(h_ver_ids_, std::size_t(C) * kTopK);
            const std::size_t sh_n = shared_needs_ar() ? (std::size_t(C) * kD) : 0U;
            float *sh_buf = shared_needs_ar() ? (d_ver_moe_mixed_ + std::size_t(C) * kLatent) : nullptr;
            auto launch_rep_sh = [&]() {
                if (!shared_needs_ar()) {
                    launch_shared_post_sync_bm(m, d_ver_x_norm_, d_ver_sh_act_, d_ver_sh_out_, C);
                }
            };
            if (!mapped_decode_reduce_pair_with_overlap(
                    route_span, d_ver_moe_mixed_, std::size_t(C) * kLatent, sh_buf, sh_n, launch_rep_sh)) {
                fallback_host_reduce(d_ver_moe_mixed_, h_ver_moe_mixed_, std::size_t(C) * kLatent + sh_n, launch_rep_sh, [&]() {
                    if (tp_moe_sh_reduce_fn_) {
                        tp_moe_sh_reduce_fn_(route_span, h_ver_moe_mixed_, std::size_t(C) * kLatent + sh_n);
                    } else {
                        exchange_batch(route_span, h_ver_moe_mixed_, std::size_t(C) * kLatent);
                        if (shared_needs_ar() && tp_reduce_fn_)
                            tp_reduce_fn_(h_ver_moe_mixed_ + std::size_t(C) * kLatent, std::size_t(C) * kD);
                    }
                });
            }
            if (!shared_needs_ar()) {
                gpu::check(hipStreamWaitEvent(stream_, ev_sh_done_, 0));
            }
        } else {
            bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, C, kClamp);
            bm_gemv(m.shared_w2, d_ver_sh_act_, d_ver_sh_out_, C);
        }
        const float *sh_ptr = shared_needs_ar() ? (d_ver_moe_mixed_ + std::size_t(C) * kLatent) : d_ver_sh_out_;
        rms_norm_out_batch_kernel<<<C, 256, 0, stream_>>>(
            d_ver_moe_mixed_, m.routed_norm->p, nullptr, d_ver_moe_out_, kLatent, 1e-5f);
        bm_gemv(m.up_proj, d_ver_moe_out_, d_ver_moe_up_, C);
        vec_add_into_batch_kernel<<<unsigned((std::size_t(C) * kD + 255U) / 256U), 256, 0, stream_>>>(
            d_ver_tmp_, d_ver_moe_up_, sh_ptr, std::size_t(C) * kD);
        vec_add_kernel<<<unsigned((std::size_t(C) * kD + 255U) / 256U), 256, 0, stream_>>>(
            d_slot_mtp_fused_, d_ver_tmp_, unsigned(std::size_t(C) * kD));
        rms_norm_out_batch_kernel<<<C, 256, 0, stream_>>>(
            d_slot_mtp_fused_, mtp.norm_out->p, nullptr, h_out_slots, kD, 1e-5f);
        launch_lm_head_batch(h_out_slots, C, out_drafts);
        if (prof_en_) {
            const double ds = std::chrono::duration<double>(std::chrono::steady_clock::now() - dp0).count();
            std::fprintf(stderr, "ms-draft(C=%u): %.3f ms\n", C, ds * 1000.0);
        }
    }

    template <class ExchangeBatchFn>
    std::array<unsigned, 16> forward_slots_batch(unsigned C, unsigned per_slot_bm,
                                                std::span<const unsigned> tokens,
                                                ExchangeBatchFn &&exchange_batch) {
        if (!C || C != slot_count_ || per_slot_bm != slot_rows_)
            throw std::invalid_argument("forward_slots_batch: invalid slot geometry");
        const unsigned BM = C * per_slot_bm;
        if (tokens.size() != BM || BM == 0 || BM > ver_max_bm_)
            throw std::invalid_argument("forward_slots_batch: invalid BM");
        double t_gdp = 0, t_dsa = 0, t_tp_ar = 0, t_exp_c = 0, t_exp_p = 0, t_ep2 = 0, t_post = 0, t_ffn = 0, t_lm = 0;
        const auto mclk = []() { return std::chrono::steady_clock::now(); };
        const auto mdiff = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };
        const auto wall0 = mclk();

        // Save per-slot DSA cursors for rollback
        for (unsigned l = 0; l < 92; ++l)
            if (layers_[l].kind == '*' && layers_[l].dsa)
                for (unsigned c = 0; c < C; ++c)
                    saved_slot_dsa_used_[l][c] = layers_[l].dsa->slots[c].used;

        // 1. Fetch BM embedding rows -> d_ver_lanes_
        std::vector<std::uint16_t> emb_host(std::size_t(BM) * kD);
        for (unsigned t = 0; t < BM; ++t) {
            weight::Slice row_slice;
            auto st = weight::subslice(emb_slice_, {size_t(tokens[t]) * kD * 2U, kD * 2U}, row_slice);
            if (!st) throw std::runtime_error(st.detail);
            weight::check_read(weight::read_slice(row_slice,
                std::as_writable_bytes(std::span(emb_host.data() + size_t(t) * kD, kD))));
        }
        gpu::check(hipMemcpyAsync(d_ver_emb_bf16_, emb_host.data(), emb_host.size() * 2U,
                                  hipMemcpyHostToDevice, stream_));
        init_lanes_from_bf16_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
            d_ver_emb_bf16_, d_ver_lanes_, kD, BM);

        const int bms = ms_bm_slot(BM);
        const unsigned max_groups = std::min<unsigned>(BM * kTopK, 16U);

        for (unsigned l = 0; l < 92; ++l) {
            if (pattern_[l] == 'E') continue;
            DecodeArState pending_ar{};
            auto &fl = layers_[l];
            if (fl.kind == 'M' || fl.kind == '*') {
                if (fl.kind == 'M') {
                    const auto ta0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    auto &g = *fl.gdp;
                    auto emit_gdp_attn = [&]() {
                        if (fl.has_moe) {
                            wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                                d_ver_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_ver_shortcut_, kD, 1e-5f);
                        }
                        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_lanes_, fl.attn_read, fl.attn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                        const bool fused = dense_fmt_ == DenseFormat::IU4 &&
                            dispatch_flash_tiles(BM, [&]<int N>(ProjectionTile tile) {
                                const unsigned grid = (gdp_heads_ * 772U + 7U) / 8U;
                                gguf_nano::matmat_iu4_g64_soa_gdp6_hip_kernel<8, N><<<grid, 256, 0, stream_>>>(
                                    g.wq.ptr, tile.at(d_ver_q_, g.wq.rows), g.wq.rows,
                                    g.wk.ptr, tile.at(d_ver_k_, g.wk.rows), g.wk.rows,
                                    g.wv.ptr, tile.at(d_ver_v_, g.wv.rows), g.wv.rows,
                                    g.w_beta.ptr, tile.at(d_ver_beta_, g.w_beta.rows), g.w_beta.rows,
                                    g.w_decay.ptr, tile.at(d_ver_decay_, g.w_decay.rows), g.w_decay.rows,
                                    g.wo_gate.ptr, tile.at(d_ver_gate_, g.wo_gate.rows), g.wo_gate.rows,
                                    tile.at(d_ver_x_norm_, kD), kD);
                            });
                        if (!fused) {
                            bm_gemv(g.wq, d_ver_x_norm_, d_ver_q_, BM);
                            bm_gemv(g.wk, d_ver_x_norm_, d_ver_k_, BM);
                            bm_gemv(g.wv, d_ver_x_norm_, d_ver_v_, BM);
                            bm_gemv(g.w_beta, d_ver_x_norm_, d_ver_beta_, BM);
                            bm_gemv(g.w_decay, d_ver_x_norm_, d_ver_decay_, BM);
                            bm_gemv(g.wo_gate, d_ver_x_norm_, d_ver_gate_, BM);
                        }
                        scatter_qkv_batch_kernel<<<dim3((gdp_heads_ * 704U + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_q_, d_ver_k_, d_ver_v_, d_ver_qkv_, BM, gdp_heads_);
                        recurrence_batch_kernel<128, 64, 3, 4><<<dim3(gdp_heads_, C), 256, 0, stream_>>>(
                            g.slot_mem->p, g.slot_hist->p, d_ver_qkv_, g.taps->p,
                            d_ver_beta_, d_ver_decay_, g.a_log->p, g.dt_bias->p,
                            d_ver_gate_, g.o_norm->p, d_ver_y_, per_slot_bm, -20.0f, 1e-5f, 1e-6f,
                            per_slot_bm > 1U ? g.slot_snap_mem->p : nullptr,
                            per_slot_bm > 1U ? g.slot_snap_hist->p : nullptr);
                        bm_gemv(g.wo, d_ver_y_, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, BM);
                    };
                    if (bms >= 0)
                        capture_and_launch(g_ms_attn_[bms][l], emit_gdp_attn);
                    else
                        emit_gdp_attn();
                    if (prof_en_) { gpu::check(hipStreamSynchronize(stream_)); t_gdp += mdiff(ta0, mclk()); }
                } else {
                    const auto ta0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    auto &d = *fl.dsa;
                    if (fl.has_moe) {
                        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_lanes_, fl.moe->shortcut_read, fl.moe->shortcut_norm->p, d_ver_shortcut_, kD, 1e-5f);
                    }
                    wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                        d_ver_lanes_, fl.attn_read, fl.attn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                    const bool fused = dense_fmt_ == DenseFormat::IU4 &&
                        dispatch_flash_tiles(BM, [&]<int N>(ProjectionTile tile) {
                            const unsigned grid = (128U + dsa_q_dim_ + 512U + 7U) / 8U;
                            gguf_nano::matmat_iu4_g64_soa_attn4_hip_kernel<8, N><<<grid, 256, 0, stream_>>>(
                                d.idx_wk.ptr, tile.at(d_ver_idx_k_, d.idx_wk.rows), d.idx_wk.rows,
                                d.wq.ptr, tile.at(d_ver_q_, d.wq.rows), d.wq.rows,
                                d.wk.ptr, tile.at(d_ver_k_, d.wk.rows), d.wk.rows,
                                d.wv.ptr, tile.at(d_ver_v_, d.wv.rows), d.wv.rows,
                                tile.at(d_ver_x_norm_, kD), kD);
                        });
                    if (!fused) {
                        bm_gemv(d.idx_wk, d_ver_x_norm_, d_ver_idx_k_, BM);
                        bm_gemv(d.wq, d_ver_x_norm_, d_ver_q_, BM);
                        bm_gemv(d.wk, d_ver_x_norm_, d_ver_k_, BM);
                        bm_gemv(d.wv, d_ver_x_norm_, d_ver_v_, BM);
                    }
                    rms_norm_out_batch_kernel<<<BM, 256, 0, stream_>>>(
                        d_ver_idx_k_, d.idx_k_norm_w->p, d.idx_k_norm_b->p, d_ver_idx_k_, 128U, 1e-6f);
                    // Plan only. Keep the qualified per-slot projections until device parity.
                    const auto slots = strix::exec::plan_dsa_slots(
                        d.slots, per_slot_bm, cap_, 2048U, 4U, batch_idx_en_ &&
                        (dsa_q_heads_ == 16U || dsa_q_heads_ == 32U));
                    if (!slots.valid() || d.slots.size() != C)
                        throw std::out_of_range("forward_slots_batch: invalid DSA slots or KV capacity exceeded");
                    for (unsigned c = 0; c < C; ++c) {
                        auto &skv = d.slots[c];
                        const unsigned base_row = slots.row(c, 0U);
                        const unsigned first_selected = slots.projection_rows ? 0U : slots.first_selected(skv.used);
                        append_e4m3_batch_kernel<<<dim3(1, per_slot_bm), 128, 0, stream_>>>(
                            d_ver_idx_k_ + std::size_t(base_row) * 128U,
                            skv.idx_keys->p, skv.idx_scales->p, 128U, skv.used, 1U);
                        append_e4m3_batch_kernel<<<dim3(2, per_slot_bm), 128, 0, stream_>>>(
                            d_ver_k_ + std::size_t(base_row) * 256U,
                            skv.kv->p, skv.kv_scales->p, 256U, skv.used, 2U);
                        append_e4m3_batch_kernel<<<dim3(2, per_slot_bm), 128, 0, stream_>>>(
                            d_ver_v_ + std::size_t(base_row) * 256U,
                            skv.kv->p + 256U, skv.kv_scales->p + 2U, 256U, skv.used, 2U);
                        if (can_batch_index(skv.used, per_slot_bm)) {
                            verify_index_batch(d, skv, base_row, per_slot_bm);
                        } else for (unsigned t = 0; t < per_slot_bm; ++t) {
                            const unsigned n = skv.used + t + 1U;
                            const unsigned *sel_ptr = nullptr;
                            unsigned k_sel = n;
                            const unsigned row = base_row + t;
                            if (t >= first_selected) {
                                const float *xn = d_ver_x_norm_ + std::size_t(row) * kD;
                                rms_norm_out_kernel<<<1, 256, 0, stream_>>>(
                                    xn, d.idx_q_norm_w->p, d.idx_q_norm_b->p, d_tmp_, kD, 1e-6f);
                                gemv(d.idx_wq_b, d_tmp_, d_idx_q_);
                                gemv(d.idx_weights, xn, d_idx_w_);
                                round_iq_e4m3_kernel<<<8, 128, 0, stream_>>>(d_idx_q_, d_idx_qr_, 128U, 8U);
                                gpu::index_scores_8x128<128><<<(n + 127U) / 128U, 128, 0, stream_>>>(
                                    skv.idx_keys->p, skv.idx_scales->p, d_idx_qr_, d_idx_w_, d_scores_, n);
                                dsa_topk_batch_kernel<2048U><<<1, 256, 0, stream_>>>(
                                    d_scores_, d_idx_ids_, skv.used + t, n);
                                sel_ptr = d_idx_ids_;
                                k_sel = 2048U;
                            }
                            launch_dsa_selected_attn(
                                skv.kv->p, skv.kv_scales->p, sel_ptr,
                                d_ver_q_ + std::size_t(row) * dsa_q_dim_,
                                d_ver_y_ + std::size_t(row) * dsa_q_dim_, k_sel, stream_);
                        }
                        skv.used += per_slot_bm;
                    }
                    bm_gemv(d.wo, d_ver_y_, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, BM);
                    if (prof_en_) { gpu::check(hipStreamSynchronize(stream_)); t_dsa += mdiff(ta0, mclk()); }
                }
                if (can_overlap_decode(decode_ar_overlap_en_, world_, stream_comm_ != nullptr, fl.kind, fl.has_moe)) {
                    pending_ar = decode_ar_start(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD);
                } else if (world_ > 1) {
                    const auto tx0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_ver_tp_tmp_, std::size_t(BM) * kD, nullptr, 0U)) {
                        fallback_host_reduce(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD, []() {}, [&]() {
                            if (tp_reduce_fn_) tp_reduce_fn_(h_ver_tp_tmp_, std::size_t(BM) * kD);
                        });
                    }
                    if (prof_en_) t_tp_ar += mdiff(tx0, mclk());
                }
                if (!fl.has_moe) {
                    wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                        d_ver_lanes_, fl.attn_write, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, kD, BM);
                }
            }
            if (fl.has_moe || fl.kind == '-') {
                if (fl.has_moe) {
                    auto &m = *fl.moe;
                    const unsigned slot = m.slot;
                    const auto te0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    // Only routing reads the saved shortcut. Join before touching attention lanes.
                    auto emit_norm = [&]() {
                        if (fl.kind == 'M' || fl.kind == '*') {
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.attn_write, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, kD, BM);
                        }
                        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_lanes_, fl.ffn_read, fl.ffn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                    };
                    auto emit_shared = [&]() {
                        if (shared_needs_ar()) {
                            float *d_ver_sh_out_fused = d_ver_moe_mixed_ + std::size_t(BM) * kLatent;
                            bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, BM, kClamp);
                            bm_gemv(m.shared_w2, d_ver_sh_act_, d_ver_sh_out_fused, BM);
                        } else if (world_ <= 1) {
                            bm_gemv(m.shared_w1, d_ver_x_norm_, d_ver_sh_act_, BM, kClamp);
                            bm_gemv(m.shared_w2, d_ver_sh_act_, d_ver_sh_out_, BM);
                        }
                    };
                    auto emit_moe_pre = [&]() {
                        if (!pending_ar.active) emit_norm();
                        if (dense_fmt_ == DenseFormat::IU4 && BM >= 2U && BM <= 4U) {
                            const unsigned tot_r = kLatent + kExperts;
                            const unsigned grid = (tot_r + 7U) / 8U;
                            if (BM == 2U)
                                gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 2><<<grid, 256, 0, stream_>>>(
                                    m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                            else if (BM == 3U)
                                gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 3><<<grid, 256, 0, stream_>>>(
                                    m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                            else
                                gguf_nano::matmat_iu4_g64_soa_pair_hip_kernel<8, 4><<<grid, 256, 0, stream_>>>(
                                    m.down_proj.ptr, d_ver_z_, kLatent, m.gate.ptr, d_ver_logits_, kExperts, d_ver_shortcut_, kD);
                        } else {
                            bm_gemv(m.down_proj, d_ver_shortcut_, d_ver_z_, BM);
                            bm_gemv(m.gate, d_ver_shortcut_, d_ver_logits_, BM);
                        }
                        gguf_nano::route_fast_batch_kernel<<<BM, 32, 0, stream_>>>(
                            d_ver_logits_, m.router_biases->p, kExperts, kTopK, d_ver_ids_, d_ver_wts_);
                        gpu_group_experts_kernel<<<1, 256, 0, stream_>>>(
                            d_ver_ids_, BM, kTopK, first_expert_, expert_count_, d_ver_groups_, d_ver_grp_n_);
                        if (slot < n_compact_) {
                            compact_slots_[slot]->run_grouped_slots(
                                d_ver_groups_, d_ver_grp_n_, max_groups,
                                d_ver_z_, d_ver_moe_act_slots_, d_ver_moe_y_slots_,
                                kClamp, kRoutedScale, d_ver_wts_, stream_);
                        } else {
                            const auto &pl = *planar_slots_[slot];
                            k_planar_w1_grouped_kernel<4><<<dim3((kHidden + 3U) / 4U, max_groups), 128, 0, stream_>>>(
                                pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
                                d_ver_z_, d_ver_moe_act_slots_, kLatent, kHidden, kClamp);
                            k_planar_w2_grouped_kernel<4><<<dim3((kLatent + 3U) / 4U, max_groups), 128, 0, stream_>>>(
                                pl.bytes->p, pl.stride, d_ver_groups_, d_ver_grp_n_,
                                d_ver_moe_act_slots_, d_ver_moe_y_slots_, kHidden, kLatent, kRoutedScale, d_ver_wts_);
                        }
                        reduce_routed_slots_batch_kernel<<<dim3((kLatent + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_moe_y_slots_, d_ver_ids_, first_expert_, expert_count_, kTopK, d_ver_moe_mixed_, kLatent);
                        if (!pending_ar.active) emit_shared();
                        if (world_ > 1) {
                            gpu::check(hipMemcpyAsync(h_ver_ids_, d_ver_ids_, std::size_t(BM) * kTopK * sizeof(unsigned),
                                                      hipMemcpyDeviceToHost, stream_));
                        }
                    };
                    if (bms >= 0)
                        capture_and_launch(g_ms_moe_pre_[bms][slot], emit_moe_pre);
                    else
                        emit_moe_pre();
                    if (pending_ar.active) {
                        decode_ar_finish(pending_ar);
                        emit_norm();
                        emit_shared();
                    }
                    if (prof_en_) {
                        gpu::check(hipStreamSynchronize(stream_));
                        if (slot < n_compact_) t_exp_c += mdiff(te0, mclk());
                        else t_exp_p += mdiff(te0, mclk());
                    }
                    const auto tx0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    if (world_ > 1) {
                        const auto route_span = std::span<const unsigned>(h_ver_ids_, std::size_t(BM) * kTopK);
                        const std::size_t sh_n = shared_needs_ar() ? (std::size_t(BM) * kD) : 0U;
                        float *sh_buf = shared_needs_ar() ? (d_ver_moe_mixed_ + std::size_t(BM) * kLatent) : nullptr;
                        auto launch_rep_sh = [&]() {
                            if (!shared_needs_ar()) {
                                launch_shared_post_sync_bm(m, d_ver_x_norm_, d_ver_sh_act_, d_ver_sh_out_, BM);
                            }
                        };
                        if (!mapped_decode_reduce_pair_with_overlap(
                                route_span, d_ver_moe_mixed_, std::size_t(BM) * kLatent, sh_buf, sh_n, launch_rep_sh)) {
                            fallback_host_reduce(d_ver_moe_mixed_, h_ver_moe_mixed_, std::size_t(BM) * kLatent + sh_n, launch_rep_sh, [&]() {
                                if (tp_moe_sh_reduce_fn_) {
                                    tp_moe_sh_reduce_fn_(route_span, h_ver_moe_mixed_, std::size_t(BM) * kLatent + sh_n);
                                } else {
                                    exchange_batch(route_span, h_ver_moe_mixed_, std::size_t(BM) * kLatent);
                                    if (shared_needs_ar() && tp_reduce_fn_)
                                        tp_reduce_fn_(h_ver_moe_mixed_ + std::size_t(BM) * kLatent, std::size_t(BM) * kD);
                                }
                            });
                        }
                        if (!shared_needs_ar()) {
                            gpu::check(hipStreamWaitEvent(stream_, ev_sh_done_, 0));
                        }
                    }
                    if (prof_en_) t_ep2 += mdiff(tx0, mclk());
                    const auto tp0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    const float *ver_sh_out_ptr = shared_needs_ar() ? (d_ver_moe_mixed_ + std::size_t(BM) * kLatent) : d_ver_sh_out_;
                    auto emit_moe_post = [&]() {
                        rms_norm_out_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_moe_mixed_, m.routed_norm->p, nullptr, d_ver_moe_out_, kLatent, 1e-5f);
                        bm_gemv(m.up_proj, d_ver_moe_out_, d_ver_moe_up_, BM);
                        vec_add_into_batch_kernel<<<unsigned((std::size_t(BM) * kD + 255U) / 256U), 256, 0, stream_>>>(
                            d_ver_tmp_, d_ver_moe_up_, ver_sh_out_ptr, std::size_t(BM) * kD);
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_lanes_, fl.ffn_write, d_ver_tmp_, kD, BM);
                    };
                    if (bms >= 0)
                        capture_and_launch(g_ms_moe_post_[bms][slot], emit_moe_post);
                    else
                        emit_moe_post();
                    if (prof_en_) { gpu::check(hipStreamSynchronize(stream_)); t_post += mdiff(tp0, mclk()); }
                } else {
                    const auto tf0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
                    auto &ff = *fl.dense_ffn;
                    auto emit_ffn = [&]() {
                        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
                            d_ver_lanes_, fl.ffn_read, fl.ffn_norm->p, d_ver_x_norm_, kD, 1e-5f);
                        bm_gemv(ff.w1, d_ver_x_norm_, d_ver_y_, BM, kClamp);
                        bm_gemv(ff.w2, d_ver_y_, world_ > 1 ? d_ver_tp_tmp_ : d_ver_tmp_, BM);
                        if (world_ <= 1) {
                            wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                                d_ver_lanes_, fl.ffn_write, d_ver_tmp_, kD, BM);
                        }
                    };
                    if (bms >= 0)
                        capture_and_launch(g_ms_attn_[bms][l], emit_ffn);
                    else
                        emit_ffn();
                    if (world_ > 1) {
                        if (!mapped_decode_reduce_pair(std::span<const unsigned>{}, d_ver_tp_tmp_, std::size_t(BM) * kD, nullptr, 0U)) {
                            fallback_host_reduce(d_ver_tp_tmp_, h_ver_tp_tmp_, std::size_t(BM) * kD, []() {}, [&]() {
                                if (tp_reduce_fn_) tp_reduce_fn_(h_ver_tp_tmp_, std::size_t(BM) * kD);
                            });
                        }
                        wide_write_batch_kernel<<<dim3((kD + 255U) / 256U, BM), 256, 0, stream_>>>(
                            d_ver_lanes_, fl.ffn_write, d_ver_tp_tmp_, kD, BM);
                    }
                    if (prof_en_) { gpu::check(hipStreamSynchronize(stream_)); t_ffn += mdiff(tf0, mclk()); }
                }
            }
        }

        const auto tl0 = prof_en_ ? mclk() : std::chrono::steady_clock::time_point{};
        wide_read_rms_norm_batch_kernel<<<BM, 256, 0, stream_>>>(
            d_ver_lanes_, final_read_, final_norm_->p, d_ver_hidden_, kD, 1e-5f);
        std::array<unsigned, 16> truth{};
        launch_lm_head_batch(d_ver_hidden_, BM, truth.data());
        if (prof_en_) {
            t_lm = mdiff(tl0, mclk());
            const double tot = mdiff(wall0, mclk());
            std::fprintf(stderr, "ms-fwd(C=%u BM=%u): tot=%.2f gdp=%.2f dsa=%.2f tp_ar=%.2f exp_c=%.2f exp_p=%.2f ep2=%.2f post=%.2f ffn=%.2f lm=%.2f ms\n",
                         C, BM, tot * 1000.0, t_gdp * 1000.0, t_dsa * 1000.0, t_tp_ar * 1000.0,
                         t_exp_c * 1000.0, t_exp_p * 1000.0, t_ep2 * 1000.0, t_post * 1000.0, t_ffn * 1000.0, t_lm * 1000.0);
        }
        return truth;
    }

    void rollback_verify_slots(unsigned C, unsigned per_slot_bm, const unsigned *kept, const unsigned *accepted_idx) {
        if (!C || C != slot_count_ || per_slot_bm != slot_rows_)
            throw std::invalid_argument("rollback_verify_slots: invalid slot geometry");
        const std::size_t mem_n = std::size_t(gdp_heads_) * 128U * 64U;
        const std::size_t hist_n = std::size_t(gdp_heads_) * 704U * 4U;
        for (unsigned c = 0; c < C; ++c) {
            if (kept[c] == 0U) continue;
            gpu::check(hipMemcpyAsync(d_slot_hidden_ + std::size_t(c) * kD,
                                      d_ver_hidden_ + std::size_t(c * per_slot_bm + accepted_idx[c]) * kD,
                                      kD * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }
        bool any_rb = false;
        for (unsigned c = 0; c < C; ++c)
            if (kept[c] < per_slot_bm) { any_rb = true; break; }
        if (any_rb) {
            for (unsigned l = 0; l < 92; ++l) {
                auto &fl = layers_[l];
                if (fl.kind == 'M' && fl.gdp) {
                    for (unsigned c = 0; c < C; ++c) {
                        if (kept[c] > 0U && kept[c] < per_slot_bm) {
                            const std::size_t snap_idx = std::size_t(c) * per_slot_bm + (kept[c] - 1U);
                            gpu::check(hipMemcpyAsync(fl.gdp->slot_mem->p + std::size_t(c) * mem_n,
                                                      fl.gdp->slot_snap_mem->p + snap_idx * mem_n,
                                                      mem_n * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                            gpu::check(hipMemcpyAsync(fl.gdp->slot_hist->p + std::size_t(c) * hist_n,
                                                      fl.gdp->slot_snap_hist->p + snap_idx * hist_n,
                                                      hist_n * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                        }
                    }
                } else if (fl.kind == '*' && fl.dsa) {
                    for (unsigned c = 0; c < C; ++c)
                        fl.dsa->slots[c].used = saved_slot_dsa_used_[l][c] + kept[c];
                }
            }
        }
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
