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

#include "nemochonk/reference.hpp"
#include "ragged_bank.cuh"
#include "strix/exec/gpu_rows.cuh"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/reference_checkpoint.hpp"
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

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

struct Bf16Mat {
    DevBuf<std::uint16_t> w;
    unsigned rows = 0;
    unsigned cols = 0;
    std::size_t bytes() const { return w.count * sizeof(std::uint16_t); }
};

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
__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffU, v, offset);
    return v;
}

__device__ __forceinline__ float bf16_lo(std::uint32_t u) { return __uint_as_float(u << 16U); }
__device__ __forceinline__ float bf16_hi(std::uint32_t u) { return __uint_as_float(u & 0xFFFF0000U); }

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
    __shared__ float work[256];
    const unsigned tid = threadIdx.x;

    float mean = 0.0f;
    if (bias) {
        for (unsigned j = tid; j < n; j += 256U)
            mean += x[j];
        work[tid] = mean;
        for (unsigned s = 128U; s; s >>= 1) {
            __syncthreads();
            if (tid < s) work[tid] += work[tid + s];
        }
        __syncthreads();
        mean = work[0] / float(n);
        __syncthreads();
    }

    float ss = 0.0f;
    for (unsigned j = tid; j < n; j += 256U) {
        const float v = x[j] - mean;
        ss += v * v;
    }
    work[tid] = ss;
    for (unsigned s = 128U; s; s >>= 1) {
        __syncthreads();
        if (tid < s) work[tid] += work[tid + s];
    }
    __syncthreads();
    const float inv = rsqrtf(work[0] / float(n) + eps);
    for (unsigned j = tid; j < n; j += 256U) {
        const float v = (x[j] - mean) * inv * gain[j];
        y[j] = bias ? v + bias[j] : v;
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

__global__ void init_lanes_batch_kernel(const float *__restrict__ emb,
                                        float *__restrict__ lanes,
                                        unsigned d, unsigned T) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(T) * d;
    if (i >= total) return;
    const unsigned t = unsigned(i / d);
    const unsigned j = unsigned(i - std::size_t(t) * d);
    const float v = emb[i];
    float *base = lanes + std::size_t(t) * 3U * d;
    base[j] = v;
    base[d + j] = v;
    base[2U * d + j] = v;
}

// ---------------------------------------------------------------------------
// Fast coalesced BF16 GEMV (T == 1, RPB=4 warps/block, uint4 = 8 BF16/load)
// ---------------------------------------------------------------------------
template <int RPB = 4>
__global__ void matvec_bf16_kernel(const std::uint16_t *__restrict__ W,
                                   const float *__restrict__ X,
                                   float *__restrict__ Y,
                                   unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;
    const unsigned n8 = k >> 3;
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
    sum = warp_sum32(sum);
    if (lane == 0)
        Y[r] = apply_sq_clamp(sum, clamp);
}

// ---------------------------------------------------------------------------
// 2-stage BF16 LM-head argmax (zero logit transfer to host)
// ---------------------------------------------------------------------------
template <int RPB = 4>
__global__ void lm_head_argmax_bf16_s1(const std::uint16_t *__restrict__ W,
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
        const float v = warp_sum32(sum);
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
template <int RPB = 4, int MAX_BM = 4>
__global__ void lm_head_argmax_bf16_batch_s1(const std::uint16_t *__restrict__ W,
                                             const float *__restrict__ X,
                                             float *__restrict__ block_val,
                                             unsigned *__restrict__ block_idx,
                                             unsigned k, unsigned vocab,
                                             unsigned bm, unsigned n_blocks) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    float best_v[MAX_BM];
    unsigned best_i[MAX_BM];
#pragma unroll
    for (int b = 0; b < MAX_BM; ++b) {
        best_v[b] = -INFINITY;
        best_i[b] = 0;
    }
    if (r < vocab) {
        const unsigned n8 = k >> 3;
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
                const float v = warp_sum32(sum[b]);
                if (lane == 0) {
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

__global__ void gdp_recurrence_batch_kernel(float *__restrict__ memory,
                                            float *__restrict__ history,
                                            const float *__restrict__ qkv,
                                            const float *__restrict__ taps,
                                            const float *__restrict__ beta,
                                            const float *__restrict__ decay,
                                            const float *__restrict__ log_a,
                                            const float *__restrict__ bias,
                                            const float *__restrict__ gate,
                                            const float *__restrict__ gain,
                                            float *__restrict__ out,
                                            unsigned T,
                                            float *__restrict__ snap_mem,
                                            float *__restrict__ snap_hist,
                                            bool save_snaps) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    __shared__ float x[kGdpW], y[kGdpV], inv[kGdpR + 1];

    const std::size_t mem_head_n = std::size_t(kGdpV) * kGdpK;
    const std::size_t hist_head_n = std::size_t(kGdpW) * kGdpTap;
    const std::size_t mem_total_n = std::size_t(kGdpHeads) * mem_head_n;
    const std::size_t hist_total_n = std::size_t(kGdpHeads) * hist_head_n;

    for (unsigned tok = 0; tok < T; ++tok) {
        const float *inp = qkv + std::size_t(tok) * kGdpHeads * kGdpW;
        for (int i = j; i < kGdpW; i += blockDim.x) {
            const int c = h * kGdpW + i;
            float *p = history + c * kGdpTap;
            float a = 0.0f;
            for (int t = 0; t < kGdpTap; ++t) {
                p[t] = (t + 1 < kGdpTap) ? p[t + 1] : inp[c];
                a += p[t] * taps[c * kGdpTap + t];
            }
            x[i] = a / (1.0f + expf(-a));
        }
        __syncthreads();
        if (j <= kGdpR) {
            float ss = 1e-6f;
            for (int i = 0; i < kGdpK; ++i)
                ss += x[j * kGdpK + i] * x[j * kGdpK + i];
            inv[j] = 1.0f / sqrtf(ss);
        }
        __syncthreads();
        for (int i = j; i < (1 + kGdpR) * kGdpK; i += blockDim.x)
            x[i] *= inv[i / kGdpK];
        __syncthreads();
        if (j < kGdpV) {
            const float dt = decay[std::size_t(tok) * kGdpHeads + h] + bias[h];
            const float retain = expf(fmaxf(-20.0f, -expf(log_a[h]) * (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt))))));
            float *s = memory + (std::size_t(h) * kGdpV + j) * kGdpK;
            for (int i = 0; i < kGdpK; ++i)
                s[i] *= retain;
            for (int r = 0; r < kGdpR; ++r) {
                const float *key = x + (r + 1) * kGdpK;
                float d = x[(1 + kGdpR) * kGdpK + r * kGdpV + j];
                for (int i = 0; i < kGdpK; ++i)
                    d -= key[i] * s[i];
                d /= 1.0f + expf(-beta[(std::size_t(tok) * kGdpHeads + h) * kGdpR + r]);
                for (int i = 0; i < kGdpK; ++i)
                    s[i] += key[i] * d;
            }
            float a = 0.0f;
            for (int i = 0; i < kGdpK; ++i)
                a += x[i] * s[i];
            const float g = gate[(std::size_t(tok) * kGdpHeads + h) * kGdpV + j];
            y[j] = a / sqrtf(float(kGdpK)) * (g / (1.0f + expf(-g)));
        }
        __syncthreads();
        if (j < kGdpV) {
            float ss = 0.0f;
            for (int i = 0; i < kGdpV; ++i)
                ss += y[i] * y[i];
            const int b = h * kGdpV + j;
            out[std::size_t(tok) * kGdpHeads * kGdpV + b] = y[j] * gain[b] / sqrtf(ss / kGdpV + 1e-5f);
        }
        if (save_snaps && snap_mem && snap_hist && tok + 1 < T) {
            float *sm = snap_mem + std::size_t(tok) * mem_total_n + std::size_t(h) * mem_head_n;
            float *sh = snap_hist + std::size_t(tok) * hist_total_n + std::size_t(h) * hist_head_n;
            if (j < kGdpV) {
                const float *s = memory + (std::size_t(h) * kGdpV + j) * kGdpK;
                for (int i = 0; i < kGdpK; ++i)
                    sm[j * kGdpK + i] = s[i];
            }
            for (int i = j; i < kGdpW; i += blockDim.x) {
                const int c = h * kGdpW + i;
                for (int t = 0; t < kGdpTap; ++t)
                    sh[i * kGdpTap + t] = history[c * kGdpTap + t];
            }
        }
        __syncthreads();
    }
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
                                          unsigned start_pos, unsigned T) {
    const unsigned t = blockIdx.x;
    if (t >= T) return;
    const unsigned pos = start_pos + t;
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

__global__ void dsa_index_scores_kernel(const std::uint8_t *__restrict__ keys,
                                        const float *__restrict__ scales,
                                        const float *__restrict__ q,
                                        const float *__restrict__ w,
                                        float *__restrict__ scores,
                                        unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sc = scales[i];
    float sum = 0.0f;
    for (unsigned h = 0; h < kDsaIdxHeads; ++h) {
        float a = 0.0f;
        for (unsigned j = 0; j < kDsaIdxDim; ++j)
            a += q[h * kDsaIdxDim + j] * sf::e4m3(keys[std::size_t(i) * kDsaIdxDim + j]) * sc;
        sum += w[h] * fmaxf(a, 0.0f);
    }
    scores[i] = sum / sqrtf(float(kDsaIdxDim * kDsaIdxHeads));
}

// Causal full-context attention (when n <= kDsaTop) or selected top-k attention (when n > kDsaTop).
// For full-context, runs all T tokens in parallel with grid = (kDsaHeads, T).
// 4-head-tiled causal full-context attention (for n_end <= kDsaTop).
// Decodes shared E4M3 K and V ONCE per 4 heads (4x fewer decodes & global reads)
// and computes softmax peak via parallel block reduction (eliminates 256x serial scan).
// Dynamic smem = 4 * n_end * sizeof(float) (<= 32 KiB for n_end <= 2048).
__global__ void dsa_attend_causal_batch_h4_kernel(const std::uint8_t *__restrict__ kv,
                                                  const float *__restrict__ kv_scales,
                                                  const float *__restrict__ plain,
                                                  const float *__restrict__ q_all,
                                                  float *__restrict__ out_all,
                                                  unsigned start_pos, unsigned T,
                                                  unsigned n_end) {
    const unsigned h_base = blockIdx.x * 4U;
    const unsigned t = blockIdx.y;
    const unsigned n = start_pos + t + 1U;
    const unsigned tid = threadIdx.x;
    const float *q0 = q_all + (std::size_t(t) * kDsaHeads + h_base) * kDsaDim;
    const float *q1 = q0 + kDsaDim;
    const float *q2 = q1 + kDsaDim;
    const float *q3 = q2 + kDsaDim;

    extern __shared__ float scores[];
    float *s0 = scores;
    float *s1 = s0 + n_end;
    float *s2 = s1 + n_end;
    float *s3 = s2 + n_end;

    __shared__ float rmax[4][256];
    __shared__ float peak[4];

    const float inv_sqrt_d = 1.0f / sqrtf(float(kDsaDim));
    float lmax0 = -INFINITY, lmax1 = -INFINITY, lmax2 = -INFINITY, lmax3 = -INFINITY;
    for (unsigned p = tid; p < n; p += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (plain) {
            const float *kp = plain + std::size_t(p) * 2U * kDsaDim;
            for (unsigned i = 0; i < kDsaDim; ++i) {
                const float kv_i = kp[i];
                a0 = fmaf(q0[i], kv_i, a0);
                a1 = fmaf(q1[i], kv_i, a1);
                a2 = fmaf(q2[i], kv_i, a2);
                a3 = fmaf(q3[i], kv_i, a3);
            }
        } else {
            const std::uint8_t *kp = kv + std::size_t(p) * 2U * kDsaDim;
            const float sc0 = kv_scales[std::size_t(p) * 4U];
            const float sc1 = kv_scales[std::size_t(p) * 4U + 1U];
            for (unsigned i = 0; i < 128U; ++i) {
                const float kv_i = sf::e4m3(kp[i]) * sc0;
                a0 = fmaf(q0[i], kv_i, a0);
                a1 = fmaf(q1[i], kv_i, a1);
                a2 = fmaf(q2[i], kv_i, a2);
                a3 = fmaf(q3[i], kv_i, a3);
            }
            for (unsigned i = 128U; i < kDsaDim; ++i) {
                const float kv_i = sf::e4m3(kp[i]) * sc1;
                a0 = fmaf(q0[i], kv_i, a0);
                a1 = fmaf(q1[i], kv_i, a1);
                a2 = fmaf(q2[i], kv_i, a2);
                a3 = fmaf(q3[i], kv_i, a3);
            }
        }
        const float v0 = a0 * inv_sqrt_d;
        const float v1 = a1 * inv_sqrt_d;
        const float v2 = a2 * inv_sqrt_d;
        const float v3 = a3 * inv_sqrt_d;
        s0[p] = v0;
        s1[p] = v1;
        s2[p] = v2;
        s3[p] = v3;
        lmax0 = fmaxf(lmax0, v0);
        lmax1 = fmaxf(lmax1, v1);
        lmax2 = fmaxf(lmax2, v2);
        lmax3 = fmaxf(lmax3, v3);
    }
    rmax[0][tid] = lmax0;
    rmax[1][tid] = lmax1;
    rmax[2][tid] = lmax2;
    rmax[3][tid] = lmax3;
    for (unsigned s = 128U; s; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            rmax[0][tid] = fmaxf(rmax[0][tid], rmax[0][tid + s]);
            rmax[1][tid] = fmaxf(rmax[1][tid], rmax[1][tid + s]);
            rmax[2][tid] = fmaxf(rmax[2][tid], rmax[2][tid + s]);
            rmax[3][tid] = fmaxf(rmax[3][tid], rmax[3][tid + s]);
        }
    }
    __syncthreads();
    if (tid < 4U)
        peak[tid] = rmax[tid][0];
    __syncthreads();

    if (tid < kDsaDim) {
        const float pk0 = peak[0], pk1 = peak[1], pk2 = peak[2], pk3 = peak[3];
        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const unsigned sc_off = 2U + (tid >> 7);
        for (unsigned p = 0; p < n; ++p) {
            const float w0 = expf(s0[p] - pk0);
            const float w1 = expf(s1[p] - pk1);
            const float w2 = expf(s2[p] - pk2);
            const float w3 = expf(s3[p] - pk3);
            tot0 += w0;
            tot1 += w1;
            tot2 += w2;
            tot3 += w3;
            float v;
            if (plain)
                v = plain[(std::size_t(p) * 2U + 1U) * kDsaDim + tid];
            else
                v = sf::e4m3(kv[(std::size_t(p) * 2U + 1U) * kDsaDim + tid]) *
                    kv_scales[std::size_t(p) * 4U + sc_off];
            sum0 = fmaf(w0, v, sum0);
            sum1 = fmaf(w1, v, sum1);
            sum2 = fmaf(w2, v, sum2);
            sum3 = fmaf(w3, v, sum3);
        }
        float *out0 = out_all + (std::size_t(t) * kDsaHeads + h_base) * kDsaDim;
        out0[tid] = sum0 / tot0;
        out0[kDsaDim + tid] = sum1 / tot1;
        out0[2U * kDsaDim + tid] = sum2 / tot2;
        out0[3U * kDsaDim + tid] = sum3 / tot3;
    }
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

__global__ void dsa_attend_selected_kernel(const std::uint8_t *__restrict__ kv,
                                           const float *__restrict__ kv_scales,
                                           const unsigned *__restrict__ ids,
                                           const float *__restrict__ q_all,
                                           float *__restrict__ out_all,
                                           unsigned n_sel) {
    const unsigned h = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float *q = q_all + h * kDsaDim;
    float *out = out_all + h * kDsaDim;
    extern __shared__ float scores[];
    const float inv_sqrt_d = 1.0f / sqrtf(float(kDsaDim));
    for (unsigned s = tid; s < n_sel; s += blockDim.x) {
        const unsigned p = ids[s];
        const std::uint8_t *kp = kv + std::size_t(p) * 2U * kDsaDim;
        const float sc0 = kv_scales[std::size_t(p) * 4U];
        const float sc1 = kv_scales[std::size_t(p) * 4U + 1U];
        float a = 0.0f;
        for (unsigned i = 0; i < 128U; ++i)
            a += q[i] * sf::e4m3(kp[i]) * sc0;
        for (unsigned i = 128U; i < kDsaDim; ++i)
            a += q[i] * sf::e4m3(kp[i]) * sc1;
        scores[s] = a * inv_sqrt_d;
    }
    __syncthreads();
    if (tid < kDsaDim) {
        float peak = -INFINITY;
        for (unsigned s = 0; s < n_sel; ++s)
            peak = fmaxf(peak, scores[s]);
        float total = 0.0f, sum = 0.0f;
        for (unsigned s = 0; s < n_sel; ++s) {
            const float w = expf(scores[s] - peak);
            total += w;
            const unsigned p = ids[s];
            const float v = sf::e4m3(kv[(std::size_t(p) * 2U + 1U) * kDsaDim + tid]) *
                            kv_scales[std::size_t(p) * 4U + 2U + (tid >> 7)];
            sum += w * v;
        }
        out[tid] = sum / total;
    }
}

__global__ void fill_iota_kernel(unsigned *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

// ---------------------------------------------------------------------------
// Router kernel (matches gpu_rows::route exactly: logits+bias top-k,
// softmax(log_sigmoid(logits[best])))
// ---------------------------------------------------------------------------
__global__ void route_batch_kernel(float *__restrict__ logits_all,
                                   const float *__restrict__ bias,
                                   unsigned *__restrict__ ids_all,
                                   float *__restrict__ wts_all,
                                   unsigned T) {
    const unsigned t = blockIdx.x;
    if (t >= T) return;
    float *logits = logits_all + std::size_t(t) * kExperts;
    unsigned *ids = ids_all + std::size_t(t) * kTopK;
    float *wts = wts_all + std::size_t(t) * kTopK;
    float sum = 0.0f, peak = -INFINITY;
    for (unsigned j = 0; j < kTopK; ++j) {
        unsigned best = 0;
        for (unsigned i = 1; i < kExperts; ++i)
            if (logits[i] + bias[i] > logits[best] + bias[best])
                best = i;
        ids[j] = best;
        float a = logits[best];
        logits[best] = -INFINITY;
        a = fminf(a, 0.0f) - log1pf(expf(-fabsf(a)));
        wts[j] = a;
        peak = fmaxf(peak, a);
    }
    for (unsigned j = 0; j < kTopK; ++j)
        sum += wts[j] = expf(wts[j] - peak);
    for (unsigned j = 0; j < kTopK; ++j)
        wts[j] /= sum;
}

// ---------------------------------------------------------------------------
// Planar MXFP4+E8M0 TierStream kernels (zero 11.73 MiB staging copy!)
// ---------------------------------------------------------------------------
#ifdef STRIX_ROW_TIERSTREAM
// Single-token routed W1: grid = (ceil(kHidden/4), kTopK), block = 128 (4 warps)
__global__ void mxfp4_w1_routed_ts_kernel(ts_dg_device_view view,
                                          int gated_layer,
                                          const unsigned *__restrict__ routed_ids,
                                          const float *__restrict__ z,
                                          float *__restrict__ act_slots,
                                          float clamp) {
    const unsigned slot_k = blockIdx.y;
    const unsigned unit = routed_ids[slot_k];
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
    if (ts_slot < 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * 4U + wid;
    if (r >= kHidden) return;

    const auto part = view.parts[0];
    const std::uint8_t *base = static_cast<const std::uint8_t *>(part.base) + std::size_t(ts_slot) * part.stride;
    constexpr unsigned n_grp = kLatent >> 5; // 48
    const uint4 *w4 = reinterpret_cast<const uint4 *>(base + kW1WOff + std::size_t(r) * (kLatent >> 1));
    const std::uint8_t *s_row = base + kW1SOff + std::size_t(r) * n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(z);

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
    acc = warp_sum32(acc);
    if (lane == 0)
        act_slots[std::size_t(slot_k) * kHidden + r] = apply_sq_clamp(acc, clamp);
}

// Single-token routed W2: grid = (ceil(kLatent/8), kTopK), block = 256 (8 warps)
__global__ void mxfp4_w2_routed_ts_kernel(ts_dg_device_view view,
                                          int gated_layer,
                                          const unsigned *__restrict__ routed_ids,
                                          const float *__restrict__ act_slots,
                                          float *__restrict__ y_slots) {
    const unsigned slot_k = blockIdx.y;
    const unsigned unit = routed_ids[slot_k];
    const int64_t ts_slot = ts_dg_slot(&view, gated_layer, int32_t(unit));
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
    acc = warp_sum32(acc);
    if (lane == 0)
        y_slots[std::size_t(slot_k) * kLatent + r] = acc;
}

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
    acc = warp_sum32(acc);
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
    acc = warp_sum32(acc);
    if (lane == 0)
        y_slots_all[std::size_t(slot_idx[ri]) * kLatent + r] = acc;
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
    DevBuf<float> final_norm_;
    ReadCoeff final_read_{};
    Bf16Mat lm_head_;
    std::size_t dense_bytes_ = 0;
    std::size_t head_bytes_ = 0;

    // Expert backends (non-owning, owned by caller/Runner)
#ifdef STRIX_ROW_TIERSTREAM
    gpu::GatedBank *ts_bank_ = nullptr;
    ts_dg_device_view ts_view_{};
    std::unique_ptr<gpu::Buffer<unsigned>> ts_route_view_buf_;
    std::vector<std::vector<int32_t>> ts_last_hot_;
#endif
    ragged_bank::RaggedExpertBank *ragged_ = nullptr;
    unsigned ts_slot_offset_ = 0;

    // Activation scratch (grown lazily for max chunk T)
    unsigned scratch_T_ = 0;
    unsigned last_row_ = 0;
    DevBuf<float> d_emb_, d_lanes_, d_x_, d_shortcut_, d_y_;
    DevBuf<float> d_q_, d_k_, d_v_, d_qkv_, d_beta_, d_decay_, d_ogate_, d_gout_;
    DevBuf<float> d_ik_, d_iq_raw_, d_iq_, d_iw_, d_att_out_;
    DevBuf<float> d_ffn_h_, d_z_, d_logits_, d_mixed_, d_up_norm_, d_sh_h_, d_sh_out_;
    DevBuf<float> d_act_slots_, d_y_slots_, d_wts_, d_h_final_;
    DevBuf<float> d_eh_e_, d_eh_h_, d_eh_cat_, d_mtp_h_[4];
    DevBuf<unsigned> d_route_ids_, d_row_idx_, d_slot_idx_;
    DevBuf<__nv_bfloat16> d_x_bf16_, d_y_bf16_;
    DevBuf<__nv_bfloat16> d_exp_w_bf16_, d_exp_x_bf16_;
    DevBuf<float> d_exp_y_f32_;
    DevBuf<float> d_y_f32_tmp_;
    double prof_ts_wait_s_ = 0.0, prof_moe_gpu_s_ = 0.0, prof_dense_s_ = 0.0;
    double prof_emb_s_ = 0.0, prof_gdp_s_ = 0.0, prof_dsa_s_ = 0.0;
    double prof_ffn_s_ = 0.0, prof_moe_proj_s_ = 0.0, prof_moe_host_s_ = 0.0;
    std::uint64_t prof_prefetch_calls_ = 0, prof_prefetch_units_ = 0;
    DevBuf<float> d_idx_scores_;
    DevBuf<unsigned> d_idx_ids_;
    DevBuf<float> d_arg_val_;
    DevBuf<unsigned> d_arg_idx_, d_arg_out_;
    std::vector<float> h_emb_buf_;
    std::vector<unsigned> h_route_ids_, h_row_idx_, h_slot_idx_;
    std::vector<unsigned> h_union_;
    std::vector<std::uint8_t> h_bf16_stage_;
    std::vector<float> h_f32_stage_;

    // Host read helpers
    void read_f32_vec(const std::string &name, std::size_t expected, DevBuf<float> &dst) {
        auto vec = w_.dense(name, {expected});
        dst.upload(vec.data(), vec.size(), stream_);
    }

    void read_f32_raw(const std::string &name, std::size_t expected, DevBuf<float> &dst) {
        auto vec = w_.dense(name, {expected}, "F32");
        dst.upload(vec.data(), vec.size(), stream_);
    }

    Bf16Mat load_bf16(const std::string &key, unsigned rows, unsigned cols, bool is_head = false) {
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
        mat.w.alloc(n);
        gpu::check(cudaMemcpy(mat.w.ptr, h_bf16_stage_.data(), nbytes, cudaMemcpyHostToDevice));
        if (is_head) head_bytes_ += nbytes;
        else dense_bytes_ += nbytes;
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
        scratch_T_ = T;
        d_emb_.ensure(std::size_t(T) * kD);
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
        // For T==1 decode, act_slots holds kTopK*kHidden. For prefill, max per-expert rows can be up to T.
        d_act_slots_.ensure(std::size_t(std::max(T, kTopK)) * kHidden);
        d_y_slots_.ensure(std::size_t(T) * kTopK * kLatent);
        d_h_final_.ensure(std::size_t(T) * kD);
        d_x_bf16_.ensure(std::size_t(T) * 22528U);
        d_y_bf16_.ensure(std::size_t(T) * 22528U);
        d_y_f32_tmp_.ensure(std::size_t(T) * 22528U);
        h_emb_buf_.resize(std::size_t(T) * kD);
        h_route_ids_.resize(std::size_t(T) * kTopK);
        h_row_idx_.reserve(std::size_t(T) * kTopK);
        h_slot_idx_.reserve(std::size_t(T) * kTopK);
    }

    // Linear projection: Y[T, rows] = X[T, cols] @ W[rows, cols]^T
    void linear_proj(const Bf16Mat &W, const float *X, float *Y, unsigned T, float clamp = -1.0f) {
        if (T == 1U) {
            const unsigned blocks = (W.rows + 3U) / 4U;
            matvec_bf16_kernel<4><<<blocks, 128, 0, stream_>>>(W.w.ptr, X, Y, W.cols, W.rows, clamp);
            return;
        }
        const std::size_t x_n = std::size_t(T) * W.cols;
        d_x_bf16_.ensure(x_n);
        f32_to_bf16_kernel<<<(x_n + 255U) / 256U, 256, 0, stream_>>>(X, d_x_bf16_.ptr, x_n);
        const float alpha = 1.0f, beta = 0.0f;
        // Column-major C[rows, T] = W[rows, cols]^T * X[cols, T]
        // Wait: W is row-major [rows, cols] == col-major [cols, rows], so OP_T gives [rows, cols].
        // X is row-major [T, cols] == col-major [cols, T], so OP_N gives [cols, T].
        // Output C is col-major [rows, T] == row-major [T, rows].
        cublas_check(cublasGemmEx(cublas_,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  int(W.rows), int(T), int(W.cols),
                                  &alpha,
                                  W.w.ptr, CUDA_R_16BF, int(W.cols),
                                  d_x_bf16_.ptr, CUDA_R_16BF, int(W.cols),
                                  &beta,
                                  Y, CUDA_R_32F, int(W.rows),
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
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
        m.gate = load_bf16(p + "gate.weight", kExperts, kD);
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
        linear_proj(g.wk, d_x_.ptr, d_k_.ptr, T);
        linear_proj(g.wv, d_x_.ptr, d_v_.ptr, T);
        const std::size_t n_qkv = std::size_t(T) * kGdpHeads * kGdpW;
        gdp_pack_qkv_batch_kernel<<<(n_qkv + 255U) / 256U, 256, 0, stream_>>>(
            d_q_.ptr, d_k_.ptr, d_v_.ptr, d_qkv_.ptr, T);
        linear_proj(g.w_beta, d_x_.ptr, d_beta_.ptr, T);
        linear_proj(g.w_decay, d_x_.ptr, d_decay_.ptr, T);
        linear_proj(g.wo_gate, d_x_.ptr, d_ogate_.ptr, T);
        gdp_recurrence_batch_kernel<<<kGdpHeads, 256, 0, stream_>>>(
            g.memory.ptr, g.history.ptr, d_qkv_.ptr, g.taps.ptr,
            d_beta_.ptr, d_decay_.ptr, g.a_log.ptr, g.dt_bias.ptr,
            d_ogate_.ptr, g.o_norm.ptr, d_gout_.ptr, T,
            g.snap_mem.ptr, g.snap_hist.ptr, save_snaps);
        linear_proj(g.wo, d_gout_.ptr, d_y_.ptr, T);
    }

    void run_dsa(CudaDSA &d, unsigned T) {
        if (d.used + T > cap_)
            throw std::runtime_error("DSA KV cache capacity exceeded");
        linear_proj(d.wq, d_x_.ptr, d_q_.ptr, T);
        linear_proj(d.wk, d_x_.ptr, d_k_.ptr, T);
        linear_proj(d.wv, d_x_.ptr, d_v_.ptr, T);
        if (d.plain.count == 0) {
            linear_proj(d.idx_wk, d_x_.ptr, d_ik_.ptr, T);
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
                // Indexer path when context > 2048
                do_norm(d_x_.ptr, d_y_.ptr, d.idx_q_norm_w, &d.idx_q_norm_b, kD, T, 1e-6f);
                linear_proj(d.idx_wq_b, d_y_.ptr, d_iq_raw_.ptr, T);
                dsa_round_iq_e4m3_kernel<<<(T * kDsaIdxHeads + 63U) / 64U, 64, 0, stream_>>>(
                    d_iq_raw_.ptr, d_iq_.ptr, T);
                linear_proj(d.idx_weights, d_x_.ptr, d_iw_.ptr, T);
                d_idx_scores_.ensure(n_end);
                d_idx_ids_.ensure(n_end);
                for (unsigned t = 0; t < T; ++t) {
                    const unsigned n = d.used + t + 1U;
                    if (n <= kDsaTop) {
                        const dim3 grid(kDsaHeads, 1);
                        dsa_attend_causal_batch_kernel<<<grid, 256, std::size_t(n) * sizeof(float), stream_>>>(
                            d.kv.ptr, d.kv_scales.ptr, nullptr,
                            d_q_.ptr + std::size_t(t) * 8192U,
                            d_att_out_.ptr + std::size_t(t) * 8192U, d.used + t, 1U);
                    } else {
                        dsa_index_scores_kernel<<<(n + 255U) / 256U, 256, 0, stream_>>>(
                            d.idx_keys.ptr, d.idx_scales.ptr,
                            d_iq_.ptr + std::size_t(t) * kDsaIdxHeads * kDsaIdxDim,
                            d_iw_.ptr + std::size_t(t) * kDsaIdxHeads,
                            d_idx_scores_.ptr, n);
                        fill_iota_kernel<<<(n + 255U) / 256U, 256, 0, stream_>>>(d_idx_ids_.ptr, n);
                        gpu::check(cudaStreamSynchronize(stream_));
                        thrust::stable_sort_by_key(
                            thrust::device,
                            d_idx_scores_.ptr, d_idx_scores_.ptr + n,
                            d_idx_ids_.ptr, thrust::greater<float>());
                        dsa_attend_selected_kernel<<<kDsaHeads, 256, std::size_t(kDsaTop) * sizeof(float), stream_>>>(
                            d.kv.ptr, d.kv_scales.ptr, d_idx_ids_.ptr,
                            d_q_.ptr + std::size_t(t) * 8192U,
                            d_att_out_.ptr + std::size_t(t) * 8192U, kDsaTop);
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
                dsa_attend_causal_batch_kernel<<<grid, 256, std::size_t(n_end) * sizeof(float), stream_>>>(
                    nullptr, nullptr, d.plain.ptr, d_q_.ptr, d_att_out_.ptr, d.used, T);
            }
        }
        d.used += T;
        linear_proj(d.wo, d_att_out_.ptr, d_y_.ptr, T);
    }

    void run_moe(CudaMoE &m, const float *routed_in, unsigned T) {
        const auto tp0 = std::chrono::steady_clock::now();
        linear_proj(m.down_proj, routed_in, d_z_.ptr, T);
        linear_proj(m.gate, routed_in, d_logits_.ptr, T);
        route_batch_kernel<<<T, 1, 0, stream_>>>(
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
                const dim3 g1((kHidden + 3U) / 4U, kTopK);
                mxfp4_w1_routed_ts_kernel<<<g1, 128, 0, stream_>>>(
                    ts_view_, g, d_route_ids_.ptr, d_z_.ptr, d_act_slots_.ptr, kClamp);
                const dim3 g2((kLatent + 7U) / 8U, kTopK);
                mxfp4_w2_routed_ts_kernel<<<g2, 256, 0, stream_>>>(
                    ts_view_, g, d_route_ids_.ptr, d_act_slots_.ptr, d_y_slots_.ptr);
                reduce_routed_slots_kernel<<<(kLatent + 255U) / 256U, 256, 0, stream_>>>(
                    d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale);
                gpu::check(cudaStreamSynchronize(stream_));
                ts_bank_->end();
            } else {
                // Batched prefill / MTP verify: group (tok, k) routes by expert_id,
                // hold sorted unique experts in TierStream groups (<= 64 at a time),
                // and run one batched W1+W2 launch per active expert!
                const auto th0 = std::chrono::steady_clock::now();
                const std::size_t total_routes = std::size_t(T) * kTopK;
                gpu::check(cudaMemcpyAsync(h_route_ids_.data(), d_route_ids_.ptr,
                                           total_routes * sizeof(unsigned),
                                           cudaMemcpyDeviceToHost, stream_));
                gpu::check(cudaStreamSynchronize(stream_));

                // Build unique sorted expert list & flat contiguous assignment arrays
                // (1 single H2D upload per layer instead of 512 tiny uploads!)
                std::array<std::vector<unsigned>, kExperts> exp_tok, exp_slot;
                h_union_.clear();
                for (unsigned t = 0; t < T; ++t) {
                    for (unsigned k = 0; k < kTopK; ++k) {
                        const unsigned sidx = t * kTopK + k;
                        const unsigned eid = h_route_ids_[sidx];
                        if (exp_tok[eid].empty())
                            h_union_.push_back(eid);
                        exp_tok[eid].push_back(t);
                        exp_slot[eid].push_back(sidx);
                    }
                }
                std::sort(h_union_.begin(), h_union_.end());
                h_row_idx_.clear();
                h_slot_idx_.clear();
                std::array<unsigned, kExperts> exp_off{}, exp_cnt{};
                for (unsigned eid : h_union_) {
                    exp_off[eid] = unsigned(h_row_idx_.size());
                    exp_cnt[eid] = unsigned(exp_tok[eid].size());
                    h_row_idx_.insert(h_row_idx_.end(), exp_tok[eid].begin(), exp_tok[eid].end());
                    h_slot_idx_.insert(h_slot_idx_.end(), exp_slot[eid].begin(), exp_slot[eid].end());
                }
                d_row_idx_.upload(h_row_idx_.data(), h_row_idx_.size(), stream_);
                d_slot_idx_.upload(h_slot_idx_.data(), h_slot_idx_.size(), stream_);

                // Pre-allocate dequantized BF16 expert scratch once (21 MiB W1/W2)
                d_exp_w_bf16_.ensure(std::size_t(kHidden) * kLatent);
                const std::size_t w1_bytes = std::size_t(kHidden) * (kLatent >> 1);
                const std::size_t w2_bytes = std::size_t(kLatent) * (kHidden >> 1);
                const float alpha = 1.0f, beta = 0.0f;

                // Save top-64 hottest experts for this layer and asynchronously prefetch
                // next layer's predicted experts into TierStream landing blocks
                // (safe no-op when landing_blocks == 0; mirrors ds41_tier_site.cu:450).
                if (ts_last_hot_.size() <= ts_slot)
                    ts_last_hot_.resize(ts_slot + 1);
                if (ts_slot + 1 < ts_last_hot_.size() && !ts_last_hot_[ts_slot + 1].empty()) {
                    const int g_next = ts_dg_gated_index(ts_bank_->context(), int(ts_slot + 1));
                    if (g_next >= 0) {
                        const auto &pred = ts_last_hot_[ts_slot + 1];
                        gpu::checked(ts_dg_prefetch_landings(
                            ts_bank_->context(), g_next, pred.data(), int(pred.size())));
                        ++prof_prefetch_calls_;
                        prof_prefetch_units_ += pred.size();
                    }
                }
                {
                    std::vector<unsigned> hot = h_union_;
                    const std::size_t keep = std::min<std::size_t>(hot.size(), 64U);
                    std::partial_sort(hot.begin(), hot.begin() + keep, hot.end(),
                                      [&](unsigned a, unsigned b) { return exp_cnt[a] > exp_cnt[b]; });
                    hot.resize(keep);
                    std::sort(hot.begin(), hot.end());
                    auto &dst_hot = ts_last_hot_[ts_slot];
                    dst_hot.resize(keep);
                    for (std::size_t i = 0; i < keep; ++i)
                        dst_hot[i] = int32_t(hot[i]);
                }
                prof_moe_host_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();

                // Resolve active expert slots in TierStream-holdable groups.
                // Note: pass remaining union (up to max_grp); halve only within this layer if refused.
                std::size_t pos = 0;
                std::size_t max_grp = 64;
                while (pos < h_union_.size()) {
                    const std::size_t rem = h_union_.size() - pos;
                    std::span<const unsigned> slice(h_union_.data() + pos, rem);
                    std::size_t taken = 0;
                    const auto tw0 = std::chrono::steady_clock::now();
                    for (;;) {
                        taken = ts_bank_->hold(ts_slot, slice, std::min(max_grp, rem));
                        if (taken) break;
                        max_grp /= 2;
                        if (!max_grp)
                            throw std::runtime_error("flash_fast_cuda: TierStream cannot hold one expert");
                        ts_bank_->release();
                    }
                    prof_ts_wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();

                    const auto tg0 = std::chrono::steady_clock::now();
                    for (std::size_t ui = 0; ui < taken; ++ui) {
                        const unsigned eid = h_union_[pos + ui];
                        const unsigned n_rows = exp_cnt[eid];
                        const unsigned off = exp_off[eid];
                        const unsigned *toks_p = d_row_idx_.ptr + off;
                        const unsigned *slots_p = d_slot_idx_.ptr + off;

                        if (n_rows == 1U) {
                            d_act_slots_.ensure(kHidden);
                            const dim3 g1((kHidden + 3U) / 4U, 1);
                            mxfp4_w1_one_batch_ts_kernel<<<g1, 128, 0, stream_>>>(
                                ts_view_, g, eid, d_z_.ptr, toks_p, 1U, d_act_slots_.ptr, kClamp);
                            const dim3 g2((kLatent + 7U) / 8U, 1);
                            mxfp4_w2_one_batch_ts_kernel<<<g2, 256, 0, stream_>>>(
                                ts_view_, g, eid, d_act_slots_.ptr, slots_p, 1U, d_y_slots_.ptr);
                        } else {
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
                                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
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
                                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                         "cublasGemmEx(MoE W2 BF16)");

                            // Scatter into deterministic slot buffer [T * kTopK, kLatent]
                            scatter_f32_slots_kernel<<<(gx_n + 255U) / 256U, 256, 0, stream_>>>(
                                d_exp_y_f32_.ptr, slots_p, d_y_slots_.ptr, kLatent, n_rows);
                        }
                    }
                    gpu::check(cudaStreamSynchronize(stream_));
                    prof_moe_gpu_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                    ts_bank_->release();
                    pos += taken;
                }
                const std::size_t n_mix = std::size_t(T) * kLatent;
                reduce_routed_slots_batch_kernel<<<(n_mix + 255U) / 256U, 256, 0, stream_>>>(
                    d_y_slots_.ptr, d_wts_.ptr, d_mixed_.ptr, kRoutedScale, T);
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

    void forward_rows(std::span<const unsigned> ids, bool save_snaps) {
        const unsigned T = unsigned(ids.size());
        ensure_scratch(T);
        last_row_ = T > 0 ? (T - 1U) : 0U;
        const auto te0 = std::chrono::steady_clock::now();
        for (unsigned t = 0; t < T; ++t) {
            auto emb = w_.embedding("tok_embeddings.weight", kVocab, kD, ids[t]);
            std::copy_n(emb.data(), kD, h_emb_buf_.data() + std::size_t(t) * kD);
        }
        d_emb_.upload(h_emb_buf_.data(), std::size_t(T) * kD, stream_);
        init_lanes_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
            d_emb_.ptr, d_lanes_.ptr, kD, T);
        prof_emb_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();

        for (unsigned l = 0; l < layers_.size(); ++l) {
            auto &L = layers_[l];
            if (L.kind == 'E') continue;
            if (L.has_moe) {
                wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.moe->shortcut_read, kD, T);
                do_norm(d_x_.ptr, d_shortcut_.ptr, L.moe->shortcut_norm, nullptr, kD, T, 1e-5f);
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
                run_moe(*L.moe, d_shortcut_.ptr, T);
                wide_write_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_y_.ptr, L.ffn_write, kD, T);
            } else if (L.kind == 'M') {
                wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
                    d_lanes_.ptr, d_x_.ptr, L.attn_read, kD, T);
                do_norm(d_x_.ptr, d_x_.ptr, L.attn_norm, nullptr, kD, T, 1e-5f);
                const auto tg0 = std::chrono::steady_clock::now();
                run_gdp(*L.gdp, T, save_snaps);
                prof_gdp_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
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
                prof_ffn_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            }
        }
        wide_read_batch_kernel<<<(std::size_t(T) * kD + 255U) / 256U, 256, 0, stream_>>>(
            d_lanes_.ptr, d_x_.ptr, final_read_, kD, T);
        do_norm(d_x_.ptr, d_h_final_.ptr, final_norm_, nullptr, kD, T, 1e-5f);
        prof_dense_s_ = prof_emb_s_ + prof_gdp_s_ + prof_dsa_s_ + prof_ffn_s_ + prof_moe_proj_s_;
    }

  public:
    FlashFastCudaRunner(const std::string &root, const std::string &pattern, unsigned cap,
                        unsigned mtp_k, ragged_bank::RaggedExpertBank *ragged, unsigned ts_slot_offset)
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
        cublas_check(cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode");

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

        const unsigned n_arg_blocks = (kVocab + 3U) / 4U;
        d_arg_val_.alloc(std::size_t(max_bm_) * n_arg_blocks);
        d_arg_idx_.alloc(std::size_t(max_bm_) * n_arg_blocks);
        d_arg_out_.alloc(max_bm_);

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
        gpu::check(cudaStreamSynchronize(stream_));
    }

    ~FlashFastCudaRunner() {
        if (cublas_) (void)cublasDestroy(cublas_);
        if (stream_) (void)cudaStreamDestroy(stream_);
    }

#ifdef STRIX_ROW_TIERSTREAM
    void set_tierstream_bank(gpu::GatedBank *bank) {
        ts_bank_ = bank;
        if (bank)
            gpu::checked(ts_dg_get_device_view(bank->context(), &ts_view_));
    }
#endif

    void reset_prof() {
        prof_ts_wait_s_ = prof_moe_gpu_s_ = prof_dense_s_ = 0.0;
        prof_emb_s_ = prof_gdp_s_ = prof_dsa_s_ = 0.0;
        prof_ffn_s_ = prof_moe_proj_s_ = prof_moe_host_s_ = 0.0;
        prof_prefetch_calls_ = prof_prefetch_units_ = 0;
    }
    void print_prof(const char *tag) const {
        std::cerr << "prof[" << tag << "] ts_wait=" << prof_ts_wait_s_
                  << "s moe_gpu=" << prof_moe_gpu_s_
                  << "s moe_host=" << prof_moe_host_s_
                  << "s dense=" << prof_dense_s_
                  << "s (emb=" << prof_emb_s_
                  << "s gdp=" << prof_gdp_s_
                  << "s dsa=" << prof_dsa_s_
                  << "s ffn=" << prof_ffn_s_
                  << "s moe_proj=" << prof_moe_proj_s_
                  << "s) prefetch=" << prof_prefetch_calls_
                  << "(" << prof_prefetch_units_ << ")\n";
    }
    double dense_gib() const { return double(dense_bytes_) / double(1ULL << 30); }
    double head_gib() const { return double(head_bytes_) / double(1ULL << 30); }
    bool has_mtp() const { return mtp_ != nullptr; }
    unsigned mtp_used() const { return mtp_ ? mtp_->dsa->used : 0U; }
    void set_mtp_used(unsigned u) { if (mtp_) mtp_->dsa->used = u; }
    const float *hidden_ptr(unsigned row) const { return d_h_final_.ptr + std::size_t(row) * kD; }
    const float *hidden_ptr() const { return d_h_final_.ptr + std::size_t(last_row_) * kD; }
    float *mtp_h_ptr(unsigned i) { return d_mtp_h_[i].ptr; }

    void forward_prefill_chunk(std::span<const unsigned> ids) {
        forward_rows(ids, false);
    }

    void forward_token(unsigned id) {
        forward_rows(std::span<const unsigned>(&id, 1), false);
    }

    unsigned select_next() { return select_next(last_row_); }
    unsigned select_next(unsigned row) {
        const unsigned n_blocks = (kVocab + 3U) / 4U;
        lm_head_argmax_bf16_s1<4><<<n_blocks, 128, 0, stream_>>>(
            lm_head_.w.ptr, hidden_ptr(row), d_arg_val_.ptr, d_arg_idx_.ptr, kD, kVocab);
        lm_head_argmax_s2<<<1, 256, 0, stream_>>>(
            d_arg_val_.ptr, d_arg_idx_.ptr, d_arg_out_.ptr, n_blocks);
        unsigned pick = 0;
        gpu::check(cudaMemcpyAsync(&pick, d_arg_out_.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        return pick;
    }

    unsigned draft_next(const float *h_prev, unsigned tok_in, float *h_out) {
        ensure_scratch(1U);
        auto emb = w_.embedding("tok_embeddings.weight", kVocab, kD, tok_in);
        d_emb_.upload(emb.data(), kD, stream_);
        do_norm(d_emb_.ptr, d_eh_e_.ptr, mtp_->norm_e, nullptr, kD, 1U, 1e-5f);
        do_norm(h_prev, d_eh_h_.ptr, mtp_->norm_h, nullptr, kD, 1U, 1e-5f);
        concat_eh_batch_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(
            d_eh_e_.ptr, d_eh_h_.ptr, d_eh_cat_.ptr, kD, 1U);
        linear_proj(mtp_->eh_linear, d_eh_cat_.ptr, d_lanes_.ptr, 1U);
        // Attention
        do_norm(d_lanes_.ptr, d_x_.ptr, mtp_->attn_norm, nullptr, kD, 1U, 1e-5f);
        run_dsa(*mtp_->dsa, 1U);
        add_inplace_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_.ptr, d_y_.ptr, kD);
        // MoE
        do_norm(d_lanes_.ptr, d_x_.ptr, mtp_->ffn_norm, nullptr, kD, 1U, 1e-5f);
        run_moe(*mtp_->moe, d_x_.ptr, 1U);
        add_inplace_kernel<<<(kD + 255U) / 256U, 256, 0, stream_>>>(d_lanes_.ptr, d_y_.ptr, kD);
        do_norm(d_lanes_.ptr, h_out, mtp_->norm_out, nullptr, kD, 1U, 1e-5f);
        const unsigned n_blocks = (kVocab + 3U) / 4U;
        lm_head_argmax_bf16_s1<4><<<n_blocks, 128, 0, stream_>>>(
            lm_head_.w.ptr, h_out, d_arg_val_.ptr, d_arg_idx_.ptr, kD, kVocab);
        lm_head_argmax_s2<<<1, 256, 0, stream_>>>(
            d_arg_val_.ptr, d_arg_idx_.ptr, d_arg_out_.ptr, n_blocks);
        unsigned pick = 0;
        gpu::check(cudaMemcpyAsync(&pick, d_arg_out_.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, stream_));
        gpu::check(cudaStreamSynchronize(stream_));
        return pick;
    }

    std::vector<unsigned> verify_batch(std::span<const unsigned> ids) {
        const unsigned BM = unsigned(ids.size());
        forward_rows(ids, BM > 1U);
        std::vector<unsigned> picks(BM);
        if (BM == 0U) return picks;
        if (BM == 1U) {
            picks[0] = select_next(0U);
            return picks;
        }
        const unsigned n_blocks = (kVocab + 3U) / 4U;
        constexpr unsigned kMaxHeadBatch = 4U;
        for (unsigned base = 0; base < BM; base += kMaxHeadBatch) {
            const unsigned chunk = std::min(kMaxHeadBatch, BM - base);
            d_arg_val_.ensure(std::size_t(chunk) * n_blocks);
            d_arg_idx_.ensure(std::size_t(chunk) * n_blocks);
            d_arg_out_.ensure(chunk);
            lm_head_argmax_bf16_batch_s1<4, 4><<<n_blocks, 128, 0, stream_>>>(
                lm_head_.w.ptr, hidden_ptr(base), d_arg_val_.ptr, d_arg_idx_.ptr,
                kD, kVocab, chunk, n_blocks);
            lm_head_argmax_batch_s2<<<dim3(1, chunk), 256, 0, stream_>>>(
                d_arg_val_.ptr, d_arg_idx_.ptr, d_arg_out_.ptr, n_blocks);
            gpu::check(cudaMemcpyAsync(picks.data() + base, d_arg_out_.ptr,
                                       std::size_t(chunk) * sizeof(unsigned),
                                       cudaMemcpyDeviceToHost, stream_));
            gpu::check(cudaStreamSynchronize(stream_));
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
        gpu::check(cudaStreamSynchronize(stream_));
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
