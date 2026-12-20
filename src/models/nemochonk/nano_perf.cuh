#pragma once
// High-performance portable CUDA/HIP kernels and runtime helpers for
// NemoChonk-Nano-95B-A7B-Preview resident GGUF runner (nano_run.cu).
//
// Keeps all optimizations self-contained and clean for easy merging:
//  - Vectorized BF16 / F32 / MXFP4(b17) warp-per-row GEMV kernels
//  - Register-tiled batched BF16 GEMM for chunked prefill
//  - Device-indirect grouped MXFP4 MoE up/down/combine (zero host syncs!)
//  - Fused hc_read+RMSNorm, add+hc_write, RMSNorm/LayerNorm kernels
//  - Parallel warp-reduced top-K routing
//  - Device-side BF16 logit projection + single-copy argmax reduction
//  - 100% GPU-resident E4M3 DeviceAttnCache (graph-capture safe via *d_pos)
//  - Double-buffered pinned-host async multi-threaded shard loader
//  - CUDA Graph capture & replay helper for decode steps

#include "strix/exec/gpu_rows.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define STRIX_NP_API(x) hip##x
#define STRIX_NP_WARP 64
#define STRIX_NP_FULL_MASK 0xffffffffffffffffULL
#else
#include <cuda_runtime.h>
#ifdef STRIX_NANO_USE_CUBLAS
#include <cublas_v2.h>
#endif
#define STRIX_NP_API(x) cuda##x
#define STRIX_NP_WARP 32
#define STRIX_NP_FULL_MASK 0xffffffffU
#endif

namespace strix::nemochonk::nano::perf {
namespace gpu = exec::gpu_rows;
namespace sf = weight::scalar_float;
using Byte = std::uint8_t;

// ---------------------------------------------------------------------------
// Warp reduction helpers (CUDA 32-wide / HIP 64-wide safe)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum32(float v) {
#ifdef __HIPCC__
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_down(v, d, 32);
#else
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_down_sync(0xffffffffU, v, d);
#endif
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
#ifdef __HIPCC__
    for (int d = 16; d > 0; d >>= 1)
        v = fmaxf(v, __shfl_down(v, d, 32));
#else
    for (int d = 16; d > 0; d >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffU, v, d));
#endif
    return v;
}

__device__ __forceinline__ float warp_bcast32(float v, int src = 0) {
#ifdef __HIPCC__
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffU, v, src);
#endif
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

// ---------------------------------------------------------------------------
// Dot product of one 32-element MXFP4 (b17) block:
//   p[0]     = e8m0 scale
//   p[1..16] = 16 bytes; low nibbles = elem 0..15, high nibbles = elem 16..31
// Scales ONCE per 32-element block instead of 32 times.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float b17_dot32(const Byte *p, const float *x) {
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
}

// ---------------------------------------------------------------------------
// Vectorized BF16 GEMV: 1 logical 32-lane warp per output row, uint4 (8 bf16)
// coalesced loads, float4 x loads, warp-shuffle reduction.
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 4>
__global__ void matvec_bf16_fast_kernel(const std::uint16_t *__restrict__ W, const float *__restrict__ x,
                                        float *__restrict__ y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= rows)
        return;

    const std::uint16_t *wrow = W + size_t(r) * k;
    float sum = 0.f;
    if ((k & 7U) == 0U) {
        const unsigned nvec = k >> 3;
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        for (unsigned j = lane; j < nvec; j += 32U) {
            const uint4 wv = w4[j];
            const float4 xa = x4[j * 2 + 0];
            const float4 xb = x4[j * 2 + 1];
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x & 0xffffU)), xa.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y & 0xffffU)), xa.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z & 0xffffU)), xb.x, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w & 0xffffU)), xb.z, sum);
            sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U)
            sum = fmaf(bf16_to_f32(wrow[j]), x[j], sum);
    }
    sum = warp_sum32(sum);
    if (lane == 0)
        y[r] = apply_sq_clamp(sum, clamp);
}

// ---------------------------------------------------------------------------
// Vectorized F32 GEMV: 1 logical 32-lane warp per output row, float4 loads.
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 4>
__global__ void matvec_f32_fast_kernel(const float *__restrict__ W, const float *__restrict__ x,
                                       float *__restrict__ y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= rows)
        return;

    const float *wrow = W + size_t(r) * k;
    float sum = 0.f;
    if ((k & 3U) == 0U) {
        const unsigned nvec = k >> 2;
        const float4 *w4 = reinterpret_cast<const float4 *>(wrow);
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        for (unsigned j = lane; j < nvec; j += 32U) {
            const float4 wv = w4[j];
            const float4 xv = x4[j];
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
    if (lane == 0)
        y[r] = apply_sq_clamp(sum, clamp);
}

// ---------------------------------------------------------------------------
// Vectorized MXFP4 (b17) GEMV: 1 logical 32-lane warp per output row.
// Each lane handles full 32-element (17-byte) blocks with single scale mul.
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 4>
__global__ void matvec_b17_fast_kernel(const Byte *__restrict__ W, const float *__restrict__ x,
                                       float *__restrict__ y, unsigned k, unsigned rows, float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= rows)
        return;

    const unsigned nblocks = k >> 5;
    const Byte *wrow = W + size_t(r) * nblocks * 17U;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, x + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0)
        y[r] = apply_sq_clamp(sum, clamp);
}

// ---------------------------------------------------------------------------
// Device-indirect Grouped MoE MXFP4 (b17) kernels (ZERO host syncs!)
//   up:   grid = (ceil(inter / ROWS_PER_BLK), top_k)
//   down: grid = (ceil(latent / ROWS_PER_BLK), top_k)
// Reads d_ids[slot] directly on device so CUDA Graph capture works across
// all 28 MoE layers!
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 4>
__global__ void moe_b17_up_grouped_kernel(const Byte *__restrict__ up_exps,
                                          const unsigned *__restrict__ d_ids,
                                          const float *__restrict__ z, float *__restrict__ d_act,
                                          unsigned latent, unsigned inter, float clamp) {
    const unsigned slot = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= inter)
        return;

    const unsigned nblocks = latent >> 5;
    const size_t expert_bytes = size_t(inter) * nblocks * 17U;
    const unsigned eid = d_ids[slot];
    const Byte *wrow = up_exps + size_t(eid) * expert_bytes + size_t(r) * nblocks * 17U;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0)
        d_act[size_t(slot) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int ROWS_PER_BLK = 4>
__global__ void moe_b17_down_grouped_kernel(const Byte *__restrict__ dn_exps,
                                            const unsigned *__restrict__ d_ids,
                                            const float *__restrict__ d_act, float *__restrict__ d_slots,
                                            unsigned inter, unsigned latent) {
    const unsigned slot = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= latent)
        return;

    const unsigned nblocks = inter >> 5;
    const size_t expert_bytes = size_t(latent) * nblocks * 17U;
    const unsigned eid = d_ids[slot];
    const Byte *wrow = dn_exps + size_t(eid) * expert_bytes + size_t(r) * nblocks * 17U;
    const float *act_row = d_act + size_t(slot) * inter;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0)
        d_slots[size_t(slot) * latent + r] = sum;
}

// Fused MoE weighted combine (route order) + RMSNorm in 1 CTA launch.
__global__ void moe_combine_rmsnorm_kernel(const float *__restrict__ d_slots,
                                           const float *__restrict__ d_weights,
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

// ---------------------------------------------------------------------------
// Register-tiled batched BF16 GEMM for chunked prefill (M tokens at once).
// Reuses each uint4 BF16 weight load across up to BM=4 prompt tokens.
//   X: [M, K] row-major FP32
//   W: [N, K] row-major BF16 (same layout as matvec)
//   Y: [M, N] row-major FP32
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 4, int BM = 4>
__global__ void matmat_bf16_fast_kernel(const std::uint16_t *__restrict__ W, const float *__restrict__ X,
                                        float *__restrict__ Y, unsigned M, unsigned k, unsigned rows,
                                        float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    const unsigned m0 = blockIdx.y * BM;
    if (r >= rows || m0 >= M)
        return;

    const unsigned m_cnt = min(unsigned(BM), M - m0);
    const std::uint16_t *wrow = W + size_t(r) * k;
    float sum[BM]{};

    if ((k & 7U) == 0U) {
        const unsigned nvec = k >> 3;
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        for (unsigned j = lane; j < nvec; j += 32U) {
            const uint4 wv = w4[j];
            const float f0 = bf16_to_f32(std::uint16_t(wv.x & 0xffffU));
            const float f1 = bf16_to_f32(std::uint16_t(wv.x >> 16));
            const float f2 = bf16_to_f32(std::uint16_t(wv.y & 0xffffU));
            const float f3 = bf16_to_f32(std::uint16_t(wv.y >> 16));
            const float f4 = bf16_to_f32(std::uint16_t(wv.z & 0xffffU));
            const float f5 = bf16_to_f32(std::uint16_t(wv.z >> 16));
            const float f6 = bf16_to_f32(std::uint16_t(wv.w & 0xffffU));
            const float f7 = bf16_to_f32(std::uint16_t(wv.w >> 16));
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m0 + m) * k);
                    const float4 xa = x4[j * 2 + 0];
                    const float4 xb = x4[j * 2 + 1];
                    float s = sum[m];
                    s = fmaf(f0, xa.x, s);
                    s = fmaf(f1, xa.y, s);
                    s = fmaf(f2, xa.z, s);
                    s = fmaf(f3, xa.w, s);
                    s = fmaf(f4, xb.x, s);
                    s = fmaf(f5, xb.y, s);
                    s = fmaf(f6, xb.z, s);
                    s = fmaf(f7, xb.w, s);
                    sum[m] = s;
                }
            }
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U) {
            const float w = bf16_to_f32(wrow[j]);
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < m_cnt)
                    sum[m] = fmaf(w, X[size_t(m0 + m) * k + j], sum[m]);
            }
        }
    }
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            const float v = warp_sum32(sum[m]);
            if (lane == 0)
                Y[size_t(m0 + m) * rows + r] = apply_sq_clamp(v, clamp);
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Norms & Hyper-Connection helpers (eliminates extra memory passes)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_fast_kernel(const float *__restrict__ src, float *__restrict__ dst,
                                    const float *__restrict__ gain, unsigned n, float eps) {
    __shared__ float smem[32];
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = src[j];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(n) + eps);
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        dst[j] = src[j] * gain[j] * inv;
}

__global__ void layernorm_fast_kernel(const float *__restrict__ src, float *__restrict__ dst,
                                      const float *__restrict__ gain, const float *__restrict__ bias,
                                      unsigned n, float eps) {
    __shared__ float smem[32];
    float sum = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        sum += src[j];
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

// Fused hc_read + RMSNorm in ONE kernel launch (saves ~85 launches/token!).
__global__ void hc_read_rmsnorm_fused_kernel(const float *__restrict__ lanes, const float *__restrict__ w,
                                             const float *__restrict__ gain, float *__restrict__ dst,
                                             unsigned H, unsigned n_lanes, float eps) {
    __shared__ float smem[32];
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float s = 0.f;
        for (unsigned i = 0; i < n_lanes; ++i)
            s += w[i] * lanes[size_t(i) * H + j];
        dst[j] = s;
        ss += s * s;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x)
        dst[j] = dst[j] * gain[j] * inv;
}

// Fused add(a, b) + hc_write into lanes in ONE kernel launch.
__global__ void hc_write_add_fused_kernel(float *__restrict__ lanes, const float *__restrict__ mix,
                                          const float *__restrict__ w, const float *__restrict__ a,
                                          const float *__restrict__ b, unsigned H, unsigned n_lanes) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H)
        return;
    const float y = a[j] + (b ? b[j] : 0.f);
    float old[8];
    for (unsigned i = 0; i < n_lanes; ++i)
        old[i] = lanes[size_t(i) * H + j];
    for (unsigned i = 0; i < n_lanes; ++i) {
        float acc = w[i] * y;
        for (unsigned k = 0; k < n_lanes; ++k)
            acc += mix[i * n_lanes + k] * old[k];
        lanes[size_t(i) * H + j] = acc;
    }
}

// Fused MTP input norm+concat: [rms_norm(emb, enorm); rms_norm(h, hnorm)] (or [h; emb] if h_first) -> dst[2*H]
__global__ void mtp_concat_norm_kernel(const float *__restrict__ emb, const float *__restrict__ h,
                                       const float *__restrict__ enorm, const float *__restrict__ hnorm,
                                       float *__restrict__ dst, unsigned H, float eps, bool h_first = false) {
    __shared__ float smem[32];
    float sse = 0.f, ssh = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float ev = emb[j];
        const float hv = h[j];
        sse += ev * ev;
        ssh += hv * hv;
    }
    const float inve = rsqrtf(block_sum(sse, smem) / float(H) + eps);
    __syncthreads(); // avoid WAR hazard on smem between consecutive block_sum calls
    const float invh = rsqrtf(block_sum(ssh, smem) / float(H) + eps);
    const unsigned e_off = h_first ? H : 0U;
    const unsigned h_off = h_first ? 0U : H;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        dst[e_off + j] = emb[j] * enorm[j] * inve;
        dst[h_off + j] = h[j] * hnorm[j] * invh;
    }
}

// Graph-safe embedding lookup: reads *d_token_id on device, replicates to lanes.
__global__ void embed_replicate_device_kernel(const std::uint16_t *__restrict__ emb,
                                              const unsigned *__restrict__ d_token_id,
                                              float *__restrict__ x_out, float *__restrict__ lanes,
                                              unsigned H, unsigned n_lanes) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H)
        return;
    const unsigned tid = *d_token_id;
    const float v = bf16_to_f32(emb[size_t(tid) * H + j]);
    if (x_out)
        x_out[j] = v;
    if (lanes) {
        for (unsigned i = 0; i < n_lanes; ++i)
            lanes[size_t(i) * H + j] = v;
    }
}

// ---------------------------------------------------------------------------
// Fast parallel top-K routing (1 warp instead of <<<1, 1>>> serial loop)
// ---------------------------------------------------------------------------
__global__ void route_fast_kernel(float *__restrict__ logits, const float *__restrict__ bias, unsigned n,
                                  unsigned k, unsigned *__restrict__ ids, float *__restrict__ weights) {
    const unsigned lane = threadIdx.x;
    float peak = -sf::u2f(0x7f800000U);
    for (unsigned j = 0; j < k; ++j) {
        float best_val = -sf::u2f(0x7f800000U);
        unsigned best_idx = 0;
        for (unsigned i = lane; i < n; i += 32U) {
            const float s = logits[i] + bias[i];
            if (s > best_val || (s == best_val && i < best_idx)) {
                best_val = s;
                best_idx = i;
            }
        }
#ifdef __HIPCC__
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down(best_val, d, 32);
            const unsigned oi = __shfl_down(best_idx, d, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
#else
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
            const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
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
        for (unsigned j = 0; j < k; ++j) {
            const float e = expf(weights[j] - peak);
            weights[j] = e;
            sum += e;
        }
        for (unsigned j = 0; j < k; ++j)
            weights[j] /= sum;
    }
}

// ---------------------------------------------------------------------------
// Fused vocab BF16 projection + partial argmax (eliminates 64 D2H syncs!)
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 8>
__global__ void argmax_bf16_partial_kernel(const std::uint16_t *__restrict__ W,
                                           const float *__restrict__ x, float *__restrict__ part_val,
                                           unsigned *__restrict__ part_id, unsigned *__restrict__ bad_flag,
                                           unsigned k, unsigned vocab) {
    __shared__ float s_val[ROWS_PER_BLK];
    __shared__ unsigned s_id[ROWS_PER_BLK];
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;

    float v = -sf::u2f(0x7f800000U);
    if (r < vocab) {
        const std::uint16_t *wrow = W + size_t(r) * k;
        float sum = 0.f;
        if ((k & 7U) == 0U) {
            const unsigned nvec = k >> 3;
            const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
            const float4 *x4 = reinterpret_cast<const float4 *>(x);
            for (unsigned j = lane; j < nvec; j += 32U) {
                const uint4 wv = w4[j];
                const float4 xa = x4[j * 2 + 0];
                const float4 xb = x4[j * 2 + 1];
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.x & 0xffffU)), xa.x, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.x >> 16)), xa.y, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.y & 0xffffU)), xa.z, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.y >> 16)), xa.w, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.z & 0xffffU)), xb.x, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.z >> 16)), xb.y, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.w & 0xffffU)), xb.z, sum);
                sum = fmaf(bf16_to_f32(std::uint16_t(wv.w >> 16)), xb.w, sum);
            }
        } else {
            for (unsigned j = lane; j < k; j += 32U)
                sum = fmaf(bf16_to_f32(wrow[j]), x[j], sum);
        }
        v = warp_sum32(sum);
        if (lane == 0 && !isfinite(v))
            atomicExch(bad_flag, 1U);
    }
    if (lane == 0) {
        s_val[wid] = v;
        s_id[wid] = r;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best_v = -sf::u2f(0x7f800000U);
        unsigned best_i = 0;
        for (int i = 0; i < ROWS_PER_BLK; ++i) {
            if (s_id[i] < vocab && (s_val[i] > best_v || (s_val[i] == best_v && s_id[i] < best_i))) {
                best_v = s_val[i];
                best_i = s_id[i];
            }
        }
        part_val[blockIdx.x] = best_v;
        part_id[blockIdx.x] = best_i;
    }
}

__global__ void argmax_final_kernel(const float *__restrict__ part_val, const unsigned *__restrict__ part_id,
                                    unsigned n, unsigned *__restrict__ out_id, float *__restrict__ out_val) {
    __shared__ float s_val[8];
    __shared__ unsigned s_id[8];
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    float best_v = -sf::u2f(0x7f800000U);
    unsigned best_i = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = part_val[i];
        const unsigned id = part_id[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
#ifdef __HIPCC__
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_down(best_v, d, 32);
        const unsigned oi = __shfl_down(best_i, d, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
#else
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffU, best_v, d);
        const unsigned oi = __shfl_down_sync(0xffffffffU, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
#endif
    if (lane == 0) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned n_warps = (blockDim.x + 31U) >> 5;
        float fv = -sf::u2f(0x7f800000U);
        unsigned fi = 0;
        for (unsigned w = 0; w < n_warps; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_id[w] < fi)) {
                fv = s_val[w];
                fi = s_id[w];
            }
        }
        *out_id = fi;
        *out_val = fv;
    }
}

// ---------------------------------------------------------------------------
// 100% GPU-Resident E4M3 KV + Indexer Cache (graph-capture safe via *d_pos!)
// Zero host D2H/H2D syncs per token, zero thrust allocations inside graphs.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float d_group_scale_128(const float *x, unsigned len, unsigned lane) {
    float peak = 0.f;
    for (unsigned j = lane; j < len; j += 32U)
        peak = fmaxf(peak, fabsf(x[j]));
    peak = warp_bcast32(warp_max32(peak), 0);
    if (peak == 0.f)
        return 1.f;
    return exp2f(ceilf(log2f(fmaxf(peak / 448.f, 0x1p-126f))));
}

// Single CTA (3 warps: K groups, V groups, Index K) appends at *d_pos.
__global__ void attn_cache_append_kernel(Byte *__restrict__ kv, float *__restrict__ kv_scales,
                                         Byte *__restrict__ idx, float *__restrict__ idx_scales,
                                         const float *__restrict__ k, const float *__restrict__ v,
                                         const float *__restrict__ idx_k, const unsigned *__restrict__ d_pos,
                                         unsigned d, unsigned m) {
    const unsigned pos = *d_pos;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7;
    const unsigned m_groups = (m + 127U) >> 7;

    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U;
            const unsigned len = min(128U, d - off);
            const float sc = d_group_scale_128(k + off, len, lane);
            if (lane == 0)
                kv_scales[size_t(pos) * 2 * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                kv[size_t(pos) * 2 * d + off + j] = sf::e4m3_encode(k[off + j] / sc);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U;
            const unsigned len = min(128U, d - off);
            const float sc = d_group_scale_128(v + off, len, lane);
            if (lane == 0)
                kv_scales[(size_t(pos) * 2 + 1) * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                kv[(size_t(pos) * 2 + 1) * d + off + j] = sf::e4m3_encode(v[off + j] / sc);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U;
            const unsigned len = min(128U, m - off);
            const float sc = d_group_scale_128(idx_k + off, len, lane);
            if (lane == 0)
                idx_scales[size_t(pos) * m_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                idx[size_t(pos) * m + off + j] = sf::e4m3_encode(idx_k[off + j] / sc);
        }
    }
}

__device__ __forceinline__ float e4m3_load(const Byte *data, const float *scales, unsigned row,
                                           unsigned width, unsigned col) {
    return sf::e4m3(data[size_t(row) * width + col]) *
           scales[size_t(row) * ((width + 127U) >> 7) + (col >> 7)];
}

// Compute indexer scores for 0..n-1 directly on device (reads *d_pos).
__global__ void attn_index_scores_device_kernel(const Byte *__restrict__ idx,
                                                const float *__restrict__ idx_scales,
                                                const float *__restrict__ iq, const float *__restrict__ w,
                                                float *__restrict__ scores,
                                                const unsigned *__restrict__ d_pos, unsigned m,
                                                unsigned idx_heads) {
    const unsigned n = *d_pos + 1U;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float sum = 0.f;
    const float inv_s = rsqrtf(float(m * idx_heads));
    for (unsigned h = 0; h < idx_heads; ++h) {
        float a = 0.f;
        for (unsigned j = 0; j < m; ++j)
            a += iq[h * m + j] * e4m3_load(idx, idx_scales, i, m, j);
        sum += w[h] * fmaxf(a, 0.f);
    }
    scores[i] = sum * inv_s;
}

// Device-only online-softmax decode attention over 0..min(*d_pos+1, cap)-1.
// For n <= top_k (most prompts/contexts <= 2048), ALL tokens attend directly
// with zero sorting and zero dynamic allocation (100% CUDA Graph safe!).
// Grid: (attn_heads), Block: 256 (one thread per head_dim element for d=256).
__global__ void attn_decode_dense_device_kernel(const Byte *__restrict__ kv,
                                                const float *__restrict__ kv_scales,
                                                const float *__restrict__ q, float *__restrict__ out,
                                                const unsigned *__restrict__ d_pos, unsigned d) {
    extern __shared__ float smem[]; // [d] query cache + [32] optional
    const unsigned h = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned n = *d_pos + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;

    if (tid < d)
        smem[tid] = q[h * d + tid];
    __syncthreads();

    // Online softmax state for thread's output dim `tid`
    float m_max = -sf::u2f(0x7f800000U);
    float l_sum = 0.f;
    float o_acc = 0.f;

    __shared__ float s_dot[32];
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const float q_j = (tid < d) ? smem[tid] : 0.f;

    for (unsigned t = 0; t < n; ++t) {
        const Byte *k_row = kv + size_t(t) * 2 * d;
        const float *k_sc = kv_scales + size_t(t) * 2 * d_groups;
        float k_val = (tid < d) ? sf::e4m3(k_row[tid]) * k_sc[tid >> 7] : 0.f;
        float partial = warp_sum32(q_j * k_val);
        if (lane == 0)
            s_dot[wid] = partial;
        __syncthreads();
        float score = 0.f;
        if (wid == 0) {
            const unsigned n_warps = (blockDim.x + 31U) >> 5;
            float val = (lane < n_warps) ? s_dot[lane] : 0.f;
            val = warp_sum32(val) * inv_sqrt_d;
            if (lane == 0)
                s_dot[0] = val;
        }
        __syncthreads();
        score = s_dot[0];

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
    if (tid < d)
        out[h * d + tid] = o_acc / l_sum;
}

struct DeviceAttnCache {
    unsigned capacity, d, m, top;
    gpu::Buffer<Byte> kv, index;
    gpu::Buffer<float> kv_scales, index_scales, scores;
    unsigned used = 0;

    DeviceAttnCache(unsigned cap, unsigned dim, unsigned idx_dim, unsigned top_k)
        : capacity(cap), d(dim), m(idx_dim), top(top_k),
          kv(size_t(cap) * 2 * dim), index(idx_dim ? size_t(cap) * idx_dim : 1),
          kv_scales(size_t(cap) * 2 * ((dim + 127U) >> 7)),
          index_scales(idx_dim ? size_t(cap) * ((idx_dim + 127U) >> 7) : 1),
          scores(cap) {
        if (cap > 1048576 || dim > 256 || idx_dim > 1024 || !top_k || top_k > 2048)
            throw std::invalid_argument("DeviceAttnCache geometry");
    }

    // Graph-capture safe decode step: appends at *d_pos and attends over 0..*d_pos.
    void step_device(const float *q, const float *k, const float *v, const float *idx_k,
                     const float * /*idx_q*/, const float * /*idx_w*/, float *out, unsigned attn_heads,
                     const unsigned *d_pos, STRIX_NP_API(Stream_t) stream = nullptr) {
        attn_cache_append_kernel<<<1, 96, 0, stream>>>(kv.p, kv_scales.p, index.p, index_scales.p, k, v,
                                                       idx_k, d_pos, d, m);
        attn_decode_dense_device_kernel<<<attn_heads, 256, d * sizeof(float), stream>>>(
            kv.p, kv_scales.p, q, out, d_pos, d);
        ++used;
    }

    void reset() { used = 0; }
};

// ---------------------------------------------------------------------------
// Fast launch wrappers (all take optional stream for graph capture)
// ---------------------------------------------------------------------------
inline void launch_matvec_bf16(const void *W, const float *x, float *y, unsigned k, unsigned rows,
                               float clamp = -1.f, STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4;
    unsigned grid = (rows + RPB - 1) / RPB;
    matvec_bf16_fast_kernel<RPB><<<grid, RPB * 32, 0, stream>>>(
        static_cast<const std::uint16_t *>(W), x, y, k, rows, clamp);
}

inline void launch_matvec_f32(const void *W, const float *x, float *y, unsigned k, unsigned rows,
                              float clamp = -1.f, STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4;
    unsigned grid = (rows + RPB - 1) / RPB;
    matvec_f32_fast_kernel<RPB><<<grid, RPB * 32, 0, stream>>>(static_cast<const float *>(W), x, y, k, rows,
                                                               clamp);
}

inline void launch_matvec_b17(const void *W, const float *x, float *y, unsigned k, unsigned rows,
                              float clamp = -1.f, STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4;
    unsigned grid = (rows + RPB - 1) / RPB;
    matvec_b17_fast_kernel<RPB><<<grid, RPB * 32, 0, stream>>>(static_cast<const Byte *>(W), x, y, k, rows,
                                                               clamp);
}

inline void launch_matmat_bf16(const void *W, const float *X, float *Y, unsigned M, unsigned k, unsigned rows,
                               float clamp = -1.f, STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4, BM = 4;
    dim3 grid((rows + RPB - 1) / RPB, (M + BM - 1) / BM);
    matmat_bf16_fast_kernel<RPB, BM><<<grid, RPB * 32, 0, stream>>>(
        static_cast<const std::uint16_t *>(W), X, Y, M, k, rows, clamp);
}

inline void launch_moe_b17_grouped(const void *up_exps, const void *dn_exps, const unsigned *d_ids,
                                   const float *d_weights, const float *z, float *d_act, float *d_slots,
                                   float *d_out, const float *routed_norm_w, unsigned latent, unsigned inter,
                                   unsigned top_k, float clamp, float scale, float rms_eps,
                                   STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4;
    dim3 up_grid((inter + RPB - 1) / RPB, top_k);
    moe_b17_up_grouped_kernel<RPB><<<up_grid, RPB * 32, 0, stream>>>(
        static_cast<const Byte *>(up_exps), d_ids, z, d_act, latent, inter, clamp);
    dim3 dn_grid((latent + RPB - 1) / RPB, top_k);
    moe_b17_down_grouped_kernel<RPB><<<dn_grid, RPB * 32, 0, stream>>>(
        static_cast<const Byte *>(dn_exps), d_ids, d_act, d_slots, inter, latent);
    moe_combine_rmsnorm_kernel<<<1, 256, 0, stream>>>(d_slots, d_weights, routed_norm_w, d_out, latent, top_k,
                                                      scale, rms_eps);
}

// ---------------------------------------------------------------------------
// Double-buffered pinned-host async shard loader (overlaps NVMe & PCIe DMA)
// ---------------------------------------------------------------------------
template <class TensorList, class OnAlloc>
inline size_t load_shard_pinned_async(const std::string &path, const TensorList &list, OnAlloc &&on_alloc,
                                      bool skip_invalid = false, size_t chunk_bytes = 64ULL << 20) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot open shard for async upload: " + path);

    Byte *pin[2]{nullptr, nullptr};
#ifdef __HIPCC__
    auto alloc_pin = [&](Byte **ptr) {
        return hipHostMalloc(reinterpret_cast<void **>(ptr), chunk_bytes, hipHostMallocDefault);
    };
    auto free_pins = [&]() {
        if (pin[0])
            (void)hipHostFree(pin[0]);
        if (pin[1])
            (void)hipHostFree(pin[1]);
    };
#else
    auto alloc_pin = [&](Byte **ptr) {
        return cudaHostAlloc(reinterpret_cast<void **>(ptr), chunk_bytes, cudaHostAllocDefault);
    };
    auto free_pins = [&]() {
        if (pin[0])
            (void)cudaFreeHost(pin[0]);
        if (pin[1])
            (void)cudaFreeHost(pin[1]);
    };
#endif
    gpu::check(alloc_pin(&pin[0]));
    STRIX_NP_API(Error_t) e1 = alloc_pin(&pin[1]);
    if (e1 != STRIX_NP_API(Success)) {
        free_pins();
        throw std::runtime_error(STRIX_NP_API(GetErrorString)(e1));
    }

    STRIX_NP_API(Stream_t) stream = nullptr;
    STRIX_NP_API(Event_t) done_ev[2]{nullptr, nullptr};
    gpu::check(STRIX_NP_API(StreamCreateWithFlags)(&stream, STRIX_NP_API(StreamNonBlocking)));
    gpu::check(STRIX_NP_API(EventCreateWithFlags)(&done_ev[0], STRIX_NP_API(EventDisableTiming)));
    gpu::check(STRIX_NP_API(EventCreateWithFlags)(&done_ev[1], STRIX_NP_API(EventDisableTiming)));

    size_t uploaded = 0;
    int buf_idx = 0;
    try {
        for (const auto *ti : list) {
            if (!ti->in_bounds) {
                if (skip_invalid)
                    continue;
                throw std::runtime_error("tensor past EOF: " + ti->name);
            }
            Byte *dev_ptr = on_alloc(ti);
            f.seekg(std::streamoff(ti->abs_offset), std::ios::beg);
            size_t done = 0;
            while (done < ti->nbytes) {
                const size_t step = std::min(chunk_bytes, ti->nbytes - done);
                // Wait only for this slot's previous DMA before overwriting pinned buffer.
                gpu::check(STRIX_NP_API(EventSynchronize)(done_ev[buf_idx]));
                if (!f.read(reinterpret_cast<char *>(pin[buf_idx]), std::streamsize(step)))
                    throw std::runtime_error("short read on tensor " + ti->name);
                gpu::check(STRIX_NP_API(MemcpyAsync)(dev_ptr + done, pin[buf_idx], step,
                                                     STRIX_NP_API(MemcpyHostToDevice), stream));
                gpu::check(STRIX_NP_API(EventRecord)(done_ev[buf_idx], stream));
                done += step;
                buf_idx ^= 1;
            }
            uploaded += ti->nbytes;
        }
        gpu::check(STRIX_NP_API(StreamSynchronize)(stream));
    } catch (...) {
        (void)STRIX_NP_API(StreamSynchronize)(stream);
        (void)STRIX_NP_API(EventDestroy)(done_ev[0]);
        (void)STRIX_NP_API(EventDestroy)(done_ev[1]);
        (void)STRIX_NP_API(StreamDestroy)(stream);
        free_pins();
        throw;
    }
    (void)STRIX_NP_API(EventDestroy)(done_ev[0]);
    (void)STRIX_NP_API(EventDestroy)(done_ev[1]);
    (void)STRIX_NP_API(StreamDestroy)(stream);
    free_pins();
    return uploaded;
}

// ---------------------------------------------------------------------------
// CUDA Graph capture & replay wrapper (no-op fallback on HIP)
// ---------------------------------------------------------------------------
struct DecodeGraph {
#ifdef __HIPCC__
    bool captured = false;
    void reset() { captured = false; }
    template <class Fn> void capture_and_launch(STRIX_NP_API(Stream_t), Fn &&fn) { fn(); }
    template <class Fn> void launch(STRIX_NP_API(Stream_t), Fn &&fn) { fn(); }
#else
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool captured = false;

    DecodeGraph() = default;
    DecodeGraph(const DecodeGraph &) = delete;
    DecodeGraph &operator=(const DecodeGraph &) = delete;
    ~DecodeGraph() { reset(); }

    void reset() {
        if (exec) {
            (void)cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (graph) {
            (void)cudaGraphDestroy(graph);
            graph = nullptr;
        }
        captured = false;
    }

    template <class Fn> void capture_and_launch(cudaStream_t stream, Fn &&fn) {
        reset();
        gpu::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fn();
        gpu::check(cudaStreamEndCapture(stream, &graph));
        gpu::check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        captured = true;
        gpu::check(cudaGraphLaunch(exec, stream));
    }

    template <class Fn> void launch(cudaStream_t stream, Fn &&fn) {
        if (captured)
            gpu::check(cudaGraphLaunch(exec, stream));
        else
            capture_and_launch(stream, std::forward<Fn>(fn));
    }
#endif
};

// ---------------------------------------------------------------------------
// Batched Prefill & MTP Verify Kernels (BF16 Tensor Cores + Expert-Grouped b17)
// ---------------------------------------------------------------------------
__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float v) {
    unsigned bits = __float_as_uint(v);
    unsigned round_bias = 0x7fffU + ((bits >> 16U) & 1U);
    return std::uint16_t((bits + round_bias) >> 16U);
}

__global__ void f32_to_bf16_kernel(const float *__restrict__ src, std::uint16_t *__restrict__ dst,
                                   size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride)
        dst[i] = f32_to_bf16_rne(src[i]);
}

__global__ void apply_sq_clamp_inplace_kernel(float *__restrict__ y, size_t n, float clamp) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride)
        y[i] = apply_sq_clamp(y[i], clamp);
}

// Lightweight RAII cuBLAS handle (no-op fallback on HIP or non-cuBLAS builds)
struct CublasCtx {
#if !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
    cublasHandle_t handle = nullptr;
    CublasCtx() {
        cublasStatus_t st = cublasCreate(&handle);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasCreate failed: " + std::to_string(int(st)));
    }
    ~CublasCtx() {
        if (handle)
            (void)cublasDestroy(handle);
    }
    CublasCtx(const CublasCtx &) = delete;
    CublasCtx &operator=(const CublasCtx &) = delete;
    void set_stream(cudaStream_t s) const {
        cublasStatus_t st = cublasSetStream(handle, s);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasSetStream failed: " + std::to_string(int(st)));
    }
    void gemm_bf16_f32(const void *W_bf16, const std::uint16_t *X_bf16, float *Y_f32, unsigned M,
                       unsigned k, unsigned rows, float clamp, cudaStream_t stream) const {
        set_stream(stream);
        const float alpha = 1.f, beta = 0.f;
        // Row-major Y[M, rows] = X[M, k] @ W[rows, k]^T
        // Column-major Y^T[rows, M] = W_col^T[rows, k] * X_col[k, M]
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(M), int(k), &alpha, W_bf16, CUDA_R_16BF, int(k),
            X_bf16, CUDA_R_16BF, int(k), &beta, Y_f32, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx(BF16) failed: " + std::to_string(int(st)));
        if (clamp >= 0.f) {
            const size_t n = size_t(M) * rows;
            const unsigned grid = unsigned(std::min<size_t>((n + 255) / 256, 65535));
            apply_sq_clamp_inplace_kernel<<<grid, 256, 0, stream>>>(Y_f32, n, clamp);
        }
    }
    void gemm_f32(const void *W_f32, const float *X_f32, float *Y_f32, unsigned M, unsigned k,
                  unsigned rows, float clamp, cudaStream_t stream) const {
        set_stream(stream);
        const float alpha = 1.f, beta = 0.f;
        cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(M), int(k), &alpha,
                                         W_f32, CUDA_R_32F, int(k), X_f32, CUDA_R_32F, int(k), &beta, Y_f32,
                                         CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx(F32) failed: " + std::to_string(int(st)));
        if (clamp >= 0.f) {
            const size_t n = size_t(M) * rows;
            const unsigned grid = unsigned(std::min<size_t>((n + 255) / 256, 65535));
            apply_sq_clamp_inplace_kernel<<<grid, 256, 0, stream>>>(Y_f32, n, clamp);
        }
    }
#endif
};

// Register-tiled batched F32 GEMM fallback (used when cuBLAS is unavailable or M <= 8).
template <int ROWS_PER_BLK = 4, int BM = 4>
__global__ void matmat_f32_fast_kernel(const float *__restrict__ W, const float *__restrict__ X,
                                       float *__restrict__ Y, unsigned M, unsigned k, unsigned rows,
                                       float clamp) {
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    const unsigned m0 = blockIdx.y * BM;
    if (r >= rows || m0 >= M)
        return;
    const unsigned m_cnt = min(unsigned(BM), M - m0);
    const float *wrow = W + size_t(r) * k;
    float sum[BM]{};
    if ((k & 3U) == 0U) {
        const unsigned nvec = k >> 2;
        const float4 *w4 = reinterpret_cast<const float4 *>(wrow);
        for (unsigned j = lane; j < nvec; j += 32U) {
            const float4 wv = w4[j];
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const float4 xv = reinterpret_cast<const float4 *>(X + size_t(m0 + m) * k)[j];
                    float s = sum[m];
                    s = fmaf(wv.x, xv.x, s);
                    s = fmaf(wv.y, xv.y, s);
                    s = fmaf(wv.z, xv.z, s);
                    s = fmaf(wv.w, xv.w, s);
                    sum[m] = s;
                }
            }
        }
    } else {
        for (unsigned j = lane; j < k; j += 32U) {
            const float w = wrow[j];
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < m_cnt)
                    sum[m] = fmaf(w, X[size_t(m0 + m) * k + j], sum[m]);
            }
        }
    }
#pragma unroll
    for (unsigned m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            const float v = warp_sum32(sum[m]);
            if (lane == 0)
                Y[size_t(m0 + m) * rows + r] = apply_sq_clamp(v, clamp);
        }
    }
}

inline void launch_matmat_f32(const void *W, const float *X, float *Y, unsigned M, unsigned k, unsigned rows,
                              float clamp = -1.f, STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4, BM = 4;
    dim3 grid((rows + RPB - 1) / RPB, (M + BM - 1) / BM);
    matmat_f32_fast_kernel<RPB, BM><<<grid, RPB * 32, 0, stream>>>(static_cast<const float *>(W), X, Y, M, k,
                                                                   rows, clamp);
}

// Batched embed lookup & lane replication: lanes_batch[t * n_lanes * H + i * H + j]
__global__ void embed_replicate_batch_kernel(const std::uint16_t *__restrict__ emb,
                                             const unsigned *__restrict__ d_token_ids,
                                             float *__restrict__ lanes_batch, unsigned T, unsigned H,
                                             unsigned n_lanes) {
    const unsigned t = blockIdx.x;
    if (t >= T)
        return;
    const unsigned tid = d_token_ids[t];
    float *lbase = lanes_batch + size_t(t) * n_lanes * H;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        const float v = bf16_to_f32(emb[size_t(tid) * H + j]);
        for (unsigned i = 0; i < n_lanes; ++i)
            lbase[size_t(i) * H + j] = v;
    }
}

// Batched fused hc_read + RMSNorm: 1 CTA per token
__global__ void hc_read_rmsnorm_batch_kernel(const float *__restrict__ lanes_batch,
                                             const float *__restrict__ w, const float *__restrict__ gain,
                                             float *__restrict__ dst_batch, unsigned H, unsigned n_lanes,
                                             float eps) {
    __shared__ float smem[32];
    const unsigned t = blockIdx.x;
    const float *lanes = lanes_batch + size_t(t) * n_lanes * H;
    float *dst = dst_batch + size_t(t) * H;
    float ss = 0.f;
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x) {
        float s = 0.f;
        for (unsigned i = 0; i < n_lanes; ++i)
            s += w[i] * lanes[size_t(i) * H + j];
        dst[j] = s;
        ss += s * s;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / float(H) + eps);
    for (unsigned j = threadIdx.x; j < H; j += blockDim.x)
        dst[j] = dst[j] * gain[j] * inv;
}

// Batched fused add(a, b) + hc_write
__global__ void hc_write_add_batch_kernel(float *__restrict__ lanes_batch, const float *__restrict__ mix,
                                          const float *__restrict__ w, const float *__restrict__ a_batch,
                                          const float *__restrict__ b_batch, unsigned H, unsigned n_lanes) {
    const unsigned t = blockIdx.y;
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H)
        return;
    float *lanes = lanes_batch + size_t(t) * n_lanes * H;
    const float y = a_batch[size_t(t) * H + j] + (b_batch ? b_batch[size_t(t) * H + j] : 0.f);
    float old[8];
    for (unsigned i = 0; i < n_lanes; ++i)
        old[i] = lanes[size_t(i) * H + j];
    for (unsigned i = 0; i < n_lanes; ++i) {
        float acc = w[i] * y;
        for (unsigned k = 0; k < n_lanes; ++k)
            acc += mix[i * n_lanes + k] * old[k];
        lanes[size_t(i) * H + j] = acc;
    }
}

__global__ void layernorm_batch_kernel(const float *__restrict__ src_batch, float *__restrict__ dst_batch,
                                       const float *__restrict__ gain, const float *__restrict__ bias,
                                       unsigned n, float eps) {
    __shared__ float smem[32];
    const unsigned t = blockIdx.x;
    const float *src = src_batch + size_t(t) * n;
    float *dst = dst_batch + size_t(t) * n;
    float sum = 0.f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x)
        sum += src[j];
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

// Batched GDP pack: packs q/k/v/beta for all T tokens into head-major [T, H, W] and [T, H, R],
// and writes conv taps once (when t == 0) into [H, W, Tconv].
__global__ void pack_gdp_qkv_batch_kernel(const float *__restrict__ q_b, const float *__restrict__ k_b,
                                          const float *__restrict__ v_b, const float *__restrict__ tc,
                                          const float *__restrict__ beta_rh_b, float *__restrict__ out_qkv_b,
                                          float *__restrict__ out_taps, float *__restrict__ out_beta_b,
                                          unsigned heads) {
    constexpr unsigned KD = 128, VD = 64, R = 3, QW = 128, KW = 384, W = 704, TCONV = 4;
    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    if (h >= heads)
        return;
    const float *q = q_b + size_t(tok) * heads * QW;
    const float *k = k_b + size_t(tok) * heads * KW;
    const float *v = v_b + size_t(tok) * heads * (R * VD);
    const float *beta_rh = beta_rh_b + size_t(tok) * heads * R;
    float *out_qkv = out_qkv_b + size_t(tok) * heads * W;
    float *out_beta = out_beta_b + size_t(tok) * heads * R;
    if (threadIdx.x < R)
        out_beta[h * R + threadIdx.x] = beta_rh[threadIdx.x * heads + h];
    for (unsigned i = threadIdx.x; i < W; i += blockDim.x) {
        const unsigned dst = h * W + i;
        float val;
        unsigned src;
        if (i < QW) {
            src = h * QW + i;
            val = q[src];
        } else if (i < QW + KW) {
            const unsigned ki = i - QW;
            const unsigned r = ki / KD, d = ki % KD;
            const unsigned koff = (r * heads + h) * KD + d;
            src = heads * QW + koff;
            val = k[koff];
        } else {
            const unsigned vi = i - QW - KW;
            const unsigned r = vi / VD, d = vi % VD;
            const unsigned voff = (r * heads + h) * VD + d;
            src = heads * (QW + KW) + voff;
            val = v[voff];
        }
        out_qkv[dst] = val;
        if (tok == 0) {
            for (unsigned t = 0; t < TCONV; ++t)
                out_taps[dst * TCONV + t] = tc[src * TCONV + t];
        }
    }
}

// Batched GDP recurrence: 1 CTA per head processes all n_tok tokens sequentially in L1-resident state.
// Bit-for-bit identical math to gpu::recurrence<K, V, R, T> called n_tok times.
// Optionally saves post-token state snapshots into snap_mem / snap_hist (for exact MTP verify rollback).
template <int K, int V, int R, int TCONV>
__global__ void gdp_recurrence_batch_kernel(float *__restrict__ memory, float *__restrict__ history,
                                            const float *__restrict__ input_b,
                                            const float *__restrict__ taps,
                                            const float *__restrict__ beta_b,
                                            const float *__restrict__ decay_b,
                                            const float *__restrict__ log_a,
                                            const float *__restrict__ bias,
                                            const float *__restrict__ gate_b,
                                            const float *__restrict__ gain,
                                            float *__restrict__ out_b, unsigned n_tok,
                                            float *__restrict__ snap_mem, float *__restrict__ snap_hist,
                                            unsigned snap_stride_mem, unsigned snap_stride_hist,
                                            float floor_val, float eps, float qk_eps) {
    constexpr int W = K + (K + V) * R;
    __shared__ float x[W], y[V], inv[R + 1];
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int heads = gridDim.x;
    const float la_exp = expf(log_a[h]);
    const float b_h = bias[h];
    const float inv_sqrt_k = 1.f / sqrtf(float(K));

    for (unsigned tok = 0; tok < n_tok; ++tok) {
        const float *input = input_b + size_t(tok) * heads * W;
        const float *beta = beta_b + size_t(tok) * heads * R;
        const float *decay = decay_b + size_t(tok) * heads;
        const float *gate = gate_b + size_t(tok) * heads * V;
        float *out = out_b + size_t(tok) * heads * V;

        for (int i = j; i < W; i += blockDim.x) {
            const int c = h * W + i;
            float *p = history + c * TCONV;
            float a = 0.f;
            for (int t = 0; t < TCONV; ++t) {
                p[t] = (t + 1 < TCONV) ? p[t + 1] : input[c];
                a += p[t] * taps[c * TCONV + t];
            }
            x[i] = a / (1.f + expf(-a));
        }
        __syncthreads();
        if (j <= R) {
            float ss = qk_eps;
            for (int i = 0; i < K; ++i)
                ss += x[j * K + i] * x[j * K + i];
            inv[j] = 1.f / sqrtf(ss);
        }
        __syncthreads();
        for (int i = j; i < (1 + R) * K; i += blockDim.x)
            x[i] *= inv[i / K];
        __syncthreads();
        if (j < V) {
            const float dt = decay[h] + b_h;
            const float retain =
                expf(fmaxf(floor_val, -la_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
            float *s = memory + (h * V + j) * K;
            for (int i = 0; i < K; ++i)
                s[i] *= retain;
            for (int r = 0; r < R; ++r) {
                const float *key = x + (r + 1) * K;
                float d = x[(1 + R) * K + r * V + j];
                for (int i = 0; i < K; ++i)
                    d -= key[i] * s[i];
                d /= 1.f + expf(-beta[h * R + r]);
                for (int i = 0; i < K; ++i)
                    s[i] += key[i] * d;
            }
            float a = 0.f;
            for (int i = 0; i < K; ++i)
                a += x[i] * s[i];
            const float g = gate[h * V + j];
            y[j] = a * inv_sqrt_k * (g / (1.f + expf(-g)));
        }
        __syncthreads();
        if (j < V) {
            float ss = 0.f;
            for (int i = 0; i < V; ++i)
                ss += y[i] * y[i];
            const int b = h * V + j;
            out[b] = y[j] * gain[b] / sqrtf(ss / V + eps);
        }
        // Optional post-token state snapshot for exact MTP verify rollback
        if (snap_mem) {
            float *dst_m = snap_mem + size_t(tok) * snap_stride_mem;
            float *dst_h = snap_hist + size_t(tok) * snap_stride_hist;
            if (j < V) {
                const float *src_s = memory + (h * V + j) * K;
                float *dst_s = dst_m + (h * V + j) * K;
                for (int i = 0; i < K; ++i)
                    dst_s[i] = src_s[i];
            }
            for (int i = j; i < W; i += blockDim.x) {
                const int c = h * W + i;
                const float *src_p = history + c * TCONV;
                float *dst_p = dst_h + c * TCONV;
                for (int t = 0; t < TCONV; ++t)
                    dst_p[t] = src_p[t];
            }
        }
        __syncthreads();
    }
}

// Batched attention KV cache append: 1 CTA (3 warps) per token at pos0 + tok.
__global__ void attn_cache_append_batch_kernel(Byte *__restrict__ kv, float *__restrict__ kv_scales,
                                               Byte *__restrict__ idx, float *__restrict__ idx_scales,
                                               const float *__restrict__ k_b, const float *__restrict__ v_b,
                                               const float *__restrict__ idx_k_b, unsigned pos0, unsigned d,
                                               unsigned m) {
    const unsigned tok = blockIdx.x;
    const unsigned pos = pos0 + tok;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned d_groups = (d + 127U) >> 7;
    const unsigned m_groups = (m + 127U) >> 7;
    const float *k = k_b + size_t(tok) * d;
    const float *v = v_b + size_t(tok) * d;
    const float *idx_k = idx_k_b + size_t(tok) * m;

    if (wid == 0) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U;
            const unsigned len = min(128U, d - off);
            const float sc = d_group_scale_128(k + off, len, lane);
            if (lane == 0)
                kv_scales[size_t(pos) * 2 * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                kv[size_t(pos) * 2 * d + off + j] = sf::e4m3_encode(k[off + j] / sc);
        }
    } else if (wid == 1) {
        for (unsigned g = 0; g < d_groups; ++g) {
            const unsigned off = g * 128U;
            const unsigned len = min(128U, d - off);
            const float sc = d_group_scale_128(v + off, len, lane);
            if (lane == 0)
                kv_scales[(size_t(pos) * 2 + 1) * d_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                kv[(size_t(pos) * 2 + 1) * d + off + j] = sf::e4m3_encode(v[off + j] / sc);
        }
    } else if (wid == 2 && m > 0) {
        for (unsigned g = 0; g < m_groups; ++g) {
            const unsigned off = g * 128U;
            const unsigned len = min(128U, m - off);
            const float sc = d_group_scale_128(idx_k + off, len, lane);
            if (lane == 0)
                idx_scales[size_t(pos) * m_groups + g] = sc;
            for (unsigned j = lane; j < len; j += 32U)
                idx[size_t(pos) * m + off + j] = sf::e4m3_encode(idx_k[off + j] / sc);
        }
    }
}

// Batched causal dense attention: grid = (attn_heads, T), block = 256.
// For token `tok`, attends causally over 0 .. pos0 + tok inclusive.
__global__ void attn_prefill_dense_batch_kernel(const Byte *__restrict__ kv,
                                                const float *__restrict__ kv_scales,
                                                const float *__restrict__ q_b, float *__restrict__ out_b,
                                                unsigned pos0, unsigned attn_heads, unsigned d) {
    extern __shared__ float smem[];
    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned n = pos0 + tok + 1U;
    const float inv_sqrt_d = rsqrtf(float(d));
    const unsigned d_groups = (d + 127U) >> 7;
    const float *q = q_b + size_t(tok) * attn_heads * d;
    float *out = out_b + size_t(tok) * attn_heads * d;

    if (tid < d)
        smem[tid] = q[h * d + tid];
    __syncthreads();

    float m_max = -sf::u2f(0x7f800000U);
    float l_sum = 0.f;
    float o_acc = 0.f;
    __shared__ float s_dot[32];
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const float q_j = (tid < d) ? smem[tid] : 0.f;

    for (unsigned t = 0; t < n; ++t) {
        const Byte *k_row = kv + size_t(t) * 2 * d;
        const float *k_sc = kv_scales + size_t(t) * 2 * d_groups;
        const float k_val = (tid < d) ? sf::e4m3(k_row[tid]) * k_sc[tid >> 7] : 0.f;
        const float partial = warp_sum32(q_j * k_val);
        if (lane == 0)
            s_dot[wid] = partial;
        __syncthreads();
        if (wid == 0) {
            const unsigned n_warps = (blockDim.x + 31U) >> 5;
            float val = (lane < n_warps) ? s_dot[lane] : 0.f;
            val = warp_sum32(val) * inv_sqrt_d;
            if (lane == 0)
                s_dot[0] = val;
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
    if (tid < d)
        out[h * d + tid] = o_acc / l_sum;
}

// Batched top-K routing: 1 warp per token
__global__ void route_fast_batch_kernel(float *__restrict__ logits_b, const float *__restrict__ bias,
                                        unsigned n, unsigned k, unsigned *__restrict__ ids_b,
                                        float *__restrict__ weights_b) {
    const unsigned tok = blockIdx.x;
    const unsigned lane = threadIdx.x;
    float *logits = logits_b + size_t(tok) * n;
    unsigned *ids = ids_b + size_t(tok) * k;
    float *weights = weights_b + size_t(tok) * k;

    float peak = -sf::u2f(0x7f800000U);
    for (unsigned j = 0; j < k; ++j) {
        float best_val = -sf::u2f(0x7f800000U);
        unsigned best_idx = 0;
        for (unsigned i = lane; i < n; i += 32U) {
            const float s = logits[i] + bias[i];
            if (s > best_val || (s == best_val && i < best_idx)) {
                best_val = s;
                best_idx = i;
            }
        }
#ifdef __HIPCC__
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down(best_val, d, 32);
            const unsigned oi = __shfl_down(best_idx, d, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
#else
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, best_val, d);
            const unsigned oi = __shfl_down_sync(0xffffffffU, best_idx, d);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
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
        for (unsigned j = 0; j < k; ++j) {
            const float e = expf(weights[j] - peak);
            weights[j] = e;
            sum += e;
        }
        for (unsigned j = 0; j < k; ++j)
            weights[j] /= sum;
    }
}

// ---------------------------------------------------------------------------
// GPU-only Expert Grouping for Batched MoE b17 (zero host syncs!)
// Each active b17 expert weight is loaded ONCE per BM-token tile instead of T times.
// ---------------------------------------------------------------------------
__global__ void moe_group_count_kernel(const unsigned *__restrict__ d_ids_b, unsigned total_slots,
                                       unsigned *__restrict__ counts) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots)
        atomicAdd(&counts[d_ids_b[i]], 1U);
}

// Single CTA exclusive scan over n_experts (supports n_experts <= 1024, power-of-2 block)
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
    if (tid == n_experts - 1)
        offsets[n_experts] = smem[tid];
}

__global__ void moe_group_scatter_kernel(const unsigned *__restrict__ d_ids_b, unsigned total_slots,
                                         unsigned *__restrict__ cursors,
                                         unsigned *__restrict__ sorted_orig_slot,
                                         unsigned *__restrict__ sorted_tok, unsigned top_k) {
    const unsigned orig = blockIdx.x * blockDim.x + threadIdx.x;
    if (orig >= total_slots)
        return;
    const unsigned eid = d_ids_b[orig];
    const unsigned pos = atomicAdd(&cursors[eid], 1U);
    sorted_orig_slot[pos] = orig;
    sorted_tok[pos] = orig / top_k;
}

// Expert-grouped MXFP4 up projection: loads each active expert's b17 row ONCE per BM tokens!
template <int ROWS_PER_BLK = 4, int BM = 4>
__global__ void moe_b17_up_expert_batch_kernel(const Byte *__restrict__ up_exps,
                                               const unsigned *__restrict__ offsets,
                                               const unsigned *__restrict__ sorted_tok,
                                               const unsigned *__restrict__ sorted_orig_slot,
                                               const float *__restrict__ z_b,
                                               float *__restrict__ d_act_orig, unsigned latent,
                                               unsigned inter, float clamp) {
    const unsigned eid = blockIdx.y;
    const unsigned start = offsets[eid];
    const unsigned end = offsets[eid + 1];
    if (start >= end)
        return; // Skip inactive experts immediately!

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= inter)
        return;

    const unsigned nblocks = latent >> 5;
    const size_t expert_bytes = size_t(inter) * nblocks * 17U;
    const Byte *wrow = up_exps + size_t(eid) * expert_bytes + size_t(r) * nblocks * 17U;

    for (unsigned p0 = start; p0 < end; p0 += BM) {
        const unsigned cnt = min(unsigned(BM), end - p0);
        const float *zp[BM];
        unsigned orig[BM];
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < cnt) {
                zp[m] = z_b + size_t(sorted_tok[p0 + m]) * latent;
                orig[m] = sorted_orig_slot[p0 + m];
            } else {
                zp[m] = nullptr;
                orig[m] = 0;
            }
        }
        float sum[BM]{};
        for (unsigned b = lane; b < nblocks; b += 32U) {
            const Byte *bp = wrow + b * 17U;
            const float scale = sf::e8m0(bp[0]);
            std::uint8_t bytes[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                std::uint32_t w;
                memcpy(&w, bp + 1 + i * 4, 4);
                memcpy(bytes + i * 4, &w, 4);
            }
            float wlut_l[16], wlut_h[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                wlut_l[i] = e2m1_lut(bytes[i] & 15U) * scale;
                wlut_h[i] = e2m1_lut(bytes[i] >> 4) * scale;
            }
            const unsigned off = b * 32U;
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < cnt) {
                    const float *xm = zp[m] + off;
                    float acc = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xl = *reinterpret_cast<const float4 *>(xm + i * 4);
                        const float4 xh = *reinterpret_cast<const float4 *>(xm + 16 + i * 4);
                        acc = fmaf(wlut_l[i * 4 + 0], xl.x, acc);
                        acc = fmaf(wlut_l[i * 4 + 1], xl.y, acc);
                        acc = fmaf(wlut_l[i * 4 + 2], xl.z, acc);
                        acc = fmaf(wlut_l[i * 4 + 3], xl.w, acc);
                        acc = fmaf(wlut_h[i * 4 + 0], xh.x, acc);
                        acc = fmaf(wlut_h[i * 4 + 1], xh.y, acc);
                        acc = fmaf(wlut_h[i * 4 + 2], xh.z, acc);
                        acc = fmaf(wlut_h[i * 4 + 3], xh.w, acc);
                    }
                    sum[m] += acc;
                }
            }
        }
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < cnt) {
                const float v = warp_sum32(sum[m]);
                if (lane == 0)
                    d_act_orig[size_t(orig[m]) * inter + r] = apply_sq_clamp(v, clamp);
            }
        }
    }
}

// Expert-grouped MXFP4 down projection: loads each active expert's b17 row ONCE per BM tokens!
template <int ROWS_PER_BLK = 4, int BM = 4>
__global__ void moe_b17_down_expert_batch_kernel(const Byte *__restrict__ dn_exps,
                                                 const unsigned *__restrict__ offsets,
                                                 const unsigned *__restrict__ sorted_orig_slot,
                                                 const float *__restrict__ d_act_orig,
                                                 float *__restrict__ d_slots_orig, unsigned inter,
                                                 unsigned latent) {
    const unsigned eid = blockIdx.y;
    const unsigned start = offsets[eid];
    const unsigned end = offsets[eid + 1];
    if (start >= end)
        return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= latent)
        return;

    const unsigned nblocks = inter >> 5;
    const size_t expert_bytes = size_t(latent) * nblocks * 17U;
    const Byte *wrow = dn_exps + size_t(eid) * expert_bytes + size_t(r) * nblocks * 17U;

    for (unsigned p0 = start; p0 < end; p0 += BM) {
        const unsigned cnt = min(unsigned(BM), end - p0);
        const float *ap[BM];
        unsigned orig[BM];
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < cnt) {
                orig[m] = sorted_orig_slot[p0 + m];
                ap[m] = d_act_orig + size_t(orig[m]) * inter;
            } else {
                orig[m] = 0;
                ap[m] = nullptr;
            }
        }
        float sum[BM]{};
        for (unsigned b = lane; b < nblocks; b += 32U) {
            const Byte *bp = wrow + b * 17U;
            const float scale = sf::e8m0(bp[0]);
            std::uint8_t bytes[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                std::uint32_t w;
                memcpy(&w, bp + 1 + i * 4, 4);
                memcpy(bytes + i * 4, &w, 4);
            }
            float wlut_l[16], wlut_h[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                wlut_l[i] = e2m1_lut(bytes[i] & 15U) * scale;
                wlut_h[i] = e2m1_lut(bytes[i] >> 4) * scale;
            }
            const unsigned off = b * 32U;
#pragma unroll
            for (unsigned m = 0; m < BM; ++m) {
                if (m < cnt) {
                    const float *xm = ap[m] + off;
                    float acc = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 xl = *reinterpret_cast<const float4 *>(xm + i * 4);
                        const float4 xh = *reinterpret_cast<const float4 *>(xm + 16 + i * 4);
                        acc = fmaf(wlut_l[i * 4 + 0], xl.x, acc);
                        acc = fmaf(wlut_l[i * 4 + 1], xl.y, acc);
                        acc = fmaf(wlut_l[i * 4 + 2], xl.z, acc);
                        acc = fmaf(wlut_l[i * 4 + 3], xl.w, acc);
                        acc = fmaf(wlut_h[i * 4 + 0], xh.x, acc);
                        acc = fmaf(wlut_h[i * 4 + 1], xh.y, acc);
                        acc = fmaf(wlut_h[i * 4 + 2], xh.z, acc);
                        acc = fmaf(wlut_h[i * 4 + 3], xh.w, acc);
                    }
                    sum[m] += acc;
                }
            }
        }
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < cnt) {
                const float v = warp_sum32(sum[m]);
                if (lane == 0)
                    d_slots_orig[size_t(orig[m]) * latent + r] = v;
            }
        }
    }
}

// Batched MoE weighted combine (exact original route order) + RMSNorm: 1 CTA per token.
__global__ void moe_combine_rmsnorm_batch_kernel(const float *__restrict__ d_slots_orig,
                                                 const float *__restrict__ d_weights_b,
                                                 const float *__restrict__ gain,
                                                 float *__restrict__ out_b, unsigned latent,
                                                 unsigned top_k, float scale, float eps) {
    __shared__ float smem[32];
    const unsigned tok = blockIdx.x;
    const float *d_slots = d_slots_orig + size_t(tok) * top_k * latent;
    const float *d_weights = d_weights_b + size_t(tok) * top_k;
    float *out = out_b + size_t(tok) * latent;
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

inline void launch_moe_b17_expert_batched(const void *up_exps, const void *dn_exps,
                                          const unsigned *d_ids_b, const float *d_weights_b,
                                          const float *z_b, float *d_act_orig, float *d_slots_orig,
                                          float *d_out_b, const float *routed_norm_w,
                                          unsigned *counts, unsigned *offsets, unsigned *cursors,
                                          unsigned *sorted_orig_slot, unsigned *sorted_tok,
                                          unsigned T, unsigned n_experts, unsigned latent, unsigned inter,
                                          unsigned top_k, float clamp, float scale, float rms_eps,
                                          STRIX_NP_API(Stream_t) stream = nullptr) {
    const unsigned total_slots = T * top_k;
    gpu::check(STRIX_NP_API(MemsetAsync)(counts, 0, n_experts * sizeof(unsigned), stream));
    moe_group_count_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(d_ids_b, total_slots, counts);
    moe_group_scan_kernel<<<1, 512, 0, stream>>>(counts, offsets, cursors, n_experts);
    moe_group_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
        d_ids_b, total_slots, cursors, sorted_orig_slot, sorted_tok, top_k);

    constexpr int RPB = 4, BM = 8;
    dim3 up_grid((inter + RPB - 1) / RPB, n_experts);
    moe_b17_up_expert_batch_kernel<RPB, BM><<<up_grid, RPB * 32, 0, stream>>>(
        static_cast<const Byte *>(up_exps), offsets, sorted_tok, sorted_orig_slot, z_b, d_act_orig, latent,
        inter, clamp);
    dim3 dn_grid((latent + RPB - 1) / RPB, n_experts);
    moe_b17_down_expert_batch_kernel<RPB, BM><<<dn_grid, RPB * 32, 0, stream>>>(
        static_cast<const Byte *>(dn_exps), offsets, sorted_orig_slot, d_act_orig, d_slots_orig, inter,
        latent);
    moe_combine_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(d_slots_orig, d_weights_b, routed_norm_w,
                                                            d_out_b, latent, top_k, scale, rms_eps);
}

// Compact slot-parallel MoE MXFP4 for small batches (T <= 8, e.g. MTP verify K+1=2..4).
// Launches ONLY T * top_k active slots instead of all 512 experts (zero empty CTAs!).
template <int ROWS_PER_BLK = 4>
__global__ void moe_b17_up_compact_kernel(const Byte *__restrict__ up_exps,
                                          const unsigned *__restrict__ d_ids_b,
                                          const float *__restrict__ z_b, float *__restrict__ d_act_orig,
                                          unsigned latent, unsigned inter, unsigned top_k, float clamp) {
    const unsigned orig = blockIdx.y;
    const unsigned tok = orig / top_k;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= inter)
        return;
    const unsigned nblocks = latent >> 5;
    const size_t expert_bytes = size_t(inter) * nblocks * 17U;
    const unsigned eid = d_ids_b[orig];
    const Byte *wrow = up_exps + size_t(eid) * expert_bytes + size_t(r) * nblocks * 17U;
    const float *z = z_b + size_t(tok) * latent;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, z + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0)
        d_act_orig[size_t(orig) * inter + r] = apply_sq_clamp(sum, clamp);
}

template <int ROWS_PER_BLK = 4>
__global__ void moe_b17_down_compact_kernel(const Byte *__restrict__ dn_exps,
                                            const unsigned *__restrict__ d_ids_b,
                                            const float *__restrict__ d_act_orig,
                                            float *__restrict__ d_slots_orig, unsigned inter,
                                            unsigned latent) {
    const unsigned orig = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;
    if (r >= latent)
        return;
    const unsigned nblocks = inter >> 5;
    const size_t expert_bytes = size_t(latent) * nblocks * 17U;
    const unsigned eid = d_ids_b[orig];
    const Byte *wrow = dn_exps + size_t(eid) * expert_bytes + size_t(r) * nblocks * 17U;
    const float *act_row = d_act_orig + size_t(orig) * inter;
    float sum = 0.f;
    for (unsigned b = lane; b < nblocks; b += 32U)
        sum += b17_dot32(wrow + b * 17U, act_row + b * 32U);
    sum = warp_sum32(sum);
    if (lane == 0)
        d_slots_orig[size_t(orig) * latent + r] = sum;
}

inline void launch_moe_b17_compact_slots(const void *up_exps, const void *dn_exps,
                                         const unsigned *d_ids_b, const float *d_weights_b,
                                         const float *z_b, float *d_act_orig, float *d_slots_orig,
                                         float *d_out_b, const float *routed_norm_w, unsigned T,
                                         unsigned latent, unsigned inter, unsigned top_k, float clamp,
                                         float scale, float rms_eps, STRIX_NP_API(Stream_t) stream = nullptr) {
    constexpr int RPB = 4;
    const unsigned total_slots = T * top_k;
    dim3 up_grid((inter + RPB - 1) / RPB, total_slots);
    moe_b17_up_compact_kernel<RPB><<<up_grid, RPB * 32, 0, stream>>>(
        static_cast<const Byte *>(up_exps), d_ids_b, z_b, d_act_orig, latent, inter, top_k, clamp);
    dim3 dn_grid((latent + RPB - 1) / RPB, total_slots);
    moe_b17_down_compact_kernel<RPB><<<dn_grid, RPB * 32, 0, stream>>>(
        static_cast<const Byte *>(dn_exps), d_ids_b, d_act_orig, d_slots_orig, inter, latent);
    moe_combine_rmsnorm_batch_kernel<<<T, 256, 0, stream>>>(d_slots_orig, d_weights_b, routed_norm_w,
                                                            d_out_b, latent, top_k, scale, rms_eps);
}

// ---------------------------------------------------------------------------
// Batched vocab BF16 projection + partial argmax (reads output.weight ONCE
// across all M <= 4 MTP verify tokens — saves ~2.6 ms per verify round!)
// ---------------------------------------------------------------------------
template <int ROWS_PER_BLK = 8, int BM = 4>
__global__ void argmax_bf16_batch_partial_kernel(const std::uint16_t *__restrict__ W,
                                                 const float *__restrict__ X,
                                                 float *__restrict__ part_val,
                                                 unsigned *__restrict__ part_id,
                                                 unsigned *__restrict__ bad_flag, unsigned M, unsigned k,
                                                 unsigned vocab) {
    __shared__ float s_val[BM][ROWS_PER_BLK];
    __shared__ unsigned s_id[ROWS_PER_BLK];
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * ROWS_PER_BLK + wid;

    float v[BM];
#pragma unroll
    for (unsigned m = 0; m < BM; ++m)
        v[m] = -sf::u2f(0x7f800000U);

    if (r < vocab) {
        const std::uint16_t *wrow = W + size_t(r) * k;
        float sum[BM]{};
        if ((k & 7U) == 0U) {
            const unsigned nvec = k >> 3;
            const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
            for (unsigned j = lane; j < nvec; j += 32U) {
                const uint4 wv = w4[j];
                const float f0 = bf16_to_f32(std::uint16_t(wv.x & 0xffffU));
                const float f1 = bf16_to_f32(std::uint16_t(wv.x >> 16));
                const float f2 = bf16_to_f32(std::uint16_t(wv.y & 0xffffU));
                const float f3 = bf16_to_f32(std::uint16_t(wv.y >> 16));
                const float f4 = bf16_to_f32(std::uint16_t(wv.z & 0xffffU));
                const float f5 = bf16_to_f32(std::uint16_t(wv.z >> 16));
                const float f6 = bf16_to_f32(std::uint16_t(wv.w & 0xffffU));
                const float f7 = bf16_to_f32(std::uint16_t(wv.w >> 16));
#pragma unroll
                for (unsigned m = 0; m < BM; ++m) {
                    if (m < M) {
                        const float4 *x4 = reinterpret_cast<const float4 *>(X + size_t(m) * k);
                        const float4 xa = x4[j * 2 + 0];
                        const float4 xb = x4[j * 2 + 1];
                        float s = sum[m];
                        s = fmaf(f0, xa.x, s);
                        s = fmaf(f1, xa.y, s);
                        s = fmaf(f2, xa.z, s);
                        s = fmaf(f3, xa.w, s);
                        s = fmaf(f4, xb.x, s);
                        s = fmaf(f5, xb.y, s);
                        s = fmaf(f6, xb.z, s);
                        s = fmaf(f7, xb.w, s);
                        sum[m] = s;
                    }
                }
            }
        } else {
            for (unsigned j = lane; j < k; j += 32U) {
                const float wf = bf16_to_f32(wrow[j]);
#pragma unroll
                for (unsigned m = 0; m < BM; ++m) {
                    if (m < M)
                        sum[m] = fmaf(wf, X[size_t(m) * k + j], sum[m]);
                }
            }
        }
#pragma unroll
        for (unsigned m = 0; m < BM; ++m) {
            if (m < M) {
                v[m] = warp_sum32(sum[m]);
                if (lane == 0 && !isfinite(v[m]))
                    atomicExch(bad_flag, 1U);
            }
        }
    }
    if (lane == 0) {
        s_id[wid] = r;
#pragma unroll
        for (unsigned m = 0; m < BM; ++m)
            s_val[m][wid] = v[m];
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const unsigned m = threadIdx.x;
        float best_v = -sf::u2f(0x7f800000U);
        unsigned best_i = 0;
        for (int i = 0; i < ROWS_PER_BLK; ++i) {
            if (s_id[i] < vocab &&
                (s_val[m][i] > best_v || (s_val[m][i] == best_v && s_id[i] < best_i))) {
                best_v = s_val[m][i];
                best_i = s_id[i];
            }
        }
        part_val[size_t(m) * gridDim.x + blockIdx.x] = best_v;
        part_id[size_t(m) * gridDim.x + blockIdx.x] = best_i;
    }
}

__global__ void argmax_batch_final_kernel(const float *__restrict__ part_val,
                                          const unsigned *__restrict__ part_id, unsigned n,
                                          unsigned *__restrict__ out_ids, float *__restrict__ out_vals) {
    __shared__ float s_val[8];
    __shared__ unsigned s_id[8];
    const unsigned m = blockIdx.x;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const float *pv = part_val + size_t(m) * n;
    const unsigned *pi = part_id + size_t(m) * n;
    float best_v = -sf::u2f(0x7f800000U);
    unsigned best_i = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = pv[i];
        const unsigned id = pi[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
#ifdef __HIPCC__
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_down(best_v, d, 32);
        const unsigned oi = __shfl_down(best_i, d, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
#else
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffU, best_v, d);
        const unsigned oi = __shfl_down_sync(0xffffffffU, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
#endif
    if (lane == 0) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned n_warps = (blockDim.x + 31U) >> 5;
        float fv = -sf::u2f(0x7f800000U);
        unsigned fi = 0;
        for (unsigned w = 0; w < n_warps; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_id[w] < fi)) {
                fv = s_val[w];
                fi = s_id[w];
            }
        }
        out_ids[m] = fi;
        if (out_vals)
            out_vals[m] = fv;
    }
}

} // namespace strix::nemochonk::nano::perf

#undef STRIX_NP_API
#undef STRIX_NP_WARP
#undef STRIX_NP_FULL_MASK
