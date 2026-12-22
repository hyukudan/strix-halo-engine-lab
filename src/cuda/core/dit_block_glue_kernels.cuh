#pragma once
// Shared CUDA sm_120a DiT block glue kernels (RMSNorm+mod, gate residual, QK norm+RoPE, V transpose,
// residual add, SwiGLU, FP64-accumulated linear, mod vectors, patch projection, final mod).

#include "bf16_f16_cvt.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strix::cuda::core::dit_block_glue {

constexpr std::uint32_t kHidden = 5376, kHeads = 56, kHeadDim = 128, kInner = kHeads * kHeadDim, kRotaryHalf = 48;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) v += __shfl_xor_sync(0xffffffffU, v, mask);
    return v;
}

__device__ __forceinline__ bool is_aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

__device__ __forceinline__ uint4 pack_bf16x8(const std::uint16_t v[8]) {
    uint4 out;
    out.x = static_cast<std::uint32_t>(v[0]) | (static_cast<std::uint32_t>(v[1]) << 16U);
    out.y = static_cast<std::uint32_t>(v[2]) | (static_cast<std::uint32_t>(v[3]) << 16U);
    out.z = static_cast<std::uint32_t>(v[4]) | (static_cast<std::uint32_t>(v[5]) << 16U);
    out.w = static_cast<std::uint32_t>(v[6]) | (static_cast<std::uint32_t>(v[7]) << 16U);
    return out;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 in, std::uint16_t v[8]) {
    v[0] = static_cast<std::uint16_t>(in.x & 0xffffU);
    v[1] = static_cast<std::uint16_t>(in.x >> 16U);
    v[2] = static_cast<std::uint16_t>(in.y & 0xffffU);
    v[3] = static_cast<std::uint16_t>(in.y >> 16U);
    v[4] = static_cast<std::uint16_t>(in.z & 0xffffU);
    v[5] = static_cast<std::uint16_t>(in.z >> 16U);
    v[6] = static_cast<std::uint16_t>(in.w & 0xffffU);
    v[7] = static_cast<std::uint16_t>(in.w >> 16U);
}

// 4 warps/block (128 threads) so 4 * kHidden * 2B = 42 KB fits in default static shared memory.
// Single global read of x via uint4 loads into shared memory; ss accumulation order is preserved
// identically (c = lane, lane+32, ...) for bit-exact RMSNorm + mod rounding.
constexpr std::uint32_t kRmsWarpsPerBlock = 4U;

__global__ void rmsnorm_mod_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ w,
    const std::uint32_t* __restrict__ mod_row, const std::uint16_t* __restrict__ s1,
    const std::uint16_t* __restrict__ shift, std::uint32_t rows, std::uint32_t n,
    float eps, std::uint16_t* __restrict__ h) {
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    const std::uint32_t r = blockIdx.x * kRmsWarpsPerBlock + warp;
    if (r >= rows) return;

    const std::uint16_t* xr = x + static_cast<std::uint64_t>(r) * n;
    std::uint16_t* hr = h + static_cast<std::uint64_t>(r) * n;
    const std::uint32_t mr = mod_row ? mod_row[r] : 0U;
    const std::uint16_t* s1r = s1 ? (s1 + static_cast<std::uint64_t>(mr) * n) : nullptr;
    const std::uint16_t* shr = shift ? (shift + static_cast<std::uint64_t>(mr) * n) : nullptr;

    const bool use_smem_vec8 =
        (n <= kHidden) && ((n & 7U) == 0U) &&
        is_aligned16(xr) && is_aligned16(w) && is_aligned16(hr) &&
        (!s1r || is_aligned16(s1r)) && (!shr || is_aligned16(shr));

    if (use_smem_vec8) {
        __shared__ alignas(16) std::uint16_t s_row[kRmsWarpsPerBlock][kHidden];
        const std::uint32_t n8 = n >> 3U;
        const auto* xr4 = reinterpret_cast<const uint4*>(xr);
        auto* sr4 = reinterpret_cast<uint4*>(s_row[warp]);

        // Pass 1: single vectorized global load into shared memory.
        for (std::uint32_t c8 = lane; c8 < n8; c8 += 32U) {
            sr4[c8] = xr4[c8];
        }
        __syncwarp();

        // Exact reduction order: c = lane, lane+32, lane+64, ...
        float ss = 0.0F;
        for (std::uint32_t c = lane; c < n; c += 32U) {
            const float v = dev_bf16_to_f32(s_row[warp][c]);
            ss += v * v;
        }
        ss = warp_sum_f32(ss);
        const float inv = rsqrtf(ss / static_cast<float>(n) + eps);

        // Pass 2: vectorized uint4 reads of w/s1/shift + vectorized uint4 store to h.
        const auto* w4 = reinterpret_cast<const uint4*>(w);
        const auto* s14 = s1r ? reinterpret_cast<const uint4*>(s1r) : nullptr;
        const auto* sh4 = shr ? reinterpret_cast<const uint4*>(shr) : nullptr;
        auto* hr4 = reinterpret_cast<uint4*>(hr);

        for (std::uint32_t c8 = lane; c8 < n8; c8 += 32U) {
            std::uint16_t xv[8], wv[8], hv[8];
            unpack_bf16x8(sr4[c8], xv);
            unpack_bf16x8(w4[c8], wv);
            if (s14 && sh4) {
                std::uint16_t sv[8], shv[8];
                unpack_bf16x8(s14[c8], sv);
                unpack_bf16x8(sh4[c8], shv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float y = dev_bf16_to_f32(xv[i]) * inv * dev_bf16_to_f32(wv[i]);
                    const std::uint16_t ys = dev_f32_to_bf16_rne(y * dev_bf16_to_f32(sv[i]));
                    hv[i] = dev_f32_to_bf16_rne(dev_bf16_to_f32(ys) + dev_bf16_to_f32(shv[i]));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float y = dev_bf16_to_f32(xv[i]) * inv * dev_bf16_to_f32(wv[i]);
                    hv[i] = dev_f32_to_bf16_rne(y);
                }
            }
            hr4[c8] = pack_bf16x8(hv);
        }
        return;
    }

    // Scalar fallback for unaligned pointers, n % 8 != 0, or n > kHidden.
    float ss = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = dev_bf16_to_f32(xr[c]);
        ss += v * v;
    }
    ss = warp_sum_f32(ss);
    const float inv = rsqrtf(ss / static_cast<float>(n) + eps);

    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float y = dev_bf16_to_f32(xr[c]) * inv * dev_bf16_to_f32(w[c]);
        if (s1r && shr) {
            const std::uint16_t ys = dev_f32_to_bf16_rne(y * dev_bf16_to_f32(s1r[c]));
            hr[c] = dev_f32_to_bf16_rne(dev_bf16_to_f32(ys) + dev_bf16_to_f32(shr[c]));
        } else {
            hr[c] = dev_f32_to_bf16_rne(y);
        }
    }
}

// Vectorized 2D-grid gate residual (no per-element 64-bit div/mod, 8 BF16 elements per thread).
__global__ void gate_residual_vec8_kernel(
    std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o,
    const std::uint32_t* __restrict__ mod_row, const std::uint16_t* __restrict__ g,
    std::uint32_t rows, std::uint32_t n) {
    const std::uint32_t n8 = n >> 3U;
    const std::uint32_t c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c8 >= n8) return;
    for (std::uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const std::uint32_t mr = mod_row[r];
        auto* xr4 = reinterpret_cast<uint4*>(x + static_cast<std::uint64_t>(r) * n);
        const auto* or4 = reinterpret_cast<const uint4*>(o + static_cast<std::uint64_t>(r) * n);
        const auto* gr4 = reinterpret_cast<const uint4*>(g + static_cast<std::uint64_t>(mr) * n);
        std::uint16_t xv[8], ov[8], gv[8], rv[8];
        unpack_bf16x8(xr4[c8], xv);
        unpack_bf16x8(or4[c8], ov);
        unpack_bf16x8(gr4[c8], gv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            rv[i] = dev_f32_to_bf16_rne(dev_bf16_to_f32(xv[i]) + dev_bf16_to_f32(ov[i]) * dev_bf16_to_f32(gv[i]));
        }
        xr4[c8] = pack_bf16x8(rv);
    }
}

// Scalar 2D-grid fallback gate residual (no per-element 64-bit div/mod).
__global__ void gate_residual_kernel(
    std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o,
    const std::uint32_t* __restrict__ mod_row, const std::uint16_t* __restrict__ g,
    std::uint32_t rows, std::uint32_t n) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (std::uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const std::uint32_t mr = mod_row[r];
        const std::uint64_t idx = static_cast<std::uint64_t>(r) * n + c;
        const float xv = dev_bf16_to_f32(x[idx]);
        const float ov = dev_bf16_to_f32(o[idx]);
        const float gv = dev_bf16_to_f32(g[static_cast<std::uint64_t>(mr) * n + c]);
        x[idx] = dev_f32_to_bf16_rne(xv + ov * gv);
    }
}

__global__ void qk_norm_rope_kernel(
    const std::uint16_t* __restrict__ qkv, std::uint32_t S,
    const std::uint16_t* __restrict__ qw, const std::uint16_t* __restrict__ kw,
    const std::uint16_t* __restrict__ rc, const std::uint16_t* __restrict__ rs,
    float eps, std::uint16_t* __restrict__ q, std::uint16_t* __restrict__ k) {
    // Grid: (S, 2*kHeads/8), Block: 256 (8 warps, 1 warp per head)
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t hk = blockIdx.y * 8U + (threadIdx.x >> 5U);
    const unsigned lane = threadIdx.x & 31U;
    if (row >= S || hk >= 2U * kHeads) return;

    const bool is_k = hk >= kHeads;
    const std::uint32_t h = is_k ? (hk - kHeads) : hk;
    const std::uint16_t* src = qkv + static_cast<std::uint64_t>(row) * (3U * kInner) + (is_k ? kInner : 0U) + h * kHeadDim;
    const std::uint16_t* nw = is_k ? kw : qw;
    std::uint16_t* dst = (is_k ? k : q) + static_cast<std::uint64_t>(row) * kInner + h * kHeadDim;

    float v[4];
    float ss = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t d = lane + i * 32U;
        v[i] = dev_bf16_to_f32(src[d]);
        ss += v[i] * v[i];
    }
    ss = warp_sum_f32(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kHeadDim) + eps);

    // First store normalized values to dst so split-half RoPE can read partners safely
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t d = lane + i * 32U;
        y[i] = v[i] * inv * dev_bf16_to_f32(nw[d]);
    }

    if (rc && rs) {
        // Split-half RoPE on [0, 96): pair (j, j + 48) for j in [0, 48).
        // We use shared memory per warp (8 warps x 128 floats = 4 KB) for clean, exact split-half pairing.
        __shared__ float buf[8][128];
        const unsigned w = threadIdx.x >> 5U;
#pragma unroll
        for (int i = 0; i < 4; ++i) buf[w][lane + i * 32U] = y[i];
        __syncwarp();

        const std::uint16_t* cr = rc + static_cast<std::uint64_t>(row) * kRotaryHalf;
        const std::uint16_t* sr = rs + static_cast<std::uint64_t>(row) * kRotaryHalf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t d = lane + i * 32U;
            float out = buf[w][d];
            if (d < kRotaryHalf) {
                const float x0 = buf[w][d], x1 = buf[w][d + kRotaryHalf];
                const float c = dev_bf16_to_f32(cr[d]), s = dev_bf16_to_f32(sr[d]);
                out = x0 * c - x1 * s;
            } else if (d < 2U * kRotaryHalf) {
                const std::uint32_t j = d - kRotaryHalf;
                const float x0 = buf[w][j], x1 = buf[w][d];
                const float c = dev_bf16_to_f32(cr[j]), s = dev_bf16_to_f32(sr[j]);
                out = x0 * s + x1 * c;
            }
            dst[d] = dev_f32_to_bf16_rne(out);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + i * 32U] = dev_f32_to_bf16_rne(y[i]);
    }
}

__global__ void transpose_v_kernel(
    const std::uint16_t* __restrict__ qkv, std::uint32_t S,
    std::uint16_t* __restrict__ vt, std::uint64_t vt_pitch) {
    // Grid: (div_up(S, 32), kHeads), Block: 256 (32x8)
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t s_base = blockIdx.x * 32U;
    const std::uint32_t s_idx = s_base + (threadIdx.x & 31U);
    if (s_idx >= S) return;
    const std::uint16_t* src = qkv + static_cast<std::uint64_t>(s_idx) * (3U * kInner) + 2U * kInner + h * kHeadDim;
    std::uint16_t* dst = vt + static_cast<std::uint64_t>(h) * kHeadDim * vt_pitch + s_idx;
    for (std::uint32_t d = threadIdx.x >> 5U; d < kHeadDim; d += 8U) {
        dst[static_cast<std::uint64_t>(d) * vt_pitch] = src[d];
    }
}

__global__ void add_residual_kernel(
    std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o, std::uint64_t n) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] = dev_f32_to_bf16_rne(dev_bf16_to_f32(x[idx]) + dev_bf16_to_f32(o[idx]));
}

__global__ void swiglu_kernel(
    const std::uint16_t* __restrict__ f1, std::uint32_t rows, std::uint32_t ffn,
    const std::uint16_t* __restrict__ silu_table, std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * ffn;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / ffn);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % ffn);
    const std::uint16_t g = f1[static_cast<std::uint64_t>(r) * (2U * ffn) + c];
    const std::uint16_t u = f1[static_cast<std::uint64_t>(r) * (2U * ffn) + ffn + c];
    out[idx] = dev_f32_to_bf16_rne(dev_bf16_to_f32(silu_table[g]) * dev_bf16_to_f32(u));
}

constexpr std::uint32_t kF64TileM = 16U, kF64TileN = 16U, kF64TileK = 32U;

__global__ __launch_bounds__(256) void linear_f64_kernel(
    const float* __restrict__ x, std::uint32_t x_rs, std::uint32_t m,
    const float* __restrict__ w, const float* __restrict__ b,
    std::uint32_t n, std::uint32_t k, float* __restrict__ y) {
    __shared__ float sX[kF64TileM][kF64TileK + 1U];
    __shared__ float sW[kF64TileN][kF64TileK + 1U];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t r0 = blockIdx.y * kF64TileM;
    const std::uint32_t c0 = blockIdx.x * kF64TileN;
    const std::uint32_t lr = tid >> 4U;   // 0..15
    const std::uint32_t lc = tid & 15U;   // 0..15

    double acc = 0.0;
    for (std::uint32_t k0 = 0; k0 < k; k0 += kF64TileK) {
        const std::uint32_t lim = min(kF64TileK, k - k0);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const std::uint32_t idx = tid + it * 256U;
            const std::uint32_t sr = idx >> 5U;   // 0..15
            const std::uint32_t sk = idx & 31U;   // 0..31 (coalesced across warp!)
            const std::uint32_t gr = r0 + sr;
            const std::uint32_t gc = c0 + sr;
            sX[sr][sk] = (gr < m && sk < lim) ? x[static_cast<std::uint64_t>(gr) * x_rs + k0 + sk] : 0.0F;
            sW[sr][sk] = (gc < n && sk < lim) ? w[static_cast<std::uint64_t>(gc) * k + k0 + sk] : 0.0F;
        }
        __syncthreads();

        // Strictly ascending k accumulation (bitwise identical to reference FP64 loop)
        for (std::uint32_t i = 0; i < lim; ++i) {
            acc += static_cast<double>(sX[lr][i]) * static_cast<double>(sW[lc][i]);
        }
        __syncthreads();
    }

    const std::uint32_t gr = r0 + lr;
    const std::uint32_t gc = c0 + lc;
    if (gr < m && gc < n) {
        if (b) acc += static_cast<double>(b[gc]);
        y[static_cast<std::uint64_t>(gr) * n + gc] = static_cast<float>(acc);
    }
}

struct ModPtrs6 {
    std::uint16_t* p[6];
};

__global__ void mod_vectors_kernel(const float* __restrict__ ada, std::uint32_t rows, ModPtrs6 out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * kHidden;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / kHidden);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % kHidden);
    const float* ar = ada + static_cast<std::uint64_t>(r) * (6U * kHidden);
    // Segments: 0=shift_msa, 1=s1_msa (1+scale), 2=gate_msa, 3=shift_mlp, 4=s1_mlp (1+scale), 5=gate_mlp
#pragma unroll
    for (int seg = 0; seg < 6; ++seg) {
        float v = ar[static_cast<std::uint64_t>(seg) * kHidden + c];
        if (seg == 1 || seg == 4) v += 1.0F;
        out.p[seg][idx] = dev_f32_to_bf16_rne(v);
    }
}

__global__ void patch_proj_kernel(
    const float* __restrict__ rows, std::uint32_t m, std::uint32_t k,
    const float* __restrict__ w, const float* __restrict__ b,
    const std::int32_t* __restrict__ dst_row, std::uint16_t* __restrict__ h) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(m) * kHidden;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / kHidden);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % kHidden);
    const float* xr = rows + static_cast<std::uint64_t>(r) * k;
    const float* wr = w + static_cast<std::uint64_t>(c) * k;
    float acc = 0.0F;
    for (std::uint32_t i = 0; i < k; ++i) acc += xr[i] * wr[i];
    if (b) acc += b[c];
    const std::uint32_t dr = static_cast<std::uint32_t>(dst_row[r]);
    h[static_cast<std::uint64_t>(dr) * kHidden + c] = dev_f32_to_bf16_rne(acc);
}

__global__ void final_mod_kernel(
    const std::uint16_t* __restrict__ x, std::uint32_t row0, std::uint32_t m,
    const std::uint16_t* __restrict__ w, const float* __restrict__ shift,
    const float* __restrict__ scale, float eps, float* __restrict__ f) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    const unsigned lane = threadIdx.x & 31U;
    if (r >= m) return;
    const std::uint16_t* xr = x + static_cast<std::uint64_t>(row0 + r) * kHidden;
    float* fr = f + static_cast<std::uint64_t>(r) * kHidden;
    float ss = 0.0F;
    for (std::uint32_t c = lane; c < kHidden; c += 32U) {
        const float v = dev_bf16_to_f32(xr[c]);
        ss += v * v;
    }
    ss = warp_sum_f32(ss);
    const float inv = rsqrtf(ss / static_cast<float>(kHidden) + eps);
    for (std::uint32_t c = lane; c < kHidden; c += 32U) {
        const float y = dev_bf16_to_f32(xr[c]) * inv * dev_bf16_to_f32(w[c]);
        fr[c] = y * (1.0F + scale[c]) + shift[c];
    }
}

}  // namespace strix::cuda::core::dit_block_glue
