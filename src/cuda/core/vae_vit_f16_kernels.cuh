#pragma once
// Shared CUDA sm_120a FP16 ViT VAE decoder kernels (RMSNorm, LayerNorm, QK norm+RoPE,
// suffix scatter, patch gather, SwiGLU, scaled residual).

#include "bf16_f16_cvt.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strix::cuda::core::vae_vit_f16 {

constexpr std::uint32_t kVaeDim = 1024;
constexpr std::uint32_t kVaeHeads = 16;
constexpr std::uint32_t kVaeHeadDim = 64;
constexpr std::uint32_t kVaeFfn = 4096;
constexpr std::uint32_t kVaeLayers = 24;
constexpr std::uint32_t kVaeRegisters = 4;
constexpr std::uint32_t kVaeSuffix = 5;  // 4 register_tokens + 1 zero row
constexpr std::uint32_t kVaePatchOut = 768;  // 3 * 16 * 16
constexpr float kVaeEps = 1e-5F;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffU, v, m);
    return v;
}

__global__ void vae_rmsnorm_f16_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ w,
    std::uint32_t rows, std::uint32_t n, float eps, std::uint16_t* __restrict__ y) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    const unsigned lane = threadIdx.x & 31U;
    if (r >= rows) return;
    const std::uint16_t* xr = x + static_cast<std::uint64_t>(r) * n;
    std::uint16_t* yr = y + static_cast<std::uint64_t>(r) * n;
    float ss = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = dev_f16_to_f32(xr[c]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(n) + eps);
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = dev_f16_to_f32(xr[c]) * inv * (w ? dev_f16_to_f32(w[c]) : 1.0F);
        yr[c] = dev_f32_to_f16_rne(v);
    }
}

__global__ void vae_layernorm_f16_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ w,
    const std::uint16_t* __restrict__ b, std::uint32_t rows, std::uint32_t n,
    float eps, std::uint16_t* __restrict__ y) {
    const std::uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5U);
    const unsigned lane = threadIdx.x & 31U;
    if (r >= rows) return;
    const std::uint16_t* xr = x + static_cast<std::uint64_t>(r) * n;
    std::uint16_t* yr = y + static_cast<std::uint64_t>(r) * n;
    float sum = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) sum += dev_f16_to_f32(xr[c]);
    const float mean = warp_sum(sum) / static_cast<float>(n);
    float var = 0.0F;
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float d = dev_f16_to_f32(xr[c]) - mean;
        var += d * d;
    }
    const float inv = rsqrtf(warp_sum(var) / static_cast<float>(n) + eps);
    for (std::uint32_t c = lane; c < n; c += 32U) {
        const float v = (dev_f16_to_f32(xr[c]) - mean) * inv * dev_f16_to_f32(w[c]) + dev_f16_to_f32(b[c]);
        yr[c] = dev_f32_to_f16_rne(v);
    }
}

// Per-head unit-weight Q/K RMSNorm (eps=1e-5) + split-half 2D RoPE on head-interleaved QKV [M][heads][3][64].
// Grid: (total_rows, heads), Block: (32, 2) -> warp 0 handles Q, warp 1 handles K (2 elems/lane for D=64).
__global__ void vae_norm_rope_qkv_f16_kernel(
    std::uint16_t* __restrict__ qkv, std::uint32_t total_rows, std::uint32_t tile_rows,
    const std::uint16_t* __restrict__ rc, const std::uint16_t* __restrict__ rs,
    std::uint32_t pairs) {
    const std::uint32_t r = blockIdx.x;
    const std::uint32_t h = blockIdx.y;
    const std::uint32_t qk = threadIdx.y;   // 0=Q, 1=K
    const unsigned lane = threadIdx.x;      // 0..31
    if (r >= total_rows || h >= kVaeHeads) return;

    const std::uint32_t stride = 3U * kVaeDim;
    std::uint16_t* base = qkv + static_cast<std::uint64_t>(r) * stride + h * (3U * kVaeHeadDim) + qk * kVaeHeadDim;

    // Load 64 dims (2 per lane) and compute unit-weight RMSNorm
    const float v0 = dev_f16_to_f32(base[lane]);
    const float v1 = dev_f16_to_f32(base[lane + 32U]);
    const float ss = warp_sum(v0 * v0 + v1 * v1);
    const float inv = rsqrtf(ss * (1.0F / 64.0F) + kVaeEps);

    __shared__ float buf[2][64];
    buf[qk][lane] = v0 * inv;
    buf[qk][lane + 32U] = v1 * inv;
    __syncwarp();

    const std::uint32_t r_local = r % tile_rows;
    const std::uint16_t* cr = rc + static_cast<std::uint64_t>(r_local) * pairs;
    const std::uint16_t* sr = rs + static_cast<std::uint64_t>(r_local) * pairs;

    // Split-half RoPE: (p, p + pairs) for p in [0, pairs); dims [2*pairs, 64) stay normalized.
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const std::uint32_t d = lane + static_cast<std::uint32_t>(half * 32);
        float out = buf[qk][d];
        if (d < pairs) {
            const float x0 = buf[qk][d];
            const float x1 = buf[qk][d + pairs];
            const float c = dev_f16_to_f32(cr[d]);
            const float s = dev_f16_to_f32(sr[d]);
            out = x0 * c - x1 * s;
        } else if (d < 2U * pairs) {
            const std::uint32_t p = d - pairs;
            const float x0 = buf[qk][p];
            const float x1 = buf[qk][d];
            const float c = dev_f16_to_f32(cr[p]);
            const float s = dev_f16_to_f32(sr[p]);
            out = x0 * s + x1 * c;
        }
        base[d] = dev_f32_to_f16_rne(out);
    }
}

// Scatter patch embeddings [B*np][1024] into [B][L][1024] and append [4x register_tokens, 1x zero_row] per tile.
__global__ void vae_scatter_suffix_f16_kernel(
    const std::uint16_t* __restrict__ emb,
    const std::uint16_t* __restrict__ regs,
    std::uint32_t batch, std::uint32_t np, std::uint32_t L,
    std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(batch) * L * kVaeDim;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % kVaeDim);
    const std::uint64_t row_glob = idx / kVaeDim;
    const std::uint32_t b = static_cast<std::uint32_t>(row_glob / L);
    const std::uint32_t r = static_cast<std::uint32_t>(row_glob % L);
    if (r < np) {
        out[idx] = emb[(static_cast<std::uint64_t>(b) * np + r) * kVaeDim + c];
    } else if (r < np + kVaeRegisters) {
        out[idx] = regs[static_cast<std::uint64_t>(r - np) * kVaeDim + c];
    } else {
        out[idx] = 0;  // last row: zeros (matches precision.hpp:226)
    }
}

// Gather patch rows [0, np) from [B][L][1024] into contiguous [B*np][1024] for norm_out + proj_out.
__global__ void vae_gather_patch_f16_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint32_t batch, std::uint32_t np, std::uint32_t L,
    std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(batch) * np * kVaeDim;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % kVaeDim);
    const std::uint64_t p_glob = idx / kVaeDim;
    const std::uint32_t b = static_cast<std::uint32_t>(p_glob / np);
    const std::uint32_t p = static_cast<std::uint32_t>(p_glob % np);
    out[idx] = x[(static_cast<std::uint64_t>(b) * L + p) * kVaeDim + c];
}

__global__ void vae_swiglu_f16_kernel(
    const std::uint16_t* __restrict__ f1, std::uint32_t rows, std::uint32_t ffn,
    std::uint16_t* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * ffn;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / ffn);
    const std::uint32_t c = static_cast<std::uint32_t>(idx % ffn);
    const float g = dev_f16_to_f32(f1[static_cast<std::uint64_t>(r) * (2U * ffn) + c]);
    const float u = dev_f16_to_f32(f1[static_cast<std::uint64_t>(r) * (2U * ffn) + ffn + c]);
    const float sg = g / (1.0F + expf(-g));
    out[idx] = dev_f32_to_f16_rne(sg * u);
}

__global__ void vae_scaled_residual_f16_kernel(
    std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ o,
    const std::uint16_t* __restrict__ scale, std::uint32_t rows, std::uint32_t n) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * n;
    if (idx >= total) return;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % n);
    x[idx] = dev_f32_to_f16_rne(dev_f16_to_f32(x[idx]) + dev_f16_to_f32(o[idx]) * dev_f16_to_f32(scale[c]));
}

// Transpose batched post_quant [B][24][np] FP32 -> [B][np][24] FP16 (bit-exact RNE via dev_f32_to_f16_rne).
__global__ void vae_transpose_f32_to_f16_kernel(
    const float* __restrict__ src, std::uint32_t batch, std::uint32_t np,
    std::uint16_t* __restrict__ dst) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t tile_elems = static_cast<std::uint64_t>(np) * 24U;
    const std::uint64_t total = static_cast<std::uint64_t>(batch) * tile_elems;
    if (idx >= total) return;
    const std::uint32_t b = static_cast<std::uint32_t>(idx / tile_elems);
    const std::uint32_t rem = static_cast<std::uint32_t>(idx - static_cast<std::uint64_t>(b) * tile_elems);
    const std::uint32_t p = rem / 24U;
    const std::uint32_t c = rem - p * 24U;
    dst[idx] = dev_f32_to_f16_rne(src[(static_cast<std::uint64_t>(b) * 24U + c) * np + p]);
}

// Unpatchify [B][ny*nx][3*16*16] FP16 -> [B][3][h_px][w_px] FP32 planar (raw, no 0.5*v+0.5 shift).
// Grid: (div_up(w_px, 32), div_up(h_px, 8), B * 3), Block: (32, 8). Coalesced writes, zero per-element div/mod.
__global__ void vae_unpatchify_f16_to_f32_kernel(
    const std::uint16_t* __restrict__ proj, std::uint32_t batch,
    std::uint32_t ny, std::uint32_t nx, std::uint32_t h_px, std::uint32_t w_px,
    float* __restrict__ out) {
    const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const std::uint32_t bc = blockIdx.z;
    if (x >= w_px || y >= h_px || bc >= batch * 3U) return;

    const std::uint32_t b = bc / 3U;
    const std::uint32_t c = bc - b * 3U;
    const std::uint32_t py = y >> 4U;
    const std::uint32_t dy = y & 15U;
    const std::uint32_t px = x >> 4U;
    const std::uint32_t dx = x & 15U;
    const std::uint32_t np = ny * nx;
    const std::uint64_t src_idx =
        (static_cast<std::uint64_t>(b) * np + static_cast<std::uint64_t>(py) * nx + px) * kVaePatchOut +
        ((static_cast<std::uint64_t>(c) * 16U + dy) * 16U + dx);
    const std::uint64_t dst_idx =
        (static_cast<std::uint64_t>(bc) * h_px + y) * w_px + x;
    out[dst_idx] = dev_f16_to_f32(proj[src_idx]);
}

// ImageNet denorm + clamp [0, 1] for assembled planar RGB [3][H][W] FP32.
__global__ void vae_denorm_clamp_f32_kernel(
    const float* __restrict__ in, std::uint32_t h, std::uint32_t w,
    float* __restrict__ out) {
    constexpr float kMu[3] = {0.485F, 0.456F, 0.406F};
    constexpr float kSd[3] = {0.229F, 0.224F, 0.225F};
    const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const std::uint32_t c = blockIdx.z;
    if (x >= w || y >= h || c >= 3U) return;
    const std::uint64_t idx = (static_cast<std::uint64_t>(c) * h + y) * w + x;
    const float v = in[idx] * kSd[c] + kMu[c];
    out[idx] = fminf(fmaxf(v, 0.0F), 1.0F);
}

}  // namespace strix::cuda::core::vae_vit_f16
