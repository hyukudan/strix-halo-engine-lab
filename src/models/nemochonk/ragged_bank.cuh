#pragma once
// Lossless ragged dead-neuron MoE bank for NemoChonk-Flash-422B (planar MXFP4+E8M0).
// Wraps strix::moe::ragged::CompactLayer with exact HIP/CUDA kernels matching
// strix::exec::gpu_rows::matvec<Layout::planar> (including clamped squared-ReLU).
#include "strix/exec/gpu_rows.cuh"
#include "strix/moe/ragged_compact.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::nemochonk::ragged_bank {

namespace gpu = exec::gpu_rows;
namespace rc = moe::ragged;

static constexpr int kBlockRowsW1 = 4;
static constexpr int kBlockRowsW2 = 8;

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#ifdef __HIPCC__
        v += __shfl_xor(v, offset, 32);
#else
        v += __shfl_xor_sync(0xffffffffU, v, offset, 32);
#endif
    }
    return v;
}

__device__ __forceinline__ float dev_e2m1_2x(std::uint32_t nib) {
    // 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12 (fold 0.5f once into scale)
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float dev_e8m0(std::uint8_t e) {
    if (e == 0U) return 0.0F;
    return __uint_as_float(std::uint32_t(e) << 23);
}

// Hoist E8M0 scale lookup across monotonically non-decreasing compact group indices.
__device__ __forceinline__ float rb_group_scale_cached(const std::uint8_t* __restrict__ s_row,
                                                       std::uint32_t g,
                                                       std::uint32_t& prev_g,
                                                       float& prev_sc) {
    if (g != prev_g) {
        prev_g = g;
        prev_sc = 0.5F * dev_e8m0(__ldg(s_row + g));
    }
    return prev_sc;
}

__device__ __forceinline__ uint4 rb_load_nt_u4(const void* p) {
#ifdef __HIPCC__
    using u32x4_nt = std::uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

// Computes h[k] = clamp_relu2(dot(w1[e, k, :], x[:])) for surviving k in [0, alive_count).
// Zero-LDS Wave32 NT uint4 path when G == 32 (1 uint4 = 32 nibbles = 1 exact E8M0 group).
__global__ void k_w1_compacted(rc::CompactLayerView view,
                               std::uint32_t expert_id,
                               const float* __restrict__ x,
                               float* __restrict__ h,
                               float clamp) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t L = view.geom.latent;
    const std::uint32_t G = view.geom.group_size;

    const rc::ExpertMeta m = view.meta[expert_id];
    const std::uint32_t k = blockIdx.x * kBlockRowsW1 + warp;
    if (k >= m.padded_count) return;
    if (k >= m.alive_count) {
        if (lane == 0) h[k] = 0.0F;
        return;
    }

    const std::uint32_t n_grp = L >> 5; // G == 32
    const uint4* w4 = reinterpret_cast<const uint4*>(
        view.w1_w + m.w1_w_offset + std::size_t(k) * (L >> 1));
    const std::uint8_t* s_row =
        view.w1_s + m.w1_s_offset + std::size_t(k) * (L / G);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0F;
    for (std::uint32_t g = lane; g < n_grp; g += 32) {
        const uint4 wv = rb_load_nt_u4(w4 + g);
        const float sc = 0.5F * dev_e8m0(__ldg(s_row + g));
        const std::uint32_t xb = g << 3;
        float part = 0.0F;
        auto dot_u32 = [&](std::uint32_t u, std::uint32_t off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            part = fmaf(dev_e2m1_2x(u), a.x, part);
            part = fmaf(dev_e2m1_2x(u >> 4), a.y, part);
            part = fmaf(dev_e2m1_2x(u >> 8), a.z, part);
            part = fmaf(dev_e2m1_2x(u >> 12), a.w, part);
            part = fmaf(dev_e2m1_2x(u >> 16), b.x, part);
            part = fmaf(dev_e2m1_2x(u >> 20), b.y, part);
            part = fmaf(dev_e2m1_2x(u >> 24), b.z, part);
            part = fmaf(dev_e2m1_2x(u >> 28), b.w, part);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(part, sc, acc);
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        float v = acc;
        if (clamp >= 0.0F) {
            v = fmaxf(v, 0.0F);
            if (clamp > 0.0F)
                v = clamp * tanhf(v / clamp);
            v *= v;
        }
        h[k] = v;
    }
}

// Computes y[r] = dot(w2[e, r, :], h[:]) (or accumulates scale * wts[wt_idx] * dot) for r in [0, L).
// Zero-LDS Wave32 NT uint4 loads using precomputed view.alive_grp[] for full CU occupancy.
template <bool FusedAccum = false>
__global__ void k_w2_compacted(rc::CompactLayerView view,
                               std::uint32_t expert_id,
                               const float* __restrict__ h,
                               float* __restrict__ y,
                               float accum_scale = 0.0F,
                               const float* __restrict__ wts = nullptr,
                               unsigned wt_idx = 0U) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const rc::ExpertMeta m = view.meta[expert_id];
    const std::uint32_t r = blockIdx.x * kBlockRowsW2 + warp;
    const std::uint32_t L = view.geom.latent;
    if (r >= L) return;

    const std::uint32_t padded = m.padded_count;
    const std::uint32_t H = view.geom.hidden;
    const std::uint32_t G = view.geom.group_size;

    const std::uint8_t* agrp = view.alive_grp + m.alive_offset;
    const std::uint32_t row_bytes = padded >> 1;
    const std::uint32_t n_u4 = padded >> 5; // padded is multiple of 32
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        view.w2_w + m.w2_w_offset + std::size_t(r) * row_bytes);
    const std::uint8_t* s_row =
        view.w2_s + m.w2_s_offset + std::size_t(r) * (H / G);

    float acc = 0.0F;
    std::uint32_t prev_g = 0xFFFFFFFFU;
    float prev_sc = 0.0F;
    for (std::uint32_t u = lane; u < n_u4; u += 32) {
        const uint4 wv = rb_load_nt_u4(w_row_u4 + u);
        const std::uint32_t k0 = u << 5;
        auto dot_u32 = [&](std::uint32_t w, std::uint32_t off) {
            const std::uint32_t kb = k0 + off;
            const uint2 g8v = __ldg(reinterpret_cast<const uint2*>(agrp + kb));
            const std::uint32_t g0 = g8v.x;
            const std::uint32_t g1 = g8v.y;
            const float4 h0 = __ldg(reinterpret_cast<const float4*>(h + kb));
            const float4 h1 = __ldg(reinterpret_cast<const float4*>(h + kb + 4U));
            const std::uint32_t g_lo = g0 & 0xFFU;
            const std::uint32_t g_hi = (g1 >> 24) & 0xFFU;
            if (g_lo == g_hi) {
                const float sc = rb_group_scale_cached(s_row, g_lo, prev_g, prev_sc);
                float part = fmaf(dev_e2m1_2x(w), h0.x, fmaf(dev_e2m1_2x(w >> 4), h0.y,
                             fmaf(dev_e2m1_2x(w >> 8), h0.z, dev_e2m1_2x(w >> 12) * h0.w)));
                part = fmaf(dev_e2m1_2x(w >> 16), h1.x, fmaf(dev_e2m1_2x(w >> 20), h1.y,
                       fmaf(dev_e2m1_2x(w >> 24), h1.z, fmaf(dev_e2m1_2x(w >> 28), h1.w, part))));
                acc = fmaf(part, sc, acc);
            } else {
                acc = fmaf(dev_e2m1_2x(w) * rb_group_scale_cached(s_row, g0 & 0xFFU, prev_g, prev_sc), h0.x, acc);
                acc = fmaf(dev_e2m1_2x(w >> 4) * rb_group_scale_cached(s_row, (g0 >> 8) & 0xFFU, prev_g, prev_sc), h0.y, acc);
                acc = fmaf(dev_e2m1_2x(w >> 8) * rb_group_scale_cached(s_row, (g0 >> 16) & 0xFFU, prev_g, prev_sc), h0.z, acc);
                acc = fmaf(dev_e2m1_2x(w >> 12) * rb_group_scale_cached(s_row, (g0 >> 24) & 0xFFU, prev_g, prev_sc), h0.w, acc);
                acc = fmaf(dev_e2m1_2x(w >> 16) * rb_group_scale_cached(s_row, g1 & 0xFFU, prev_g, prev_sc), h1.x, acc);
                acc = fmaf(dev_e2m1_2x(w >> 20) * rb_group_scale_cached(s_row, (g1 >> 8) & 0xFFU, prev_g, prev_sc), h1.y, acc);
                acc = fmaf(dev_e2m1_2x(w >> 24) * rb_group_scale_cached(s_row, (g1 >> 16) & 0xFFU, prev_g, prev_sc), h1.z, acc);
                acc = fmaf(dev_e2m1_2x(w >> 28) * rb_group_scale_cached(s_row, g_hi, prev_g, prev_sc), h1.w, acc);
            }
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 8U);
        dot_u32(wv.z, 16U);
        dot_u32(wv.w, 24U);
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        if constexpr (FusedAccum) {
            y[r] += accum_scale * wts[wt_idx] * acc;
        } else {
            y[r] = acc;
        }
    }
}

// Device-indexed routed compacted W1 kernel (P2: zero per-layer host sync before EP2).
// Launches grid = (ceil(H/kBlockRowsW1), kTopK); peer-owned slots exit immediately.
__global__ void k_w1_compacted_routed(rc::CompactLayerView view,
                                      const unsigned* __restrict__ routed_ids,
                                      unsigned first_expert,
                                      const float* __restrict__ x,    // [L]
                                      float* __restrict__ h_slots,    // [kTopK, H]
                                      float clamp) {
    const unsigned slot = blockIdx.y;
    const unsigned gid = routed_ids[slot];
    if (gid < first_expert || gid >= first_expert + view.geom.n_experts) return;
    const std::uint32_t expert_id = gid - first_expert;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t L = view.geom.latent;
    const std::uint32_t H = view.geom.hidden;
    const std::uint32_t G = view.geom.group_size;

    const rc::ExpertMeta m = view.meta[expert_id];
    const std::uint32_t k = blockIdx.x * kBlockRowsW1 + warp;
    if (k >= m.padded_count) return;
    float* h = h_slots + std::size_t(slot) * H;
    if (k >= m.alive_count) {
        if (lane == 0) h[k] = 0.0F;
        return;
    }

    const std::uint32_t n_grp = L >> 5; // G == 32
    const uint4* w4 = reinterpret_cast<const uint4*>(
        view.w1_w + m.w1_w_offset + std::size_t(k) * (L >> 1));
    const std::uint8_t* s_row =
        view.w1_s + m.w1_s_offset + std::size_t(k) * (L / G);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0F;
    for (std::uint32_t g = lane; g < n_grp; g += 32) {
        const uint4 wv = rb_load_nt_u4(w4 + g);
        const float sc = 0.5F * dev_e8m0(__ldg(s_row + g));
        const std::uint32_t xb = g << 3;
        float part = 0.0F;
        auto dot_u32 = [&](std::uint32_t u, std::uint32_t off) {
            const float4 a = __ldg(x4 + xb + off);
            const float4 b = __ldg(x4 + xb + off + 1U);
            part = fmaf(dev_e2m1_2x(u), a.x, part);
            part = fmaf(dev_e2m1_2x(u >> 4), a.y, part);
            part = fmaf(dev_e2m1_2x(u >> 8), a.z, part);
            part = fmaf(dev_e2m1_2x(u >> 12), a.w, part);
            part = fmaf(dev_e2m1_2x(u >> 16), b.x, part);
            part = fmaf(dev_e2m1_2x(u >> 20), b.y, part);
            part = fmaf(dev_e2m1_2x(u >> 24), b.z, part);
            part = fmaf(dev_e2m1_2x(u >> 28), b.w, part);
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 2U);
        dot_u32(wv.z, 4U);
        dot_u32(wv.w, 6U);
        acc = fmaf(part, sc, acc);
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        float v = acc;
        if (clamp >= 0.0F) {
            v = fmaxf(v, 0.0F);
            if (clamp > 0.0F)
                v = clamp * tanhf(v / clamp);
            v *= v;
        }
        h[k] = v;
    }
}

// Device-indexed routed compacted W2 kernel writing per-slot partial y_slots[slot, r].
// Paired with deterministic reduce_routed_slots_kernel (zero atomics on mapped UMA!).
__global__ void k_w2_compacted_routed(rc::CompactLayerView view,
                                      const unsigned* __restrict__ routed_ids,
                                      unsigned first_expert,
                                      const float* __restrict__ h_slots, // [kTopK, H]
                                      float* __restrict__ y_slots,       // [kTopK, L]
                                      float accum_scale,
                                      const float* __restrict__ wts) {
    const unsigned slot = blockIdx.y;
    const unsigned gid = routed_ids[slot];
    if (gid < first_expert || gid >= first_expert + view.geom.n_experts) return;
    const std::uint32_t expert_id = gid - first_expert;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const rc::ExpertMeta m = view.meta[expert_id];
    const std::uint32_t r = blockIdx.x * kBlockRowsW2 + warp;
    const std::uint32_t L = view.geom.latent;
    if (r >= L) return;
    float* y = y_slots + std::size_t(slot) * L;
    const std::uint32_t padded = m.padded_count;
    if (padded == 0U) {
        if (lane == 0) y[r] = 0.0F;
        return;
    }

    const std::uint32_t H = view.geom.hidden;
    const std::uint32_t G = view.geom.group_size;
    const float* h = h_slots + std::size_t(slot) * H;

    const std::uint8_t* agrp = view.alive_grp + m.alive_offset;
    const std::uint32_t row_bytes = padded >> 1;
    const std::uint32_t n_u4 = padded >> 5; // padded is multiple of 32
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        view.w2_w + m.w2_w_offset + std::size_t(r) * row_bytes);
    const std::uint8_t* s_row =
        view.w2_s + m.w2_s_offset + std::size_t(r) * (H / G);

    float acc = 0.0F;
    std::uint32_t prev_g = 0xFFFFFFFFU;
    float prev_sc = 0.0F;
    for (std::uint32_t u = lane; u < n_u4; u += 32) {
        const uint4 wv = rb_load_nt_u4(w_row_u4 + u);
        const std::uint32_t k0 = u << 5;
        auto dot_u32 = [&](std::uint32_t w, std::uint32_t off) {
            const std::uint32_t kb = k0 + off;
            const uint2 g8v = __ldg(reinterpret_cast<const uint2*>(agrp + kb));
            const std::uint32_t g0 = g8v.x;
            const std::uint32_t g1 = g8v.y;
            const float4 h0 = __ldg(reinterpret_cast<const float4*>(h + kb));
            const float4 h1 = __ldg(reinterpret_cast<const float4*>(h + kb + 4U));
            const std::uint32_t g_lo = g0 & 0xFFU;
            const std::uint32_t g_hi = (g1 >> 24) & 0xFFU;
            if (g_lo == g_hi) {
                const float sc = rb_group_scale_cached(s_row, g_lo, prev_g, prev_sc);
                float part = fmaf(dev_e2m1_2x(w), h0.x, fmaf(dev_e2m1_2x(w >> 4), h0.y,
                             fmaf(dev_e2m1_2x(w >> 8), h0.z, dev_e2m1_2x(w >> 12) * h0.w)));
                part = fmaf(dev_e2m1_2x(w >> 16), h1.x, fmaf(dev_e2m1_2x(w >> 20), h1.y,
                       fmaf(dev_e2m1_2x(w >> 24), h1.z, fmaf(dev_e2m1_2x(w >> 28), h1.w, part))));
                acc = fmaf(part, sc, acc);
            } else {
                acc = fmaf(dev_e2m1_2x(w) * rb_group_scale_cached(s_row, g0 & 0xFFU, prev_g, prev_sc), h0.x, acc);
                acc = fmaf(dev_e2m1_2x(w >> 4) * rb_group_scale_cached(s_row, (g0 >> 8) & 0xFFU, prev_g, prev_sc), h0.y, acc);
                acc = fmaf(dev_e2m1_2x(w >> 8) * rb_group_scale_cached(s_row, (g0 >> 16) & 0xFFU, prev_g, prev_sc), h0.z, acc);
                acc = fmaf(dev_e2m1_2x(w >> 12) * rb_group_scale_cached(s_row, (g0 >> 24) & 0xFFU, prev_g, prev_sc), h0.w, acc);
                acc = fmaf(dev_e2m1_2x(w >> 16) * rb_group_scale_cached(s_row, g1 & 0xFFU, prev_g, prev_sc), h1.x, acc);
                acc = fmaf(dev_e2m1_2x(w >> 20) * rb_group_scale_cached(s_row, (g1 >> 8) & 0xFFU, prev_g, prev_sc), h1.y, acc);
                acc = fmaf(dev_e2m1_2x(w >> 24) * rb_group_scale_cached(s_row, (g1 >> 16) & 0xFFU, prev_g, prev_sc), h1.z, acc);
                acc = fmaf(dev_e2m1_2x(w >> 28) * rb_group_scale_cached(s_row, g_hi, prev_g, prev_sc), h1.w, acc);
            }
        };
        dot_u32(wv.x, 0U);
        dot_u32(wv.y, 8U);
        dot_u32(wv.z, 16U);
        dot_u32(wv.w, 24U);
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        y[r] = accum_scale * wts[slot] * acc;
    }
}

// Batched compacted W1 kernel: reads each expert weight uint4 ONCE across C in [2..4] tokens.
template <int C>
__global__ void k_w1_compacted_batch(rc::CompactLayerView view,
                                     std::uint32_t expert_id,
                                     const float* __restrict__ x, // [C, L]
                                     float* __restrict__ h,       // [C, alive]
                                     float clamp) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t L = view.geom.latent;
    const std::uint32_t G = view.geom.group_size;

    const rc::ExpertMeta m = view.meta[expert_id];
    const std::uint32_t k = blockIdx.x * kBlockRowsW1 + warp;
    if (k >= m.padded_count) return;
    if (k >= m.alive_count) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < C; ++c)
                h[std::size_t(c) * m.padded_count + k] = 0.0F;
        }
        return;
    }

    const std::uint32_t n_grp = L >> 5; // G == 32
    const uint4* w4 = reinterpret_cast<const uint4*>(
        view.w1_w + m.w1_w_offset + std::size_t(k) * (L >> 1));
    const std::uint8_t* s_row =
        view.w1_s + m.w1_s_offset + std::size_t(k) * (L / G);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const std::uint32_t l4 = L >> 2;

    float acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.0F;

    for (std::uint32_t g = lane; g < n_grp; g += 32) {
        const uint4 wv = rb_load_nt_u4(w4 + g);
        const float sc = 0.5F * dev_e8m0(__ldg(s_row + g));
        const std::uint32_t xb = g << 3;
        auto acc_u32 = [&](std::uint32_t u, std::uint32_t off) {
            const float w0 = dev_e2m1_2x(u) * sc;
            const float w1 = dev_e2m1_2x(u >> 4) * sc;
            const float w2 = dev_e2m1_2x(u >> 8) * sc;
            const float w3 = dev_e2m1_2x(u >> 12) * sc;
            const float w4 = dev_e2m1_2x(u >> 16) * sc;
            const float w5 = dev_e2m1_2x(u >> 20) * sc;
            const float w6 = dev_e2m1_2x(u >> 24) * sc;
            const float w7 = dev_e2m1_2x(u >> 28) * sc;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float4* xc = x4 + std::size_t(c) * l4 + xb + off;
                const float4 xa = __ldg(xc);
                const float4 xb4 = __ldg(xc + 1U);
                float part = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, w3 * xa.w)));
                part = fmaf(w4, xb4.x, fmaf(w5, xb4.y, fmaf(w6, xb4.z, fmaf(w7, xb4.w, part))));
                acc[c] += part;
            }
        };
        acc_u32(wv.x, 0U);
        acc_u32(wv.y, 2U);
        acc_u32(wv.z, 4U);
        acc_u32(wv.w, 6U);
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        float v = warp_sum32(acc[c]);
        if (lane == 0) {
            if (clamp >= 0.0F) {
                v = fmaxf(v, 0.0F);
                if (clamp > 0.0F)
                    v = clamp * tanhf(v / clamp);
                v *= v;
            }
            h[std::size_t(c) * m.padded_count + k] = v;
        }
    }
}

// Batched compacted W2 kernel: reads each expert weight uint4 ONCE across C in [2..8] tokens
// and accumulates directly into y[tok_idx[c], r] with scale * tok_wts[c].
// Zero-LDS: uses precomputed view.alive_grp[] via __ldg for full CU occupancy.
template <int C>
__global__ void k_w2_compacted_batch_accum(rc::CompactLayerView view,
                                           std::uint32_t expert_id,
                                           const float* __restrict__ h, // [C, padded]
                                           float* __restrict__ y,       // [BM, L]
                                           float scale,
                                           const unsigned* __restrict__ tok_idx,
                                           const float* __restrict__ tok_wts) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const rc::ExpertMeta m = view.meta[expert_id];
    const std::uint32_t r = blockIdx.x * kBlockRowsW2 + warp;
    const std::uint32_t L = view.geom.latent;
    if (r >= L) return;

    const std::uint32_t padded = m.padded_count;
    const std::uint32_t H = view.geom.hidden;
    const std::uint32_t G = view.geom.group_size;
    const std::uint8_t* agrp = view.alive_grp + m.alive_offset;

    const std::uint32_t row_bytes = padded >> 1;
    const std::uint32_t n_u4 = padded >> 5;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        view.w2_w + m.w2_w_offset + std::size_t(r) * row_bytes);
    const std::uint8_t* s_row =
        view.w2_s + m.w2_s_offset + std::size_t(r) * (H / G);

    float acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.0F;

    std::uint32_t prev_g = 0xFFFFFFFFU;
    float prev_sc = 0.0F;
    for (std::uint32_t u = lane; u < n_u4; u += 32) {
        const uint4 wv = rb_load_nt_u4(w_row_u4 + u);
        const std::uint32_t k0 = u << 5;
        auto do_u32 = [&](std::uint32_t w, std::uint32_t off) {
            const std::uint32_t kb = k0 + off;
            const uint2 g8v = __ldg(reinterpret_cast<const uint2*>(agrp + kb));
            const std::uint32_t g0 = g8v.x;
            const std::uint32_t g1 = g8v.y;
            const std::uint32_t g_lo = g0 & 0xFFU;
            const std::uint32_t g_hi = (g1 >> 24) & 0xFFU;
            float w0, w1, w2, w3, w4, w5, w6, w7;
            if (g_lo == g_hi) {
                const float sc = rb_group_scale_cached(s_row, g_lo, prev_g, prev_sc);
                w0 = dev_e2m1_2x(w) * sc;
                w1 = dev_e2m1_2x(w >> 4) * sc;
                w2 = dev_e2m1_2x(w >> 8) * sc;
                w3 = dev_e2m1_2x(w >> 12) * sc;
                w4 = dev_e2m1_2x(w >> 16) * sc;
                w5 = dev_e2m1_2x(w >> 20) * sc;
                w6 = dev_e2m1_2x(w >> 24) * sc;
                w7 = dev_e2m1_2x(w >> 28) * sc;
            } else {
                w0 = dev_e2m1_2x(w) * rb_group_scale_cached(s_row, g0 & 0xFFU, prev_g, prev_sc);
                w1 = dev_e2m1_2x(w >> 4) * rb_group_scale_cached(s_row, (g0 >> 8) & 0xFFU, prev_g, prev_sc);
                w2 = dev_e2m1_2x(w >> 8) * rb_group_scale_cached(s_row, (g0 >> 16) & 0xFFU, prev_g, prev_sc);
                w3 = dev_e2m1_2x(w >> 12) * rb_group_scale_cached(s_row, (g0 >> 24) & 0xFFU, prev_g, prev_sc);
                w4 = dev_e2m1_2x(w >> 16) * rb_group_scale_cached(s_row, g1 & 0xFFU, prev_g, prev_sc);
                w5 = dev_e2m1_2x(w >> 20) * rb_group_scale_cached(s_row, (g1 >> 8) & 0xFFU, prev_g, prev_sc);
                w6 = dev_e2m1_2x(w >> 24) * rb_group_scale_cached(s_row, (g1 >> 16) & 0xFFU, prev_g, prev_sc);
                w7 = dev_e2m1_2x(w >> 28) * rb_group_scale_cached(s_row, g_hi, prev_g, prev_sc);
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float* hc = h + std::size_t(c) * padded + kb;
                const float4 h0 = __ldg(reinterpret_cast<const float4*>(hc));
                const float4 h1 = __ldg(reinterpret_cast<const float4*>(hc + 4U));
                float part = fmaf(w0, h0.x, fmaf(w1, h0.y, fmaf(w2, h0.z, w3 * h0.w)));
                part = fmaf(w4, h1.x, fmaf(w5, h1.y, fmaf(w6, h1.z, fmaf(w7, h1.w, part))));
                acc[c] += part;
            }
        };
        do_u32(wv.x, 0U);
        do_u32(wv.y, 8U);
        do_u32(wv.z, 16U);
        do_u32(wv.w, 24U);
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        const float v = warp_sum32(acc[c]);
        if (lane == 0) {
            y[std::size_t(tok_idx[c]) * L + r] += scale * tok_wts[c] * v;
        }
    }
}

// Shared descriptor for zero-sync GPU-grouped multi-token MoE dispatch (CNT <= 32).
inline constexpr unsigned kMaxMoeGroupCnt = 32U;

struct alignas(16) MoeExpertGroup {
    std::uint32_t lid;                        // local expert index [0, expert_count)
    std::uint32_t cnt;                        // 1..32 tokens sharing this expert
    std::uint32_t tok[kMaxMoeGroupCnt];       // token index in [0, BM)
    std::uint32_t slot[kMaxMoeGroupCnt];      // flat slot index = tok * top_k + i in [0, BM * top_k)
};

// Device-grouped compacted W1 kernel: reads each active expert's weight uint4 ONCE
// across 1..4 tokens in the group, writing h_slots[slot[c], k] with stride H.
// Zero host sync, zero LDS, 100% HIP-graph capturable with fixed grid.y = max_groups.
template <int C>
__device__ __forceinline__ void w1_compacted_group_body(const rc::CompactLayerView& view,
                                                        const rc::ExpertMeta& m,
                                                        const MoeExpertGroup& grp,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ h_slots,
                                                        std::uint32_t k,
                                                        float clamp,
                                                        int wid, int lane) {
    (void)wid;
    const std::uint32_t L = view.geom.latent;
    const std::uint32_t H = view.geom.hidden;
    const std::uint32_t G = view.geom.group_size;
    if (k >= m.alive_count) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < C; ++c)
                h_slots[std::size_t(grp.slot[c]) * H + k] = 0.0F;
        }
        return;
    }

    const std::uint32_t n_grp = L >> 5; // G == 32
    const uint4* w4 = reinterpret_cast<const uint4*>(
        view.w1_w + m.w1_w_offset + std::size_t(k) * (L >> 1));
    const std::uint8_t* s_row =
        view.w1_s + m.w1_s_offset + std::size_t(k) * (L / G);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const std::uint32_t l4 = L >> 2;

    float acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.0F;

    for (std::uint32_t g = lane; g < n_grp; g += 32) {
        const uint4 wv = rb_load_nt_u4(w4 + g);
        const float sc = 0.5F * dev_e8m0(__ldg(s_row + g));
        const std::uint32_t xb = g << 3;
        auto acc_u32 = [&](std::uint32_t u, std::uint32_t off) {
            const float w0 = dev_e2m1_2x(u) * sc;
            const float w1 = dev_e2m1_2x(u >> 4) * sc;
            const float w2 = dev_e2m1_2x(u >> 8) * sc;
            const float w3 = dev_e2m1_2x(u >> 12) * sc;
            const float w4v = dev_e2m1_2x(u >> 16) * sc;
            const float w5 = dev_e2m1_2x(u >> 20) * sc;
            const float w6 = dev_e2m1_2x(u >> 24) * sc;
            const float w7 = dev_e2m1_2x(u >> 28) * sc;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float4* xc = x4 + std::size_t(grp.tok[c]) * l4 + xb + off;
                const float4 xa = __ldg(xc);
                const float4 xb4 = __ldg(xc + 1U);
                float part = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xa.z, w3 * xa.w)));
                part = fmaf(w4v, xb4.x, fmaf(w5, xb4.y, fmaf(w6, xb4.z, fmaf(w7, xb4.w, part))));
                acc[c] += part;
            }
        };
        acc_u32(wv.x, 0U);
        acc_u32(wv.y, 2U);
        acc_u32(wv.z, 4U);
        acc_u32(wv.w, 6U);
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        float v = warp_sum32(acc[c]);
        if (lane == 0) {
            if (clamp >= 0.0F) {
                v = fmaxf(v, 0.0F);
                if (clamp > 0.0F)
                    v = clamp * tanhf(v / clamp);
                v *= v;
            }
            h_slots[std::size_t(grp.slot[c]) * H + k] = v;
        }
    }
}

__global__ void k_w1_compacted_grouped(rc::CompactLayerView view,
                                       const MoeExpertGroup* __restrict__ groups,
                                       const unsigned* __restrict__ n_groups,
                                       const float* __restrict__ x,
                                       float* __restrict__ h_slots,
                                       float clamp) {
    const unsigned ng = *n_groups;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::uint32_t k = blockIdx.x * kBlockRowsW1 + wid;
    for (unsigned gid = blockIdx.y; gid < ng; gid += gridDim.y) {
        const MoeExpertGroup& grp = groups[gid];
        const rc::ExpertMeta m = view.meta[grp.lid];
        if (k >= m.padded_count) continue;
        if (grp.cnt <= 8U) {
            switch (grp.cnt) {
                case 1U: w1_compacted_group_body<1>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                case 2U: w1_compacted_group_body<2>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                case 3U: w1_compacted_group_body<3>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                case 4U: w1_compacted_group_body<4>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                case 5U: w1_compacted_group_body<5>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                case 6U: w1_compacted_group_body<6>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                case 7U: w1_compacted_group_body<7>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
                default: w1_compacted_group_body<8>(view, m, grp, x, h_slots, k, clamp, wid, lane); break;
            }
        } else {
            // cnt in [9..32]: chunk in groups of 8 so scalar fallback handles BM <= 32 cleanly.
            for (unsigned base = 0U; base < grp.cnt; base += 8U) {
                const unsigned rem = grp.cnt - base;
                const unsigned n = rem < 8U ? rem : 8U;
                MoeExpertGroup sub{};
                sub.lid = grp.lid;
                sub.cnt = n;
                for (unsigned c = 0U; c < n; ++c) {
                    sub.tok[c] = grp.tok[base + c];
                    sub.slot[c] = grp.slot[base + c];
                }
                switch (n) {
                    case 1U: w1_compacted_group_body<1>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    case 2U: w1_compacted_group_body<2>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    case 3U: w1_compacted_group_body<3>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    case 4U: w1_compacted_group_body<4>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    case 5U: w1_compacted_group_body<5>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    case 6U: w1_compacted_group_body<6>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    case 7U: w1_compacted_group_body<7>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                    default: w1_compacted_group_body<8>(view, m, sub, x, h_slots, k, clamp, wid, lane); break;
                }
            }
        }
    }
}

// Device-grouped compacted W2 kernel: reads each active expert's weight uint4 ONCE
// across 1..4 slots in the group, writing weighted partial y_slots[slot[c], r].
template <int C>
__device__ __forceinline__ void w2_compacted_group_body(const rc::CompactLayerView& view,
                                                        const rc::ExpertMeta& m,
                                                        const MoeExpertGroup& grp,
                                                        const float* __restrict__ h_slots,
                                                        float* __restrict__ y_slots,
                                                        std::uint32_t r,
                                                        float scale,
                                                        const float* __restrict__ wts,
                                                        int lane) {
    const std::uint32_t L = view.geom.latent;
    const std::uint32_t H = view.geom.hidden;
    const std::uint32_t G = view.geom.group_size;
    const std::uint32_t padded = m.padded_count;
    if (padded == 0U) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < C; ++c)
                y_slots[std::size_t(grp.slot[c]) * L + r] = 0.0F;
        }
        return;
    }

    const std::uint8_t* agrp = view.alive_grp + m.alive_offset;
    const std::uint32_t row_bytes = padded >> 1;
    const std::uint32_t n_u4 = padded >> 5;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        view.w2_w + m.w2_w_offset + std::size_t(r) * row_bytes);
    const std::uint8_t* s_row =
        view.w2_s + m.w2_s_offset + std::size_t(r) * (H / G);

    float acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.0F;

    std::uint32_t prev_g = 0xFFFFFFFFU;
    float prev_sc = 0.0F;
    for (std::uint32_t u = lane; u < n_u4; u += 32) {
        const uint4 wv = rb_load_nt_u4(w_row_u4 + u);
        const std::uint32_t k0 = u << 5;
        auto do_u32 = [&](std::uint32_t w, std::uint32_t off) {
            const std::uint32_t kb = k0 + off;
            const uint2 g8v = __ldg(reinterpret_cast<const uint2*>(agrp + kb));
            const std::uint32_t g0 = g8v.x;
            const std::uint32_t g1 = g8v.y;
            const std::uint32_t g_lo = g0 & 0xFFU;
            const std::uint32_t g_hi = (g1 >> 24) & 0xFFU;
            float w0, w1, w2, w3, w4v, w5, w6, w7;
            if (g_lo == g_hi) {
                const float sc = rb_group_scale_cached(s_row, g_lo, prev_g, prev_sc);
                w0 = dev_e2m1_2x(w) * sc;
                w1 = dev_e2m1_2x(w >> 4) * sc;
                w2 = dev_e2m1_2x(w >> 8) * sc;
                w3 = dev_e2m1_2x(w >> 12) * sc;
                w4v = dev_e2m1_2x(w >> 16) * sc;
                w5 = dev_e2m1_2x(w >> 20) * sc;
                w6 = dev_e2m1_2x(w >> 24) * sc;
                w7 = dev_e2m1_2x(w >> 28) * sc;
            } else {
                w0 = dev_e2m1_2x(w) * rb_group_scale_cached(s_row, g0 & 0xFFU, prev_g, prev_sc);
                w1 = dev_e2m1_2x(w >> 4) * rb_group_scale_cached(s_row, (g0 >> 8) & 0xFFU, prev_g, prev_sc);
                w2 = dev_e2m1_2x(w >> 8) * rb_group_scale_cached(s_row, (g0 >> 16) & 0xFFU, prev_g, prev_sc);
                w3 = dev_e2m1_2x(w >> 12) * rb_group_scale_cached(s_row, (g0 >> 24) & 0xFFU, prev_g, prev_sc);
                w4v = dev_e2m1_2x(w >> 16) * rb_group_scale_cached(s_row, g1 & 0xFFU, prev_g, prev_sc);
                w5 = dev_e2m1_2x(w >> 20) * rb_group_scale_cached(s_row, (g1 >> 8) & 0xFFU, prev_g, prev_sc);
                w6 = dev_e2m1_2x(w >> 24) * rb_group_scale_cached(s_row, (g1 >> 16) & 0xFFU, prev_g, prev_sc);
                w7 = dev_e2m1_2x(w >> 28) * rb_group_scale_cached(s_row, g_hi, prev_g, prev_sc);
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float* hc = h_slots + std::size_t(grp.slot[c]) * H + kb;
                const float4 h0 = __ldg(reinterpret_cast<const float4*>(hc));
                const float4 h1 = __ldg(reinterpret_cast<const float4*>(hc + 4U));
                float part = fmaf(w0, h0.x, fmaf(w1, h0.y, fmaf(w2, h0.z, w3 * h0.w)));
                part = fmaf(w4v, h1.x, fmaf(w5, h1.y, fmaf(w6, h1.z, fmaf(w7, h1.w, part))));
                acc[c] += part;
            }
        };
        do_u32(wv.x, 0U);
        do_u32(wv.y, 8U);
        do_u32(wv.z, 16U);
        do_u32(wv.w, 24U);
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        const float v = warp_sum32(acc[c]);
        if (lane == 0) {
            y_slots[std::size_t(grp.slot[c]) * L + r] = scale * __ldg(wts + grp.slot[c]) * v;
        }
    }
}

__global__ void k_w2_compacted_grouped(rc::CompactLayerView view,
                                       const MoeExpertGroup* __restrict__ groups,
                                       const unsigned* __restrict__ n_groups,
                                       const float* __restrict__ h_slots,
                                       float* __restrict__ y_slots,
                                       float scale,
                                       const float* __restrict__ wts) {
    const unsigned ng = *n_groups;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::uint32_t r = blockIdx.x * kBlockRowsW2 + warp;
    if (r >= view.geom.latent) return;
    for (unsigned gid = blockIdx.y; gid < ng; gid += gridDim.y) {
        const MoeExpertGroup& grp = groups[gid];
        const rc::ExpertMeta m = view.meta[grp.lid];
        if (grp.cnt <= 8U) {
            switch (grp.cnt) {
                case 1U: w2_compacted_group_body<1>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                case 2U: w2_compacted_group_body<2>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                case 3U: w2_compacted_group_body<3>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                case 4U: w2_compacted_group_body<4>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                case 5U: w2_compacted_group_body<5>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                case 6U: w2_compacted_group_body<6>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                case 7U: w2_compacted_group_body<7>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
                default: w2_compacted_group_body<8>(view, m, grp, h_slots, y_slots, r, scale, wts, lane); break;
            }
        } else {
            for (unsigned base = 0U; base < grp.cnt; base += 8U) {
                const unsigned rem = grp.cnt - base;
                const unsigned n = rem < 8U ? rem : 8U;
                MoeExpertGroup sub{};
                sub.lid = grp.lid;
                sub.cnt = n;
                for (unsigned c = 0U; c < n; ++c) {
                    sub.tok[c] = grp.tok[base + c];
                    sub.slot[c] = grp.slot[base + c];
                }
                switch (n) {
                    case 1U: w2_compacted_group_body<1>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    case 2U: w2_compacted_group_body<2>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    case 3U: w2_compacted_group_body<3>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    case 4U: w2_compacted_group_body<4>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    case 5U: w2_compacted_group_body<5>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    case 6U: w2_compacted_group_body<6>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    case 7U: w2_compacted_group_body<7>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                    default: w2_compacted_group_body<8>(view, m, sub, h_slots, y_slots, r, scale, wts, lane); break;
                }
            }
        }
    }
}

struct DeviceCompactLayer {
    rc::Geometry geom{};
    std::unique_ptr<gpu::Buffer<rc::ExpertMeta>> meta;
    std::unique_ptr<gpu::Buffer<std::uint16_t>> alive_idx;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> alive_grp;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> w1_w;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> w1_s;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> w2_w;
    std::unique_ptr<gpu::Buffer<std::uint8_t>> w2_s;
    std::vector<std::uint32_t> alive_counts;
    std::vector<std::uint32_t> padded_counts;
    std::uint64_t orig_bytes = 0;
    std::uint64_t compact_bytes = 0;
    std::uint64_t total_alive = 0;
    std::uint64_t total_neurons = 0;

    rc::CompactLayerView view() const {
        rc::CompactLayerView v;
        v.geom = geom;
        v.meta = meta->p;
        v.alive_idx = alive_idx->p;
        v.alive_grp = alive_grp ? alive_grp->p : nullptr;
        v.w1_w = w1_w->p;
        v.w1_s = w1_s->p;
        v.w2_w = w2_w->p;
        v.w2_s = w2_s->p;
        return v;
    }

    void run_expert(std::uint32_t expert_id, const float* input, float* act, float* out,
                    float clamp, gpu::Queue queue = {}) const {
        if (expert_id >= geom.n_experts)
            throw std::out_of_range("ragged expert id");
        const std::uint32_t padded = padded_counts[expert_id];
        if (padded == 0) {
            gpu::check(
#ifdef __HIPCC__
                hipMemsetAsync(out, 0, std::size_t(geom.latent) * sizeof(float), queue)
#else
                cudaMemsetAsync(out, 0, std::size_t(geom.latent) * sizeof(float), queue)
#endif
            );
            return;
        }
        const rc::CompactLayerView v = view();
        const int blocks_w1 = int((padded + kBlockRowsW1 - 1) / kBlockRowsW1);
        k_w1_compacted<<<blocks_w1, kBlockRowsW1 * 32, 0, queue>>>(v, expert_id, input, act, clamp);

        const int blocks_w2 = int((geom.latent + kBlockRowsW2 - 1) / kBlockRowsW2);
        k_w2_compacted<false><<<blocks_w2, kBlockRowsW2 * 32, 0, queue>>>(v, expert_id, act, out);
    }

    void run_expert_accum(std::uint32_t expert_id, const float* input, float* act, float* y_mixed,
                          float clamp, float scale, const float* wts, unsigned wt_idx,
                          gpu::Queue queue = {}) const {
        if (expert_id >= geom.n_experts)
            throw std::out_of_range("ragged expert id");
        const std::uint32_t padded = padded_counts[expert_id];
        if (padded == 0) return;
        const rc::CompactLayerView v = view();
        const int blocks_w1 = int((padded + kBlockRowsW1 - 1) / kBlockRowsW1);
        k_w1_compacted<<<blocks_w1, kBlockRowsW1 * 32, 0, queue>>>(v, expert_id, input, act, clamp);
        const int blocks_w2 = int((geom.latent + kBlockRowsW2 - 1) / kBlockRowsW2);
        k_w2_compacted<true><<<blocks_w2, kBlockRowsW2 * 32, 0, queue>>>(
            v, expert_id, act, y_mixed, scale, wts, wt_idx);
    }

    // P2: Device-indexed routed execution across all top_k slots (zero host sync).
    // Writes per-slot activations act_slots[top_k, hidden] and weighted partials y_slots[top_k, latent].
    void run_routed_slots(const unsigned* routed_ids, unsigned first_expert, unsigned top_k,
                          const float* input, float* act_slots, float* y_slots,
                          float clamp, float scale, const float* wts,
                          gpu::Queue queue = {}) const {
        const rc::CompactLayerView v = view();
        const int blocks_w1 = int((geom.hidden + kBlockRowsW1 - 1) / kBlockRowsW1);
        k_w1_compacted_routed<<<dim3(blocks_w1, top_k), kBlockRowsW1 * 32, 0, queue>>>(
            v, routed_ids, first_expert, input, act_slots, clamp);
        const int blocks_w2 = int((geom.latent + kBlockRowsW2 - 1) / kBlockRowsW2);
        k_w2_compacted_routed<<<dim3(blocks_w2, top_k), kBlockRowsW2 * 32, 0, queue>>>(
            v, routed_ids, first_expert, act_slots, y_slots, scale, wts);
    }

    void run_grouped_slots(const MoeExpertGroup* groups, const unsigned* n_groups,
                           unsigned max_groups,
                           const float* inputs, float* act_slots, float* y_slots,
                           float clamp, float scale, const float* wts,
                           gpu::Queue queue = {}) const {
        const rc::CompactLayerView v = view();
        const int blocks_w1 = int((geom.hidden + kBlockRowsW1 - 1) / kBlockRowsW1);
        k_w1_compacted_grouped<<<dim3(blocks_w1, max_groups), kBlockRowsW1 * 32, 0, queue>>>(
            v, groups, n_groups, inputs, act_slots, clamp);
        const int blocks_w2 = int((geom.latent + kBlockRowsW2 - 1) / kBlockRowsW2);
        k_w2_compacted_grouped<<<dim3(blocks_w2, max_groups), kBlockRowsW2 * 32, 0, queue>>>(
            v, groups, n_groups, act_slots, y_slots, scale, wts);
    }

    template <int C>
    void run_expert_batch_accum(std::uint32_t expert_id, const float* inputs, float* act, float* y_mixed,
                                float clamp, float scale, const unsigned* tok_idx, const float* tok_wts,
                                gpu::Queue queue = {}) const {
        const std::uint32_t padded = padded_counts[expert_id];
        if (padded == 0) return;
        const rc::CompactLayerView v = view();
        const int blocks_w1 = int((padded + kBlockRowsW1 - 1) / kBlockRowsW1);
        k_w1_compacted_batch<C><<<blocks_w1, kBlockRowsW1 * 32, 0, queue>>>(v, expert_id, inputs, act, clamp);
        const int blocks_w2 = int((geom.latent + kBlockRowsW2 - 1) / kBlockRowsW2);
        k_w2_compacted_batch_accum<C><<<blocks_w2, kBlockRowsW2 * 32, 0, queue>>>(
            v, expert_id, act, y_mixed, scale, tok_idx, tok_wts);
    }
};

// Reads a slice [first_expert, first_expert + n_experts) of a planar moe-XX.bin file
// from local NVMe into a temporary host buffer, compacts it losslessly with
// strix::moe::ragged::compact_layer, uploads the compact arrays to GPU/UMA, and
// immediately frees the raw buffer.
inline std::unique_ptr<DeviceCompactLayer> load_and_compact_slice(const rc::Geometry& full_geom,
                                                                  const std::string& path,
                                                                  std::uint32_t first_expert,
                                                                  std::uint32_t count,
                                                                  std::uint32_t n_threads = 0) {
    if (first_expert + count > full_geom.n_experts || count == 0)
        throw std::out_of_range("ragged_bank: invalid expert slice");
    rc::Geometry slice_geom = full_geom;
    slice_geom.n_experts = count;
    const std::size_t stride = full_geom.expert_stride_orig();
    const std::size_t expected = std::size_t(count) * stride;
    std::vector<std::uint8_t> raw(expected);
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("ragged_bank: cannot open " + path);
    if (first_expert > 0)
        f.seekg(std::streamoff(std::uint64_t(first_expert) * stride));
    f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(expected));
    if (std::size_t(f.gcount()) != expected)
        throw std::runtime_error("ragged_bank: short read on " + path);
    f.close();

    rc::CompactLayer host = rc::compact_layer(slice_geom, raw.data(), n_threads);
    // Release raw buffer before allocating device/UMA copies to minimize peak memory on UMA.
    raw.clear();
    raw.shrink_to_fit();

    auto dev = std::make_unique<DeviceCompactLayer>();
    dev->geom = slice_geom;
    dev->orig_bytes = expected;
    dev->compact_bytes = host.total_bytes();
    dev->total_alive = host.total_alive_neurons();
    dev->total_neurons = std::uint64_t(count) * slice_geom.hidden;
    dev->alive_counts.resize(count);
    dev->padded_counts.resize(count);
    for (std::uint32_t e = 0; e < count; ++e) {
        dev->alive_counts[e] = host.meta[e].alive_count;
        dev->padded_counts[e] = host.meta[e].padded_count;
    }

    dev->meta = std::make_unique<gpu::Buffer<rc::ExpertMeta>>(std::span<const rc::ExpertMeta>(host.meta));
    dev->alive_idx = std::make_unique<gpu::Buffer<std::uint16_t>>(
        host.alive_idx.empty() ? std::span<const std::uint16_t>() : std::span<const std::uint16_t>(host.alive_idx));
    std::vector<std::uint8_t> alive_grp(host.alive_idx.size(), 0U);
    for (std::size_t i = 0; i < host.alive_idx.size(); ++i)
        alive_grp[i] = static_cast<std::uint8_t>(host.alive_idx[i] / slice_geom.group_size);
    dev->alive_grp = std::make_unique<gpu::Buffer<std::uint8_t>>(
        alive_grp.empty() ? std::span<const std::uint8_t>() : std::span<const std::uint8_t>(alive_grp));
    dev->w1_w = std::make_unique<gpu::Buffer<std::uint8_t>>(std::span<const std::uint8_t>(host.w1_w));
    dev->w1_s = std::make_unique<gpu::Buffer<std::uint8_t>>(std::span<const std::uint8_t>(host.w1_s));
    dev->w2_w = std::make_unique<gpu::Buffer<std::uint8_t>>(std::span<const std::uint8_t>(host.w2_w));
    dev->w2_s = std::make_unique<gpu::Buffer<std::uint8_t>>(std::span<const std::uint8_t>(host.w2_s));
    return dev;
}

inline std::unique_ptr<DeviceCompactLayer> load_and_compact(const rc::Geometry& geom,
                                                            const std::string& path,
                                                            std::uint32_t n_threads = 0) {
    return load_and_compact_slice(geom, path, 0, geom.n_experts, n_threads);
}

// Holds compacted layers [0, compact_count) resident in GPU/UMA, and stores
// file paths for all layers [0, total_layers) so uncompacted layers stream
// on-demand from local NVMe via pread with zero RSS bloat.
struct RaggedExpertBank {
    rc::Geometry geom{};
    std::vector<std::string> paths;
    std::vector<std::unique_ptr<DeviceCompactLayer>> compact_layers;
    std::uint64_t total_orig_bytes = 0;
    std::uint64_t total_compact_bytes = 0;
    double compact_seconds = 0.0;

    void load(const rc::Geometry& g, const std::vector<std::string>& layer_paths,
              unsigned max_compact_layers, bool verbose = true) {
        geom = g;
        paths = layer_paths;
        const unsigned n_compact = std::min<unsigned>(max_compact_layers, unsigned(paths.size()));
        compact_layers.resize(n_compact);
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < n_compact; ++i) {
            const auto li0 = std::chrono::steady_clock::now();
            compact_layers[i] = load_and_compact(geom, paths[i], 0);
            const auto& cl = *compact_layers[i];
            total_orig_bytes += cl.orig_bytes;
            total_compact_bytes += cl.compact_bytes;
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - li0).count();
            if (verbose) {
                const double gib = 1024.0 * 1024.0 * 1024.0;
                const double alive_pct = 100.0 * double(cl.total_alive) / double(cl.total_neurons);
                std::fprintf(stderr,
                             "ragged-compact layer %02u: %.3f -> %.3f GiB (-%.3f GiB, alive %.2f%%, %.2fs)\n",
                             i, double(cl.orig_bytes) / gib, double(cl.compact_bytes) / gib,
                             double(cl.orig_bytes - cl.compact_bytes) / gib, alive_pct, sec);
            }
        }
        compact_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (verbose && n_compact > 0) {
            const double gib = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "ragged-compact TOTAL (%u/%zu layers): %.3f -> %.3f GiB (saved %.3f GiB, %.2fs)\n",
                         n_compact, paths.size(), double(total_orig_bytes) / gib,
                         double(total_compact_bytes) / gib,
                         double(total_orig_bytes - total_compact_bytes) / gib, compact_seconds);
        }
    }

    bool is_compacted(unsigned slot) const {
        return slot < compact_layers.size() && compact_layers[slot] != nullptr;
    }

    void read_raw_expert(unsigned slot, unsigned id, std::vector<std::uint8_t>& out) const {
        const std::size_t stride = geom.expert_stride_orig();
        out.resize(stride);
        std::ifstream f(paths.at(slot), std::ios::binary);
        if (!f)
            throw std::runtime_error("ragged_bank: cannot open " + paths.at(slot));
        f.seekg(std::streamoff(std::uint64_t(id) * stride));
        f.read(reinterpret_cast<char*>(out.data()), std::streamsize(stride));
        if (std::size_t(f.gcount()) != stride)
            throw std::runtime_error("ragged_bank: short expert read " + paths.at(slot));
    }

    // Run a single routed row using compacted kernels for slot < compact_layers.size(),
    // or local NVMe raw planar read + gpu_rows::device_expert otherwise.
    gpu::Vec mixture_row(unsigned slot, gpu::Row logits, gpu::Row bias, unsigned k, float scale,
                         gpu::Row z, unsigned hidden, float clamp, gpu::Layout layout,
                         gpu::RouteWork& w) const {
        if (!is_compacted(slot)) {
            std::vector<std::uint8_t> raw;
            return gpu::mixture(logits, bias, k, scale, z, hidden, clamp, layout,
                                [&](unsigned id) -> std::span<const std::uint8_t> {
                                    read_raw_expert(slot, id, raw);
                                    return raw;
                                },
                                &w);
        }
        const auto& cl = *compact_layers[slot];
        const unsigned n = unsigned(z.size());
        w.logits.put(logits);
        w.bias.put(bias);
        w.input.put(z);
        gpu::route<<<1, 1>>>(w.logits.p, w.bias.p, unsigned(logits.size()), k, w.ids.p, w.weights.p);
        const auto order = w.ids.get();
        for (unsigned i = 0; i < k; ++i) {
            cl.run_expert(order[i], w.input.p, w.act.p, w.slots.p + std::size_t(i) * n, clamp);
        }
        w.result.zero();
        for (unsigned i = 0; i < k; ++i) {
            gpu::accumulate<<<(n + 255) / 256, 256>>>(w.result.p, w.slots.p + std::size_t(i) * n, n, scale,
                                                      w.weights.p, i);
        }
        return w.result.get();
    }

    // Run a multi-row sweep using compacted kernels for slot < compact_layers.size(),
    // or local NVMe raw planar reads otherwise.
    std::vector<gpu::Vec> mixture_sweep(unsigned slot, std::span<const gpu::Routing> rows,
                                        std::span<const gpu::Vec> z, float scale, unsigned hidden,
                                        float clamp, gpu::Layout layout) const {
        if (!is_compacted(slot)) {
            std::vector<std::uint8_t> raw;
            return gpu::mixture_sweep(rows, z, scale, hidden, clamp, layout,
                                      [&](unsigned id) -> std::span<const std::uint8_t> {
                                          read_raw_expert(slot, id, raw);
                                          return raw;
                                      });
        }
        const auto& cl = *compact_layers[slot];
        const std::size_t k = rows[0].ids.size(), width = z[0].size();
        std::vector<unsigned> order;
        for (std::size_t r = 0; r < rows.size(); ++r)
            order.insert(order.end(), rows[r].ids.begin(), rows[r].ids.end());
        std::sort(order.begin(), order.end());
        order.erase(std::unique(order.begin(), order.end()), order.end());

        std::vector<gpu::Vec> part(rows.size() * k);
        gpu::Buffer<> y(width), input(width), act(hidden);
        for (unsigned id : order) {
            for (std::size_t r = 0; r < rows.size(); ++r) {
                for (std::size_t i = 0; i < k; ++i) {
                    if (rows[r].ids[i] != id) continue;
                    input.put(z[r]);
                    cl.run_expert(id, input.p, act.p, y.p, clamp);
                    part[r * k + i] = y.get();
                }
            }
        }
        std::vector<gpu::Vec> result;
        result.reserve(rows.size());
        gpu::Scratch<> sum_buf, w_buf;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            sum_buf.zero(width);
            float* sum_p = sum_buf.buf->p;
            float* w_p = w_buf.put(rows[r].weights);
            for (std::size_t i = 0; i < k; ++i) {
                y.put(part[r * k + i]);
                gpu::accumulate<<<(width + 255) / 256, 256>>>(sum_p, y.p, unsigned(width), scale, w_p,
                                                              unsigned(i));
            }
            result.push_back(sum_buf.get(width));
        }
        return result;
    }
};

} // namespace strix::nemochonk::ragged_bank
