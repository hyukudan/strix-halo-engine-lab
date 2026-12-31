#pragma once

#include <strix/moe/dedup_mask.hpp>

#include <cstdint>
#include <type_traits>
#if defined(STRIX_MOE_HIT_BUCKETS) && STRIX_MOE_HIT_BUCKETS
#include "strix/core/moe_hit_tiles.hpp"
#endif
#include "../core/act_q8_1.cuh"
#include "b17_lane_reader.cuh"
#include <strix/env_flags.hpp>
#include <strix/moe/w2_pair_reader.hpp>

namespace strix::moe_core::q8_1 {

using strix::core::act_q8_1::dot4_i8;
using strix::core::act_q8_1::load_nt_u4;
using strix::core::act_q8_1::stream_t;
using strix::core::act_q8_1::warp_max32;
using strix::core::act_q8_1::warp_sum32;

__device__ __forceinline__ float e8m0_to_f32(std::uint8_t e) {
    return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

__device__ __forceinline__ void unpack_e2m1x8_to_i8x4_pair(
    std::uint32_t w, std::int32_t &lo, std::int32_t &hi) {
    // GGML MXFP4 stores low nibbles (elements 0..15) and high nibbles (elements 16..31)
    // separately across each 16-byte block:
    //   lo = 2x e2m1 of [b3&F, b2&F, b1&F, b0&F] (elements i*4 .. i*4+3)
    //   hi = 2x e2m1 of [b3>>4, b2>>4, b1>>4, b0>>4] (elements 16+i*4 .. 16+i*4+3)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const std::uint32_t ev = w & 0x0F0F0F0Fu;
    const std::uint32_t od = (w >> 4) & 0x0F0F0F0Fu;
    const std::uint32_t ev_m = ev & 0x07070707u;
    const std::uint32_t od_m = od & 0x07070707u;
    const std::uint32_t ev_p = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, ev_m);
    const std::uint32_t ev_n = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, ev_m);
    const std::uint32_t od_p = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, od_m);
    const std::uint32_t od_n = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, od_m);
    const std::uint32_t ev_s = ((ev >> 3) & 0x01010101u) * 0xFFu;
    const std::uint32_t od_s = ((od >> 3) & 0x01010101u) * 0xFFu;
    lo = static_cast<std::int32_t>((ev_p & ~ev_s) | (ev_n & ev_s));
    hi = static_cast<std::int32_t>((od_p & ~od_s) | (od_n & od_s));
#else
    constexpr std::uint32_t kMagLut = 0xC8643210u; // nibbles: 0,1,2,3,4,6,8,12
    std::int32_t l = 0, h = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t byte = (w >> (i * 8)) & 0xFFu;
        const std::uint32_t nlo = byte & 0xFu;
        const std::uint32_t nhi = byte >> 4;
        const int mlo = static_cast<int>((kMagLut >> ((nlo & 0x7u) * 4)) & 0xFu);
        const int mhi = static_cast<int>((kMagLut >> ((nhi & 0x7u) * 4)) & 0xFu);
        const int vlo = (nlo & 0x8u) ? -mlo : mlo;
        const int vhi = (nhi & 0x8u) ? -mhi : mhi;
        l |= (vlo & 0xFF) << (i * 8);
        h |= (vhi & 0xFF) << (i * 8);
    }
    lo = l;
    hi = h;
#endif
}

// Quantize [T, K] FP32 activations (or routed intermediate z) into per-group-64
// int8_t quantized values + float scale.
// Grid: ceil(T * (K / 64) / 4), Block: 128 (4 warps, 1 warp per group of 64).
__global__ void quantize_moe_act_q8_1_g64(
    const float *__restrict__ X,
    std::int8_t *__restrict__ Q,
    float *__restrict__ S,
    unsigned T,
    unsigned K) {
    const unsigned n_groups = K >> 6;
    const unsigned total_groups = T * n_groups;
    const unsigned warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned lane = threadIdx.x & 31U;
    if (warp_id >= total_groups) return;

    const unsigned base = warp_id << 6;
    const float2 xv = *reinterpret_cast<const float2 *>(X + base + (lane << 1U));
    const float amax = warp_max32(fmaxf(fabsf(xv.x), fabsf(xv.y)));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q0 = __float2int_rn(xv.x * inv_d);
    int q1 = __float2int_rn(xv.y * inv_d);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));

    std::int8_t *dst = Q + base + (lane << 1U);
    dst[0] = static_cast<std::int8_t>(q0);
    dst[1] = static_cast<std::int8_t>(q1);
    if (lane == 0U) {
        S[warp_id] = d;
    }
}

inline void launch_quantize_moe_act_q8_1_g64(
    const float *X, std::int8_t *Q, float *S,
    unsigned T, unsigned K, stream_t stream) {
    const unsigned n_groups = K >> 6;
    const unsigned total_groups = T * n_groups;
    quantize_moe_act_q8_1_g64<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(X, Q, S, T, K);
}

__device__ __forceinline__ float apply_sq_clamp_q8_1(float v, float clamp) {
    if (clamp >= 0.0f) {
        v = fmaxf(v, 0.0f);
        if (clamp > 0.0f) {
            v = clamp * tanhf(v / clamp);
        }
        v *= v;
    }
    return v;
}

template <int RPB = 16, int MAX_T = 8>
__global__ void moe_mxfp4_soa_up_dedup128_q8_1_kernel(
    const std::uint8_t *__restrict__ up_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qz_b,
    const float *__restrict__ sz_b,
    float *__restrict__ d_act_orig,
    unsigned experts,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= inter) return;

    const unsigned nblocks = latent >> 5;
    const unsigned n_groups_64 = latent >> 6;
    const size_t exp_blocks = size_t(inter) * nblocks;
    const std::uint8_t *scales_base = up_exps + size_t(experts) * exp_blocks * 16U;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        unsigned toks[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                toks[ns] = unsigned(s) / top_k;
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;

        const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
        const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
        const std::uint8_t *scales = scales_base + row_blk;

        for (unsigned b = lane; b < nblocks; b += 32U) {
            const uint4 wv = load_nt_u4(codes + b);
            const unsigned grp64 = b >> 1U;
            const float d_w = e8m0_to_f32(__ldg(scales + b)) * 0.5f;
            std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
            unpack_e2m1x8_to_i8x4_pair(wv.x, wl0, wh0);
            unpack_e2m1x8_to_i8x4_pair(wv.y, wl1, wh1);
            unpack_e2m1x8_to_i8x4_pair(wv.z, wl2, wh2);
            unpack_e2m1x8_to_i8x4_pair(wv.w, wl3, wh3);
            const unsigned x4_off = b << 1U;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= ns) break;
                const uint4 *x4 = reinterpret_cast<const uint4 *>(qz_b + size_t(toks[t]) * latent);
                const uint4 x0 = __ldg(x4 + x4_off);
                const uint4 x1 = __ldg(x4 + x4_off + 1U);
                std::int32_t a0 = dot4_i8(wl0, static_cast<std::int32_t>(x0.x), 0);
                std::int32_t a1 = dot4_i8(wh0, static_cast<std::int32_t>(x1.x), 0);
                a0 = dot4_i8(wl1, static_cast<std::int32_t>(x0.y), a0);
                a1 = dot4_i8(wh1, static_cast<std::int32_t>(x1.y), a1);
                a0 = dot4_i8(wl2, static_cast<std::int32_t>(x0.z), a0);
                a1 = dot4_i8(wh2, static_cast<std::int32_t>(x1.z), a1);
                a0 = dot4_i8(wl3, static_cast<std::int32_t>(x0.w), a0);
                a1 = dot4_i8(wh3, static_cast<std::int32_t>(x1.w), a1);
                const float d_x = __ldg(sz_b + size_t(toks[t]) * n_groups_64 + grp64);
                sums[t] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sums[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= ns) break;
            const float v = warp_sum32(sums[t]);
            if (lane == 0U) {
                d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
            }
        }
    }
}

template <int RPB = 16, int MAX_T = 8>
__global__ void moe_mxfp4_soa_down_dedup128_q8_1_kernel(
    const std::uint8_t *__restrict__ dn_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qact_orig,
    const float *__restrict__ sact_orig,
    float *__restrict__ d_slots_orig,
    unsigned experts,
    unsigned inter,
    unsigned latent) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;

    const unsigned nblocks = inter >> 5;
    const unsigned n_groups_64 = inter >> 6;
    const size_t exp_blocks = size_t(latent) * nblocks;
    const std::uint8_t *scales_base = dn_exps + size_t(experts) * exp_blocks * 16U;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;

        const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
        const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
        const std::uint8_t *scales = scales_base + row_blk;

        for (unsigned b = lane; b < nblocks; b += 32U) {
            const uint4 wv = load_nt_u4(codes + b);
            const unsigned grp64 = b >> 1U;
            const float d_w = e8m0_to_f32(__ldg(scales + b)) * 0.5f;
            std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
            unpack_e2m1x8_to_i8x4_pair(wv.x, wl0, wh0);
            unpack_e2m1x8_to_i8x4_pair(wv.y, wl1, wh1);
            unpack_e2m1x8_to_i8x4_pair(wv.z, wl2, wh2);
            unpack_e2m1x8_to_i8x4_pair(wv.w, wl3, wh3);
            const unsigned x4_off = b << 1U;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= ns) break;
                const uint4 *x4 = reinterpret_cast<const uint4 *>(qact_orig + size_t(slots[t]) * inter);
                const uint4 x0 = __ldg(x4 + x4_off);
                const uint4 x1 = __ldg(x4 + x4_off + 1U);
                std::int32_t a0 = dot4_i8(wl0, static_cast<std::int32_t>(x0.x), 0);
                std::int32_t a1 = dot4_i8(wh0, static_cast<std::int32_t>(x1.x), 0);
                a0 = dot4_i8(wl1, static_cast<std::int32_t>(x0.y), a0);
                a1 = dot4_i8(wh1, static_cast<std::int32_t>(x1.y), a1);
                a0 = dot4_i8(wl2, static_cast<std::int32_t>(x0.z), a0);
                a1 = dot4_i8(wh2, static_cast<std::int32_t>(x1.z), a1);
                a0 = dot4_i8(wl3, static_cast<std::int32_t>(x0.w), a0);
                a1 = dot4_i8(wh3, static_cast<std::int32_t>(x1.w), a1);
                const float d_x = __ldg(sact_orig + size_t(slots[t]) * n_groups_64 + grp64);
                sums[t] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sums[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= ns) break;
            const float v = warp_sum32(sums[t]);
            if (lane == 0U) {
                d_slots_orig[size_t(slots[t]) * latent + r] = v;
            }
        }
    }
}

template <int RPB = 16, int MAX_T = 8>
inline void launch_moe_mxfp4_soa_up_dedup128_q8_1(
    const std::uint8_t *up_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qz_b,
    const float *sz_b,
    float *d_act_orig,
    unsigned experts,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned dedup_grid_y,
    stream_t stream) {
    moe_mxfp4_soa_up_dedup128_q8_1_kernel<RPB, MAX_T><<<dim3((inter + RPB - 1U) / RPB, dedup_grid_y), RPB * 32U, 0, stream>>>(
        up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
        experts, latent, inter, top_k, clamp);
}

template <int RPB = 16, int MAX_T = 8>
inline void launch_moe_mxfp4_soa_down_dedup128_q8_1(
    const std::uint8_t *dn_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qact_orig,
    const float *sact_orig,
    float *d_slots_orig,
    unsigned experts,
    unsigned inter,
    unsigned latent,
    unsigned dedup_grid_y,
    stream_t stream) {
    moe_mxfp4_soa_down_dedup128_q8_1_kernel<RPB, MAX_T><<<dim3((latent + RPB - 1U) / RPB, dedup_grid_y), RPB * 32U, 0, stream>>>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        experts, inter, latent);
}

__device__ __forceinline__ void load_b17_u32x4(
    const std::uint8_t *blk, bool safe_tail,
    std::uint32_t &w0, std::uint32_t &w1, std::uint32_t &w2, std::uint32_t &w3) {
    std::uint8_t unused_e8m0;
    load_b17_e8m0_u32x4(blk, safe_tail, unused_e8m0, w0, w1, w2, w3);
}

// All waves visit the same hits. Only dispatch on complete row blocks:
// both barriers must include every wave, including across grid-stride reuse.
template <int RPB, int Width>
__device__ __forceinline__ void store_b17_w1_transposed(
    const float (&sums)[Width], const unsigned (&slots)[Width], int ns,
    float *out, unsigned inter, float clamp) {
    static_assert(Width <= 32);
    // Pad the planes so lanes 0..3 write different banks.
    __shared__ float partial[4][Width * RPB + 1];
    __shared__ unsigned slot[Width];
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = threadIdx.x >> 5U;
    // Both launchers require complete row blocks. Every wave walks the same
    // read-only mask for blockIdx.y + k * gridDim.y, so ns is block-uniform.
    if (ns == 1) {
        const float v = warp_sum32(sums[0]);
        if (lane == 0U) {
            const unsigned row = blockIdx.x * RPB + wave;
            out[size_t(slots[0]) * inter + row] = apply_sq_clamp_q8_1(v, clamp);
        }
        return;
    }
#pragma unroll
    for (int t = 0; t < Width; ++t) {
        if (t >= ns) break;
        float v = sums[t];
#pragma unroll
        for (int offset = 16; offset >= 4; offset >>= 1)
            v += strix::core::warp_xor32(v, offset);
        if (lane < 4U) partial[lane][unsigned(t) * RPB + wave] = v;
        if (threadIdx.x == 0U) slot[t] = slots[t];
    }
    __syncthreads();
    const unsigned i = threadIdx.x;
    if (i < unsigned(ns) * RPB) {
        // Lane zero's XOR 2 then XOR 1, including operand order.
        const float even = partial[0][i] + partial[2][i];
        const float odd = partial[1][i] + partial[3][i];
        const unsigned row = blockIdx.x * RPB + i % RPB;
        out[size_t(slot[i / RPB]) * inter + row] = apply_sq_clamp_q8_1(even + odd, clamp);
    }
    __syncthreads();
}

template <int RPB = 16, int MAX_T = 8, bool Transpose = false, bool ReadAhead = false>
__global__ void moe_b17_up_dedup128_q8_1_kernel(
    const std::uint8_t *__restrict__ up_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qz_b,
    const float *__restrict__ sz_b,
    float *__restrict__ d_act_orig,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned experts = 0U) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= inter) return;

    const unsigned nblocks = latent >> 5;
    const unsigned n_groups_64 = latent >> 6;

    // ReadAhead is admitted only for one block per lane. Prime once, then
    // reuse the same mask words and raw block after their last use.
    B17LaneReader::RawBlock pending{};
    std::uint64_t masks[2]{};
    auto fetch = [&](unsigned id) {
        if (lane < nblocks)
            pending = B17LaneReader::expert_row(up_exps, id, r, inter, nblocks, experts).read_raw(lane);
    };
    if constexpr (ReadAhead) {
        masks[0] = d_uniq_mask[2U * blockIdx.y];
        masks[1] = d_uniq_mask[2U * blockIdx.y + 1U];
        if (masks[0] || masks[1]) fetch(d_uniq_eid[blockIdx.y]);
    }
    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        unsigned eid = 0;
        if constexpr (!ReadAhead) eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        unsigned toks[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = ReadAhead ? masks[word] : d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                if constexpr (!ReadAhead) toks[ns] = unsigned(s) / top_k;
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        // Issue uniform metadata before the dot. No mask load may queue
        // behind the weight read at the end of this iteration.
        unsigned next = 0;
        if constexpr (ReadAhead) {
            next = u + gridDim.y;
            if (next < uniq_count) {
                eid = d_uniq_eid[next];
                masks[0] = d_uniq_mask[2U * next];
                masks[1] = d_uniq_mask[2U * next + 1U];
            }
        } else if (ns == 0) {
            continue;
        }

        B17LaneReader reader{};
        if constexpr (!ReadAhead)
            reader = B17LaneReader::expert_row(up_exps, eid, r, inter, nblocks, experts);
        for (unsigned b = ns ? lane : nblocks; b < nblocks; b += 32U) {
            const unsigned grp64 = b >> 1U;
            const auto [e8m0, w0, w1, w2, w3] = ReadAhead
                ? B17LaneReader::decode_raw(pending)
                : reader.take(b);
            const float d_w = e8m0_to_f32(e8m0) * 0.5f;
            std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
            unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
            unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
            unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
            unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
            const unsigned x4_off = b << 1U;
#if defined(__gfx1151__)
            // Full T8 unrolling keeps per-hit activation addresses live across
            // blocks. Limit the unroll so tokens and sums stay register-indexed.
            // Check the 96 VGPR budget with tools/ci/check_dedup128_vgpr.py.
#pragma clang loop unroll_count(MAX_T == 8 ? 4 : MAX_T)
#else
#pragma unroll
#endif
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= ns) break;
                // Short rows use each token once. Avoid a second live array.
                const unsigned tok = ReadAhead ? slots[t] / top_k : toks[t];
                const uint4 *x4 = reinterpret_cast<const uint4 *>(qz_b + size_t(tok) * latent);
                const uint4 x0 = __ldg(x4 + x4_off);
                const uint4 x1 = __ldg(x4 + x4_off + 1U);
                std::int32_t a0 = dot4_i8(wl0, static_cast<std::int32_t>(x0.x), 0);
                std::int32_t a1 = dot4_i8(wh0, static_cast<std::int32_t>(x1.x), 0);
                a0 = dot4_i8(wl1, static_cast<std::int32_t>(x0.y), a0);
                a1 = dot4_i8(wh1, static_cast<std::int32_t>(x1.y), a1);
                a0 = dot4_i8(wl2, static_cast<std::int32_t>(x0.z), a0);
                a1 = dot4_i8(wh2, static_cast<std::int32_t>(x1.z), a1);
                a0 = dot4_i8(wl3, static_cast<std::int32_t>(x0.w), a0);
                a1 = dot4_i8(wh3, static_cast<std::int32_t>(x1.w), a1);
                const float d_x = __ldg(sz_b + size_t(tok) * n_groups_64 + grp64);
                sums[t] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sums[t]);
            }
            // The transpose and read-ahead launchers admit at most one block per lane.
            // Drop the loop backedge so sums need no loop-carried registers.
            if constexpr (Transpose || ReadAhead) break;
        }
        if constexpr (ReadAhead) {
            if (next < uniq_count && (masks[0] || masks[1])) fetch(eid);
            if (ns == 0) continue;
        }
        if constexpr (Transpose) {
            store_b17_w1_transposed<RPB>(sums, slots, ns, d_act_orig, inter, clamp);
            continue;
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= ns) break;
            const float v = warp_sum32(sums[t]);
            if (lane == 0U) {
                d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
            }
        }
    }
}

template <int RPB = 16, int MAX_T = 8, bool PairPlanes = false>
__global__ void moe_b17_down_dedup128_q8_1_kernel(
    const std::uint8_t *__restrict__ dn_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qact_orig,
    const float *__restrict__ sact_orig,
    float *__restrict__ d_slots_orig,
    unsigned inter,
    unsigned latent,
    unsigned experts = 0U) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= latent) return;

    const unsigned nblocks = inter >> 5;
    const unsigned n_groups_64 = inter >> 6;

    for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
        const unsigned eid = d_uniq_eid[u];
        unsigned slots[MAX_T];
        float sums[MAX_T]{};
        int ns = 0;
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            std::uint64_t mask = d_uniq_mask[u * 2U + unsigned(word)];
            while (mask && ns < MAX_T) {
                const int s = (word << 6) + (__ffsll(static_cast<long long>(mask)) - 1);
                slots[ns] = unsigned(s);
                ++ns;
                mask &= (mask - 1ULL);
            }
        }
        if (ns == 0) continue;

        auto reader = [&] {
            if constexpr (PairPlanes) {
                return strix::moe::W2PairReader{dn_exps, eid, r};
            } else {
                const size_t row_idx = size_t(eid) * latent + r;
                const bool row_safe = (experts > 0U)
                    ? ((row_idx + 1U) < size_t(experts) * latent)
                    : ((r + 1U) < latent);
                const auto *wrow = dn_exps + row_idx * nblocks * 17U;
                return B17LaneReader{wrow, nblocks, row_safe,
                                     (reinterpret_cast<std::uintptr_t>(dn_exps) & 3U) == 0U};
            }
        }();
        for (unsigned b = lane; b < nblocks; b += 32U) {
            const unsigned grp64 = b >> 1U;
            const auto [e8m0, w0, w1, w2, w3] = reader.take(b);
            const float d_w = e8m0_to_f32(e8m0) * 0.5f;
            std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
            unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
            unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
            unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
            unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
            const unsigned x4_off = b << 1U;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= ns) break;
                const uint4 *x4 = reinterpret_cast<const uint4 *>(qact_orig + size_t(slots[t]) * inter);
                const uint4 x0 = __ldg(x4 + x4_off);
                const uint4 x1 = __ldg(x4 + x4_off + 1U);
                std::int32_t a0 = dot4_i8(wl0, static_cast<std::int32_t>(x0.x), 0);
                std::int32_t a1 = dot4_i8(wh0, static_cast<std::int32_t>(x1.x), 0);
                a0 = dot4_i8(wl1, static_cast<std::int32_t>(x0.y), a0);
                a1 = dot4_i8(wh1, static_cast<std::int32_t>(x1.y), a1);
                a0 = dot4_i8(wl2, static_cast<std::int32_t>(x0.z), a0);
                a1 = dot4_i8(wh2, static_cast<std::int32_t>(x1.z), a1);
                a0 = dot4_i8(wl3, static_cast<std::int32_t>(x0.w), a0);
                a1 = dot4_i8(wh3, static_cast<std::int32_t>(x1.w), a1);
                const float d_x = __ldg(sact_orig + size_t(slots[t]) * n_groups_64 + grp64);
                sums[t] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sums[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= ns) break;
            const float v = warp_sum32(sums[t]);
            if (lane == 0U) {
                d_slots_orig[size_t(slots[t]) * latent + r] = v;
            }
        }
    }
}

template <int RPB = 16, int MAX_T = 8>
inline void launch_moe_b17_up_dedup128_q8_1(
    const std::uint8_t *up_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qz_b,
    const float *sz_b,
    float *d_act_orig,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned dedup_grid_y,
    stream_t stream,
    unsigned experts = 0U) {
    const bool short_row = latent <= 32U * 32U;
    const bool ahead = short_row && strix::envcfg::moe_b17_up_readahead();
    const dim3 grid((inter + RPB - 1U) / RPB, dedup_grid_y);
    auto launch = [&]<bool Transpose, bool ReadAhead>() {
        moe_b17_up_dedup128_q8_1_kernel<RPB, MAX_T, Transpose, ReadAhead><<<grid, RPB * 32U, 0, stream>>>(
            up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
            latent, inter, top_k, clamp, experts);
    };
    if constexpr (RPB == 16 && MAX_T <= 8) {
        if (short_row && inter % RPB == 0U && strix::envcfg::moe_b17_w1_transpose()) {
            if (ahead) return launch.template operator()<true, true>();
            return launch.template operator()<true, false>();
        }
    }
    if (ahead) return launch.template operator()<false, true>();
    launch.template operator()<false, false>();
}

template <int RPB = 16, int MAX_T = 8, bool PairPlanes = false>
inline void launch_moe_b17_down_dedup128_q8_1(
    const std::uint8_t *dn_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qact_orig,
    const float *sact_orig,
    float *d_slots_orig,
    unsigned inter,
    unsigned latent,
    unsigned dedup_grid_y,
    stream_t stream,
    unsigned experts = 0U) {
    moe_b17_down_dedup128_q8_1_kernel<RPB, MAX_T, PairPlanes><<<dim3((latent + RPB - 1U) / RPB, dedup_grid_y), RPB * 32U, 0, stream>>>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        inter, latent, experts);
}

// ---------------------------------------------------------------------------
// Portable HIP (gfx1151 wave32) / CUDA (warp32) dedup256 Q8_1 sudot4 kernels
// ---------------------------------------------------------------------------
// The legacy dedup256 name covers 4, 6 or 10 uint64_t words per expert.
// Choose the same MASK_WORDS for allocation, dedup and both projections.
// Each expert drains its entire mask in ascending slot order across tiles.
//
// K-tiled LDS staging (USE_LDS = true, 32 MXFP4 blocks = 1024 elements/K-tile):
//   s_qx: (TILE_T * 64 + 4) uint4s — lo[TILE_T][32], 64B bank pad, hi[TILE_T][32]
//   s_sx: (TILE_T * 16) floats     — per-group-64 Q8_1 scales
// Exact static LDS bytes per workgroup:
//   USE_LDS = true,  TILE_T = 16 (default): 17,472 B (17.06 KB <= 32 KB; 3 WGs / 64 KB CU)
//   USE_LDS = true,  TILE_T =  8:            8,768 B ( 8.56 KB <= 16 KB; 7 WGs / 64 KB CU)
//   USE_LDS = false, RPB = 8, TILE_T = 8:        0 B (0 barriers, L1-cached __ldg, ~42-54 VGPRs,
//                                                     16 waves/SIMD on gfx1151)
// Both global loads (uint4 coalesced) and LDS writes/reads (32-bank conflict-free)
// match the exact GGML MXFP4 low/high nibble split (0..15 low / 16..31 high) and
// apply_sq_clamp_q8_1 (clamp * tanhf(v / clamp)).

__device__ __forceinline__ std::uint32_t ballot32(bool pred) {
#if defined(__CUDACC__)
    return __ballot_sync(0xffffffffu, pred);
#else
    return static_cast<std::uint32_t>(__ballot(pred));
#endif
}

template <int TILE_T = 16, bool USE_LDS = true>
__host__ __device__ constexpr unsigned dedup256_q8_1_lds_bytes() {
    if constexpr (!USE_LDS) return 0U;
    return (unsigned(TILE_T) * 64U + 4U) * unsigned(sizeof(uint4)) +
           unsigned(TILE_T) * 16U * unsigned(sizeof(float));
}

// A 16-lane decode chunk fits four mask words at top_k <= 16.
// Keep all hits of a shared expert in one weight traversal for that shape.
template <int MASK_WORDS>
inline constexpr int decode_tile_tokens = MASK_WORDS == 4 ? 16 : 8;

__host__ __device__ constexpr int dedup256_q8_1_min_blocks(int rpb, bool use_lds, int tile_t = 8) {
    if (use_lds || rpb > 8) return 1;
#if defined(__CUDACC__)
    return 32 / rpb; // 4 blocks/SM (1024 threads/SM) for RPB=8; safe on sm_80..sm_120a
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    // Leave register room for the extra live slots and accumulators.
    return (tile_t > 8 ? 32 : 64) / rpb;
#else
    return 1;
#endif
}

// One graph-capturable block of complete wave32s (legacy <<<1, 32>>> also works).
// The caller supplies total_slots <= 64 * MASK_WORDS and space for one
// output row per distinct expert. Rank first occurrences by descending
// popcount, then ascending slot, before writing the paired id and mask.
// Full16 scratch contract: 256 four-word masks followed by 256 slot
// vectors of 16 bytes each (1536 uint64_t words total). Both projections
// must use the same trait as the producer. Full ranks omit their masks.
template <typename Word>
__device__ __forceinline__ auto full16_slots(Word *masks, unsigned rank) {
    using Byte = std::conditional_t<std::is_const_v<Word>, const unsigned char, unsigned char>;
    return reinterpret_cast<Byte *>(masks + 256U * 4U) + rank * 16U;
}

template <int MASK_WORDS = 4, bool Full16 = false>
__global__ void moe_dedup_slots256_q8_1_kernel(
    const unsigned *__restrict__ d_ids,
    unsigned total_slots,
    unsigned *__restrict__ d_uniq_eid,
    std::uint64_t *__restrict__ d_uniq_mask,
    unsigned *__restrict__ d_uniq_count) {
    if (blockIdx.x != 0U) return;
    static_assert(MASK_WORDS == 4 || MASK_WORDS == 6 || MASK_WORDS == 10);
    constexpr unsigned capacity = strix::moe::dedup_slot_capacity<MASK_WORDS>;
    __shared__ unsigned ids[capacity];
    __shared__ unsigned keys[capacity];
    __shared__ unsigned ranks[capacity];
    if (total_slots == 0U || total_slots > capacity) {
        if (threadIdx.x == 0U) *d_uniq_count = 0U;
        return;
    }
    const unsigned n = total_slots;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wave = tid >> 5U;
    const unsigned waves = blockDim.x >> 5U;
    for (unsigned s = tid; s < n; s += blockDim.x) ids[s] = d_ids[s];
    __syncthreads();

    for (unsigned s = wave; s < n; s += waves) {
        const unsigned eid = ids[s];
        unsigned count = 0U;
        for (unsigned base = 0; base < n; base += 32U) {
            const unsigned i = base + lane;
            const unsigned bits = ballot32(i < n && ids[i] == eid);
            if (bits && base + unsigned(__ffs(bits) - 1) < s) {
                count = 0U;
                break;
            }
            count += unsigned(__popc(bits));
        }
        if (lane == 0U) keys[s] = count ? count * capacity + (capacity - 1U - s) : 0U;
    }
    __syncthreads();

    // Rank in parallel. Zero keys are duplicates and rank after every leader.
    for (unsigned s = tid; s < n; s += blockDim.x) {
        const unsigned key = keys[s];
        if (!key) continue;
        unsigned rank = 0U;
        unsigned unique = 0U;
        for (unsigned i = 0; i < n; ++i) {
            rank += keys[i] > key;
            unique += keys[i] != 0U;
        }
        if (s == 0U) *d_uniq_count = unique;
        ranks[s] = rank;
        d_uniq_eid[rank] = ids[s];
    }
    __syncthreads();

    // Rebuild only leader masks with ballots, avoiding per-thread mask arrays.
    for (unsigned s = wave; s < n; s += waves) {
        if (!keys[s]) continue;
        const unsigned rank = ranks[s];
        const unsigned eid = ids[s];
        if constexpr (Full16) {
            static_assert(MASK_WORDS == 4);
            // Slot 255 is valid for token 15 but impossible for token zero.
            auto *slots = full16_slots(d_uniq_mask, rank);
            const unsigned k = n >> 4U;
            unsigned slot = n;
            if (keys[s] / capacity == 16U && lane < 16U) {
                for (unsigned j = lane * k; j < (lane + 1U) * k; ++j)
                    if (ids[j] == eid) slot = j;
            }
            if (ballot32(slot < n) == 0xffffU) {
                if (lane < 16U) slots[lane] = static_cast<unsigned char>(slot);
                continue;
            }
            if (lane == 0U) slots[0] = 255U;
        }
        for (unsigned w = 0; w < MASK_WORDS; ++w) {
            const unsigned i = w * 64U + lane;
            const std::uint64_t lo = ballot32(i < n && ids[i] == eid);
            const std::uint64_t hi = ballot32(i + 32U < n && ids[i + 32U] == eid);
            if (lane == 0U) d_uniq_mask[rank * MASK_WORDS + w] = lo | (hi << 32U);
        }
    }
    if (tid == 0U && !n) *d_uniq_count = 0U;
}

template <int MASK_WORDS = 4, bool Full16 = false>
inline void launch_moe_dedup_slots256_q8_1(
    const unsigned *d_ids,
    unsigned total_slots,
    unsigned *d_uniq_eid,
    std::uint64_t *d_uniq_mask,
    unsigned *d_uniq_count,
    stream_t stream) {
    strix::moe::check_dedup_slots<MASK_WORDS>(total_slots);
    moe_dedup_slots256_q8_1_kernel<MASK_WORDS, Full16><<<1, 256, 0, stream>>>(
        d_ids, total_slots, d_uniq_eid, d_uniq_mask, d_uniq_count);
}

template <int TILE_T, bool WITH_TOKS, int MASK_WORDS = 4>
__device__ __forceinline__ int extract_dedup256_chunk(
    const std::uint64_t *__restrict__ mask_u,
    int &word,
    std::uint64_t &cur_mask,
    unsigned top_k,
    unsigned (&slots)[TILE_T],
    unsigned (&toks)[TILE_T]) {
    static_assert(MASK_WORDS == 4 || MASK_WORDS == 6 || MASK_WORDS == 10);
    int ns = 0;
#pragma unroll
    for (int i = 0; i < TILE_T; ++i) {
        while (cur_mask == 0ULL && word < MASK_WORDS) {
            ++word;
            if (word < MASK_WORDS) {
                cur_mask = mask_u[unsigned(word)];
            }
        }
        if (word >= MASK_WORDS) break;
        const int bit = __ffsll(static_cast<long long>(cur_mask)) - 1;
        const unsigned s = unsigned((word << 6) + bit);
        slots[i] = s;
        if constexpr (WITH_TOKS) {
            toks[i] = s / top_k;
        }
        ++ns;
        cur_mask &= (cur_mask - 1ULL);
    }
    return ns;
}

// Non-LDS decode only. Keep one ascending cursor per expert across all
// full tiles and the final bucket. The callback owns width-sized accumulators.
template <int TILE_T, bool WITH_TOKS, int MASK_WORDS, class Visit>
__device__ __forceinline__ void visit_decode_hits(
    const std::uint64_t *mask_u, unsigned top_k, Visit visit) {
    int word = 0;
    std::uint64_t cur_mask = mask_u[0];
#if defined(STRIX_MOE_HIT_BUCKETS) && STRIX_MOE_HIT_BUCKETS
    if constexpr (TILE_T == 16) {
        unsigned hits = 0;
#pragma unroll
        for (int w = 0; w < MASK_WORDS; ++w) {
            hits += static_cast<unsigned>(__popcll(mask_u[w]));
        }
        strix::core::dispatch_moe_hit_tiles(hits, [&]<int Width>(unsigned, unsigned live) {
            unsigned slots[Width];
            unsigned toks[Width];
            extract_dedup256_chunk<Width, WITH_TOKS, MASK_WORDS>(
                mask_u, word, cur_mask, top_k, slots, toks);
            visit(slots, toks, static_cast<int>(live));
        });
    } else
#endif
    {
        while (true) {
            unsigned slots[TILE_T];
            unsigned toks[TILE_T];
            const int ns = extract_dedup256_chunk<TILE_T, WITH_TOKS, MASK_WORDS>(
                mask_u, word, cur_mask, top_k, slots, toks);
            if (ns == 0) break;
            visit(slots, toks, ns);
            if (word >= MASK_WORDS || (word == MASK_WORDS - 1 && cur_mask == 0ULL)) break;
        }
    }
}

template <int RPB, int TILE_T>
__device__ __forceinline__ void stage_q8_1_ktile_lds(
    const std::int8_t *__restrict__ qx_base,
    const float *__restrict__ sx_base,
    const unsigned (&row_idx)[TILE_T],
    int ns,
    unsigned K,
    unsigned n_groups_64,
    unsigned kb,
    unsigned tile_blks,
    unsigned wid,
    unsigned lane,
    uint4 *__restrict__ s_qx,
    float *__restrict__ s_sx) {
    constexpr unsigned kHiOff = unsigned(TILE_T) * 32U + 4U;
    const unsigned tile_u4 = tile_blks << 1U;
    const unsigned tile_g64 = (tile_blks + 1U) >> 1U;
    const unsigned u4_base = kb << 1U;
    const unsigned g64_base = kb >> 1U;
    const unsigned total_waves = unsigned(ns) << 1U;

    for (unsigned w = wid; w < total_waves; w += unsigned(RPB)) {
        const int t = static_cast<int>(w >> 1U);
        const unsigned u4_i = ((w & 1U) << 5U) + lane;
        unsigned ridx = 0U;
#pragma unroll
        for (int k = 0; k < TILE_T; ++k) {
            if (k == t) ridx = row_idx[k];
        }
        if (u4_i < tile_u4) {
            const uint4 *x4 = reinterpret_cast<const uint4 *>(qx_base + size_t(ridx) * K) + u4_base;
            const unsigned dst = unsigned(t) * 32U + (u4_i >> 1U) + ((u4_i & 1U) ? kHiOff : 0U);
            s_qx[dst] = __ldg(x4 + u4_i);
        }
        if ((w & 1U) == 0U && lane < tile_g64) {
            s_sx[unsigned(t) * 16U + lane] =
                __ldg(sx_base + size_t(ridx) * n_groups_64 + g64_base + lane);
        }
    }
}

template <int TILE_T>
__device__ __forceinline__ void accum_q8_1_e2m1_block_lds(
    const uint4 *__restrict__ s_qx,
    const float *__restrict__ s_sx,
    unsigned lane,
    int ns,
    float d_w,
    std::int32_t wl0, std::int32_t wl1, std::int32_t wl2, std::int32_t wl3,
    std::int32_t wh0, std::int32_t wh1, std::int32_t wh2, std::int32_t wh3,
    float (&sums)[TILE_T]) {
    constexpr unsigned kHiOff = unsigned(TILE_T) * 32U + 4U;
    const unsigned g_local = lane >> 1U;
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t >= ns) break;
        const uint4 x0 = s_qx[unsigned(t) * 32U + lane];
        const uint4 x1 = s_qx[kHiOff + unsigned(t) * 32U + lane];
        std::int32_t a0 = dot4_i8(wl0, static_cast<std::int32_t>(x0.x), 0);
        std::int32_t a1 = dot4_i8(wh0, static_cast<std::int32_t>(x1.x), 0);
        a0 = dot4_i8(wl1, static_cast<std::int32_t>(x0.y), a0);
        a1 = dot4_i8(wh1, static_cast<std::int32_t>(x1.y), a1);
        a0 = dot4_i8(wl2, static_cast<std::int32_t>(x0.z), a0);
        a1 = dot4_i8(wh2, static_cast<std::int32_t>(x1.z), a1);
        a0 = dot4_i8(wl3, static_cast<std::int32_t>(x0.w), a0);
        a1 = dot4_i8(wh3, static_cast<std::int32_t>(x1.w), a1);
        const float d_x = s_sx[unsigned(t) * 16U + g_local];
        sums[t] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sums[t]);
    }
}

template <int TILE_T, bool Full16 = false>
__device__ __forceinline__ void accum_q8_1_e2m1_block_ldg(
    const std::int8_t *__restrict__ qx_base,
    const float *__restrict__ sx_base,
    const unsigned (&row_idx)[TILE_T],
    unsigned K,
    unsigned n_groups_64,
    unsigned b,
    int ns,
    float d_w,
    std::int32_t wl0, std::int32_t wl1, std::int32_t wl2, std::int32_t wl3,
    std::int32_t wh0, std::int32_t wh1, std::int32_t wh2, std::int32_t wh3,
    float (&sums)[TILE_T]) {
    const unsigned x4_off = b << 1U;
    const unsigned grp64 = b >> 1U;
    const auto accumulate = [&](int t) {
        const size_t ridx = size_t(row_idx[t]);
        const uint4 *x4 = reinterpret_cast<const uint4 *>(qx_base + ridx * K);
        const uint4 x0 = __ldg(x4 + x4_off);
        const uint4 x1 = __ldg(x4 + x4_off + 1U);
        std::int32_t a0 = dot4_i8(wl0, static_cast<std::int32_t>(x0.x), 0);
        std::int32_t a1 = dot4_i8(wh0, static_cast<std::int32_t>(x1.x), 0);
        a0 = dot4_i8(wl1, static_cast<std::int32_t>(x0.y), a0);
        a1 = dot4_i8(wh1, static_cast<std::int32_t>(x1.y), a1);
        a0 = dot4_i8(wl2, static_cast<std::int32_t>(x0.z), a0);
        a1 = dot4_i8(wh2, static_cast<std::int32_t>(x1.z), a1);
        a0 = dot4_i8(wl3, static_cast<std::int32_t>(x0.w), a0);
        a1 = dot4_i8(wh3, static_cast<std::int32_t>(x1.w), a1);
        const float d_x = __ldg(sx_base + ridx * n_groups_64 + grp64);
        sums[t] = fmaf(d_w * d_x, static_cast<float>(a0 + a1), sums[t]);
    };
    if constexpr (Full16) {
        static_assert(TILE_T == 16);
#pragma unroll
        for (int t = 0; t < 16; ++t) accumulate(t);
    } else {
        // Limit simultaneous uint4 loads for variable hit counts.
#pragma unroll 2
        for (int t = 0; t < TILE_T; ++t) {
            if (t >= ns) break;
            accumulate(t);
        }
    }
}

// One wave per row. Transpose the even lanes' token results across eight
// waves so each global store group writes eight consecutive output rows.
template <bool Up>
__device__ __forceinline__ void store_b17_full16(
    float (&sum)[16], const unsigned char *slots, float *out, unsigned rows, float clamp) {
    using strix::core::act_q8_1::packed_token_pair;
    using strix::core::act_q8_1::warp_xor32;
    const unsigned lane = threadIdx.x & 31U;
#pragma unroll
    for (int t = 0; t < 8; ++t) sum[t] = packed_token_pair<16>(sum[t], sum[t + 8], lane);
#pragma unroll
    for (int t = 0; t < 4; ++t) sum[t] = packed_token_pair<8>(sum[t], sum[t + 4], lane);
#pragma unroll
    for (int t = 0; t < 2; ++t) sum[t] = packed_token_pair<4>(sum[t], sum[t + 2], lane);
    const float pair = packed_token_pair<2>(sum[0], sum[1], lane);
    const float v = pair + warp_xor32(pair, 1);
    // Eight rows by four consecutive tokens span all 32 banks per read wave.
    __shared__ float tile[8][20];
    if ((lane & 1U) == 0U)
        tile[threadIdx.x >> 5U][lane >> 1U] = Up ? apply_sq_clamp_q8_1(v, clamp) : v;
    __syncthreads();
    if (threadIdx.x < 128U) {
        const unsigned t = threadIdx.x >> 3U;
        const unsigned row = threadIdx.x & 7U;
        const unsigned r = blockIdx.x * 8U + row;
        if (r < rows) out[size_t(slots[t]) * rows + r] = tile[row][t];
    }
    __syncthreads();
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4>
__global__ __launch_bounds__(RPB * 32, dedup256_q8_1_min_blocks(RPB, USE_LDS, TILE_T)) void moe_mxfp4_soa_up_dedup256_q8_1_kernel(
    const std::uint8_t *__restrict__ up_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qz_b,
    const float *__restrict__ sz_b,
    float *__restrict__ d_act_orig,
    unsigned experts,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp) {
    static_assert(RPB >= 1 && RPB <= 32, "RPB must fit within max workgroup waves");
    static_assert(TILE_T >= 1 && TILE_T <= 32, "TILE_T out of range");
    static_assert(dedup256_q8_1_lds_bytes<TILE_T, USE_LDS>() <= 49152U, "LDS must stay <= 48 KB/WG");

    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * unsigned(RPB) + wid;
    const bool row_valid = (r < inter);

    const unsigned nblocks = latent >> 5;
    const unsigned n_groups_64 = latent >> 6;
    const size_t exp_blocks = size_t(inter) * nblocks;
    const std::uint8_t *scales_base = up_exps + size_t(experts) * exp_blocks * 16U;

    if constexpr (!USE_LDS) {
        if (!row_valid) return;
        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
            const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
            const std::uint8_t *scales = scales_base + row_blk;

            visit_decode_hits<TILE_T, true, MASK_WORDS>(mask_u, top_k,
                [&]<int Width>(const unsigned (&slots)[Width], const unsigned (&toks)[Width], int ns) {
                float sums[Width]{};
                for (unsigned b = lane; b < nblocks; b += 32U) {
                    const uint4 wv = load_nt_u4(codes + b);
                    const float d_w = e8m0_to_f32(__ldg(scales + b)) * 0.5f;
                    std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                    unpack_e2m1x8_to_i8x4_pair(wv.x, wl0, wh0);
                    unpack_e2m1x8_to_i8x4_pair(wv.y, wl1, wh1);
                    unpack_e2m1x8_to_i8x4_pair(wv.z, wl2, wh2);
                    unpack_e2m1x8_to_i8x4_pair(wv.w, wl3, wh3);
                    accum_q8_1_e2m1_block_ldg<Width>(
                        qz_b, sz_b, toks, latent, n_groups_64, b, ns, d_w,
                        wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                }

#pragma unroll
                for (int t = 0; t < Width; ++t) {
                    if (t >= ns) break;
                    const float v = warp_sum32(sums[t]);
                    if (lane == 0U) {
                        d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
                    }
                }
            });
        }
    } else {
        __shared__ uint4 s_qx[TILE_T * 64 + 4];
        __shared__ float s_sx[TILE_T * 16];
        bool lds_dirty = false;

        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
            const uint4 *codes = reinterpret_cast<const uint4 *>(up_exps) + row_blk;
            const std::uint8_t *scales = scales_base + row_blk;

            int word = 0;
            std::uint64_t cur_mask = mask_u[0];
            while (true) {
                unsigned slots[TILE_T];
                unsigned toks[TILE_T];
                const int ns = extract_dedup256_chunk<TILE_T, true, MASK_WORDS>(
                    mask_u, word, cur_mask, top_k, slots, toks);
                if (ns == 0) break;

                float sums[TILE_T]{};
                for (unsigned kb = 0U; kb < nblocks; kb += 32U) {
                    const unsigned tile_blks = min(32U, nblocks - kb);
                    if (lds_dirty) __syncthreads();
                    stage_q8_1_ktile_lds<RPB, TILE_T>(
                        qz_b, sz_b, toks, ns, latent, n_groups_64,
                        kb, tile_blks, wid, lane, s_qx, s_sx);
                    __syncthreads();
                    lds_dirty = true;

                    const unsigned b = kb + lane;
                    if (row_valid && b < nblocks) {
                        const uint4 wv = load_nt_u4(codes + b);
                        const float d_w = e8m0_to_f32(__ldg(scales + b)) * 0.5f;
                        std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                        unpack_e2m1x8_to_i8x4_pair(wv.x, wl0, wh0);
                        unpack_e2m1x8_to_i8x4_pair(wv.y, wl1, wh1);
                        unpack_e2m1x8_to_i8x4_pair(wv.z, wl2, wh2);
                        unpack_e2m1x8_to_i8x4_pair(wv.w, wl3, wh3);
                        accum_q8_1_e2m1_block_lds<TILE_T>(
                            s_qx, s_sx, lane, ns, d_w,
                            wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                    }
                }

                if (row_valid) {
                    for (int t = 0; t < ns; ++t) {
                        const float v = warp_sum32(sums[t]);
                        if (lane == 0U) {
                            d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
                        }
                    }
                }
                if (word >= MASK_WORDS || (word == MASK_WORDS - 1 && cur_mask == 0ULL)) break;
            }
        }
    }
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4>
__global__ __launch_bounds__(RPB * 32, dedup256_q8_1_min_blocks(RPB, USE_LDS, TILE_T)) void moe_mxfp4_soa_down_dedup256_q8_1_kernel(
    const std::uint8_t *__restrict__ dn_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qact_orig,
    const float *__restrict__ sact_orig,
    float *__restrict__ d_slots_orig,
    unsigned experts,
    unsigned inter,
    unsigned latent) {
    static_assert(RPB >= 1 && RPB <= 32, "RPB must fit within max workgroup waves");
    static_assert(TILE_T >= 1 && TILE_T <= 32, "TILE_T out of range");
    static_assert(dedup256_q8_1_lds_bytes<TILE_T, USE_LDS>() <= 49152U, "LDS must stay <= 48 KB/WG");

    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * unsigned(RPB) + wid;
    const bool row_valid = (r < latent);

    const unsigned nblocks = inter >> 5;
    const unsigned n_groups_64 = inter >> 6;
    const size_t exp_blocks = size_t(latent) * nblocks;
    const std::uint8_t *scales_base = dn_exps + size_t(experts) * exp_blocks * 16U;

    if constexpr (!USE_LDS) {
        if (!row_valid) return;
        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
            const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
            const std::uint8_t *scales = scales_base + row_blk;

            visit_decode_hits<TILE_T, false, MASK_WORDS>(mask_u, 1U,
                [&]<int Width>(const unsigned (&slots)[Width], const unsigned (&)[Width], int ns) {
                float sums[Width]{};
                for (unsigned b = lane; b < nblocks; b += 32U) {
                    const uint4 wv = load_nt_u4(codes + b);
                    const float d_w = e8m0_to_f32(__ldg(scales + b)) * 0.5f;
                    std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                    unpack_e2m1x8_to_i8x4_pair(wv.x, wl0, wh0);
                    unpack_e2m1x8_to_i8x4_pair(wv.y, wl1, wh1);
                    unpack_e2m1x8_to_i8x4_pair(wv.z, wl2, wh2);
                    unpack_e2m1x8_to_i8x4_pair(wv.w, wl3, wh3);
                    accum_q8_1_e2m1_block_ldg<Width>(
                        qact_orig, sact_orig, slots, inter, n_groups_64, b, ns, d_w,
                        wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                }

#pragma unroll
                for (int t = 0; t < Width; ++t) {
                    if (t >= ns) break;
                    const float v = warp_sum32(sums[t]);
                    if (lane == 0U) {
                        d_slots_orig[size_t(slots[t]) * latent + r] = v;
                    }
                }
            });
        }
    } else {
        __shared__ uint4 s_qx[TILE_T * 64 + 4];
        __shared__ float s_sx[TILE_T * 16];
        bool lds_dirty = false;

        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_blk = size_t(eid) * exp_blocks + size_t(r) * nblocks;
            const uint4 *codes = reinterpret_cast<const uint4 *>(dn_exps) + row_blk;
            const std::uint8_t *scales = scales_base + row_blk;

            int word = 0;
            std::uint64_t cur_mask = mask_u[0];
            while (true) {
                unsigned slots[TILE_T];
                unsigned unused_toks[TILE_T];
                const int ns = extract_dedup256_chunk<TILE_T, false, MASK_WORDS>(
                    mask_u, word, cur_mask, 1U, slots, unused_toks);
                if (ns == 0) break;

                float sums[TILE_T]{};
                for (unsigned kb = 0U; kb < nblocks; kb += 32U) {
                    const unsigned tile_blks = min(32U, nblocks - kb);
                    if (lds_dirty) __syncthreads();
                    stage_q8_1_ktile_lds<RPB, TILE_T>(
                        qact_orig, sact_orig, slots, ns, inter, n_groups_64,
                        kb, tile_blks, wid, lane, s_qx, s_sx);
                    __syncthreads();
                    lds_dirty = true;

                    const unsigned b = kb + lane;
                    if (row_valid && b < nblocks) {
                        const uint4 wv = load_nt_u4(codes + b);
                        const float d_w = e8m0_to_f32(__ldg(scales + b)) * 0.5f;
                        std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                        unpack_e2m1x8_to_i8x4_pair(wv.x, wl0, wh0);
                        unpack_e2m1x8_to_i8x4_pair(wv.y, wl1, wh1);
                        unpack_e2m1x8_to_i8x4_pair(wv.z, wl2, wh2);
                        unpack_e2m1x8_to_i8x4_pair(wv.w, wl3, wh3);
                        accum_q8_1_e2m1_block_lds<TILE_T>(
                            s_qx, s_sx, lane, ns, d_w,
                            wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                    }
                }

                if (row_valid) {
                    for (int t = 0; t < ns; ++t) {
                        const float v = warp_sum32(sums[t]);
                        if (lane == 0U) {
                            d_slots_orig[size_t(slots[t]) * latent + r] = v;
                        }
                    }
                }
                if (word >= MASK_WORDS || (word == MASK_WORDS - 1 && cur_mask == 0ULL)) break;
            }
        }
    }
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4, bool Full16 = false, bool Transpose = false>
__global__ __launch_bounds__(RPB * 32, dedup256_q8_1_min_blocks(RPB, USE_LDS, TILE_T)) void moe_b17_up_dedup256_q8_1_kernel(
    const std::uint8_t *__restrict__ up_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qz_b,
    const float *__restrict__ sz_b,
    float *__restrict__ d_act_orig,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned experts = 0U) {
    static_assert(RPB >= 1 && RPB <= 32, "RPB must fit within max workgroup waves");
    static_assert(TILE_T >= 1 && TILE_T <= 32, "TILE_T out of range");
    static_assert(dedup256_q8_1_lds_bytes<TILE_T, USE_LDS>() <= 49152U, "LDS must stay <= 48 KB/WG");

    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * unsigned(RPB) + wid;
    const bool row_valid = (r < inter);

    const unsigned nblocks = latent >> 5;
    const unsigned n_groups_64 = latent >> 6;

    if constexpr (!USE_LDS) {
        if (!Full16 && !row_valid) return;
        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_idx = size_t(eid) * inter + (row_valid ? r : 0U);
            const bool row_safe = (experts > 0U)
                ? ((row_idx + 1U) < size_t(experts) * inter)
                : ((r + 1U) < inter);
            const std::uint8_t *wrow = up_exps + row_idx * nblocks * 17U;

            const auto project = [&]<int Width, bool Packed = false>(const unsigned (&slots)[Width], const unsigned (&toks)[Width], int ns) {
                float sums[Width]{};
                B17LaneReader reader{wrow, nblocks, row_safe, (reinterpret_cast<std::uintptr_t>(up_exps) & 3U) == 0U};
                for (unsigned b = lane; b < nblocks; b += 32U) {
                    const auto [e8m0, w0, w1, w2, w3] = reader.take(b);
                    const float d_w = e8m0_to_f32(e8m0) * 0.5f;
                    std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                    unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
                    unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
                    unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
                    unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
                    accum_q8_1_e2m1_block_ldg<Width, Packed>(
                        qz_b, sz_b, toks, latent, n_groups_64, b, ns, d_w,
                        wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                }

                if constexpr (Packed) {
                    store_b17_full16<true>(sums, full16_slots(d_uniq_mask, u), d_act_orig, inter, clamp);
                    return;
                }
                if constexpr (Transpose) {
                    store_b17_w1_transposed<RPB>(sums, slots, ns, d_act_orig, inter, clamp);
                    return;
                }
#pragma unroll
                for (int t = 0; t < Width; ++t) {
                    if (t >= ns) break;
                    const float v = warp_sum32(sums[t]);
                    if (lane == 0U) {
                        d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
                    }
                }
            };
            if constexpr (Full16) {
                static_assert(RPB == 8 && TILE_T == 16 && MASK_WORDS == 4);
                const auto *slots = full16_slots(d_uniq_mask, u);
                if (slots[0] != 255U) {
                    unsigned indices[16];
#pragma unroll
                    for (unsigned t = 0; t < 16U; ++t) indices[t] = t;
                    project.template operator()<16, true>(indices, indices, 16);
                    continue;
                }
            }
            if (!row_valid) continue;
            // Eight-wide fallback tiles keep dynamic hit arrays out of scratch.
            visit_decode_hits<Full16 ? 8 : TILE_T, true, MASK_WORDS>(mask_u, top_k, project);
        }
    } else {
        __shared__ uint4 s_qx[TILE_T * 64 + 4];
        __shared__ float s_sx[TILE_T * 16];
        bool lds_dirty = false;

        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_idx = size_t(eid) * inter + r;
            const bool row_safe = (experts > 0U)
                ? ((row_idx + 1U) < size_t(experts) * inter)
                : ((r + 1U) < inter);
            const std::uint8_t *wrow = up_exps + row_idx * nblocks * 17U;

            int word = 0;
            std::uint64_t cur_mask = mask_u[0];
            while (true) {
                unsigned slots[TILE_T];
                unsigned toks[TILE_T];
                const int ns = extract_dedup256_chunk<TILE_T, true, MASK_WORDS>(
                    mask_u, word, cur_mask, top_k, slots, toks);
                if (ns == 0) break;

                float sums[TILE_T]{};
                B17LaneReader reader{wrow, nblocks, row_safe, (reinterpret_cast<std::uintptr_t>(up_exps) & 3U) == 0U};
                for (unsigned kb = 0U; kb < nblocks; kb += 32U) {
                    const unsigned tile_blks = min(32U, nblocks - kb);
                    if (lds_dirty) __syncthreads();
                    stage_q8_1_ktile_lds<RPB, TILE_T>(
                        qz_b, sz_b, toks, ns, latent, n_groups_64,
                        kb, tile_blks, wid, lane, s_qx, s_sx);
                    __syncthreads();
                    lds_dirty = true;

                    const unsigned b = kb + lane;
                    if (row_valid && b < nblocks) {
                        const auto [e8m0, w0, w1, w2, w3] = reader.take(b);
                        const float d_w = e8m0_to_f32(e8m0) * 0.5f;
                        std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                        unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
                        unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
                        unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
                        unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
                        accum_q8_1_e2m1_block_lds<TILE_T>(
                            s_qx, s_sx, lane, ns, d_w,
                            wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                    }
                }

                if (row_valid) {
                    for (int t = 0; t < ns; ++t) {
                        const float v = warp_sum32(sums[t]);
                        if (lane == 0U) {
                            d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
                        }
                    }
                }
                if (word >= MASK_WORDS || (word == MASK_WORDS - 1 && cur_mask == 0ULL)) break;
            }
        }
    }
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4, bool Full16 = false>
__global__ __launch_bounds__(RPB * 32, dedup256_q8_1_min_blocks(RPB, USE_LDS, TILE_T)) void moe_b17_down_dedup256_q8_1_kernel(
    const std::uint8_t *__restrict__ dn_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qact_orig,
    const float *__restrict__ sact_orig,
    float *__restrict__ d_slots_orig,
    unsigned inter,
    unsigned latent,
    unsigned experts = 0U) {
    static_assert(RPB >= 1 && RPB <= 32, "RPB must fit within max workgroup waves");
    static_assert(TILE_T >= 1 && TILE_T <= 32, "TILE_T out of range");
    static_assert(dedup256_q8_1_lds_bytes<TILE_T, USE_LDS>() <= 49152U, "LDS must stay <= 48 KB/WG");

    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * unsigned(RPB) + wid;
    const bool row_valid = (r < latent);

    const unsigned nblocks = inter >> 5;
    const unsigned n_groups_64 = inter >> 6;

    if constexpr (!USE_LDS) {
        if (!Full16 && !row_valid) return;
        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_idx = size_t(eid) * latent + (row_valid ? r : 0U);
            const bool row_safe = (experts > 0U)
                ? ((row_idx + 1U) < size_t(experts) * latent)
                : ((r + 1U) < latent);
            const std::uint8_t *wrow = dn_exps + row_idx * nblocks * 17U;

            const auto project = [&]<int Width, bool Packed = false>(const unsigned (&slots)[Width], const unsigned (&)[Width], int ns) {
                float sums[Width]{};
                B17LaneReader reader{wrow, nblocks, row_safe, (reinterpret_cast<std::uintptr_t>(dn_exps) & 3U) == 0U};
                for (unsigned b = lane; b < nblocks; b += 32U) {
                    const auto [e8m0, w0, w1, w2, w3] = reader.take(b);
                    const float d_w = e8m0_to_f32(e8m0) * 0.5f;
                    std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                    unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
                    unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
                    unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
                    unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
                    accum_q8_1_e2m1_block_ldg<Width, Packed>(
                        qact_orig, sact_orig, slots, inter, n_groups_64, b, ns, d_w,
                        wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                }

                if constexpr (Packed) {
                    store_b17_full16<false>(sums, full16_slots(d_uniq_mask, u), d_slots_orig, latent, 0.0f);
                    return;
                }
#pragma unroll
                for (int t = 0; t < Width; ++t) {
                    if (t >= ns) break;
                    const float v = warp_sum32(sums[t]);
                    if (lane == 0U) {
                        d_slots_orig[size_t(slots[t]) * latent + r] = v;
                    }
                }
            };
            if constexpr (Full16) {
                static_assert(RPB == 8 && TILE_T == 16 && MASK_WORDS == 4);
                const auto *slots = full16_slots(d_uniq_mask, u);
                if (slots[0] != 255U) {
                    unsigned indices[16];
#pragma unroll
                    for (unsigned t = 0; t < 16U; ++t) indices[t] = slots[t];
                    project.template operator()<16, true>(indices, indices, 16);
                    continue;
                }
            }
            if (!row_valid) continue;
            // Eight-wide fallback tiles keep dynamic hit arrays out of scratch.
            visit_decode_hits<Full16 ? 8 : TILE_T, false, MASK_WORDS>(mask_u, 1U, project);
        }
    } else {
        __shared__ uint4 s_qx[TILE_T * 64 + 4];
        __shared__ float s_sx[TILE_T * 16];
        bool lds_dirty = false;

        for (unsigned u = blockIdx.y; u < uniq_count; u += gridDim.y) {
            const unsigned eid = d_uniq_eid[u];
            const std::uint64_t *mask_u = d_uniq_mask + size_t(u) * MASK_WORDS;
            const size_t row_idx = size_t(eid) * latent + r;
            const bool row_safe = (experts > 0U)
                ? ((row_idx + 1U) < size_t(experts) * latent)
                : ((r + 1U) < latent);
            const std::uint8_t *wrow = dn_exps + row_idx * nblocks * 17U;

            int word = 0;
            std::uint64_t cur_mask = mask_u[0];
            while (true) {
                unsigned slots[TILE_T];
                unsigned unused_toks[TILE_T];
                const int ns = extract_dedup256_chunk<TILE_T, false, MASK_WORDS>(
                    mask_u, word, cur_mask, 1U, slots, unused_toks);
                if (ns == 0) break;

                float sums[TILE_T]{};
                B17LaneReader reader{wrow, nblocks, row_safe, (reinterpret_cast<std::uintptr_t>(dn_exps) & 3U) == 0U};
                for (unsigned kb = 0U; kb < nblocks; kb += 32U) {
                    const unsigned tile_blks = min(32U, nblocks - kb);
                    if (lds_dirty) __syncthreads();
                    stage_q8_1_ktile_lds<RPB, TILE_T>(
                        qact_orig, sact_orig, slots, ns, inter, n_groups_64,
                        kb, tile_blks, wid, lane, s_qx, s_sx);
                    __syncthreads();
                    lds_dirty = true;

                    const unsigned b = kb + lane;
                    if (row_valid && b < nblocks) {
                        const auto [e8m0, w0, w1, w2, w3] = reader.take(b);
                        const float d_w = e8m0_to_f32(e8m0) * 0.5f;
                        std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                        unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
                        unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
                        unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
                        unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
                        accum_q8_1_e2m1_block_lds<TILE_T>(
                            s_qx, s_sx, lane, ns, d_w,
                            wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, sums);
                    }
                }

                if (row_valid) {
                    for (int t = 0; t < ns; ++t) {
                        const float v = warp_sum32(sums[t]);
                        if (lane == 0U) {
                            d_slots_orig[size_t(slots[t]) * latent + r] = v;
                        }
                    }
                }
                if (word >= MASK_WORDS || (word == MASK_WORDS - 1 && cur_mask == 0ULL)) break;
            }
        }
    }
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4>
inline void launch_moe_mxfp4_soa_up_dedup256_q8_1(
    const std::uint8_t *up_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qz_b,
    const float *sz_b,
    float *d_act_orig,
    unsigned experts,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned dedup_grid_y,
    stream_t stream) {
    if (dedup_grid_y == 0U) return;
    moe_mxfp4_soa_up_dedup256_q8_1_kernel<RPB, TILE_T, USE_LDS, MASK_WORDS><<<dim3((inter + unsigned(RPB) - 1U) / unsigned(RPB), dedup_grid_y), unsigned(RPB) * 32U, 0, stream>>>(
        up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
        experts, latent, inter, top_k, clamp);
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4>
inline void launch_moe_mxfp4_soa_down_dedup256_q8_1(
    const std::uint8_t *dn_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qact_orig,
    const float *sact_orig,
    float *d_slots_orig,
    unsigned experts,
    unsigned inter,
    unsigned latent,
    unsigned dedup_grid_y,
    stream_t stream) {
    if (dedup_grid_y == 0U) return;
    moe_mxfp4_soa_down_dedup256_q8_1_kernel<RPB, TILE_T, USE_LDS, MASK_WORDS><<<dim3((latent + unsigned(RPB) - 1U) / unsigned(RPB), dedup_grid_y), unsigned(RPB) * 32U, 0, stream>>>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        experts, inter, latent);
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4, bool Full16 = false>
inline void launch_moe_b17_up_dedup256_q8_1(
    const std::uint8_t *up_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qz_b,
    const float *sz_b,
    float *d_act_orig,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned dedup_grid_y,
    stream_t stream,
    unsigned experts = 0U) {
    if (dedup_grid_y == 0U) return;
    if constexpr (RPB == 8 && TILE_T <= 16 && !USE_LDS && !Full16) {
        if (inter % RPB == 0U && strix::envcfg::moe_b17_w1_transpose()) {
            moe_b17_up_dedup256_q8_1_kernel<RPB, TILE_T, USE_LDS, MASK_WORDS, Full16, true><<<dim3((inter + unsigned(RPB) - 1U) / unsigned(RPB), dedup_grid_y), unsigned(RPB) * 32U, 0, stream>>>(
                up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
                latent, inter, top_k, clamp, experts);
            return;
        }
    }
    moe_b17_up_dedup256_q8_1_kernel<RPB, TILE_T, USE_LDS, MASK_WORDS, Full16><<<dim3((inter + unsigned(RPB) - 1U) / unsigned(RPB), dedup_grid_y), unsigned(RPB) * 32U, 0, stream>>>(
        up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
        latent, inter, top_k, clamp, experts);
}

template <int RPB = 16, int TILE_T = 16, bool USE_LDS = true, int MASK_WORDS = 4, bool Full16 = false>
inline void launch_moe_b17_down_dedup256_q8_1(
    const std::uint8_t *dn_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qact_orig,
    const float *sact_orig,
    float *d_slots_orig,
    unsigned inter,
    unsigned latent,
    unsigned dedup_grid_y,
    stream_t stream,
    unsigned experts = 0U) {
    if (dedup_grid_y == 0U) return;
    moe_b17_down_dedup256_q8_1_kernel<RPB, TILE_T, USE_LDS, MASK_WORDS, Full16><<<dim3((latent + unsigned(RPB) - 1U) / unsigned(RPB), dedup_grid_y), unsigned(RPB) * 32U, 0, stream>>>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        inter, latent, experts);
}

// Convenience gfx1151 zero-activation-LDS (RPB=8, TILE_T=8, 0 B LDS, 0 barriers) wrappers.
template <int RPB = 8, int TILE_T = 8, int MASK_WORDS = 4>
inline void launch_moe_mxfp4_soa_up_dedup256_q8_1_nolocal(
    const std::uint8_t *up_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qz_b,
    const float *sz_b,
    float *d_act_orig,
    unsigned experts,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned dedup_grid_y,
    stream_t stream) {
    launch_moe_mxfp4_soa_up_dedup256_q8_1<RPB, TILE_T, false, MASK_WORDS>(
        up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
        experts, latent, inter, top_k, clamp, dedup_grid_y, stream);
}

template <int RPB = 8, int TILE_T = 8, int MASK_WORDS = 4>
inline void launch_moe_mxfp4_soa_down_dedup256_q8_1_nolocal(
    const std::uint8_t *dn_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qact_orig,
    const float *sact_orig,
    float *d_slots_orig,
    unsigned experts,
    unsigned inter,
    unsigned latent,
    unsigned dedup_grid_y,
    stream_t stream) {
    launch_moe_mxfp4_soa_down_dedup256_q8_1<RPB, TILE_T, false, MASK_WORDS>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        experts, inter, latent, dedup_grid_y, stream);
}

template <int RPB = 8, int TILE_T = 8, int MASK_WORDS = 4, bool Full16 = false>
inline void launch_moe_b17_up_dedup256_q8_1_nolocal(
    const std::uint8_t *up_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qz_b,
    const float *sz_b,
    float *d_act_orig,
    unsigned latent,
    unsigned inter,
    unsigned top_k,
    float clamp,
    unsigned dedup_grid_y,
    stream_t stream,
    unsigned experts = 0U) {
    launch_moe_b17_up_dedup256_q8_1<RPB, TILE_T, false, MASK_WORDS, Full16>(
        up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
        latent, inter, top_k, clamp, dedup_grid_y, stream, experts);
}

template <int RPB = 8, int TILE_T = 8, int MASK_WORDS = 4, bool Full16 = false>
inline void launch_moe_b17_down_dedup256_q8_1_nolocal(
    const std::uint8_t *dn_exps,
    const unsigned *d_uniq_eid,
    const std::uint64_t *d_uniq_mask,
    const unsigned *d_uniq_count,
    const std::int8_t *qact_orig,
    const float *sact_orig,
    float *d_slots_orig,
    unsigned inter,
    unsigned latent,
    unsigned dedup_grid_y,
    stream_t stream,
    unsigned experts = 0U) {
    launch_moe_b17_down_dedup256_q8_1<RPB, TILE_T, false, MASK_WORDS, Full16>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        inter, latent, dedup_grid_y, stream, experts);
}

} // namespace strix::moe_core::q8_1
