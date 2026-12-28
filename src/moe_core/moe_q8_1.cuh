#pragma once

#include <cstdint>
#include "../core/act_q8_1.cuh"

namespace strix::moe_core::q8_1 {

using strix::core::act_q8_1::dot4_i8;
using strix::core::act_q8_1::f16_bits_to_f32;
using strix::core::act_q8_1::kGroupSize;
using strix::core::act_q8_1::load_nt_u4;
using strix::core::act_q8_1::stream_t;
using strix::core::act_q8_1::unpack_i4x4_to_i8x4;
using strix::core::act_q8_1::warp_max32;
using strix::core::act_q8_1::warp_sum32;

enum class MoeWeightFormat : int {
    IU4_G64_SOA = 0,
    MXFP4_SOA = 1,
};

// Decode 4 packed E2M1 nibbles into 4 signed int8 values scaled by 2x
// (exact integers: 0, 1, 2, 3, 4, 6, 8, 12, negated by sign bit).
// Callers multiply the group scale by 0.5f to cancel the 2x factor.
__device__ __forceinline__ std::int32_t unpack_e2m1x4_to_i8x4_x2(std::uint32_t w) {
    constexpr std::uint32_t kMagLut = 0xC8643210u; // nibbles: 0,1,2,3,4,6,8,12
    std::int32_t out = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t nib = (w >> (i * 4)) & 0xFu;
        const int mag = static_cast<int>((kMagLut >> ((nib & 0x7u) * 4)) & 0xFu);
        const int val = (nib & 0x8u) ? -mag : mag;
        out |= (val & 0xFF) << (i * 8);
    }
    return out;
}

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

// Wave32/warp32 grouped/deduped MoE up/gate projection reading Q8_1 (g64) activations
// via portable dot4_i8 (__dp4a on CUDA, __builtin_amdgcn_sudot4 on HIP gfx11xx).
//
// Each expert group handles up to MAX_C (default 8) routed token slots that share
// the same expert weight matrix. Each weight uint4 is loaded ONCE and reused across
// all active slots in the group.
//
// Weight layouts per expert e (size = rows * (k / 2) packed bytes + scales):
//   IU4_G64_SOA: packed int4 [rows, k/2] followed by fp16 scales [rows, k/64].
//   MXFP4_SOA:   packed e2m1 [rows, k/2] followed by e8m0 scales [rows, k/32].
template <MoeWeightFormat FMT = MoeWeightFormat::IU4_G64_SOA, int RPB = 4, int MAX_C = 8>
__global__ void moe_up_q8_1_wave_kernel(
    const std::uint8_t *__restrict__ W_experts,
    const std::int8_t *__restrict__ QX,
    const float *__restrict__ SX,
    const int *__restrict__ group_expert_ids,
    const int *__restrict__ group_offsets,
    const int *__restrict__ slot_token_ids,
    float *__restrict__ Y,
    unsigned k,
    unsigned rows,
    unsigned num_groups) {
    const unsigned g = blockIdx.y;
    if (g >= num_groups) return;

    const int begin = group_offsets[g];
    const int end = group_offsets[g + 1];
    const int count = min(end - begin, MAX_C);
    if (count <= 0) return;

    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= rows) return;

    const unsigned expert = static_cast<unsigned>(group_expert_ids[g]);
    const unsigned n_groups_64 = k >> 6;
    const unsigned n32 = k >> 5;
    const size_t packed_bytes = size_t(rows) * (k >> 1U);
    const size_t scale_bytes = (FMT == MoeWeightFormat::IU4_G64_SOA)
        ? size_t(rows) * n_groups_64 * sizeof(std::uint16_t)
        : size_t(rows) * n32 * sizeof(std::uint8_t);
    const std::uint8_t *W = W_experts + size_t(expert) * (packed_bytes + scale_bytes);

    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + size_t(r) * (k >> 1U));
    const std::uint8_t *sc_base = W + packed_bytes;

    int tok[MAX_C];
#pragma unroll
    for (int m = 0; m < MAX_C; ++m) {
        tok[m] = (m < count) ? slot_token_ids[begin + m] : 0;
    }

    float sum[MAX_C]{};
    for (unsigned jj = lane; jj < n32; jj += 32U) {
        const uint4 wv = load_nt_u4(w4 + jj);
        const unsigned grp64 = jj >> 1U;

        std::int32_t wq0, wq1, wq2, wq3, wq4, wq5, wq6, wq7;
        float d_w;
        if constexpr (FMT == MoeWeightFormat::IU4_G64_SOA) {
            const std::uint16_t *sc = reinterpret_cast<const std::uint16_t *>(sc_base) + size_t(r) * n_groups_64;
            d_w = f16_bits_to_f32(__ldg(sc + grp64));
            wq0 = unpack_i4x4_to_i8x4(wv.x);
            wq1 = unpack_i4x4_to_i8x4(wv.x >> 16);
            wq2 = unpack_i4x4_to_i8x4(wv.y);
            wq3 = unpack_i4x4_to_i8x4(wv.y >> 16);
            wq4 = unpack_i4x4_to_i8x4(wv.z);
            wq5 = unpack_i4x4_to_i8x4(wv.z >> 16);
            wq6 = unpack_i4x4_to_i8x4(wv.w);
            wq7 = unpack_i4x4_to_i8x4(wv.w >> 16);
        } else {
            const std::uint8_t *sc = sc_base + size_t(r) * n32;
            d_w = e8m0_to_f32(__ldg(sc + jj)) * 0.5f;
            wq0 = unpack_e2m1x4_to_i8x4_x2(wv.x);
            wq1 = unpack_e2m1x4_to_i8x4_x2(wv.x >> 16);
            wq2 = unpack_e2m1x4_to_i8x4_x2(wv.y);
            wq3 = unpack_e2m1x4_to_i8x4_x2(wv.y >> 16);
            wq4 = unpack_e2m1x4_to_i8x4_x2(wv.z);
            wq5 = unpack_e2m1x4_to_i8x4_x2(wv.z >> 16);
            wq6 = unpack_e2m1x4_to_i8x4_x2(wv.w);
            wq7 = unpack_e2m1x4_to_i8x4_x2(wv.w >> 16);
        }

        const unsigned x4_off = jj << 1U;
#pragma unroll
        for (int m = 0; m < MAX_C; ++m) {
            if (m >= count) break;
            const uint4 *x4 = reinterpret_cast<const uint4 *>(QX + size_t(tok[m]) * k);
            const uint4 x0 = __ldg(x4 + x4_off);
            const uint4 x1 = __ldg(x4 + x4_off + 1U);
            std::int32_t acc = 0;
            acc = dot4_i8(wq0, static_cast<std::int32_t>(x0.x), acc);
            acc = dot4_i8(wq1, static_cast<std::int32_t>(x0.y), acc);
            acc = dot4_i8(wq2, static_cast<std::int32_t>(x0.z), acc);
            acc = dot4_i8(wq3, static_cast<std::int32_t>(x0.w), acc);
            acc = dot4_i8(wq4, static_cast<std::int32_t>(x1.x), acc);
            acc = dot4_i8(wq5, static_cast<std::int32_t>(x1.y), acc);
            acc = dot4_i8(wq6, static_cast<std::int32_t>(x1.z), acc);
            acc = dot4_i8(wq7, static_cast<std::int32_t>(x1.w), acc);
            const float d_x = __ldg(SX + size_t(tok[m]) * n_groups_64 + grp64);
            sum[m] = fmaf(d_w * d_x, static_cast<float>(acc), sum[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_C; ++m) {
        if (m >= count) break;
        const float v = warp_sum32(sum[m]);
        if (lane == 0U) {
            Y[size_t(begin + m) * rows + r] = v;
        }
    }
}

inline void launch_quantize_moe_act_q8_1_g64(
    const float *X, std::int8_t *Q, float *S,
    unsigned T, unsigned K, stream_t stream) {
    const unsigned n_groups = K >> 6;
    const unsigned total_groups = T * n_groups;
    quantize_moe_act_q8_1_g64<<<(total_groups + 3U) / 4U, 128, 0, stream>>>(X, Q, S, T, K);
}

template <MoeWeightFormat FMT = MoeWeightFormat::IU4_G64_SOA, int RPB = 4, int MAX_C = 8>
inline void launch_moe_up_q8_1_wave(
    const std::uint8_t *W_experts,
    const std::int8_t *QX,
    const float *SX,
    const int *group_expert_ids,
    const int *group_offsets,
    const int *slot_token_ids,
    float *Y,
    unsigned k,
    unsigned rows,
    unsigned num_groups,
    stream_t stream) {
    const dim3 grid((rows + RPB - 1U) / RPB, num_groups);
    const dim3 block(RPB * 32U);
    moe_up_q8_1_wave_kernel<FMT, RPB, MAX_C><<<grid, block, 0, stream>>>(
        W_experts, QX, SX, group_expert_ids, group_offsets, slot_token_ids,
        Y, k, rows, num_groups);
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
        for (int t = 0; t < ns; ++t) {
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
        for (int t = 0; t < ns; ++t) {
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

__device__ __forceinline__ std::uint32_t load_u32_unaligned(const std::uint8_t *p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
           (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

__device__ __forceinline__ void load_b17_u32x4(
    const std::uint8_t *blk, bool safe_tail,
    std::uint32_t &w0, std::uint32_t &w1, std::uint32_t &w2, std::uint32_t &w3) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (safe_tail) {
        const std::uint8_t *p = blk + 1;
        const unsigned mis = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(p) & 3U);
        const auto *ap = reinterpret_cast<const std::uint32_t *>(p - mis);
        if (mis == 0U) {
            w0 = __ldg(ap + 0);
            w1 = __ldg(ap + 1);
            w2 = __ldg(ap + 2);
            w3 = __ldg(ap + 3);
        } else {
            const std::uint32_t a0 = __ldg(ap + 0);
            const std::uint32_t a1 = __ldg(ap + 1);
            const std::uint32_t a2 = __ldg(ap + 2);
            const std::uint32_t a3 = __ldg(ap + 3);
            const std::uint32_t a4 = __ldg(ap + 4);
            w0 = __builtin_amdgcn_alignbyte(a1, a0, mis);
            w1 = __builtin_amdgcn_alignbyte(a2, a1, mis);
            w2 = __builtin_amdgcn_alignbyte(a3, a2, mis);
            w3 = __builtin_amdgcn_alignbyte(a4, a3, mis);
        }
        return;
    }
#endif
    w0 = load_u32_unaligned(blk + 1);
    w1 = load_u32_unaligned(blk + 5);
    w2 = load_u32_unaligned(blk + 9);
    w3 = load_u32_unaligned(blk + 13);
}

template <int RPB = 16, int MAX_T = 8>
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
    float clamp) {
    const unsigned uniq_count = *d_uniq_count;
    if (blockIdx.y >= uniq_count) return;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned r = blockIdx.x * RPB + wid;
    if (r >= inter) return;

    const unsigned nblocks = latent >> 5;
    const unsigned n_groups_64 = latent >> 6;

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

        const std::uint8_t *wrow = up_exps + (size_t(eid) * inter + r) * nblocks * 17U;

        for (unsigned b = lane; b < nblocks; b += 32U) {
            const std::uint8_t *blk = wrow + b * 17U;
            const unsigned grp64 = b >> 1U;
            const float d_w = e8m0_to_f32(__ldg(blk)) * 0.5f;
            std::uint32_t w0, w1, w2, w3;
            load_b17_u32x4(blk, (b + 1U) < nblocks, w0, w1, w2, w3);
            std::int32_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
            unpack_e2m1x8_to_i8x4_pair(w0, wl0, wh0);
            unpack_e2m1x8_to_i8x4_pair(w1, wl1, wh1);
            unpack_e2m1x8_to_i8x4_pair(w2, wl2, wh2);
            unpack_e2m1x8_to_i8x4_pair(w3, wl3, wh3);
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
        for (int t = 0; t < ns; ++t) {
            const float v = warp_sum32(sums[t]);
            if (lane == 0U) {
                d_act_orig[size_t(slots[t]) * inter + r] = apply_sq_clamp_q8_1(v, clamp);
            }
        }
    }
}

template <int RPB = 16, int MAX_T = 8>
__global__ void moe_b17_down_dedup128_q8_1_kernel(
    const std::uint8_t *__restrict__ dn_exps,
    const unsigned *__restrict__ d_uniq_eid,
    const std::uint64_t *__restrict__ d_uniq_mask,
    const unsigned *__restrict__ d_uniq_count,
    const std::int8_t *__restrict__ qact_orig,
    const float *__restrict__ sact_orig,
    float *__restrict__ d_slots_orig,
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

        const std::uint8_t *wrow = dn_exps + (size_t(eid) * latent + r) * nblocks * 17U;

        for (unsigned b = lane; b < nblocks; b += 32U) {
            const std::uint8_t *blk = wrow + b * 17U;
            const unsigned grp64 = b >> 1U;
            const float d_w = e8m0_to_f32(__ldg(blk)) * 0.5f;
            std::uint32_t w0, w1, w2, w3;
            load_b17_u32x4(blk, (b + 1U) < nblocks, w0, w1, w2, w3);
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
        for (int t = 0; t < ns; ++t) {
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
    stream_t stream) {
    moe_b17_up_dedup128_q8_1_kernel<RPB, MAX_T><<<dim3((inter + RPB - 1U) / RPB, dedup_grid_y), RPB * 32U, 0, stream>>>(
        up_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qz_b, sz_b, d_act_orig,
        latent, inter, top_k, clamp);
}

template <int RPB = 16, int MAX_T = 8>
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
    stream_t stream) {
    moe_b17_down_dedup128_q8_1_kernel<RPB, MAX_T><<<dim3((latent + RPB - 1U) / RPB, dedup_grid_y), RPB * 32U, 0, stream>>>(
        dn_exps, d_uniq_eid, d_uniq_mask, d_uniq_count, qact_orig, sact_orig, d_slots_orig,
        inter, latent);
}

} // namespace strix::moe_core::q8_1
