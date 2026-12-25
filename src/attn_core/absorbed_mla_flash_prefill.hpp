#pragma once
// Shared absorbed FlashMLA prefill core (gfx11 wave32, BF16/F16 WMMA 16x16x16 -> FP32, FP32 online softmax).
// Preserves the exact absorbed BF16 operand contract (qt [tokens][groups][kHeads][D + kRope] BF16 and shared
// single-head latent cache [pos][D + kRope] BF16): zero K_b^T re-quantization, zero mha_k/mha_v expansion.
//
// gfx1151 (Strix Halo: 20 WGPs = 40 CUs = 80 SIMD32s, 128 KiB LDS/WGP, 32 KiB L0/CU, 32 MiB MALL) receipts:
//   - Baseline flash_rows_kernel<P, 32, true> (60,032 B LDS -> 2 WGs/WGP = 16w/WGP; 36 KiB key block > 32 KiB L0):
//       SWA R=2048: 5.38-5.51 ms/layer, DSA R=2048: 5.62-5.94 ms/layer, DSA 32K (36.6 MB > MALL): 48.77-49.86 ms/layer.
//   - T=16 L0-resident prefill (flash_rows_kernel<P, 16, true>, 34,432 B LDS -> 3 WGs/WGP = 24w/WGP, 219 VGPRs,
//     0 spills, 18 KiB key block < 32 KiB L0, 60 concurrent WGs share key tiles in 32 MiB MALL):
//       SWA R=2048: 4.82-4.89 ms/layer (-10.0%), DSA R=2048: 5.44-5.46 ms/layer (-3.1%), DSA 32K: 45.73-46.09 ms/layer (-6.2%).
//   - Strix S1-v2 M=64 (absorbed_mla_s1v2_m64_kernel, 512t = 16 waves, 53,760 B LDS <= 64 KiB -> 2 WGs/WGP = 32w/WGP,
//     190-191 VGPRs, 0 spills, 8w/SIMD): single coalesced 128-B/key global load of K[16][D+R] staged into 16-B-padded
//     LDS (1-way K writes & QK reads, eliminates divergent 16-row L0 gather & double read of [16][512]) + 2-stage 4x4
//     wave transpose into slot32 V^T (16,384 B) + distributed 8-lane/row softmax + lgkmcnt-only lds_barrier():
//       SWA R=2048: ~4.21 ms/layer (-13.4% vs T=16, -21.8% vs T=32),
//       DSA R=2048: ~4.76 ms/layer (-12.8% vs T=16, -15.3% vs T=32),
//       DSA 32K:    ~37.42 ms/layer (-18.3% vs T=16, -23.3% vs T=32).
//   - M=128 multi-query fallback (absorbed_mla_mq_t16_kernel, 1024t, 64,000 B LDS): selectable via =mq128.
//
// Dispatch & rollback via strix::envcfg::* (resolved per in-process env arm, zero raw getenv):
//   STRIX_ATTN_FLASH_MULTI_QUERY=auto        (default: S1-v2 M=64 for absorbed MLA prefill on eligible shapes,
//                                             T=16 fallback; decode R=1, verify R<=8, and sparse lists list_stride>0
//                                             stay bitwise on caller's T=32 flash_rows_kernel)
//   STRIX_ATTN_FLASH_MULTI_QUERY=0           (full rollback to caller's flash_rows_kernel<P, T>)
//   STRIX_ATTN_FLASH_MULTI_QUERY=1|t16       (explicit rollback to T=16 absorbed MLA path for any tokens >= 1)
//   STRIX_ATTN_FLASH_MULTI_QUERY=mq64|s1v2|3 (force Strix S1-v2 M=64 kernel)
//   STRIX_ATTN_FLASH_MULTI_QUERY=mq128|2     (force M=128 multi-query kernel)
#include "attn_core/flash_tile.hpp"
#include "strix/attn/mla_contract.hpp"
#include "strix/env_arms.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strix::attn_core::sparse::absorbed {

template <class P>
concept PolicyAbsorbedMla = requires(const typename P::Args& a) {
    requires P::kAbsorbedMultiQuery;
    P::kHeads;
    P::kDim;
    P::kGroups;
    P::kWindow;
    P::kOp;
    P::kScaleLog2;
    { P::multi_query_eligible(a) } -> std::convertible_to<bool>;
};

template <class P>
concept PolicyHasOutOp = requires(const typename P::Args& a, std::uint16_t*& p) {
    p = P::out_op(a, 0U);
    P::kOutOp;
};

template <class P>
concept PolicyHasSink = requires(const typename P::Args& a, float& z) { z = P::sink(a, 0U, 0U); };

template <class P>
concept PolicyHasRope = requires { P::kRope; };

template <class P>
concept PolicyHasRawState = requires(const typename P::Args& a) {
    P::emit_state(a, 0U, 0U, 0.0F, 0.0F);
    P::emit(a, 0U, 0U, 0U, 0.0F);
};

template <class P> constexpr unsigned rope_dim() {
    if constexpr (PolicyHasRope<P>) return P::kRope;
    else return 0U;
}

// Workgroup LDS-only barrier: waits for lgkmcnt(0) (LDS) without forcing vmcnt(0), so prefetched global loads
// into private registers stay in flight across QK, softmax, and PV.
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// Wave32 XOR butterfly via ds_swizzle_b32 (BitMode: 1 instruction, zero lane-index VGPRs on gfx11).
template <unsigned Mask> __device__ __forceinline__ unsigned wave_xor_u32(unsigned x) {
    static_assert(Mask < 32U, "ds_swizzle BitMode supports 5-bit lane XOR masks");
    return static_cast<unsigned>(__builtin_amdgcn_ds_swizzle(static_cast<int>(x), static_cast<int>((Mask << 10U) | 0x1FU)));
}

__device__ __forceinline__ unsigned pack_lo16(unsigned a, unsigned b) {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_perm(b, a, 0x05040100U);
#else
    return (a & 0xffffU) | ((b & 0xffffU) << 16U);
#endif
}

__device__ __forceinline__ unsigned pack_hi16(unsigned a, unsigned b) {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_perm(b, a, 0x07060302U);
#else
    return (a >> 16U) | (b & 0xffff0000U);
#endif
}

// Wave32 4x4 transpose of 4 consecutive keys (key_in_w = lane >> 3 = 0..3) x 8 U4-cols (col_in_w = lane & 7 = 0..7,
// full 128-B coalesced cache line per key) into 8-B U2 stores into slot32 V^T LDS (2 stages ^8, ^16 = 4 ds_swizzle/pass).
__device__ __forceinline__ void transpose_vt_wave4x8_x2(tile::U4 v0, tile::U4 v1, unsigned key_in_w, unsigned col_in_w,
                                                        tile::U2& a_first, tile::U2& a_second, tile::U2& b_first,
                                                        tile::U2& b_second) {
    const bool kb0 = (key_in_w & 1U) != 0U;
    const bool kb1 = (key_in_w >> 1U) != 0U;
    const bool s0 = kb0 != (((col_in_w >> 1U) & 1U) != 0U);
    const bool s1 = kb1 != ((col_in_w >> 2U) != 0U);
    const bool eo = (col_in_w & 1U) != 0U;

    // Stage 1 (^8): issue all 4 ds_swizzle ops together.
    const unsigned a_r0 = wave_xor_u32<8U>(s0 ? v0.x : v0.y);
    const unsigned a_r2 = wave_xor_u32<8U>(s0 ? v0.z : v0.w);
    const unsigned b_r0 = wave_xor_u32<8U>(s0 ? v1.x : v1.y);
    const unsigned b_r2 = wave_xor_u32<8U>(s0 ? v1.z : v1.w);
    const unsigned a_ka = s0 ? v0.y : v0.x, a_kb = s0 ? v0.w : v0.z;
    const unsigned b_ka = s0 ? v1.y : v1.x, b_kb = s0 ? v1.w : v1.z;
    const unsigned a_p0 = kb0 ? a_r0 : a_ka, a_p1 = kb0 ? a_ka : a_r0;
    const unsigned a_p2 = kb0 ? a_r2 : a_kb, a_p3 = kb0 ? a_kb : a_r2;
    const unsigned b_p0 = kb0 ? b_r0 : b_ka, b_p1 = kb0 ? b_ka : b_r0;
    const unsigned b_p2 = kb0 ? b_r2 : b_kb, b_p3 = kb0 ? b_kb : b_r2;

    // Stage 2 (^16): issue all 4 ds_swizzle ops together.
    const unsigned a_u0 = wave_xor_u32<16U>(s1 ? a_p0 : a_p2);
    const unsigned a_u1 = wave_xor_u32<16U>(s1 ? a_p1 : a_p3);
    const unsigned b_u0 = wave_xor_u32<16U>(s1 ? b_p0 : b_p2);
    const unsigned b_u1 = wave_xor_u32<16U>(s1 ? b_p1 : b_p3);
    const unsigned a_ma = s1 ? a_p2 : a_p0, a_mb = s1 ? a_p3 : a_p1;
    const unsigned b_ma = s1 ? b_p2 : b_p0, b_mb = s1 ? b_p3 : b_p1;
    const unsigned a_q0 = kb1 ? a_u0 : a_ma, a_q1 = kb1 ? a_u1 : a_mb;
    const unsigned a_q2 = kb1 ? a_ma : a_u0, a_q3 = kb1 ? a_mb : a_u1;
    const unsigned b_q0 = kb1 ? b_u0 : b_ma, b_q1 = kb1 ? b_u1 : b_mb;
    const unsigned b_q2 = kb1 ? b_ma : b_u0, b_q3 = kb1 ? b_mb : b_u1;

    const tile::U2 a_ev{pack_lo16(a_q0, a_q1), pack_lo16(a_q2, a_q3)};
    const tile::U2 a_od{pack_hi16(a_q0, a_q1), pack_hi16(a_q2, a_q3)};
    const tile::U2 b_ev{pack_lo16(b_q0, b_q1), pack_lo16(b_q2, b_q3)};
    const tile::U2 b_od{pack_hi16(b_q0, b_q1), pack_hi16(b_q2, b_q3)};
    a_first = eo ? a_od : a_ev;
    a_second = eo ? a_ev : a_od;
    b_first = eo ? b_od : b_ev;
    b_second = eo ? b_ev : b_od;
}

__device__ __forceinline__ void transpose_vt_wave4x8(tile::U4 v, unsigned key_in_w, unsigned col_in_w,
                                                     tile::U2& first, tile::U2& second) {
    const bool kb0 = (key_in_w & 1U) != 0U;
    const bool kb1 = (key_in_w >> 1U) != 0U;
    const bool s0 = kb0 != (((col_in_w >> 1U) & 1U) != 0U);
    const bool s1 = kb1 != ((col_in_w >> 2U) != 0U);
    const bool eo = (col_in_w & 1U) != 0U;

    const unsigned r0 = wave_xor_u32<8U>(s0 ? v.x : v.y);
    const unsigned r2 = wave_xor_u32<8U>(s0 ? v.z : v.w);
    const unsigned ka = s0 ? v.y : v.x, kb = s0 ? v.w : v.z;
    const unsigned p0 = kb0 ? r0 : ka, p1 = kb0 ? ka : r0;
    const unsigned p2 = kb0 ? r2 : kb, p3 = kb0 ? kb : r2;

    const unsigned u0 = wave_xor_u32<16U>(s1 ? p0 : p2);
    const unsigned u1 = wave_xor_u32<16U>(s1 ? p1 : p3);
    const unsigned ma = s1 ? p2 : p0, mb = s1 ? p3 : p1;
    const unsigned q0 = kb1 ? u0 : ma, q1 = kb1 ? u1 : mb;
    const unsigned q2 = kb1 ? ma : u0, q3 = kb1 ? mb : u1;

    const tile::U2 ev{pack_lo16(q0, q1), pack_lo16(q2, q3)};
    const tile::U2 od{pack_hi16(q0, q1), pack_hi16(q2, q3)};
    first = eo ? od : ev;
    second = eo ? ev : od;
}

__device__ __forceinline__ unsigned vt_wave4x8_dim_off(unsigned key_in_w, unsigned col_in_w) {
    const unsigned s0 = (key_in_w & 1U) ^ ((col_in_w >> 1U) & 1U);
    const unsigned s1 = (key_in_w >> 1U) ^ (col_in_w >> 2U);
    const unsigned eo = col_in_w & 1U;
    return col_in_w * 8U + (4U * s1 + 2U * s0 + eo);
}

// Strix S1-v2 geometry: M=64 (512 threads = 16 waves), T=16, distributed softmax (1x softmax work, 8 lanes/row).
// Padded K[16][D+R+8] (18,688 B, 1-way K writes & QK reads) + slot32 V^T[D][16] (16,384 B, 1-way PV reads)
// + sp (16,384 B, 1-way write & float2 read) + slot32 P (2,048 B, 1-way) + al (256 B) = 53,760 B <= 64 KiB
// (2 WGs/WGP = 32 waves/WGP = 8 waves/SIMD on gfx1151).
template <unsigned D, unsigned R> struct S1v2Geometry {
    static_assert(D % 64U == 0U && D <= 512U, "D must be a multiple of 64 up to 512");
    static_assert(R % 64U == 0U && R <= 256U, "R must be a multiple of 64 up to 256");
    static constexpr unsigned kT = 16U;
    static constexpr unsigned kMt = 4U;
    static constexpr unsigned kM = kMt * 16U;                     // 64
    static constexpr unsigned kWaves = kMt * 4U;                  // 16
    static constexpr unsigned kThreads = kWaves * 32U;            // 512
    static constexpr unsigned kQd = D / 4U;
    static constexpr unsigned kKs = kQd / 16U;
    static constexpr unsigned kDt = kQd / 16U;
    static constexpr unsigned kKPitch = D + R + 8U;               // 584 bf16 = 73 U4s -> (row*73 + col)%8 = (row+col)%8
    static constexpr unsigned kLatLines = D / 64U;                // 8 for D=512 (64 bf16 = 128 B / line)
    static constexpr unsigned kLatPasses = (kLatLines + 3U) / 4U; // 2 for D=512 (4 key-grps x 4 line-grps = 16 waves)
    static constexpr unsigned kRopeLines = R / 64U;               // 1 for R=64
    static constexpr unsigned kRopePasses = R == 0U ? 0U : (kRopeLines + 3U) / 4U;
    static constexpr unsigned kKOff = 0U;
    static constexpr unsigned kKBytes = kT * kKPitch * 2U;        // 18,688 B for D=512, R=64
    static constexpr unsigned kVtOff = kKOff + kKBytes;
    static constexpr unsigned kVtBytes = D * kT * 2U;             // 16,384 B for D=512 (slot32)
    static constexpr unsigned kSpOff = kVtOff + kVtBytes;
    static constexpr unsigned kSpBytes = 4U * kM * kT * 4U;       // 16,384 B
    static constexpr unsigned kPOff = kSpOff + kSpBytes;
    static constexpr unsigned kPBytes = kM * kT * 2U;             // 2,048 B (slot32)
    static constexpr unsigned kAlOff = kPOff + kPBytes;
    static constexpr unsigned kBytes = kAlOff + kM * 4U;          // 53,760 B for D=512, R=64
    static_assert(kBytes <= 65536U, "S1-v2 LDS budget exceeded");
    static_assert(kThreads == kM * 8U, "100% softmax thread utilization (8 lanes per query row)");
};

// Strix S1-v2 M=64 absorbed FlashMLA prefill kernel:
//   - Single coalesced global load of K[16][D+R] into registers (eliminates divergent 16-row L0 gather & double read).
//   - Stages 16-B padded K[16][D+R+8] (1-way QK reads) and derives slot32 V^T[D][16] from the exact same K_lat
//     registers via wave32 8x8 transpose (1-way ds_store_b128).
//   - Distributed 8-lane/row online softmax (1x softmax work, 100% thread utilization, ds_swizzle reductions) +
//     lds_barrier() (lgkmcnt-only, keeps prefetched global loads in flight across QK + softmax + PV).
//   - 53,760 B LDS + <= 192 VGPRs (0 spills) -> 2 WGs/WGP = 32 waves/WGP (8 waves/SIMD) on gfx1151.
template <class P>
#if defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8)))
#endif
__global__ __launch_bounds__((S1v2Geometry<P::kDim, rope_dim<P>()>::kThreads)) void
absorbed_mla_s1v2_m64_kernel(typename P::Args a, unsigned tokens) {
    constexpr unsigned D = P::kDim;
    constexpr unsigned R = rope_dim<P>();
    constexpr unsigned Dk = D + R;
    constexpr unsigned H = P::kHeads;
    constexpr unsigned Grps = P::kGroups;
    constexpr unsigned Htot = H * Grps;
    constexpr unsigned kMtilesPerTok = Htot / 16U;
    static_assert(R % 64U == 0U, "rope tail must be a multiple of 64");
    constexpr unsigned Rq = R / 4U;
    constexpr unsigned Kt = R / 64U;
    using G = S1v2Geometry<D, R>;
    constexpr tile::Operand O = P::kOp;

    constexpr bool kMultiTok = (kMtilesPerTok <= G::kMt);
    constexpr unsigned kToksPerWg = kMultiTok ? (G::kMt / kMtilesPerTok) : 1U;
    static_assert(kMultiTok ? (G::kMt % kMtilesPerTok == 0U) : (kMtilesPerTok % G::kMt == 0U),
                  "Mt=4 must divide or be divisible by token head M-tiles");

    __shared__ __attribute__((aligned(16))) unsigned char lds[G::kBytes];
    auto* const k_lds = reinterpret_cast<std::uint16_t*>(lds + G::kKOff);
    auto* const vt_lds = lds + G::kVtOff;
    auto* const sp = reinterpret_cast<float*>(lds + G::kSpOff);
    auto* const p_lds = lds + G::kPOff;
    auto* const al_lds = reinterpret_cast<float*>(lds + G::kAlOff);

    const unsigned tid = threadIdx.x;
    const unsigned w = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5U)));
    const unsigned lane = tid & 31U;
    const unsigned ln = lane & 15U;
    const unsigned hf = lane >> 4U;
    const unsigned mt = w & 3U;
    const unsigned qd = w >> 2U;

    const unsigned wg = kMultiTok ? (gridDim.x - 1U - blockIdx.x) : (gridDim.y - 1U - blockIdx.y);
    const unsigned head_blk = kMultiTok ? 0U : blockIdx.x;
    const unsigned tok_base = wg * kToksPerWg;
    const unsigned wg_toks = tok_base < tokens ? (tokens - tok_base < kToksPerWg ? tokens - tok_base : kToksPerWg) : 0U;
    if (wg_toks == 0U) return;

    const unsigned ltok = kMultiTok ? (mt / kMtilesPerTok) : 0U;
    const unsigned tok = tok_base + ltok;
    const bool live = tok < tokens;
    const unsigned hbase = kMultiTok ? ((mt % kMtilesPerTok) * 16U) : (head_blk * G::kM + mt * 16U);
    const unsigned r_row = tok * Grps + hbase / H;
    const unsigned h_in_grp = hbase % H;

    unsigned wg_lo = 0U, wg_last = 0U, blocks = 0U;
    unsigned tok_lo = 0U, tok_last = 0U, tok_n = 0U;
    if constexpr (P::kWindow) {
        const unsigned t0 = P::window_t0(a);
        const unsigned win = P::window_len(a);
        const unsigned t_first = t0 + tok_base;
        const unsigned t_last = t0 + tok_base + wg_toks - 1U;
        wg_lo = t_first + 1U - strix::attn::mla::window_count(t_first, win);
        wg_last = t_last;
        blocks = win == 0U ? 0U : (wg_last - wg_lo + 16U) / 16U;
        if (live) {
            const unsigned tp = t0 + tok;
            tok_n = strix::attn::mla::window_count(tp, win);
            tok_lo = tp + 1U - tok_n;
            tok_last = tp;
        }
    } else {
        unsigned max_n = 0U;
#pragma unroll
        for (unsigned dt = 0U; dt < kToksPerWg; ++dt) {
            if (dt < wg_toks) {
                const unsigned cn = P::token_count(a, tok_base + dt);
                if (cn > max_n) max_n = cn;
            }
        }
        wg_last = max_n;
        blocks = (max_n + 15U) / 16U;
        if (live) tok_n = P::token_count(a, tok);
    }

    if (blocks == 0U) {
        if (live) {
#pragma unroll
            for (unsigned c = 0U; c < G::kDt; ++c)
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) {
                    const std::size_t idx =
                        static_cast<std::size_t>(h_in_grp + 2U * e + hf) * D + qd * G::kQd + 16U * c + ln;
                    if constexpr (PolicyHasOutOp<P>) P::out_op(a, r_row)[idx] = 0U;
                    else P::out(a, r_row)[idx] = 0.0F;
                }
        }
        return;
    }

    tile::Frag qf[G::kKs + Kt];
    if (live && tok_n > 0U) {
        const std::uint16_t* const qr = P::query_op(a, r_row) + static_cast<std::size_t>(h_in_grp + ln) * Dk;
#pragma unroll
        for (unsigned k = 0U; k < G::kKs; ++k) qf[k] = tile::frag32(qr + qd * G::kQd + 16U * k);
        if constexpr (Kt != 0U) {
#pragma unroll
            for (unsigned k = 0U; k < Kt; ++k) qf[G::kKs + k] = tile::frag32(qr + D + qd * Rq + 16U * k);
        }
    }
    tile::Acc o[G::kDt];
#pragma unroll
    for (unsigned c = 0U; c < G::kDt; ++c) o[c] = tile::acc_zero();
    tile::SoftmaxState st;

    // Coalesced K[16][D+R] fetch geometry: each wave covers 4 keys (key_grp = w & 3) x 8 U4-cols (full 128-B cache
    // line per key, 100% 1-way K LDS writes, 2-stage 4x4 transpose into slot32 V^T).
    const unsigned k_grp = w & 3U;
    const unsigned k_line_wg = (w >> 2U) & 3U;
    const unsigned k_half = k_grp >> 1U;
    const unsigned k_sub8 = k_grp & 1U;
    constexpr bool kLatFull = (G::kLatPasses * 4U == G::kLatLines);
    tile::U4 k_lat_reg[G::kLatPasses];
    [[maybe_unused]] tile::U4 k_rope_reg[G::kRopePasses > 0U ? G::kRopePasses : 1U];

    const auto key_pos = [&](unsigned b_base, unsigned off) __attribute__((always_inline)) -> unsigned {
        if constexpr (P::kWindow) {
            const unsigned p = b_base + off;
            return p <= wg_last ? p : wg_last;
        } else {
            const unsigned j = b_base + off;
            return P::shared_key(a, j < wg_last ? j : wg_last - 1U);
        }
    };
    const auto fetch_k = [&](unsigned b_base, unsigned t_cur) __attribute__((always_inline)) {
        const unsigned col_w = t_cur & 7U;
        const unsigned key_w = (t_cur & 31U) >> 3U;
        const std::uint16_t* const krow = P::key_row(a, 0U, key_pos(b_base, k_grp * 4U + key_w));
        const std::uint16_t* const klat_base = krow + (G::kLatPasses * k_line_wg * 64U + 8U * col_w);
#pragma unroll
        for (unsigned p = 0U; p < G::kLatPasses; ++p) {
            if (kLatFull || (G::kLatPasses * k_line_wg + p < G::kLatLines)) {
                k_lat_reg[p] = *reinterpret_cast<const tile::U4*>(klat_base + 64U * p);
            }
        }
        if constexpr (R != 0U) {
            if (G::kRopePasses * k_line_wg < G::kRopeLines) {
                const std::uint16_t* const krope_base = krow + (D + G::kRopePasses * k_line_wg * 64U + 8U * col_w);
#pragma unroll
                for (unsigned p = 0U; p < G::kRopePasses; ++p) {
                    if (G::kRopePasses * k_line_wg + p < G::kRopeLines) {
                        k_rope_reg[p] = *reinterpret_cast<const tile::U4*>(krope_base + 64U * p);
                    }
                }
            }
        }
    };
    const unsigned d_off0 = G::kLatPasses * k_line_wg * 64U + vt_wave4x8_dim_off(lane >> 3U, lane & 7U);
    const unsigned vt_u2_first0 = 2U * ::strix::core::lds_rows::slot32(d_off0, k_half) + k_sub8;
    const unsigned vt_u2_second0 = 2U * ::strix::core::lds_rows::slot32(d_off0 ^ 1U, k_half) + k_sub8;

    const auto stage_k_and_vt = [&]() __attribute__((always_inline)) {
        const unsigned col_w = lane & 7U;
        const unsigned key_w = lane >> 3U;
        const unsigned k_key = k_grp * 4U + key_w;
        std::uint16_t* const kdst = k_lds + k_key * G::kKPitch + 8U * col_w;
        if constexpr (R != 0U) {
            if (G::kRopePasses * k_line_wg < G::kRopeLines) {
#pragma unroll
                for (unsigned p = 0U; p < G::kRopePasses; ++p) {
                    const unsigned rope_line = G::kRopePasses * k_line_wg + p;
                    if (rope_line < G::kRopeLines) {
                        *reinterpret_cast<tile::U4*>(kdst + D + 64U * rope_line) = k_rope_reg[p];
                    }
                }
            }
        }
        auto* const vt_u2 = reinterpret_cast<tile::U2*>(vt_lds);
        if constexpr (G::kLatPasses == 2U && kLatFull) {
            const unsigned line0 = 2U * k_line_wg;
            *reinterpret_cast<tile::U4*>(kdst + 64U * line0) = k_lat_reg[0];
            *reinterpret_cast<tile::U4*>(kdst + 64U * (line0 + 1U)) = k_lat_reg[1];
            tile::U2 a0, a1, b0, b1;
            transpose_vt_wave4x8_x2(k_lat_reg[0], k_lat_reg[1], key_w, col_w, a0, a1, b0, b1);
            vt_u2[vt_u2_first0] = a0;
            vt_u2[vt_u2_second0] = a1;
            vt_u2[vt_u2_first0 + 256U] = b0;
            vt_u2[vt_u2_second0 + 256U] = b1;
        } else {
#pragma unroll
            for (unsigned p = 0U; p < G::kLatPasses; ++p) {
                const unsigned line = G::kLatPasses * k_line_wg + p;
                if (kLatFull || line < G::kLatLines) {
                    *reinterpret_cast<tile::U4*>(kdst + 64U * line) = k_lat_reg[p];
                    tile::U2 f0, f1;
                    transpose_vt_wave4x8(k_lat_reg[p], key_w, col_w, f0, f1);
                    vt_u2[vt_u2_first0 + 256U * p] = f0;
                    vt_u2[vt_u2_second0 + 256U * p] = f1;
                }
            }
        }
    };

    // Wave-uniform softmax token bounds (Htot is a multiple of 16 and wave w owns 4 aligned rows 4*w..4*w+3).
    const unsigned sh_tok = tok_base + (kMultiTok ? ((4U * w) / Htot) : 0U);
    const bool sh_live = sh_tok < tokens;
    unsigned sh_lo = 0U, sh_last = 0U, sh_n = 0U;
    if (sh_live) {
        if constexpr (P::kWindow) {
            const unsigned tp = P::window_t0(a) + sh_tok;
            sh_n = strix::attn::mla::window_count(tp, P::window_len(a));
            sh_lo = tp + 1U - sh_n;
            sh_last = tp;
        } else {
            sh_n = P::token_count(a, sh_tok);
        }
    }

    fetch_k(P::kWindow ? wg_lo : 0U, tid);

    for (unsigned b = 0U; b < blocks; ++b) {
        const unsigned b_base = (P::kWindow ? wg_lo : 0U) + b * 16U;
        unsigned t_cur = tid;
#if defined(__AMDGCN__)
        asm volatile("" : "+v"(t_cur));
#endif
        const unsigned ln_c = t_cur & 15U;
        const unsigned hf_c = (t_cur & 31U) >> 4U;

        stage_k_and_vt();
        lds_barrier();

        if (b + 1U < blocks) fetch_k(b_base + 16U, t_cur);

        const bool active = P::kWindow ? (live && tok_n > 0U && b_base <= tok_last && b_base + 15U >= tok_lo)
                                       : (live && b_base < tok_n);
        if (active) {
            const std::uint16_t* const krow_lds = k_lds + ln_c * G::kKPitch;
            tile::Acc s = tile::acc_zero();
#pragma unroll
            for (unsigned k = 0U; k < G::kKs; ++k) {
                s = tile::mma<O>(qf[k], tile::frag32(krow_lds + qd * G::kQd + 16U * k), s);
            }
            if constexpr (Kt != 0U) {
#pragma unroll
                for (unsigned k = 0U; k < Kt; ++k) {
                    s = tile::mma<O>(qf[G::kKs + k], tile::frag32(krow_lds + D + qd * Rq + 16U * k), s);
                }
            }
            float* const spw = sp + (static_cast<std::size_t>(qd) * G::kM + mt * 16U + hf_c) * 16U + ln_c;
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) spw[2U * e * 16U] = s[e];
        }
        lds_barrier();
        {
            const unsigned sh = t_cur >> 3U;
            const unsigned sg = t_cur & 7U;
            const bool sh_act = P::kWindow ? (sh_live && sh_n > 0U && b_base <= sh_last && b_base + 15U >= sh_lo)
                                           : (sh_live && b_base < sh_n);
            float sv[2];
            if (sh_act) {
                const float* const s0 = sp + sh * 16U + sg * 2U;
                const float2 f0 = *reinterpret_cast<const float2*>(s0);
                const float2 f1 = *reinterpret_cast<const float2*>(s0 + G::kM * 16U);
                const float2 f2 = *reinterpret_cast<const float2*>(s0 + 2U * G::kM * 16U);
                const float2 f3 = *reinterpret_cast<const float2*>(s0 + 3U * G::kM * 16U);
                sv[0] = ((f0.x + f1.x) + f2.x) + f3.x;
                sv[1] = ((f0.y + f1.y) + f2.y) + f3.y;
#pragma unroll
                for (unsigned i = 0U; i < 2U; ++i) {
                    const unsigned ki = b_base + sg * 2U + i;
                    const bool ok = P::kWindow ? (ki >= sh_lo && ki <= sh_last) : (ki < sh_n);
                    sv[i] = ok ? sv[i] * P::kScaleLog2 : -__builtin_huge_valf();
                }
            } else {
                sv[0] = -__builtin_huge_valf();
                sv[1] = -__builtin_huge_valf();
            }
            float bm = sv[0] > sv[1] ? sv[0] : sv[1];
            {
                const float o1 = __builtin_bit_cast(float, wave_xor_u32<1U>(__builtin_bit_cast(unsigned, bm)));
                bm = o1 > bm ? o1 : bm;
                const float o2 = __builtin_bit_cast(float, wave_xor_u32<2U>(__builtin_bit_cast(unsigned, bm)));
                bm = o2 > bm ? o2 : bm;
                const float o4 = __builtin_bit_cast(float, wave_xor_u32<4U>(__builtin_bit_cast(unsigned, bm)));
                bm = o4 > bm ? o4 : bm;
            }
            std::uint16_t pb[2];
            float alpha = 1.0F;
            if (bm == -__builtin_huge_valf()) {
                pb[0] = 0U;
                pb[1] = 0U;
            } else {
                const float mn = bm > st.m ? bm : st.m;
                alpha = __builtin_amdgcn_exp2f(st.m - mn);
#pragma unroll
                for (unsigned i = 0U; i < 2U; ++i) {
                    const float e = __builtin_amdgcn_exp2f(sv[i] - mn);
                    if constexpr (O == tile::Operand::bf16) {
                        const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, e);
                        const std::uint16_t nan_b = static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
                        const std::uint16_t rne_b =
                            static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
                        pb[i] = ((bits & 0x7fffffffU) > 0x7f800000U) ? nan_b : rne_b;
                    } else {
                        pb[i] = tile::to_operand<O>(e);
                    }
                }
                float ps = tile::operand_value<O>(pb[0]) + tile::operand_value<O>(pb[1]);
                ps += __builtin_bit_cast(float, wave_xor_u32<1U>(__builtin_bit_cast(unsigned, ps)));
                ps += __builtin_bit_cast(float, wave_xor_u32<2U>(__builtin_bit_cast(unsigned, ps)));
                ps += __builtin_bit_cast(float, wave_xor_u32<4U>(__builtin_bit_cast(unsigned, ps)));
                st.l = st.l * alpha + ps;
                st.m = mn;
            }
            const unsigned p_half = sg >> 2U;
            const unsigned p_in_half = sg & 3U;
            reinterpret_cast<unsigned*>(p_lds)[4U * ::strix::core::lds_rows::slot32(sh, p_half) + p_in_half] =
                pack_lo16(pb[0], pb[1]);
            if (sg == 0U) al_lds[tile::row_slot(sh)] = alpha;
        }
        lds_barrier();

        if (active) {
            {
                float av[8];
                tile::row_scalars(al_lds, mt, t_cur & 31U, av);
                const bool rescale =
                    __any(av[0] != 1.0F || av[1] != 1.0F || av[2] != 1.0F || av[3] != 1.0F ||
                          av[4] != 1.0F || av[5] != 1.0F || av[6] != 1.0F || av[7] != 1.0F);
                if (rescale) {
#pragma unroll
                    for (unsigned c = 0U; c < G::kDt; ++c)
#pragma unroll
                        for (unsigned e = 0U; e < 8U; ++e) o[c][e] *= av[e];
                }
            }
            const tile::Frag pf = tile::frag_slot32(p_lds, mt * 16U + ln_c);
#pragma unroll
            for (unsigned c = 0U; c < G::kDt; ++c) {
                o[c] = tile::mma<O>(pf, tile::frag_slot32(vt_lds, qd * G::kQd + 16U * c + ln_c), o[c]);
            }
        }
        lds_barrier();
    }

    {
        const unsigned sh = tid >> 3U;
        const unsigned sg = tid & 7U;
        if (sg == 0U) {
            float inv_l = 0.0F;
            if (sh_live && sh_n > 0U) {
                if constexpr (PolicyHasSink<P>) {
                    const unsigned sh_h = kMultiTok ? (sh % Htot) : (head_blk * G::kM + sh);
                    const float z = P::sink(a, sh_tok * Grps + sh_h / H, sh_h % H);
                    inv_l = 1.0F / (st.l + __builtin_amdgcn_exp2f(z * 1.4426950408889634F - st.m));
                } else {
                    inv_l = tile::finalize_scale(st);
                }
            }
            al_lds[tile::row_slot(sh)] = inv_l;
        }
    }
    lds_barrier();

    if (live) {
        float iv[8];
        tile::row_scalars(al_lds, mt, lane, iv);
        const bool non_empty = tok_n > 0U;
#pragma unroll
        for (unsigned c = 0U; c < G::kDt; ++c)
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const std::size_t idx =
                    static_cast<std::size_t>(h_in_grp + 2U * e + hf) * D + qd * G::kQd + 16U * c + ln;
                const float val = non_empty ? (o[c][e] * iv[e]) : 0.0F;
                if constexpr (PolicyHasOutOp<P>) P::out_op(a, r_row)[idx] = tile::to_operand<P::kOutOp>(val);
                else P::out(a, r_row)[idx] = val;
            }
    }
}

// Wave32 4x4 transpose of 4 consecutive keys (key_in_wave = lane >> 3 = 0..3, col_in_wave = lane & 7 = 0..7) x 8 dims
// (one 16-B U4 load per lane) into 2 8-B stores into pitch-48 V^T LDS (d_base = 8*col8 + 2*key_in_wave).
__device__ __forceinline__ void store_vt_wave4x8_p48(unsigned char* lds_vt, tile::U4 v_lat, unsigned key_grp,
                                                     unsigned key_in_wave, unsigned col8) {
    const unsigned b0 = key_in_wave & 1U;
    const unsigned b1 = key_in_wave >> 1U;
    const unsigned w0 = v_lat.x, w1 = v_lat.y, w2 = v_lat.z, w3 = v_lat.w;
    const unsigned r_lo = static_cast<unsigned>(__shfl_xor(static_cast<int>(b0 ? w0 : w1), 8, 32));
    const unsigned r_hi = static_cast<unsigned>(__shfl_xor(static_cast<int>(b0 ? w2 : w3), 8, 32));
    const unsigned p0 = b0 ? r_lo : w0;
    const unsigned p1 = b0 ? w1 : r_lo;
    const unsigned p2 = b0 ? r_hi : w2;
    const unsigned p3 = b0 ? w3 : r_hi;
    const unsigned u0 = static_cast<unsigned>(__shfl_xor(static_cast<int>(b1 ? p0 : p2), 16, 32));
    const unsigned u1 = static_cast<unsigned>(__shfl_xor(static_cast<int>(b1 ? p1 : p3), 16, 32));
    const unsigned k0 = b1 ? u0 : p0;
    const unsigned k1 = b1 ? u1 : p1;
    const unsigned k2 = b1 ? p2 : u0;
    const unsigned k3 = b1 ? p3 : u1;
    const tile::U2 even{(k0 & 0xffffU) | ((k1 & 0xffffU) << 16U), (k2 & 0xffffU) | ((k3 & 0xffffU) << 16U)};
    const tile::U2 odd{(k0 >> 16U) | (k1 & 0xffff0000U), (k2 >> 16U) | (k3 & 0xffff0000U)};
    const unsigned d_base = 8U * col8 + 2U * key_in_wave;
    *reinterpret_cast<tile::U2*>(lds_vt + d_base * 48U + key_grp * 8U) = even;
    *reinterpret_cast<tile::U2*>(lds_vt + (d_base + 1U) * 48U + key_grp * 8U) = odd;
}

template <unsigned D, unsigned Mt> struct MqT16Geometry {
    static_assert(D % 64U == 0U && D <= 512U, "D must be a multiple of 64 up to 512");
    static_assert(Mt == 4U || Mt == 8U, "Mt=4 (M=64, 512t) or Mt=8 (M=128, 1024t)");
    static constexpr unsigned kT = 16U;
    static constexpr unsigned kM = Mt * 16U;
    static constexpr unsigned kWaves = Mt * 4U;
    static constexpr unsigned kThreads = kWaves * 32U;
    static constexpr unsigned kQd = D / 4U;
    static constexpr unsigned kKs = kQd / 16U;
    static constexpr unsigned kDt = kQd / 16U;
    static constexpr unsigned kPitch = 48U;
    static constexpr unsigned kVtBytes = D * kPitch;              // 24,576 B for D=512
    static constexpr unsigned kSpOff = kVtBytes;
    static constexpr unsigned kSpBytes = 4U * kM * kT * 4U;       // 16,384 B (M=64) or 32,768 B (M=128)
    static constexpr unsigned kPOff = kSpOff + kSpBytes;
    static constexpr unsigned kPBytes = kM * kPitch;              // 3,072 B (M=64) or 6,144 B (M=128)
    static constexpr unsigned kAlOff = kPOff + kPBytes;
    static constexpr unsigned kBytes = kAlOff + kM * 4U;          // 44,288 B (M=64) or 64,000 B (M=128)
    static_assert(kBytes <= 65536U, "LDS budget exceeded");
    static_assert(kThreads == kM * 8U, "100% softmax thread utilization (8 lanes per query row)");
    static constexpr unsigned kLatWaveJobs = 4U * (D / 64U);      // 32 for D=512
    static constexpr unsigned kLatPasses = (kLatWaveJobs + kWaves - 1U) / kWaves;
};

// Shared multi-query absorbed FlashMLA kernel (T=16, pitch-48 V^T shared across M = 16*Mt query rows, zero sp/P
// aliasing, 1-block-ahead V gather warming L0/L1 for QK, SWA ring + dense causal DSA, NaN-safe window clamp).
template <class P, unsigned Mt>
__global__ __launch_bounds__((MqT16Geometry<P::kDim, Mt>::kThreads)) void
absorbed_mla_mq_t16_kernel(typename P::Args a, unsigned tokens) {
    constexpr unsigned D = P::kDim;
    constexpr unsigned R = rope_dim<P>();
    constexpr unsigned Dk = D + R;
    constexpr unsigned H = P::kHeads;
    constexpr unsigned Grps = P::kGroups;
    constexpr unsigned Htot = H * Grps;
    constexpr unsigned kMtilesPerTok = Htot / 16U;
    static_assert(R % 64U == 0U, "rope tail must be a multiple of 64");
    constexpr unsigned Rq = R / 4U;
    constexpr unsigned Kt = R / 64U;
    using G = MqT16Geometry<D, Mt>;
    constexpr tile::Operand O = P::kOp;

    constexpr bool kMultiTok = (kMtilesPerTok <= Mt);
    constexpr unsigned kToksPerWg = kMultiTok ? (Mt / kMtilesPerTok) : 1U;
    static_assert(kMultiTok ? (Mt % kMtilesPerTok == 0U) : (kMtilesPerTok % Mt == 0U),
                  "Mt must divide or be divisible by token head M-tiles");

    __shared__ __attribute__((aligned(16))) unsigned char lds[G::kBytes];
    auto* const sp = reinterpret_cast<float*>(lds + G::kSpOff);
    auto* const p_lds = lds + G::kPOff;
    auto* const al_lds = reinterpret_cast<float*>(lds + G::kAlOff);

    const unsigned tid = threadIdx.x;
    const unsigned w = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5U)));
    const unsigned lane = tid & 31U;
    const unsigned ln = lane & 15U;
    const unsigned hf = lane >> 4U;
    const unsigned mt = w % Mt;
    const unsigned qd = w / Mt;

    const unsigned wg = kMultiTok ? (gridDim.x - 1U - blockIdx.x) : (gridDim.y - 1U - blockIdx.y);
    const unsigned head_blk = kMultiTok ? 0U : blockIdx.x;
    const unsigned tok_base = wg * kToksPerWg;
    const unsigned wg_toks = tok_base < tokens ? (tokens - tok_base < kToksPerWg ? tokens - tok_base : kToksPerWg) : 0U;
    if (wg_toks == 0U) return;

    const unsigned ltok = kMultiTok ? (mt / kMtilesPerTok) : 0U;
    const unsigned tok = tok_base + ltok;
    const bool live = tok < tokens;
    const unsigned hbase = kMultiTok ? ((mt % kMtilesPerTok) * 16U) : (head_blk * G::kM + mt * 16U);
    const unsigned r_row = tok * Grps + hbase / H;
    const unsigned h_in_grp = hbase % H;

    unsigned wg_lo = 0U, wg_last = 0U, blocks = 0U;
    unsigned tok_lo = 0U, tok_last = 0U, tok_n = 0U;
    if constexpr (P::kWindow) {
        const unsigned t0 = P::window_t0(a);
        const unsigned win = P::window_len(a);
        const unsigned t_first = t0 + tok_base;
        const unsigned t_last = t0 + tok_base + wg_toks - 1U;
        wg_lo = t_first + 1U - strix::attn::mla::window_count(t_first, win);
        wg_last = t_last;
        blocks = win == 0U ? 0U : (wg_last - wg_lo + 16U) / 16U;
        if (live) {
            const unsigned tp = t0 + tok;
            tok_n = strix::attn::mla::window_count(tp, win);
            tok_lo = tp + 1U - tok_n;
            tok_last = tp;
        }
    } else {
        unsigned max_n = 0U;
#pragma unroll
        for (unsigned dt = 0U; dt < kToksPerWg; ++dt) {
            if (dt < wg_toks) {
                const unsigned cn = P::token_count(a, tok_base + dt);
                if (cn > max_n) max_n = cn;
            }
        }
        wg_last = max_n;
        blocks = (max_n + 15U) / 16U;
        if (live) tok_n = P::token_count(a, tok);
    }

    if (blocks == 0U) {
        if (live) {
#pragma unroll
            for (unsigned c = 0U; c < G::kDt; ++c)
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) {
                    const std::size_t idx =
                        static_cast<std::size_t>(h_in_grp + 2U * e + hf) * D + qd * G::kQd + 16U * c + ln;
                    if constexpr (PolicyHasOutOp<P>) P::out_op(a, r_row)[idx] = 0U;
                    else P::out(a, r_row)[idx] = 0.0F;
                }
        }
        return;
    }

    tile::Frag qf[G::kKs + Kt];
    if (live && tok_n > 0U) {
        const std::uint16_t* const qr = P::query_op(a, r_row) + static_cast<std::size_t>(h_in_grp + ln) * Dk;
#pragma unroll
        for (unsigned k = 0U; k < G::kKs; ++k) qf[k] = tile::frag32(qr + qd * G::kQd + 16U * k);
        if constexpr (Kt != 0U) {
#pragma unroll
            for (unsigned k = 0U; k < Kt; ++k) qf[G::kKs + k] = tile::frag32(qr + D + qd * Rq + 16U * k);
        }
    }
    tile::Acc o[G::kDt];
#pragma unroll
    for (unsigned c = 0U; c < G::kDt; ++c) o[c] = tile::acc_zero();
    tile::SoftmaxState st;

    const unsigned col_in_w = lane & 7U;
    const unsigned key_in_w = lane >> 3U;
    tile::U4 v_reg[G::kLatPasses];

    const auto key_pos = [&](unsigned b_base, unsigned off) __attribute__((always_inline)) -> unsigned {
        if constexpr (P::kWindow) {
            const unsigned p = b_base + off;
            return p <= wg_last ? p : wg_last;
        } else {
            const unsigned j = b_base + off;
            return P::shared_key(a, j < wg_last ? j : wg_last - 1U);
        }
    };
    const auto fetch_v = [&](unsigned b_base) __attribute__((always_inline)) {
#pragma unroll
        for (unsigned p = 0U; p < G::kLatPasses; ++p) {
            const unsigned job = w + p * G::kWaves;
            if (G::kLatWaveJobs % G::kWaves == 0U || job < G::kLatWaveJobs) {
                const unsigned key = (job & 3U) * 4U + key_in_w;
                const unsigned col8 = (job >> 2U) * 8U + col_in_w;
                v_reg[p] = *reinterpret_cast<const tile::U4*>(P::key_row(a, 0U, key_pos(b_base, key)) + 8U * col8);
            }
        }
    };
    const auto stage_vt = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (unsigned p = 0U; p < G::kLatPasses; ++p) {
            const unsigned job = w + p * G::kWaves;
            if (G::kLatWaveJobs % G::kWaves == 0U || job < G::kLatWaveJobs) {
                store_vt_wave4x8_p48(lds, v_reg[p], job & 3U, key_in_w, (job >> 2U) * 8U + col_in_w);
            }
        }
    };

    fetch_v(P::kWindow ? wg_lo : 0U);

    // Loop-invariant softmax row geometry (sh = 0..M-1, sg = 0..7 -> 2 keys/lane).
    const unsigned sh = tid >> 3U;
    const unsigned sg = tid & 7U;
    const unsigned sh_tok = tok_base + (kMultiTok ? (sh / Htot) : 0U);
    const bool sh_live = sh_tok < tokens;
    unsigned sh_lo = 0U, sh_last = 0U, sh_n = 0U;
    if (sh_live) {
        if constexpr (P::kWindow) {
            const unsigned tp = P::window_t0(a) + sh_tok;
            sh_n = strix::attn::mla::window_count(tp, P::window_len(a));
            sh_lo = tp + 1U - sh_n;
            sh_last = tp;
        } else {
            sh_n = P::token_count(a, sh_tok);
        }
    }

    for (unsigned b = 0U; b < blocks; ++b) {
        const unsigned b_base = (P::kWindow ? wg_lo : 0U) + b * 16U;
        const bool active = P::kWindow ? (live && tok_n > 0U && b_base <= tok_last && b_base + 15U >= tok_lo)
                                       : (live && b_base < tok_n);
        if (active) {
            const std::uint16_t* const krow = P::key_row(a, 0U, key_pos(b_base, ln));
            tile::Acc s = tile::acc_zero();
#pragma unroll
            for (unsigned k = 0U; k < G::kKs; ++k) s = tile::mma<O>(qf[k], tile::frag32(krow + qd * G::kQd + 16U * k), s);
            if constexpr (Kt != 0U) {
#pragma unroll
                for (unsigned k = 0U; k < Kt; ++k) s = tile::mma<O>(qf[G::kKs + k], tile::frag32(krow + D + qd * Rq + 16U * k), s);
            }
            float* const spw = sp + (static_cast<std::size_t>(qd) * G::kM + mt * 16U + hf) * 16U + ln;
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) spw[2U * e * 16U] = s[e];
        }
        stage_vt();
        if (b + 1U < blocks) fetch_v(b_base + 16U);
        __syncthreads();

        {
            const bool sh_act = P::kWindow ? (sh_live && sh_n > 0U && b_base <= sh_last && b_base + 15U >= sh_lo)
                                           : (sh_live && b_base < sh_n);
            float sv[2];
            if (sh_act) {
                tile::sum_partials<4U, 2U>(sp + sh * 16U + sg * 2U, G::kM * 16U, sv);
#pragma unroll
                for (unsigned i = 0U; i < 2U; ++i) {
                    const unsigned ki = b_base + sg * 2U + i;
                    const bool ok = P::kWindow ? (ki >= sh_lo && ki <= sh_last) : (ki < sh_n);
                    sv[i] = ok ? sv[i] * P::kScaleLog2 : -__builtin_huge_valf();
                }
            } else {
                sv[0] = -__builtin_huge_valf();
                sv[1] = -__builtin_huge_valf();
            }
            std::uint16_t pb[2];
            const float alpha = tile::online_step<O, 2U, 8U, tile::SumOf::rounded>(sv, st, pb);
            *reinterpret_cast<unsigned*>(p_lds + sh * G::kPitch + sg * 4U) = pb[0] | (static_cast<unsigned>(pb[1]) << 16U);
            if (sg == 0U) al_lds[tile::row_slot(sh)] = alpha;
        }
        __syncthreads();

        if (active) {
            float av[8];
            tile::row_scalars(al_lds, mt, lane, av);
#pragma unroll
            for (unsigned c = 0U; c < G::kDt; ++c)
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) o[c][e] *= av[e];
            const tile::Frag pf = tile::frag32(p_lds + (mt * 16U + ln) * G::kPitch);
#pragma unroll
            for (unsigned c = 0U; c < G::kDt; ++c)
                o[c] = tile::mma<O>(pf, tile::frag32(lds + (qd * G::kQd + 16U * c + ln) * G::kPitch), o[c]);
        }
        __syncthreads();
    }

    if (sg == 0U) {
        float inv_l = 0.0F;
        if (sh_live && sh_n > 0U) {
            if constexpr (PolicyHasSink<P>) {
                const unsigned sh_h = kMultiTok ? (sh % Htot) : (head_blk * G::kM + sh);
                const float z = P::sink(a, sh_tok * Grps + sh_h / H, sh_h % H);
                inv_l = 1.0F / (st.l + __builtin_amdgcn_exp2f(z * 1.4426950408889634F - st.m));
            } else {
                inv_l = tile::finalize_scale(st);
            }
        }
        al_lds[tile::row_slot(sh)] = inv_l;
    }
    __syncthreads();

    if (live) {
        float iv[8];
        tile::row_scalars(al_lds, mt, lane, iv);
        const bool non_empty = tok_n > 0U;
#pragma unroll
        for (unsigned c = 0U; c < G::kDt; ++c)
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const std::size_t idx =
                    static_cast<std::size_t>(h_in_grp + 2U * e + hf) * D + qd * G::kQd + 16U * c + ln;
                const float val = non_empty ? (o[c][e] * iv[e]) : 0.0F;
                if constexpr (PolicyHasOutOp<P>) P::out_op(a, r_row)[idx] = tile::to_operand<P::kOutOp>(val);
                else P::out(a, r_row)[idx] = val;
            }
    }
}

enum class Mode : int { Auto = -1, Off = 0, T16 = 1, Mq128 = 2, Mq64 = 3 };
enum class Dispatch : unsigned { None = 0U, T16 = 1U, Mq128 = 2U, Mq64 = 3U };

inline Mode multi_query_mode() {
    static strix::env_arms::Resolved<Mode> mode;
    return mode.get([] {
        const char* p = strix::envcfg::text("STRIX_ATTN_FLASH_MULTI_QUERY");
        if (p == nullptr || *p == '\0' || std::strcmp(p, "auto") == 0) return Mode::Auto;
        if (std::strcmp(p, "mq128") == 0 || std::strcmp(p, "2") == 0) return Mode::Mq128;
        if (std::strcmp(p, "mq64") == 0 || std::strcmp(p, "s1v2") == 0 || std::strcmp(p, "3") == 0) return Mode::Mq64;
        if (std::strcmp(p, "t16") == 0) return Mode::T16;
        return strix::envcfg::flag("STRIX_ATTN_FLASH_MULTI_QUERY", true) ? Mode::T16 : Mode::Off;
    });
}

inline constexpr unsigned kMultiQueryAutoMinTokens = 16U;

template <PolicyAbsorbedMla P, unsigned CallerT>
inline Dispatch select_dispatch(const typename P::Args& a, unsigned grid_rows) {
    const Mode m = multi_query_mode();
    if (m == Mode::Off) return Dispatch::None;
    constexpr unsigned Grps = P::kGroups;
    if (grid_rows == 0U || (grid_rows % Grps) != 0U) return Dispatch::None;
    const unsigned tokens = grid_rows / Grps;
    if (!P::multi_query_eligible(a)) return Dispatch::None;

    constexpr unsigned Htot = P::kHeads * Grps;
    constexpr unsigned kMtilesPerTok = Htot / 16U;
    constexpr bool kCanMq = (P::kDim % 64U == 0U && P::kDim <= 512U) && (rope_dim<P>() % 64U == 0U);
    constexpr bool kCanS1v2 = kCanMq && (rope_dim<P>() <= 256U) && !PolicyHasRawState<P> &&
                              ((kMtilesPerTok <= 4U) ? (4U % kMtilesPerTok == 0U) : (kMtilesPerTok % 4U == 0U));

    if (m == Mode::Mq128) {
        if constexpr (!kCanMq || PolicyHasRawState<P>) return Dispatch::None;
        return Dispatch::Mq128;
    }
    if (m == Mode::Mq64) {
        if constexpr (!kCanS1v2) return Dispatch::None;
        return Dispatch::Mq64;
    }

    if constexpr (CallerT == 32U && P::kDim >= 256U) {
        if (m == Mode::T16) return Dispatch::T16;
        // Mode::Auto: keep decode (R=1) & verify (R<=8) bitwise on T=32; prefill (tokens >= 16) uses Strix S1-v2
        // M=64 when eligible (wins across SWA R=2048, DSA R=2048, DSA 32K on gfx1151), falling back to T=16.
        if (tokens < kMultiQueryAutoMinTokens) return Dispatch::None;
        if constexpr (kCanS1v2) return Dispatch::Mq64;
        return Dispatch::T16;
    }
    return Dispatch::None;
}

template <PolicyAbsorbedMla P>
inline bool launch_absorbed_mla_mq(const typename P::Args& a, unsigned grid_rows, hipStream_t s, Dispatch d) {
    constexpr unsigned Grps = P::kGroups;
    constexpr unsigned Htot = P::kHeads * Grps;
    constexpr unsigned kMtilesPerTok = Htot / 16U;
    const unsigned tokens = grid_rows / Grps;

    const auto launch_mt = [&]<unsigned Mt>() -> bool {
        constexpr bool kFit = (kMtilesPerTok <= Mt) ? (Mt % kMtilesPerTok == 0U) : (kMtilesPerTok % Mt == 0U);
        if constexpr (!kFit) {
            return false;
        } else {
            constexpr bool kMultiTok = (kMtilesPerTok <= Mt);
            constexpr unsigned kToksPerWg = kMultiTok ? (Mt / kMtilesPerTok) : 1U;
            constexpr unsigned kHeadBlks = kMultiTok ? 1U : (kMtilesPerTok / Mt);
            const unsigned tok_blks = (tokens + kToksPerWg - 1U) / kToksPerWg;
            const dim3 g = kMultiTok ? dim3(tok_blks, 1U, 1U) : dim3(kHeadBlks, tok_blks, 1U);
            using G = MqT16Geometry<P::kDim, Mt>;
            STRIX_HIP_LAUNCH(Rdna3Layout, (absorbed_mla_mq_t16_kernel<P, Mt><<<g, G::kThreads, 0, s>>>(a, tokens)));
            return true;
        }
    };

    if (d == Dispatch::Mq128) return launch_mt.template operator()<8U>();
    if (d == Dispatch::Mq64) {
        constexpr bool kFit64 = (kMtilesPerTok <= 4U) ? (4U % kMtilesPerTok == 0U) : (kMtilesPerTok % 4U == 0U);
        constexpr bool kRopeOk = (rope_dim<P>() <= 256U);
        if constexpr (!kFit64 || !kRopeOk) {
            return false;
        } else {
            constexpr bool kMultiTok = (kMtilesPerTok <= 4U);
            constexpr unsigned kToksPerWg = kMultiTok ? (4U / kMtilesPerTok) : 1U;
            constexpr unsigned kHeadBlks = kMultiTok ? 1U : (kMtilesPerTok / 4U);
            const unsigned tok_blks = (tokens + kToksPerWg - 1U) / kToksPerWg;
            const dim3 g = kMultiTok ? dim3(tok_blks, 1U, 1U) : dim3(kHeadBlks, tok_blks, 1U);
            using G = S1v2Geometry<P::kDim, rope_dim<P>()>;
            STRIX_HIP_LAUNCH(Rdna3Layout, (absorbed_mla_s1v2_m64_kernel<P><<<g, G::kThreads, 0, s>>>(a, tokens)));
            return true;
        }
    }
    return false;
}

}  // namespace strix::attn_core::sparse::absorbed
