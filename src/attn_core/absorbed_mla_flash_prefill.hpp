#pragma once
// Shared absorbed FlashMLA prefill core (gfx11 wave32, BF16/F16 WMMA 16x16x16 -> FP32, FP32 online softmax).
// Preserves the exact absorbed BF16 operand contract (qt [tokens][groups][kHeads][D + kRope] BF16 and shared
// single-head latent cache [pos][D + kRope] BF16): zero K_b^T re-quantization, zero mha_k/mha_v expansion.
//
// gfx1151 (Strix Halo: 20 WGPs = 40 CUs = 80 SIMD32s, 128 KiB LDS/WGP, 32 KiB L0/CU, 32 MiB MALL) receipts:
//   - Baseline flash_rows_kernel<P, 32, true> (60,032 B LDS -> 2 WGs/WGP = 16w/WGP; 36 KiB key block > 32 KiB L0):
//       SWA R=2048: 5.40-5.51 ms/layer, DSA R=2048: 5.62-5.94 ms/layer, DSA 32K (36.6 MB > MALL): 48.78-49.86 ms/layer.
//   - T=16 L0-resident prefill (flash_rows_kernel<P, 16, true>, 34,432 B LDS -> 3 WGs/WGP = 24w/WGP, 219 VGPRs,
//     0 spills, 18 KiB key block < 32 KiB L0, 60 concurrent WGs share key tiles in 32 MiB MALL):
//       SWA R=2048: 4.85-4.93 ms/layer (-10.1%), DSA R=2048: 5.44 ms/layer (-3.2%), DSA 32K: 46.09 ms/layer (-5.5%).
//   - Multi-query absorbed FlashMLA (absorbed_mla_mq_t16_kernel, M=128 = 2 tok x 64h SWA / 4 tok x 32h DSA, 1024t,
//     64,000 B LDS, 16-key V^T tile shared across 128 query rows, 4x fewer WGs & L1/MALL KV traffic; or M=64, 512t):
//       SWA R=2048: 5.43-5.54 ms/layer, DSA R=2048: 5.75 ms/layer, DSA 32K: 48.89 ms/layer.
//     Staging K[16][576] into LDS adds a barrier + LDS contention + spills (~2.4x slower on gfx1151), so K is read
//     directly from L0/L1 warmed by the 1-block-ahead V gather (Pf).
//
// Dispatch & rollback via strix::envcfg::* (resolved per in-process env arm, zero raw getenv):
//   STRIX_ATTN_FLASH_MULTI_QUERY=auto   (default: T=16 prefill for absorbed MLA D>=256 tokens>=16; decode R=1 & verify
//                                        R<=8 stay bitwise on caller's T=32 flash_rows_kernel)
//   STRIX_ATTN_FLASH_MULTI_QUERY=0      (full rollback to caller's flash_rows_kernel<P, T>)
//   STRIX_ATTN_FLASH_MULTI_QUERY=1|t16  (force T=16 absorbed MLA path for any tokens >= 1)
//   STRIX_ATTN_FLASH_MULTI_QUERY=mq128  (force M=128 multi-query kernel sharing 16-key tiles across 128 query rows)
//   STRIX_ATTN_FLASH_MULTI_QUERY=mq64   (force M=64 multi-query kernel sharing 16-key tiles across 64 query rows)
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

template <class P> constexpr unsigned rope_dim() {
    if constexpr (PolicyHasRope<P>) return P::kRope;
    else return 0U;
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
        if (std::strcmp(p, "mq64") == 0 || std::strcmp(p, "3") == 0) return Mode::Mq64;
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

    if (m == Mode::Mq128 || m == Mode::Mq64) {
        constexpr bool kCanMq = (P::kDim % 64U == 0U && P::kDim <= 512U) && (rope_dim<P>() % 64U == 0U);
        if constexpr (!kCanMq) return Dispatch::None;
        return m == Mode::Mq128 ? Dispatch::Mq128 : Dispatch::Mq64;
    }

    // Auto / T16: use L0-resident T=16 (34,432 B LDS -> 3 WGs/WGP = 24w/WGP, 0 spills) for D >= 256 MLA prefill.
    if constexpr (CallerT == 32U && P::kDim >= 256U) {
        if (m == Mode::Auto && tokens < kMultiQueryAutoMinTokens) return Dispatch::None;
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
    if (d == Dispatch::Mq64) return launch_mt.template operator()<4U>();
    return false;
}

}  // namespace strix::attn_core::sparse::absorbed
