#pragma once

// Bit-exact tiled integer WMMA prefill/verify walk (v_wmma_i32_16x16x16_iu8, RDNA 3 / 3.5 Wave32) for
// rot-lut325-h64-pair-a8g64-v1 and rot-lut275-h64-pair-a8g64-v1.
//
// Mathematical identity (core/rot_lut_pair_body.hpp::gemv_a8):
//   Within each 64-weight group g, the dot product of signed int8 weight levels (|w| <= 127) and staged
//   int8 activations (|x| <= 127) is an exact int32 sum (|dot| <= 64 * 127 * 127 < 2^20 < 2^24). Four
//   K=16 non-saturating signed WMMA instructions starting from a zero int32 accumulator compute that exact
//   integer dot for a 16x16 (token x output) tile. Each group then contributes one FP32 FMA
//   fmaf(float(dot), scale * step, acc[g % L]) in ascending step order, followed by the exact pairwise
//   binary-tree reduction over lane buckets l = 0 .. L - 1. Every output bit is identical to gemv_a8 and
//   walk_a8<Chunk=1/4>.
#include "core/lowprec_hip/iu8_wmma.hpp"
#include "core/rot_lut325_a8_device.hpp"

#include "strix/env_flags.hpp"

#include <type_traits>

namespace strix::hip_rot_lut325::wmma {

namespace rl = strix::core::rot_lut325;
namespace dev = rl::device;
namespace iu8 = strix::core::iu8_wmma;

inline constexpr unsigned kTileM = rl::kWmmaChunk;  // 32 tokens per tile (2 x 16 WMMA tiles)
inline constexpr unsigned kTileN = 16U;             // 16 output rows per tile (1 x 16 WMMA tile)
inline constexpr unsigned kWaves = 4U;
inline constexpr unsigned kThreads = kWaves * rl::kLanes;

#if defined(__HIP_DEVICE_COMPILE__)
#define STRIX_WMMA_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#else
#define STRIX_WMMA_SCHED_BARRIER() ((void)0)
#endif

template <class Format, class Ops, unsigned K16>
__device__ __forceinline__ iu8::Fragment decode_b_fragment(const typename Format::Words& w) {
    const dev::K16Words kw = Format::template fragment<Ops, K16>(w);
    return {__builtin_bit_cast(int, kw.w[0]), __builtin_bit_cast(int, kw.w[1]),
            __builtin_bit_cast(int, kw.w[2]), __builtin_bit_cast(int, kw.w[3])};
}

template <class Format, class Ops, unsigned Rows>
__device__ __forceinline__ void accumulate_one_m16(const typename Format::Words& w, const uint4 (&codes)[4][Rows],
                                                   const float* steps_base, unsigned m_base, unsigned lane_n,
                                                   float sc, float (&acc)[8]) {
    iu8::Accumulator dot{};
    const auto k16_step = [&](auto k16_tag) {
        constexpr unsigned k16 = decltype(k16_tag)::value;
        const iu8::Fragment b = decode_b_fragment<Format, Ops, k16>(w);
        const uint4 av = codes[k16][m_base + lane_n];
        const iu8::Fragment a{__builtin_bit_cast(int, av.x), __builtin_bit_cast(int, av.y),
                              __builtin_bit_cast(int, av.z), __builtin_bit_cast(int, av.w)};
        dot = iu8::signed_k16(a, b, dot);
        STRIX_WMMA_SCHED_BARRIER();
    };
    k16_step(std::integral_constant<unsigned, 0U>{});
    k16_step(std::integral_constant<unsigned, 1U>{});
    k16_step(std::integral_constant<unsigned, 2U>{});
    k16_step(std::integral_constant<unsigned, 3U>{});
    #pragma unroll
    for (unsigned e = 0U; e < 8U; ++e)
        acc[e] = fmaf(static_cast<float>(dot[e]), sc * steps_base[2U * e], acc[e]);
    STRIX_WMMA_SCHED_BARRIER();
}

template <class Format, class Ops>
__device__ __forceinline__ void accumulate_two_m16(const typename Format::Words& w, const uint4 (&codes)[4][kTileM + 2U],
                                                   const float* steps_base, unsigned lane_n,
                                                   float sc, float (&acc0)[8], float (&acc1)[8]) {
    iu8::Accumulator dot0{}, dot1{};
    const auto k16_step = [&](auto k16_tag) {
        constexpr unsigned k16 = decltype(k16_tag)::value;
        const iu8::Fragment b = decode_b_fragment<Format, Ops, k16>(w);
        const uint4 av0 = codes[k16][lane_n];
        const iu8::Fragment a0{__builtin_bit_cast(int, av0.x), __builtin_bit_cast(int, av0.y),
                               __builtin_bit_cast(int, av0.z), __builtin_bit_cast(int, av0.w)};
        dot0 = iu8::signed_k16(a0, b, dot0);
        const uint4 av1 = codes[k16][16U + lane_n];
        const iu8::Fragment a1{__builtin_bit_cast(int, av1.x), __builtin_bit_cast(int, av1.y),
                               __builtin_bit_cast(int, av1.z), __builtin_bit_cast(int, av1.w)};
        dot1 = iu8::signed_k16(a1, b, dot1);
        STRIX_WMMA_SCHED_BARRIER();
    };
    k16_step(std::integral_constant<unsigned, 0U>{});
    k16_step(std::integral_constant<unsigned, 1U>{});
    k16_step(std::integral_constant<unsigned, 2U>{});
    k16_step(std::integral_constant<unsigned, 3U>{});
    #pragma unroll
    for (unsigned e = 0U; e < 8U; ++e)
        acc0[e] = fmaf(static_cast<float>(dot0[e]), sc * steps_base[2U * e], acc0[e]);
    STRIX_WMMA_SCHED_BARRIER();
    #pragma unroll
    for (unsigned e = 0U; e < 8U; ++e)
        acc1[e] = fmaf(static_cast<float>(dot1[e]), sc * steps_base[16U + 2U * e], acc1[e]);
    STRIX_WMMA_SCHED_BARRIER();
}

// Only live rows have a destination in the compact plan.
template <class Epilogue>
__device__ __forceinline__ void store_half(const dev::Pairs& pairs, float* out, unsigned rows_stride, unsigned first_pair, unsigned base,
                                           unsigned count, unsigned m_base, unsigned lane_h, unsigned out_row,
                                           const float (&v0)[8], const float (&v1)[8]) {
    unsigned rm = m_base + lane_h;
    #pragma unroll
    for (unsigned e = 0U; e < 8U; ++e) {
        if (base + rm < count) {
            const auto dst = pairs.destination(first_pair + base + rm);
            out[std::size_t{dst} * rows_stride + out_row] = Epilogue::value(v0[e], v1[e]);
        }
        rm += 2U;
    }
}

// LaneMode: 4 (lanes >= 4), 2 (lanes == 2), 1 (lanes == 1). Specializing removes cross-mode LICM
// address-VGPR bloat and keeps every mode compact with zero register spills.
// Keep CSR descriptors unchanged. Short tiles reuse the same lane tree, looping
// over a second tile only for hot experts. Two waves suffice for L=2 at M=16.
template <class Ops, class Epilogue, unsigned LaneMode, unsigned TileM = kTileM,
          unsigned Threads = (TileM == 16U && LaneMode == 2U ? 64U : kThreads)>
__global__ __launch_bounds__(Threads, 4) void wmma_walk_a8(dev::WalkA8 w) {
    static_assert(LaneMode == 1U || LaneMode == 2U || LaneMode == 4U);
    static_assert(TileM == 32U || (TileM == 16U && LaneMode != 1U));
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    constexpr unsigned M = Epilogue::kMatrices;
    constexpr unsigned kGroupWaves = LaneMode;

    const unsigned group = blockIdx.y;
    unsigned first = group, count = 1U;
    if (w.pairs.count) {
        if (group >= *w.pairs.count) return;
        first = w.pairs.begins[group];
        count = w.pairs.begins[group + 1U] - first;
    }
    const unsigned n0 = blockIdx.x * kTileN;
    if (n0 >= w.rows) return;
    const unsigned expert = w.pairs.experts[group];
    const unsigned tid = threadIdx.x;
    if (expert >= w.experts) {
        const unsigned live_n = w.rows - n0 < kTileN ? w.rows - n0 : kTileN;
        const std::size_t total = std::size_t{count} * live_n;
        for (std::size_t idx = tid; idx < total; idx += Threads) {
            const unsigned p = first + static_cast<unsigned>(idx / live_n);
            const unsigned n = static_cast<unsigned>(idx % live_n);
            w.out[std::size_t{w.pairs.destination(p)} * w.rows + n0 + n] = __int_as_float(0x7fc00000);
        }
        return;
    }

    const unsigned wave = tid >> 5U;
    const unsigned lane = tid & 31U;
    const unsigned lane_n = lane & 15U;
    const unsigned lane_h = lane >> 4U;
    const unsigned out_row = n0 + lane_n;
    const bool live_row = out_row < w.rows;
    const unsigned safe_row = live_row ? out_row : 0U;

    const unsigned lanes = 1U << w.lane_shift;
    const unsigned panel_rows_shift = 5U - w.lane_shift;
    const unsigned panel = safe_row >> panel_rows_shift;
    const unsigned row_in_panel = safe_row & ((1U << panel_rows_shift) - 1U);
    const std::size_t expert_panel_base = (std::size_t{expert} * w.panels + panel) * w.ksteps * kTileBytes;

    const unsigned subs = LaneMode == 4U ? (lanes >> 2U) : 1U;
    // At M16/L>=4 the two 64-thread halves stage adjacent K groups.
    // Otherwise all threads cooperate on one group as in the M32 walk.
    constexpr unsigned stage_groups = Threads / (4U * TileM);
    const unsigned stage_row = stage_groups == 1U ? tid >> 2U : (tid >> 2U) % TileM;
    const unsigned first_group = stage_groups == 1U ? 0U : tid / (4U * TileM);
    const unsigned stage_k16 = tid & 3U;

    // Single base offset inside any [32][16] float LDS plane: immediate ds offsets cover e = 0..7.
    const unsigned red_base = lane_h * kTileN + lane_n;

    union StageOrReduce {
        struct {
            // Eight consecutive writers cover two rows and four K16 planes.
            // Pitch 2 mod 8 maps their uint4 stores to all eight bank groups.
            uint4 codes[kGroupWaves][4][TileM + 2U];
            float steps[kGroupWaves][TileM];
        } stage;
        float reduce[LaneMode == 4U ? 3U : M][TileM * kTileN];
    };
    __shared__ StageOrReduce shared;
    // Tree stack only needed for LaneMode == 4 (lanes in {8, 16, 32}); size 1 placeholder otherwise.
    __shared__ float tree[LaneMode == 4U ? 3U : 1U][M][LaneMode == 4U ? (TileM * kTileN) : 1U];
    __shared__ unsigned s_input[TileM];

    #pragma unroll 1
    for (unsigned base = 0U; base < count; base += TileM) {
        if (tid < TileM) {
            const unsigned p = first + base + (base + tid < count ? tid : 0U);
            s_input[tid] = w.pairs.rows ? w.pairs.rows[p] : (w.pairs.pair_inputs ? p : 0U);
        }
        __syncthreads();

        #pragma unroll 1
        for (unsigned sub = 0U; sub < subs; ++sub) {
            const unsigned l_base = LaneMode == 4U ? (sub * kWaves) : 0U;
            const unsigned my_l = LaneMode == 4U ? (l_base + wave) : (LaneMode == 2U ? (wave & 1U) : 0U);
            const unsigned my_slot = LaneMode == 4U ? wave : my_l;
            const unsigned tile_lane = (row_in_panel << w.lane_shift) | my_l;

            float acc0[M][8]{};
            float acc1[M][8]{};
            #pragma unroll 1
            for (unsigned step = 0U; step < w.ksteps; ++step) {
                #pragma unroll 1
                for (unsigned wi = first_group; wi < kGroupWaves; wi += stage_groups) {
                    const unsigned g_i = step * lanes + l_base + wi;
                    const std::size_t at = std::size_t{s_input[stage_row]} * w.groups + g_i;
                    shared.stage.codes[wi][stage_k16][stage_row] =
                        reinterpret_cast<const uint4*>(w.codes + at * rl::kGroup)[stage_k16];
                    if (stage_k16 == 0U) shared.stage.steps[wi][stage_row] = w.steps[at];
                }
                __syncthreads();

                const std::size_t tile_off = expert_panel_base + std::size_t{step} * kTileBytes;
                if constexpr (LaneMode == 4U) {
                    const float* st_ptr = &shared.stage.steps[my_slot][lane_h];
                    #pragma unroll
                    for (unsigned m = 0U; m < M; ++m) {
                        const auto words = Format::load(w.tiles[m] + tile_off, tile_lane);
                        const float sc = Ops::widen(rl::half_bits(words.f)) * rl::kUnit;
                        if constexpr (TileM == 16U) {
                            accumulate_one_m16<Format, Ops>(words, shared.stage.codes[my_slot], st_ptr,
                                                            0U, lane_n, sc, acc0[m]);
                        } else {
                            accumulate_two_m16<Format, Ops>(words, shared.stage.codes[my_slot], st_ptr,
                                                            lane_n, sc, acc0[m], acc1[m]);
                        }
                    }
                } else {
                    const bool active_wave = LaneMode == 2U || wave < (TileM / 16U);
                    const unsigned m_base = (LaneMode == 2U ? (wave >> 1U) : wave) * 16U;
                    if (active_wave) {
                        const float* st_ptr = &shared.stage.steps[my_slot][m_base + lane_h];
                        #pragma unroll
                        for (unsigned m = 0U; m < M; ++m) {
                            const auto words = Format::load(w.tiles[m] + tile_off, tile_lane);
                            const float sc = Ops::widen(rl::half_bits(words.f)) * rl::kUnit;
                            accumulate_one_m16<Format, Ops>(words, shared.stage.codes[my_slot], st_ptr,
                                                            m_base, lane_n, sc, acc0[m]);
                        }
                    }
                }
                __syncthreads();
            }

            if constexpr (LaneMode == 1U) {
                if (wave < (TileM / 16U) && live_row)
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, wave * 16U, lane_h, out_row,
                                         acc0[0], acc0[M - 1U]);
            } else if constexpr (LaneMode == 2U) {
                const unsigned m_base = (wave >> 1U) * 16U;
                const unsigned plane_off = m_base * kTileN + red_base;
                if ((wave & 1U) == 1U) {
                    #pragma unroll
                    for (unsigned m = 0U; m < M; ++m) {
                        float* rp = shared.reduce[m] + plane_off;
                        #pragma unroll
                        for (unsigned e = 0U; e < 8U; ++e) rp[2U * e * kTileN] = acc0[m][e];
                    }
                }
                __syncthreads();
                if ((wave & 1U) == 0U && live_row) {
                    float v0[8], v1[8];
                    const float* rp0 = shared.reduce[0] + plane_off;
                    const float* rp1 = shared.reduce[M - 1U] + plane_off;
                    #pragma unroll
                    for (unsigned e = 0U; e < 8U; ++e) {
                        v0[e] = acc0[0][e] + rp0[2U * e * kTileN];
                        v1[e] = acc0[M - 1U][e] + rp1[2U * e * kTileN];
                    }
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, m_base, lane_h, out_row, v0, v1);
                }
                __syncthreads();
            } else {
                const auto reduce_half = [&](unsigned m, unsigned half_off, float (&acc_h)[8]) {
                    const unsigned plane_off = half_off + red_base;
                    if (wave > 0U) {
                        float* wp = shared.reduce[wave - 1U] + plane_off;
                        #pragma unroll
                        for (unsigned e = 0U; e < 8U; ++e) wp[2U * e * kTileN] = acc_h[e];
                    }
                    __syncthreads();
                    if (wave == 0U) {
                        const float* r0 = shared.reduce[0] + plane_off;
                        const float* r1 = shared.reduce[1] + plane_off;
                        const float* r2 = shared.reduce[2] + plane_off;
                        #pragma unroll
                        for (unsigned e = 0U; e < 8U; ++e) {
                            const unsigned off = 2U * e * kTileN;
                            float v = (acc_h[e] + r0[off]) + (r1[off] + r2[off]);
                            if (subs > 1U) {
                                unsigned bit = 0U;
                                while ((sub & (1U << bit)) != 0U) {
                                    v = tree[bit][m][plane_off + off] + v;
                                    ++bit;
                                }
                                if (sub + 1U < subs) tree[bit][m][plane_off + off] = v;
                                else acc_h[e] = v;
                            } else {
                                acc_h[e] = v;
                            }
                        }
                    }
                    __syncthreads();
                };
                #pragma unroll
                for (unsigned m = 0U; m < M; ++m) {
                    reduce_half(m, 0U, acc0[m]);
                    if constexpr (TileM == 32U) reduce_half(m, 16U * kTileN, acc1[m]);
                }
                if (sub + 1U == subs && wave == 0U && live_row) {
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, 0U, lane_h, out_row, acc0[0], acc0[M - 1U]);
                    if constexpr (TileM == 32U)
                        store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, 16U, lane_h, out_row, acc1[0], acc1[M - 1U]);
                }
            }
        }
    }
}

#undef STRIX_WMMA_SCHED_BARRIER

template <class Ops, class Runtime, class Epilogue>
typename Runtime::Error launch_wmma_walk_a8(const rl::BasicWalkA8Launch<typename Ops::Format::Shape>& a,
                                            typename Runtime::Stream stream) {
    if (!a.valid(Epilogue::kMatrices)) return Runtime::invalid;
    const auto s = a.shape;
    const unsigned panels = s.rows / (rl::kLanes / s.lanes());
    const unsigned ksteps = s.groups() / s.lanes();
    const dev::WalkA8 w{{a.tiles[0].data(), a.tiles[Epilogue::kMatrices - 1].data()}, a.codes.data(), a.steps.data(),
                        a.out.data(),
                        {a.pairs.count, a.pairs.experts, a.pairs.begins, a.pairs.rows, a.pairs.output_slots, a.pairs.pair_inputs},
                        s.rows, s.experts, static_cast<unsigned>(std::countr_zero(s.lanes())), ksteps,
                        panels, s.groups(), 1U};
    const typename Runtime::Grid grid((s.rows + kTileN - 1U) / kTileN, a.pairs.groups);
    static const bool short_tiles = envcfg::flag("STRIX_ROT_LUT_WMMA_M16", false, EnvFlagMatch::exact);
    if (short_tiles && s.lanes() >= 4U)
        wmma_walk_a8<Ops, Epilogue, 4U, 16U><<<grid, kThreads, 0, stream>>>(w);
    else if (short_tiles && s.lanes() == 2U)
        wmma_walk_a8<Ops, Epilogue, 2U, 16U><<<grid, 64U, 0, stream>>>(w);
    else if (s.lanes() >= 4U) wmma_walk_a8<Ops, Epilogue, 4U><<<grid, kThreads, 0, stream>>>(w);
    else if (s.lanes() == 2U) wmma_walk_a8<Ops, Epilogue, 2U><<<grid, kThreads, 0, stream>>>(w);
    else wmma_walk_a8<Ops, Epilogue, 1U><<<grid, kThreads, 0, stream>>>(w);
    return Runtime::last_error();
}

}  // namespace strix::hip_rot_lut325::wmma
