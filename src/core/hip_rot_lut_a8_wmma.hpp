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

#include "strix/core/rot_lut275.hpp"
#include "strix/hip_rot_lut_policy.hpp"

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

template <class Format, class Ops, bool SharedB = false, unsigned Rows>
__device__ __forceinline__ void accumulate_one_m16(const typename Format::Words& w, const uint4 (&codes)[4][Rows],
                                                   const float* steps_base, unsigned m_base, unsigned lane_n,
                                                   float sc, float (&acc)[8], const iu8::Fragment* panel = nullptr) {
    iu8::Accumulator dot{};
    const auto k16_step = [&](auto k16_tag) {
        constexpr unsigned k16 = decltype(k16_tag)::value;
        const iu8::Fragment b = SharedB ? panel[k16 * kTileN] : decode_b_fragment<Format, Ops, k16>(w);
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
template <class Ops, class Epilogue, bool Pipeline, unsigned LaneMode, unsigned TileM = kTileM,
          unsigned Threads = (TileM == 16U && LaneMode == 2U ? 64U : kThreads), bool split = false,
          bool local_reduce = false, bool sparse_only = false>
__global__ __launch_bounds__(Threads, 4) void wmma_walk_a8(dev::WalkA8 w) {
    static_assert(LaneMode == 1U || LaneMode == 2U || LaneMode == 4U);
    static_assert(TileM == 32U || (TileM == 16U && LaneMode != 1U));
    // Two M16 consumers per K bucket. Keep the same K tree and CSR group,
    // with one decoded B panel shared by both waves and both half-waves.
    static_assert(!split || (!Pipeline && TileM == 32U && LaneMode >= 2U && Threads == 64U * LaneMode));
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
    if constexpr (sparse_only) {
        static_assert(TileM == 16U);
        if (count > TileM) return;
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

    const unsigned wave = split && LaneMode == 4U ? (tid >> 5U) % kWaves : tid >> 5U;
    const unsigned half_base = split ? (tid / (32U * LaneMode)) * 16U : 0U;
    const unsigned lane = tid & 31U;
    const unsigned lane_n = lane & 15U;
    const unsigned lane_h = lane >> 4U;
    const unsigned out_row = n0 + lane_n;
    const bool live_row = out_row < w.rows;
    // Transpose the four K lanes in LDS. Each producer wave reads four
    // adjacent groups for each of four rows instead of one for 16 rows.
    // Both WMMA half-waves consume the same transposed fragment.
    constexpr bool transpose = Pipeline && LaneMode == 4U;
    const unsigned producer_n = transpose ? wave * 4U + lane_n / 4U : lane_n;
    const unsigned safe_row = n0 + producer_n < w.rows ? n0 + producer_n : 0U;

    const unsigned lanes = 1U << w.lane_shift;
    const unsigned panel_rows_shift = 5U - w.lane_shift;
    const unsigned panel = safe_row >> panel_rows_shift;
    const unsigned row_in_panel = safe_row & ((1U << panel_rows_shift) - 1U);
    const std::size_t expert_panel_base = (std::size_t{expert} * w.panels + panel) * w.ksteps * kTileBytes;

    const unsigned subs = LaneMode == 4U ? (lanes >> 2U) : 1U;
    // A four-way walk gives each wave a private activation plane. Eight
    // adjacent rows per transaction, four adjacent uint4 loads per row.
    constexpr bool private_plane = Pipeline && LaneMode == 4U;
    constexpr unsigned stage_stride = private_plane ? 8U : TileM;
    constexpr unsigned stage_groups = Threads / (4U * TileM);
    const unsigned first_group = stage_groups == 1U ? 0U : tid / (4U * TileM);
    const unsigned first_row = ((private_plane ? lane : tid) >> 2U) % TileM;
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
    // Alternate planes so the next producer cannot race a slower reader.
    __shared__ typename Format::Words panels[transpose ? 2U : 1U][M][transpose ? 64U : 1U];
    // Tree stack only needed for LaneMode == 4 (lanes in {8, 16, 32}); size 1 placeholder otherwise.
    // The split launch admits at most four subtrees (two pending levels).
    __shared__ float tree[LaneMode == 4U ? (split ? 2U : 3U) : 1U][M][LaneMode == 4U ? (TileM * kTileN) : 1U];
    __shared__ iu8::Fragment decoded[split ? M : 1U][split ? LaneMode : 1U][split ? 4U * kTileN : 1U];
    __shared__ unsigned short scales[split ? M : 1U][split ? LaneMode : 1U][split ? kTileN : 1U];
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
            const unsigned producer_k = transpose ? (lane_n & 3U) : wave;
            const unsigned tile_lane = (row_in_panel << w.lane_shift) | (transpose ? l_base + producer_k : my_l);

            float acc0[M][8]{};
            float acc1[M][8]{};
            // Keep the next panel in registers across the current WMMA chain.
            typename Format::Words next[M]{};
            #pragma unroll
            for (unsigned m = 0U; m < M; ++m)
                if constexpr (Pipeline) {
                    if (!transpose || !lane_h) next[m] = Format::load(w.tiles[m] + expert_panel_base, tile_lane);
                }
            #pragma unroll 1
            for (unsigned step = 0U; step < w.ksteps; ++step) {
                typename Format::Words current[M];
                if constexpr (split) {
                    // Each producer owns a whole 64-weight group. Assign gate
                    // and up to different waves so their decoders never overlap.
                    const unsigned m = tid / (32U * LaneMode);
                    if (m < M && lane_h == 0U) {
                        const auto words = Format::load(w.tiles[m] + expert_panel_base +
                                                        std::size_t{step} * kTileBytes, tile_lane);
                        scales[m][my_slot][lane_n] = static_cast<unsigned short>(rl::half_bits(words.f));
                        auto* dst = decoded[m][my_slot] + lane_n;
                        dst[0] = decode_b_fragment<Format, Ops, 0U>(words);
                        dst[kTileN] = decode_b_fragment<Format, Ops, 1U>(words);
                        dst[2U * kTileN] = decode_b_fragment<Format, Ops, 2U>(words);
                        dst[3U * kTileN] = decode_b_fragment<Format, Ops, 3U>(words);
                    }
                }
                #pragma unroll
                for (unsigned m = 0U; m < M; ++m) {
                    if constexpr (split) continue;
                    if constexpr (!Pipeline) {
                        current[m] = Format::load(w.tiles[m] + expert_panel_base + std::size_t{step} * kTileBytes, tile_lane);
                        continue;
                    }
                    if constexpr (transpose) {
                        if (!lane_h) panels[step & 1U][m][producer_k * kTileN + producer_n] = next[m];
                    } else {
                        current[m] = next[m];
                    }
                    if ((!transpose || !lane_h) && step + 1U < w.ksteps)
                        next[m] = Format::load(w.tiles[m] + expert_panel_base + std::size_t{step + 1U} * kTileBytes,
                                               tile_lane);
                }
                #pragma unroll
                for (unsigned i = 0U; i < TileM; i += stage_stride) {
                    const unsigned stage_row = first_row + i;
                    #pragma unroll
                    for (unsigned k = private_plane ? 0U : first_group; k < (private_plane ? 1U : kGroupWaves); k += stage_groups) {
                        const unsigned wi = private_plane ? wave : k;
                        const unsigned g_i = step * lanes + l_base + wi;
                        const std::size_t at = std::size_t{s_input[stage_row]} * w.groups + g_i;
                        shared.stage.codes[wi][stage_k16][stage_row] =
                            reinterpret_cast<const uint4*>(w.codes + at * rl::kGroup)[stage_k16];
                        if (stage_k16 == 0U) shared.stage.steps[wi][stage_row] = w.steps[at];
                    }
                }
                __syncthreads();
                if constexpr (transpose) {
                    #pragma unroll
                    for (unsigned m = 0U; m < M; ++m)
                        current[m] = panels[step & 1U][m][wave * kTileN + lane_n];
                }

                if constexpr (LaneMode == 4U || split) {
                    const float* st_ptr = &shared.stage.steps[my_slot][half_base + lane_h];
                    #pragma unroll
                    for (unsigned m = 0U; m < M; ++m) {
                        if constexpr (split) {
                            accumulate_one_m16<Format, Ops, true>({}, shared.stage.codes[my_slot], st_ptr,
                                half_base, lane_n, Ops::widen(scales[m][my_slot][lane_n]) * rl::kUnit,
                                acc0[m], decoded[m][my_slot] + lane_n);
                            continue;
                        }
                        const auto words = current[m];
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
                            const auto words = current[m];
                            const float sc = Ops::widen(rl::half_bits(words.f)) * rl::kUnit;
                            accumulate_one_m16<Format, Ops>(words, shared.stage.codes[my_slot], st_ptr,
                                                            m_base, lane_n, sc, acc0[m]);
                        }
                    }
                }
                if constexpr (private_plane) __builtin_amdgcn_wave_barrier();
                else __syncthreads();
            }
            // All waves must finish their private planes before reusing LDS.
            if constexpr (private_plane) __syncthreads();

            if constexpr (LaneMode == 1U) {
                if (wave < (TileM / 16U) && live_row)
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, wave * 16U, lane_h, out_row,
                                         acc0[0], acc0[M - 1U]);
            } else if constexpr (LaneMode == 2U) {
                const unsigned m_base = (wave >> 1U) * 16U;
                unsigned store_half_lane = lane_h;
                if constexpr (local_reduce) asm volatile("" : "+v"(store_half_lane));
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
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, m_base, store_half_lane, out_row, v0, v1);
                }
                __syncthreads();
            } else {
                // Keep unrolled reduction and store offsets out of the K loop.
                unsigned reduce_lane = lane;
                if constexpr (local_reduce) asm volatile("" : "+v"(reduce_lane));
                const unsigned reduce_base = local_reduce ? reduce_lane / 16U * kTileN + reduce_lane % 16U : red_base;
                const unsigned store_lane = local_reduce ? reduce_lane / 16U : lane_h;
                const auto publish = [&](unsigned half_off, float (&acc_h)[8]) {
                    const unsigned plane_off = half_off + reduce_base;
                    if (wave > 0U) {
                        float* wp = shared.reduce[wave - 1U] + plane_off;
                        #pragma unroll
                        for (unsigned e = 0U; e < 8U; ++e) wp[2U * e * kTileN] = acc_h[e];
                    }
                };
                const auto reduce_half = [&](unsigned m, unsigned half_off, float (&acc_h)[8]) {
                    const unsigned plane_off = half_off + reduce_base;

                    if (wave == 0U) {
                        const float* r0 = shared.reduce[0] + plane_off;
                        const float* r1 = shared.reduce[1] + plane_off;
                        const float* r2 = shared.reduce[2] + plane_off;
                        #pragma unroll
                        for (unsigned e = 0U; e < 8U; ++e) {
                            const unsigned off = 2U * e * kTileN;
                            float v = (acc_h[e] + r0[off]) + (r1[off] + r2[off]);
                            if constexpr (split) {
                                // L = 4, 8 or 16. Fold adjacent subtrees in exactly
                                // the same order without a dynamic stack walk.
                                if (sub & 1U) v = tree[0][m][plane_off + off] + v;
                                if (sub == 3U) v = tree[1][m][plane_off + off] + v;
                                if (sub + 1U == subs) acc_h[e] = v;
                                else tree[sub & 1U][m][plane_off + off] = v;
                            } else if (subs > 1U) {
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
                };
                #pragma unroll
                for (unsigned m = 0U; m < M; ++m) {
                    publish(half_base * kTileN, acc0[m]);
                    if constexpr (Pipeline && TileM == 32U) publish(16U * kTileN, acc1[m]);
                    __syncthreads();
                    reduce_half(m, half_base * kTileN, acc0[m]);
                    if constexpr (TileM == 32U && !split) {
                        if constexpr (!Pipeline) {
                            __syncthreads();
                            publish(16U * kTileN, acc1[m]);
                            __syncthreads();
                        }
                        reduce_half(m, 16U * kTileN, acc1[m]);
                    }
                    __syncthreads();
                }
                if (sub + 1U == subs && wave == 0U && live_row) {
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, half_base, store_lane, out_row, acc0[0], acc0[M - 1U]);
                    if constexpr (TileM == 32U && !split)
                        store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, 16U, store_lane, out_row, acc1[0], acc1[M - 1U]);
                }
            }
        }
    }
}

#undef STRIX_WMMA_SCHED_BARRIER

// Each consumer owns two adjacent K buckets per plane,
// kept independent through the last step to preserve the integer walk's tree.
template <class Ops, class Epilogue, unsigned Buckets>
__global__ __launch_bounds__(256, Buckets == 16 ? 6 : (Buckets == 4 ? 8 : 10))
__attribute__((amdgpu_num_vgpr(128)))
void wmma_walk_bm64(dev::WalkA8 w) {
    using Format = typename Ops::Format;
    constexpr unsigned M = Epilogue::kMatrices;
    // With 80 groups (K=5120), each panel packs two columns of 16
    // buckets. Finish one eight-bucket subtree at a time for 32 rows,
    // keeping only the reduced left subtree across planes.
    constexpr unsigned planes = Buckets == 16 ? 2 : 1;
    constexpr unsigned L = Buckets / planes;
    // Process a 64-row descriptor in two passes to bound live sums.
    constexpr unsigned tiles_m = 2U;
    constexpr unsigned waves = 8U / M;
    constexpr unsigned N = waves * 32U / L;
    constexpr unsigned pairs_per_n = L / 2U;
    static_assert((M == 1 || M == 2) && (L == 4 || L == 2 || (M == 2 && Buckets == 16)));
    const unsigned group = blockIdx.y;
    if (group >= *w.pairs.count) return;
    const unsigned first = w.pairs.begins[group], count = w.pairs.begins[group + 1U] - first;
    if (count <= 16U) return;  // the companion M16 grid owns these groups
    const unsigned expert = w.pairs.experts[group];
    const unsigned tid = threadIdx.x, lane = tid % 32U;
    const unsigned n0 = blockIdx.x * N;
    if (expert >= w.experts) {
        for (unsigned i = tid; i < count * N; i += 256U)
            w.out[std::size_t{w.pairs.destination(first + i / N)} * w.rows + n0 + i % N] = __int_as_float(0x7fc00000);
        return;
    }
    // Keep per-phase address calculations local instead of carrying every
    // LDS offset and VMEM address across all 64 live accumulators.
    const auto local_tid = [=]() {
        unsigned id = tid;
        asm volatile("" : "+v"(id));
        return id;
    };
    const unsigned matrix = M == 2 ? tid / 128U : 0U;
    // A fragment spans four banks. Spread each eight consecutive writers
    // over eight fragment positions while keeping fixed-bucket reads permuted.
    const auto weight_cell = [=](unsigned k, unsigned col) {
        return matrix * L * N + k * N + (col ^ (k * (8U / L)));
    };
    const auto activation_row = [](unsigned row, unsigned slot, unsigned f) {
        return row ^ ((slot & 1U) * 4U + f);
    };
    __shared__ union Scratch {
        iu8::Fragment b[4][256];
        float partial[4][4][8][32];
    } scratch;
    __shared__ float scales[256];
    __shared__ iu8::Fragment a[tiles_m][L][4][16];
    __shared__ float steps[tiles_m][L][16];
    __shared__ unsigned inputs[tiles_m * 16U];

    #pragma unroll 1
    for (unsigned base = 0; base < count; base += tiles_m * 16U) {
        const unsigned live_m16 = (count - base + 15U) / 16U;
        if (tid < tiles_m * 16U) {
            const unsigned p = first + base + (base + tid < count ? tid : 0U);
            inputs[tid] = w.pairs.rows ? w.pairs.rows[p] : (w.pairs.pair_inputs ? p : 0U);
        }
        __syncthreads();

        // Each matrix owns four waves for gate/up. L16 producers fetch
        // half of each of two panels per wave, otherwise one full panel.
        const auto matrix_tid = [](unsigned id) { return M == 2 ? id % 128U : id; };
        const unsigned id = matrix_tid(local_tid());
        const std::size_t panel = (std::size_t{expert} * w.panels + blockIdx.x * waves * planes +
                                   id / (32U / planes)) * w.ksteps;
        const auto* tiles = w.tiles[matrix] + panel * Format::kTileBytes;
        const unsigned tile_lane = planes == 1 ? lane : (id / L % 2U) * Buckets + id % L;
        #pragma unroll
        for (unsigned plane = 0; plane < planes; ++plane) {
            float sum[tiles_m][2][8]{};
            const unsigned weight_lane = tile_lane + plane * L;
            auto next = Format::load(tiles, weight_lane);
            #pragma unroll 1
            for (unsigned step = 0; step < w.ksteps; ++step) {
                const auto words = next;
                #pragma unroll
                for (unsigned t = 0; t < tiles_m; ++t) {
                    if (t && t >= live_m16) break;
                    // Queue independent A loads before decoding B. L16
                    // has two fragments per producer, L2 only half a block.
                    constexpr unsigned chunks = L == 8 ? 2 : 1;
                    const unsigned writer = local_tid();
                    iu8::Fragment code[chunks];
                    float scale[chunks];
                    #pragma unroll
                    for (unsigned c = 0; c < chunks; ++c) {
                        const unsigned i = writer + c * 256U;
                        if (i >= 16U * L * 4U) continue;
                        const unsigned row = i / (4U * L), slot = i / 4U % L;
                        const unsigned g = step * Buckets + plane * L + slot;
                        const auto at = std::size_t{inputs[t * 16U + row]} * w.groups + g;
                        code[c] = reinterpret_cast<const iu8::Fragment*>(w.codes + at * rl::kGroup)[i % 4U];
                        if (i % 4U == 0U) scale[c] = w.steps[at];
                    }
                    if (t == 0U) {
                        const unsigned producer = local_tid();
                        const unsigned cell = weight_cell(producer % L, matrix_tid(producer) / L);
                        scales[cell] = Ops::widen(rl::half_bits(words.f)) * rl::kUnit;
                        scratch.b[0][cell] = decode_b_fragment<Format, Ops, 0>(words);
                        scratch.b[1][cell] = decode_b_fragment<Format, Ops, 1>(words);
                        scratch.b[2][cell] = decode_b_fragment<Format, Ops, 2>(words);
                        scratch.b[3][cell] = decode_b_fragment<Format, Ops, 3>(words);
                    }
                    #pragma unroll
                    for (unsigned c = 0; c < chunks; ++c) {
                        const unsigned i = writer + c * 256U;
                        if (i >= 16U * L * 4U) continue;
                        const unsigned row = i / (4U * L), slot = i / 4U % L;
                        a[t][slot][i % 4U][activation_row(row, slot, i % 4U)] = code[c];
                        if (i % 4U == 0U) steps[t][slot][row] = scale[c];
                    }
                    __syncthreads();
                    // Keep the panel load beyond A's VMEM drain so the
                    // current WMMA chain can overlap the next fetch.
                    if (t == 0U && step + 1U < w.ksteps)
                        next = Format::load(tiles + std::size_t{step + 1U} * Format::kTileBytes, weight_lane);

                    #pragma unroll
                    for (unsigned j = 0; j < 2; ++j) {
                        const unsigned consumer = local_tid();
                        const unsigned col = matrix_tid(consumer) / (32U * pairs_per_n) * 16U + consumer % 16U;
                        const unsigned k = consumer / 32U % pairs_per_n * 2U + j;
                        const unsigned slot = k, b = weight_cell(k, col);
                        // Unit float spacing throughout bias +/- 64*127*127.
                        iu8::Accumulator dot;
                        #pragma unroll
                        for (unsigned e = 0; e < 8; ++e) dot[e] = rl::kDotBias;
                        const auto read_a = [&](unsigned f) {
                            return a[t][slot][f][activation_row(consumer % 16U, slot, f)];
                        };
                        auto av = read_a(0), bv = scratch.b[0][b];
                        #pragma unroll
                        for (unsigned f = 1; f < 4; ++f) {
                            const auto an = read_a(f), bn = scratch.b[f][b];
                            dot = iu8::signed_k16(av, bv, dot);
                            av = an;
                            bv = bn;
                        }
                        dot = iu8::signed_k16(av, bv, dot);
                        auto& acc = sum[t][j];
                        #pragma unroll
                        for (unsigned e = 0; e < 8; ++e) {
                            const float d = __int_as_float(dot[e]) - rl::kDotBiasFloat;
                            const float s = scales[b] * steps[t][slot][2U * e + consumer / 16U % 2U];
                            acc[e] = fmaf(d, s, acc[e]);
                        }
                        // Consume each completed group before reusing the activation plane.
                        asm volatile("" : : "v"(acc[0]), "v"(acc[1]), "v"(acc[2]),
                                     "v"(acc[3]), "v"(acc[4]), "v"(acc[5]),
                                     "v"(acc[6]), "v"(acc[7]));
                    }
                }
                // The two activation tiles have disjoint storage. Drain both
                // before replacing B or reusing its storage for reduction.
                __syncthreads();
            }
            const unsigned out_tid = local_tid();
            const unsigned out_wave = out_tid / 32U, out_lane = out_tid % 32U;
            const unsigned col = matrix_tid(out_tid) / 32U / pairs_per_n * 16U + out_lane % 16U;
            // Recycle the 16 KiB B image as four mailboxes, one per odd wave.
            #pragma unroll
            for (unsigned t = 0; t < tiles_m; ++t)
                #pragma unroll
                for (unsigned e = 0; e < 8; ++e) sum[t][0][e] += sum[t][1][e];
            #pragma unroll
            for (unsigned stride = 1; stride < pairs_per_n; stride *= 2U) {
                if (out_wave % (2U * stride) == stride) {
                    #pragma unroll
                    for (unsigned t = 0; t < tiles_m; ++t)
                        #pragma unroll
                        for (unsigned e = 0; e < 8; ++e)
                            scratch.partial[out_wave / (2U * stride)][t][e][out_lane] = sum[t][0][e];
                }
                __syncthreads();
                if (out_wave % (2U * stride) == 0U) {
                    #pragma unroll
                    for (unsigned t = 0; t < tiles_m; ++t)
                        #pragma unroll
                        for (unsigned e = 0; e < 8; ++e)
                            sum[t][0][e] += scratch.partial[out_wave / (2U * stride)][t][e][out_lane];
                }
                __syncthreads();
            }
            if constexpr (planes == 2) {
                // Each L16 leader reloads its own slot across the two planes.
                __shared__ float left[M][tiles_m][8][32];
                // Both matrices traverse disjoint K ranges together. Finish
                // the 8+8 tree before either leader publishes its output.
                #pragma unroll
                for (unsigned t = 0; t < tiles_m; ++t)
                    #pragma unroll
                    for (unsigned e = 0; e < 8; ++e) {
                        if (out_wave % waves != 0U) continue;
                        if (plane == 0) left[matrix][t][e][out_lane] = sum[t][0][e];
                        else sum[t][0][e] = left[matrix][t][e][out_lane] + sum[t][0][e];
                    }
                if (plane == 0) continue;
            }
            // The up leaders publish their reduced FP32 values in the now
            // idle mailboxes. Gate leaders alone evaluate the shared epilogue.
            if constexpr (M == 2) {
                if (out_wave >= waves && out_wave % pairs_per_n == 0U) {
                    #pragma unroll
                    for (unsigned t = 0; t < tiles_m; ++t)
                        #pragma unroll
                        for (unsigned e = 0; e < 8; ++e)
                            scratch.partial[out_wave - waves][t][e][out_lane] = sum[t][0][e];
                }
                __syncthreads();
            }
            if ((M == 1 || out_wave < waves) && out_wave % pairs_per_n == 0U) {
                #pragma unroll
                for (unsigned t = 0; t < tiles_m; ++t) {
                    if (t >= live_m16) break;
                    if constexpr (M == 2) {
                        #pragma unroll
                        for (unsigned e = 0; e < 8; ++e)
                            sum[t][1][e] = scratch.partial[out_wave][t][e][out_lane];
                    }
                    store_half<Epilogue>(w.pairs, w.out, w.rows, first, base, count, 16U * t,
                                         out_lane / 16U, n0 + col, sum[t][0], sum[t][M - 1U]);
                }
            }
        }
        __syncthreads();
    }
}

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
    const int mode = wmma_tile_mode();
    static const bool pipeline = envcfg::flag("STRIX_ROT_LUT_WMMA_PIPELINE", false, EnvFlagMatch::exact);
    using Shape = typename Ops::Format::Shape;
    const unsigned expected = a.pairs.expected_pairs(s.experts);
    if constexpr (std::is_same_v<Shape, rl::Shape> || std::is_same_v<Shape, core::rot_lut275::Shape>) {
        constexpr unsigned span = 256U / Epilogue::kMatrices;
        const bool cooperative = Epilogue::kMatrices == 1 ? bm64_mode(mode) : mode == kBm64GateUpMode;
        if (cooperative && a.pairs.count) {
            const auto launch = [&]<unsigned L>() {
                const typename Runtime::Grid bm_grid(s.rows / (span / (L == 16U ? 8U : L)), a.pairs.groups);
                wmma_walk_bm64<Ops, Epilogue, L><<<bm_grid, 256U, 0, stream>>>(w);
                const auto status = Runtime::last_error();
                if (status != Runtime::success) return status;
                // Both grids read the same compact histogram. Reject whole
                // blocks before staging, with no CPU readback or CSR rewrite.
                constexpr unsigned lanes = L == 2U ? 2U : 4U;
                constexpr unsigned threads = lanes * 32U;
                const auto sparse = [&]<bool Pipeline>() {
                    wmma_walk_a8<Ops, Epilogue, Pipeline, lanes, 16U, threads, false,
                                 Epilogue::kMatrices == 2, true><<<grid, threads, 0, stream>>>(w);
                    return Runtime::last_error();
                };
                return pipeline ? sparse.template operator()<true>() : sparse.template operator()<false>();
            };
            if constexpr (Epilogue::kMatrices == 2) {
                if (s.lanes() == 16U && s.rows % 16U == 0U) return launch.template operator()<16U>();
            }
            if (s.lanes() == 4U && s.rows % (span / 4U) == 0U) return launch.template operator()<4U>();
            if (s.lanes() == 2U && s.rows % (span / 2U) == 0U) return launch.template operator()<2U>();
        }
    }
    const bool split_tiles = mode == 3 || (mode == 4 && rl::split_candidate(
        a.pairs.count != nullptr, expected, s.experts, s.lanes(), pipeline));
    const bool short_tiles = mode == 1 || bm64_mode(mode) || (mode == 2 && rl::prefer_m16(expected, s.experts)) ||
                             (mode == 4 && !split_tiles);
    const auto dispatch = [&]<bool Pipeline>() {
        if constexpr (Epilogue::kMatrices == 2 &&
                      (std::is_same_v<Shape, rl::Shape> || std::is_same_v<Shape, core::rot_lut275::Shape>)) {
            if (bm64_mode(mode) && s.lanes() >= 2U) {
                if (s.lanes() >= 4U)
                    wmma_walk_a8<Ops, Epilogue, Pipeline, 4U, 16U, kThreads, false, true><<<grid, kThreads, 0, stream>>>(w);
                else
                    wmma_walk_a8<Ops, Epilogue, Pipeline, 2U, 16U, 64U, false, true><<<grid, 64U, 0, stream>>>(w);
                return;
            }
        }
        if (short_tiles && s.lanes() >= 4U)
            wmma_walk_a8<Ops, Epilogue, Pipeline, 4U, 16U><<<grid, kThreads, 0, stream>>>(w);
        else if (short_tiles && s.lanes() == 2U)
            wmma_walk_a8<Ops, Epilogue, Pipeline, 2U, 16U><<<grid, 64U, 0, stream>>>(w);
        else if (s.lanes() >= 4U) wmma_walk_a8<Ops, Epilogue, Pipeline, 4U><<<grid, kThreads, 0, stream>>>(w);
        else if (s.lanes() == 2U) wmma_walk_a8<Ops, Epilogue, Pipeline, 2U><<<grid, kThreads, 0, stream>>>(w);
        else wmma_walk_a8<Ops, Epilogue, Pipeline, 1U><<<grid, kThreads, 0, stream>>>(w);
    };
    if (split_tiles && !pipeline && s.lanes() >= 4U && s.lanes() <= 16U)
        wmma_walk_a8<Ops, Epilogue, false, 4U, 32U, 2U * kThreads, true><<<grid, 2U * kThreads, 0, stream>>>(w);
    else if (split_tiles && !pipeline && s.lanes() == 2U)
        wmma_walk_a8<Ops, Epilogue, false, 2U, 32U, kThreads, true><<<grid, kThreads, 0, stream>>>(w);
    else if (pipeline) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
    return Runtime::last_error();
}

}  // namespace strix::hip_rot_lut325::wmma
