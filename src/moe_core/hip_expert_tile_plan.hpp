#pragma once

// HIP adapter: drive the grouped decode WMMA/whole-tile bodies with the shared
// moe_core::expert_tile_plan (expert asc, assignment asc, padded tiles). The
// plan is converted to the incumbent CompactOutput layout (count, experts,
// begins, rows, slots). For a tile height equal to the incumbent height the
// tile sequence, begins, rows and slots are identical to build_compact, so the
// projection bodies read the same operands in the same order: bit-exact.
// W4A4 has no gfx1151 block-scaled MMA; this path covers BF16-activation
// NVFP4/MXFP8 weights only.
// Docs: wave4/merge/moeport-SPEC.md

#include "moe_core/expert_tile_plan.hpp"
#include "strix/hip/arch.hpp"
#include "strix/hip_arch_caps.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__HIPCC__)
#include "moe_core/compact_route_plan.hpp"
#endif

namespace strix::moe_core::hip_expert_tiles {

namespace etp = ::strix::moe_core::expert_tile_plan;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HETP_HD __host__ __device__
#else
#define STRIX_HETP_HD
#endif

// Expert of an assignment, or `experts` when the route is skipped (failed row or
// out-of-range id), matching build_compact's expert_at exclusion.
STRIX_HETP_HD inline unsigned expert_at(const unsigned* ids, const unsigned* status, unsigned top_k,
                                        unsigned experts, unsigned a) {
    if (status && status[a / top_k] != 0U) return experts;
    return ids[a] < experts ? ids[a] : experts;
}

// Fill expert e's padded block of the shared plan, starting at tile index `live`
// (padded base live * tile). Same writes as etp::build_host for that expert.
STRIX_HETP_HD inline unsigned fill_expert(const unsigned* ids, const unsigned* status, unsigned assignments,
                                          unsigned top_k, unsigned experts, unsigned e, unsigned live, etp::Plan p,
                                          unsigned* tiles, unsigned* sorted) {
    const unsigned base = live * p.tile;
    unsigned n = 0U;
    for (unsigned a = 0; a < assignments; ++a)
        if (expert_at(ids, status, top_k, experts, a) == e) sorted[base + n++] = a;
    const unsigned count_tiles = (n + p.tile - 1U) / p.tile;
    for (unsigned t = 0; t < count_tiles; ++t) {
        tiles[live + t] = e;
        const unsigned end = base + (t + 1U) * p.tile;
        tiles[p.max_ctas + live + t] = end < base + n ? end : base + n;
    }
    return count_tiles;
}

STRIX_HETP_HD inline void clear(etp::Plan p, unsigned* tiles, unsigned* sorted) {
    for (unsigned i = 0; i < p.rows; ++i) sorted[i] = etp::kEmpty;
    for (unsigned t = 0; t < p.max_ctas; ++t) {
        tiles[t] = etp::kEmpty;
        tiles[p.max_ctas + t] = 0U;
    }
}

// Host builder with route status; equals etp::build_host when status is null.
inline void build_host(const unsigned* ids, const unsigned* status, unsigned rows, unsigned top_k,
                       unsigned experts, etp::Plan p, unsigned* tiles, unsigned* sorted) {
    clear(p, tiles, sorted);
    unsigned live = 0U;
    for (unsigned e = 0; e < experts; ++e)
        live += fill_expert(ids, status, rows * top_k, top_k, experts, e, live, p, tiles, sorted);
    tiles[2U * p.max_ctas] = live;
}

// Valid rows of tile t (padded start t * tile).
STRIX_HETP_HD inline unsigned tile_count(etp::Plan p, const unsigned* tiles, unsigned t) {
    return tiles[p.max_ctas + t] - t * p.tile;
}

// Incumbent CompactOutput words: count, experts[cap], begins[cap + 1], rows[A], slots[A] (global slot).
inline void to_compact_host(etp::Plan p, const unsigned* tiles, const unsigned* sorted, unsigned top_k,
                            unsigned* count, unsigned* experts, unsigned* begins, unsigned* rows,
                            unsigned* slots) {
    const unsigned live = tiles[2U * p.max_ctas];
    unsigned pairs = 0U;
    for (unsigned t = 0; t < live; ++t) {
        experts[t] = tiles[t];
        begins[t] = pairs;
        const unsigned n = tile_count(p, tiles, t);
        for (unsigned j = 0; j < n; ++j) {
            const unsigned a = sorted[t * p.tile + j];
            rows[pairs + j] = a / top_k;
            slots[pairs + j] = a;
        }
        pairs += n;
    }
    begins[live] = pairs;
    *count = live;
}

// LDS words of the legacy padded plan layout (kept for fits() admission stability).
constexpr unsigned shared_words(etp::Plan p) { return etp::tiles_len(p) + p.rows + p.max_ctas + 1U; }

namespace detail {

inline constexpr unsigned kMaxWaveHistWords = 2048U;

// Compile-pass wave width: 32 on RDNA3/3.5/4 (gfx1151), 64 on CDNA3/4 (gfx942/gfx950).
constexpr unsigned target_wave_width() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
    constexpr unsigned expected = STRIX_HIP_TARGET_WAVE_SIZE != 0
        ? static_cast<unsigned>(STRIX_HIP_TARGET_WAVE_SIZE)
        : ::strix::hip::arch::caps(::strix::hip::arch::kCompileTarget).wave_size;
    return (expected != 0U && expected == static_cast<unsigned>(__AMDGCN_WAVEFRONT_SIZE)) ? expected : 0U;
#elif defined(__HIP_DEVICE_COMPILE__) && STRIX_HIP_TARGET_WAVE_SIZE != 0
    return static_cast<unsigned>(STRIX_HIP_TARGET_WAVE_SIZE);
#else
    constexpr unsigned width = ::strix::hip::arch::caps(::strix::hip::arch::kCompileTarget).wave_size;
    return width != 0U ? width : 32U;
#endif
}

template<unsigned Threads, unsigned WaveWidth>
constexpr unsigned wave_count() {
    static_assert(Threads > 0U && WaveWidth > 0U);
    return (Threads + WaveWidth - 1U) / WaveWidth;
}

template<unsigned Experts, unsigned Threads, unsigned WaveWidth>
constexpr unsigned slice_count() {
    static_assert(Experts > 0U && Experts <= Threads && Threads <= 1024U);
    constexpr unsigned waves = wave_count<Threads, WaveWidth>();
    constexpr unsigned budget = kMaxWaveHistWords / Experts;
    constexpr unsigned capped = budget > 0U ? budget : 1U;
    return waves < capped ? waves : capped;
}

struct SliceBounds {
    unsigned begin;
    unsigned end;
};

STRIX_HETP_HD constexpr SliceBounds slice_bounds(unsigned assignments, unsigned slices, unsigned slice) {
    const unsigned q = assignments / slices;
    const unsigned rem = assignments % slices;
    const unsigned begin = slice * q + (slice < rem ? slice : rem);
    const unsigned len = q + (slice < rem ? 1U : 0U);
    return {begin, begin + len};
}

STRIX_HETP_HD constexpr unsigned wave_stride(unsigned threads, unsigned wave_width, unsigned wave) {
    const unsigned base = wave * wave_width;
    const unsigned rem = threads - base;
    return rem < wave_width ? rem : wave_width;
}

STRIX_HETP_HD constexpr unsigned expert_tiles(unsigned count, unsigned tile) {
    return (count == 0U || tile == 0U) ? 0U : 1U + (count - 1U) / tile;
}

#if defined(__HIPCC__)
template<unsigned WaveWidth>
using WaveMask = std::conditional_t<WaveWidth == 64U, unsigned long long, unsigned>;

__device__ __forceinline__ void wave_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#endif
}

template<unsigned WaveWidth>
__device__ __forceinline__ WaveMask<WaveWidth> wave_ballot(bool active) {
    return static_cast<WaveMask<WaveWidth>>(__ballot(active));
}

template<unsigned WaveWidth>
__device__ __forceinline__ unsigned wave_ctz(WaveMask<WaveWidth> mask) {
    if constexpr (WaveWidth == 64U) {
        return static_cast<unsigned>(__builtin_ctzll(mask));
    } else {
        return static_cast<unsigned>(__builtin_ctz(mask));
    }
}

template<unsigned WaveWidth>
__device__ __forceinline__ unsigned wave_popc(WaveMask<WaveWidth> mask) {
    if constexpr (WaveWidth == 64U) {
        return static_cast<unsigned>(__popcll(mask));
    } else {
        return static_cast<unsigned>(__popc(mask));
    }
}

template<unsigned WaveWidth>
__device__ __forceinline__ unsigned wave_popc_below(WaveMask<WaveWidth> mask, unsigned lane) {
    if constexpr (WaveWidth == 64U) {
        return static_cast<unsigned>(__popcll(mask & ((1ULL << lane) - 1ULL)));
    } else {
        return static_cast<unsigned>(__popc(mask & ((1U << lane) - 1U)));
    }
}

template<unsigned WaveWidth>
__device__ __forceinline__ unsigned wave_shuffle(unsigned value, unsigned src_lane) {
    return static_cast<unsigned>(
        __shfl(static_cast<int>(value), static_cast<int>(src_lane), static_cast<int>(WaveWidth)));
}

template<unsigned WaveWidth, unsigned Threads>
__device__ __forceinline__ unsigned wave_inclusive_scan(unsigned x, unsigned lane) {
    static_assert(WaveWidth == 32U || WaveWidth == 64U);
#if defined(__HIP_DEVICE_COMPILE__) && STRIX_HAS_DPP_ROW
    if constexpr (WaveWidth == 32U && (Threads % 32U) == 0U) {
        if (__builtin_amdgcn_wavefrontsize() == 32) {
            x += static_cast<unsigned>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xf, 0xf, false));
            x += static_cast<unsigned>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xf, 0xf, false));
            x += static_cast<unsigned>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xf, 0xf, false));
            x += static_cast<unsigned>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xf, 0xf, false));
            const unsigned row0 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(x), 15));
            return (lane & 16U) ? x + row0 : x;
        }
    }
#endif
#pragma unroll
    for (unsigned d = 1U; d < WaveWidth; d <<= 1U) {
        const unsigned y = static_cast<unsigned>(__shfl_up(static_cast<int>(x), d, static_cast<int>(WaveWidth)));
        if (lane >= d) x += y;
    }
    return x;
}
#endif

}  // namespace detail

// Host-executable CTA model of build_compact_from_plan's 3-phase wave-parallel
// algorithm (wave-sliced histogram, two-level wave/LDS inclusive prefix scan,
// parallel tile publish, and wave-ballot ordered scatter) for both wave32
// (gfx1151) and wave64 (gfx950) equivalence verification.
template<unsigned Experts, unsigned Threads, unsigned WaveWidth>
inline void build_compact_from_plan_host(const unsigned* ids, const unsigned* status, unsigned assignments,
                                         unsigned top_k, unsigned tile, bool local_slots, unsigned* out_count,
                                         unsigned* out_experts, unsigned* out_begins, unsigned* out_rows,
                                         unsigned* out_slots, unsigned* out_inverse) {
    static_assert(Experts > 0U && Experts <= Threads && Threads <= 1024U);
    static_assert(WaveWidth == 32U || WaveWidth == 64U);
    constexpr unsigned kWaves = detail::wave_count<Threads, WaveWidth>();
    constexpr unsigned kSlices = detail::slice_count<Experts, Threads, WaveWidth>();
    using Mask = std::conditional_t<WaveWidth == 64U, std::uint64_t, std::uint32_t>;

    std::array<std::array<unsigned, Experts>, kSlices> wave_hist{};
    std::array<unsigned, kWaves> wave_pairs{};
    std::array<unsigned, kWaves> wave_tiles{};

    // Phase 1: per-wave zero + parallel histogram over contiguous assignment slices.
    for (unsigned wave = 0U; wave < kSlices; ++wave) {
        const unsigned stride = detail::wave_stride(Threads, WaveWidth, wave);
        const auto bounds = detail::slice_bounds(assignments, kSlices, wave);
        for (unsigned lane = stride; lane-- > 0U;) {
            for (unsigned a = bounds.begin + lane; a < bounds.end; a += stride) {
                const unsigned e = expert_at(ids, status, top_k, Experts, a);
                if (e < Experts) wave_hist[wave][e] += 1U;
            }
        }
    }

    // Phase 2a: per-expert slice prefix + intra-wave inclusive scan for pairs & tiles.
    std::array<unsigned, Threads> count_reg{};
    std::array<unsigned, Threads> tiles_reg{};
    std::array<unsigned, Threads> pairs_inc{};
    std::array<unsigned, Threads> tiles_inc{};
    for (unsigned tid = 0U; tid < Threads; ++tid) {
        unsigned count = 0U;
        if (tid < Experts) {
            for (unsigned s = 0U; s < kSlices; ++s) {
                const unsigned c = wave_hist[s][tid];
                wave_hist[s][tid] = count;
                count += c;
            }
        }
        count_reg[tid] = count;
        tiles_reg[tid] = detail::expert_tiles(count, tile);
    }
    for (unsigned wave = 0U; wave < kWaves; ++wave) {
        const unsigned base = wave * WaveWidth;
        const unsigned stride = detail::wave_stride(Threads, WaveWidth, wave);
        std::array<unsigned, WaveWidth> p_lane{};
        std::array<unsigned, WaveWidth> t_lane{};
        for (unsigned lane = 0U; lane < stride; ++lane) {
            p_lane[lane] = count_reg[base + lane];
            t_lane[lane] = tiles_reg[base + lane];
        }
        for (unsigned d = 1U; d < WaveWidth; d <<= 1U) {
            const auto p_prev = p_lane;
            const auto t_prev = t_lane;
            for (unsigned lane = d; lane < stride; ++lane) {
                p_lane[lane] += p_prev[lane - d];
                t_lane[lane] += t_prev[lane - d];
            }
        }
        for (unsigned lane = 0U; lane < stride; ++lane) {
            pairs_inc[base + lane] = p_lane[lane];
            tiles_inc[base + lane] = t_lane[lane];
        }
        wave_pairs[wave] = p_lane[stride - 1U];
        wave_tiles[wave] = t_lane[stride - 1U];
    }

    // Phase 2b: inter-wave prefix sum, globalize wave_hist offsets, and publish tile metadata.
    for (unsigned tid = 0U; tid < Threads; ++tid) {
        const unsigned wave = tid / WaveWidth;
        for (unsigned w = 0U; w < wave; ++w) {
            pairs_inc[tid] += wave_pairs[w];
            tiles_inc[tid] += wave_tiles[w];
        }
        const unsigned first_pair = pairs_inc[tid] - count_reg[tid];
        const unsigned first_tile = tiles_inc[tid] - tiles_reg[tid];
        if (tid < Experts) {
            for (unsigned s = 0U; s < kSlices; ++s) {
                wave_hist[s][tid] += first_pair;
            }
            for (unsigned t = 0U; t < tiles_reg[tid]; ++t) {
                out_experts[first_tile + t] = tid;
                out_begins[first_tile + t] = first_pair + t * tile;
            }
        }
        if (tid == Threads - 1U) {
            *out_count = tiles_inc[tid];
            out_begins[tiles_inc[tid]] = pairs_inc[tid];
        }
    }

    // Phase 3: wave-ordered stable scatter (ascending assignment index within every expert).
    for (unsigned wave = 0U; wave < kSlices; ++wave) {
        const unsigned stride = detail::wave_stride(Threads, WaveWidth, wave);
        const auto bounds = detail::slice_bounds(assignments, kSlices, wave);
        for (unsigned base = bounds.begin; base < bounds.end; base += stride) {
            std::array<unsigned, WaveWidth> lane_a{};
            std::array<unsigned, WaveWidth> lane_e{};
            std::array<bool, WaveWidth> lane_valid{};
            Mask active = 0U;
            for (unsigned lane = 0U; lane < stride; ++lane) {
                const unsigned a = base + lane;
                const bool in_slice = a < bounds.end;
                const unsigned e = in_slice ? expert_at(ids, status, top_k, Experts, a) : Experts;
                const bool valid = in_slice && e < Experts;
                lane_a[lane] = a;
                lane_e[lane] = e;
                lane_valid[lane] = valid;
                if (valid) active |= (Mask{1} << lane);
            }
            while (active != Mask{0}) {
                const unsigned leader = static_cast<unsigned>(std::countr_zero(active));
                const unsigned leader_e = lane_e[leader];
                Mask peers = 0U;
                for (unsigned lane = 0U; lane < stride; ++lane) {
                    if (lane_valid[lane] && lane_e[lane] == leader_e) peers |= (Mask{1} << lane);
                }
                peers &= active;
                const unsigned prefix = wave_hist[wave][leader_e];
                wave_hist[wave][leader_e] = prefix + static_cast<unsigned>(std::popcount(peers));
                for (unsigned lane = 0U; lane < stride; ++lane) {
                    if (lane_valid[lane] && lane_e[lane] == leader_e) {
                        const Mask below = peers & ((Mask{1} << lane) - Mask{1});
                        const unsigned pos = prefix + static_cast<unsigned>(std::popcount(below));
                        const unsigned a = lane_a[lane];
                        out_rows[pos] = a / top_k;
                        if (out_slots) out_slots[pos] = local_slots ? a % top_k : a;
                        if (out_inverse) out_inverse[a] = pos;
                    }
                }
                active &= ~peers;
            }
        }
    }
}

#if defined(__HIPCC__)
// Thin plan-build kernel: one CTA counts routes in parallel wave slices, computes
// exact ordered expert/tile prefixes via wave + LDS scan, publishes tile metadata
// in parallel, and scatters assignments in ascending slot order per expert.
// Threads >= Experts. Uses compact static LDS only (no dynamic LDS or extra global scratch).
template<unsigned Experts, unsigned Threads>
__global__ __launch_bounds__(Threads) void build_compact_from_plan(expert_batch_decode::CompactRoutes r,
                                                                  expert_batch_decode::CompactOutput out,
                                                                  etp::Plan p) {
    static_assert(Experts > 0U && Experts <= Threads && Threads <= 1024U);
    constexpr unsigned kWaveWidth = detail::target_wave_width();
    static_assert(kWaveWidth == 32U || kWaveWidth == 64U);
    constexpr unsigned kWaves = detail::wave_count<Threads, kWaveWidth>();
    constexpr unsigned kSlices = detail::slice_count<Experts, Threads, kWaveWidth>();

    __shared__ unsigned wave_hist[kSlices][Experts];
    __shared__ unsigned wave_pairs[kWaves];
    __shared__ unsigned wave_tiles[kWaves];

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid / kWaveWidth;
    const unsigned lane = tid % kWaveWidth;

    // Phase 1: per-wave zero + parallel histogram over contiguous assignment slices.
    if (wave < kSlices) {
        const unsigned stride = detail::wave_stride(Threads, kWaveWidth, wave);
        for (unsigned e = lane; e < Experts; e += stride) {
            wave_hist[wave][e] = 0U;
        }
        detail::wave_fence();
        const auto bounds = detail::slice_bounds(r.assignments, kSlices, wave);
        for (unsigned a = bounds.begin + lane; a < bounds.end; a += stride) {
            const unsigned e = expert_at(r.ids, r.status, r.top_k, Experts, a);
            if (e < Experts) atomicAdd(&wave_hist[wave][e], 1U);
        }
    }
    __syncthreads();

    // Phase 2a: per-expert slice prefix + intra-wave inclusive scan for pairs & tiles.
    unsigned count = 0U;
    if (tid < Experts) {
        for (unsigned s = 0U; s < kSlices; ++s) {
            const unsigned c = wave_hist[s][tid];
            wave_hist[s][tid] = count;
            count += c;
        }
    }
    const unsigned tiles = detail::expert_tiles(count, p.tile);
    unsigned pairs_inc = detail::wave_inclusive_scan<kWaveWidth, Threads>(count, lane);
    unsigned tiles_inc = detail::wave_inclusive_scan<kWaveWidth, Threads>(tiles, lane);
    if (lane == kWaveWidth - 1U || tid == Threads - 1U) {
        wave_pairs[wave] = pairs_inc;
        wave_tiles[wave] = tiles_inc;
    }
    __syncthreads();

    // Phase 2b: inter-wave prefix sum, globalize wave_hist offsets, and publish tile metadata.
    for (unsigned w = 0U; w < wave; ++w) {
        pairs_inc += wave_pairs[w];
        tiles_inc += wave_tiles[w];
    }
    const unsigned first_pair = pairs_inc - count;
    const unsigned first_tile = tiles_inc - tiles;
    if (tid < Experts) {
        for (unsigned s = 0U; s < kSlices; ++s) {
            wave_hist[s][tid] += first_pair;
        }
        for (unsigned t = 0U; t < tiles; ++t) {
            out.experts[first_tile + t] = tid;
            out.begins[first_tile + t] = first_pair + t * p.tile;
        }
    }
    if (tid == Threads - 1U) {
        *out.count = tiles_inc;
        out.begins[tiles_inc] = pairs_inc;
    }
    __syncthreads();

    // Phase 3: wave-ordered stable scatter (ascending assignment index within every expert).
    if (wave < kSlices) {
        const unsigned stride = detail::wave_stride(Threads, kWaveWidth, wave);
        const auto bounds = detail::slice_bounds(r.assignments, kSlices, wave);
        for (unsigned base = bounds.begin; base < bounds.end; base += stride) {
            const unsigned a = base + lane;
            const bool in_slice = a < bounds.end;
            const unsigned e = in_slice ? expert_at(r.ids, r.status, r.top_k, Experts, a) : Experts;
            const bool valid = in_slice && e < Experts;
            detail::WaveMask<kWaveWidth> active = detail::wave_ballot<kWaveWidth>(valid);
            while (active != detail::WaveMask<kWaveWidth>{0}) {
                const unsigned leader = detail::wave_ctz<kWaveWidth>(active);
                const unsigned leader_e = detail::wave_shuffle<kWaveWidth>(e, leader);
                const detail::WaveMask<kWaveWidth> peers =
                    detail::wave_ballot<kWaveWidth>(valid && e == leader_e) & active;
                unsigned prefix = 0U;
                if (lane == leader) {
                    prefix = wave_hist[wave][leader_e];
                    wave_hist[wave][leader_e] = prefix + detail::wave_popc<kWaveWidth>(peers);
                }
                prefix = detail::wave_shuffle<kWaveWidth>(prefix, leader);
                if (valid && e == leader_e) {
                    const unsigned pos = prefix + detail::wave_popc_below<kWaveWidth>(peers, lane);
                    out.rows[pos] = a / r.top_k;
                    if (out.slots) out.slots[pos] = out.local_slots ? a % r.top_k : a;
                    if (out.inverse) out.inverse[a] = pos;
                }
                active &= ~peers;
            }
            if (base + stride < bounds.end) detail::wave_fence();
        }
    }
}

inline bool selected() {
    static const bool enabled = envcfg::flag("STRIX_MOE_HIP_EXPERT_TILE_PLAN", false, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr std::size_t kMaxSharedBytes = 48U * 1024U;

// Same routes/output contract as expert_batch_decode::enqueue_compact. Returns false
// when the plan does not fit LDS (caller keeps the incumbent planner).
template<unsigned Experts>
inline bool fits(unsigned rows, unsigned top_k, unsigned height) {
    const auto p = etp::plan_for(rows, top_k, Experts, height);
    return height != 0U && std::size_t{shared_words(p)} * sizeof(unsigned) <= kMaxSharedBytes;
}

template<unsigned Experts, unsigned Threads = (Experts + 31U) / 32U * 32U>
inline auto enqueue(expert_batch_decode::CompactRoutes routes, expert_batch_decode::CompactOutput output, unsigned rows,
                    device_plan::detail::Stream stream) {
    const auto p = etp::plan_for(rows, routes.top_k, Experts, output.tile_rows);
    build_compact_from_plan<Experts, Threads><<<1U, Threads, 0U, stream>>>(routes, output, p);
    return device_plan::detail::launch_error();
}
#endif

#undef STRIX_HETP_HD

}  // namespace strix::moe_core::hip_expert_tiles
