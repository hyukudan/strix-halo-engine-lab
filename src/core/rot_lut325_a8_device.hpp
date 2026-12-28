#pragma once

// Integer walk of RotLUT-3.25 (rot-lut325-h64-pair-a8g64-v1) for either
// backend. One input stage per row serves every expert and every matrix
// that reads the row. A weight tile is decoded once into signed level
// bytes and applied to each pair with 4-byte integer dots. The host
// statement is strix::core::rot_lut325::stage_a8 and gemv_a8.
#include "core/rot_lut325_device.hpp"

#include <type_traits>

namespace strix::core::rot_lut325::device {

using rot_lut325::kBurstTiles;
using rot_lut325::select_walk_burst;

struct StageA8 {
    const float* input;  // [rows, 64 * groups]
    std::int8_t* codes;  // [rows, 64 * groups]
    float* steps;        // [rows, groups]
    unsigned groups;
    const std::uint32_t* begins{};
    const std::uint32_t* count{};
};

__device__ __forceinline__ float finite_magnitude(float x) {
    const float m = fabsf(x);
    return m <= 3.4028234663852886e38F ? m : __int_as_float(0x7f800000);
}

template <class Ops, unsigned D>
__device__ __forceinline__ float peak_step(float peak) {
    return fmaxf(peak, Ops::template peer<D>(peak));
}

__device__ __forceinline__ std::int8_t a8_code(float x, float peak, float inv) {
    const float code = inv != 0.0F ? x * inv : (x / peak) * kCodeMax;
    return static_cast<std::int8_t>(__float2int_rn(fminf(kCodeMax, fmaxf(-kCodeMax, code))));
}

// Grid (groups / 4 rounded up, rows). One wave rotates and codes one group.
template <class Ops>
__device__ __forceinline__ void stage_a8_row(StageA8 s, unsigned row) {
    const unsigned g = blockIdx.x * kWaves + threadIdx.x / kLanes;
    if (g >= s.groups) return;
    const unsigned lane = threadIdx.x % kLanes;
    const std::size_t group = std::size_t{row} * s.groups + g, first = group * kGroup;
    const float lo = s.input[first + lane], hi = s.input[first + lane + 32];
    const float a = half_transform<Ops>(negative(lane) ? -lo : lo, lane);
    const float b = half_transform<Ops>(negative(lane + 32) ? -hi : hi, lane);
    const float u = (a + b) * 0.125F, v = (a - b) * 0.125F;
    float peak = fmaxf(finite_magnitude(u), finite_magnitude(v));
    peak = peak_step<Ops, 1>(peak);
    peak = peak_step<Ops, 2>(peak);
    peak = peak_step<Ops, 4>(peak);
    peak = peak_step<Ops, 8>(peak);
    peak = peak_step<Ops, 16>(peak);
    const bool finite = peak <= 3.4028234663852886e38F;
    const bool coded = finite && peak != 0.0F;
    const float inv = coded && peak >= 0x1p-119F ? kCodeMax / peak : 0.0F;
    s.codes[first + lane] = coded ? a8_code(u, peak, inv) : std::int8_t{0};
    s.codes[first + lane + 32] = coded ? a8_code(v, peak, inv) : std::int8_t{0};
    if (!lane) s.steps[group] = finite ? peak / kCodeMax : __int_as_float(0x7fc00000);
}

template <class Ops>
__global__ void stage_a8(StageA8 s) {
    if (s.count && blockIdx.y >= s.begins[*s.count]) return;
    stage_a8_row<Ops>(s, blockIdx.y);
}

// Expert-major pair lists in the layout of moe_core/compact_route_plan.hpp,
// or direct pairs. Pair p writes row p unless remapped by the caller.
struct Pairs {
    const std::uint32_t* count;    // null: direct. Group y is then pair y of expert experts[y].
    const std::uint32_t* experts;  // one per group
    const std::uint32_t* begins;   // count + 1 (unused when direct)
    const std::uint32_t* rows;     // input row of a pair. Null: the pair itself, or row zero
    const std::uint32_t* output_slots;
    __device__ unsigned destination(unsigned p) const { return output_slots ? output_slots[p] : p; }
    bool pair_inputs;              // with null rows: pair p reads input row p
};

struct WalkA8 {
    const std::uint8_t* tiles[2];
    const std::int8_t* codes;
    const float* steps;
    float* out;  // [pairs, rows]
    Pairs pairs;
    unsigned rows, experts, lane_shift, ksteps, panels, groups, burst;
};

struct Plain {
    static constexpr unsigned kMatrices = 1;
    __device__ static __forceinline__ float value(float a, float) { return a; }
};
// Gate and up of one pair in the same wave, then the family's activation.
template <class Act>
struct Gated {
    static constexpr unsigned kMatrices = 2;
    __device__ static __forceinline__ float value(float gate, float up) { return Act::apply(gate, up); }
};

struct TileWords {
    uint4 a;
    uint2 b;
    unsigned f;
};
template <class T>
__device__ __forceinline__ T load_ro(const T* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}
__device__ __forceinline__ TileWords load_words(const std::uint8_t* t, unsigned lane) {
    return {reinterpret_cast<const uint4*>(t)[lane], reinterpret_cast<const uint2*>(t + 16 * kLanes)[lane],
            reinterpret_cast<const std::uint16_t*>(t + kScaleOffset)[lane]};
}
__device__ __forceinline__ TileWords load_words_global(const std::uint8_t* t, unsigned lane) {
    return {load_ro(reinterpret_cast<const uint4*>(t) + lane),
            load_ro(reinterpret_cast<const uint2*>(t + 16 * kLanes) + lane),
            load_ro(reinterpret_cast<const std::uint16_t*>(t + kScaleOffset) + lane)};
}

// w[2p] and w[2p+1] hold positions 8p .. 8p+3 and 8p+4 .. 8p+7 of a half.
template <class Ops>
__device__ __forceinline__ void half_levels(unsigned a, unsigned b, unsigned c, unsigned* w) {
    const unsigned code[4]{a, b, c, fourth(a, b, c)};
    #pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        w[2 * p] = Ops::template levels<false>(code[p] & 0x0f0f0f0fU);
        w[2 * p + 1] = Ops::template levels<true>((code[p] >> 2U) & 0x0f0f0f0fU);
    }
}

struct K16Words {
    unsigned w[4];
};

// rot-lut325 as the walks read it: 16 + 8 code bytes and the field of a lane, six bits per pair.
struct Pair325 {
    using Shape = rot_lut325::Shape;
    using Words = TileWords;
    static constexpr unsigned kTileBytes = rot_lut325::kTileBytes;
    __device__ static __forceinline__ Words load(const std::uint8_t* t, unsigned lane) { return load_words(t, lane); }
    __device__ static __forceinline__ Words load_global(const std::uint8_t* t, unsigned lane) {
        return load_words_global(t, lane);
    }
    // FP32 products of one group for the live rows.
    template <class Ops, unsigned Rows>
    __device__ static __forceinline__ void group(const Ops& ops, float (&sum)[Rows], const Words& w, float scale,
                                                 const float4* v, unsigned lanes, unsigned stride, unsigned active) {
        half_group(ops, sum, w.a.x, w.a.y, w.a.z, scale, v, lanes, stride, active);
        half_group(ops, sum, w.a.w, w.b.x, w.b.y, scale, v + 8 * lanes, lanes, stride, active);
    }
    // The 64 signed level bytes of one group as sixteen words.
    template <class Ops>
    __device__ static __forceinline__ void levels(const Words& w, unsigned* level) {
        half_levels<Ops>(w.a.x, w.a.y, w.a.z, level);
        half_levels<Ops>(w.a.w, w.b.x, w.b.y, level + 8);
    }
    // Streaming dot of one group against four uint4 code vectors: decodes one word at a time without materializing
    // a 16-VGPR level array (exact same 16 dot4 accumulations as levels() + group_dot()).
    template <class Ops>
    __device__ static __forceinline__ int dot_half(unsigned a, unsigned b, unsigned c, const uint4& q0, const uint4& q1, int dot) {
        const unsigned d = fourth(a, b, c);
        dot = Ops::dot4(Ops::template levels<false>(a & 0x0f0f0f0fU), q0.x, dot);
        dot = Ops::dot4(Ops::template levels<true>((a >> 2U) & 0x0f0f0f0fU), q0.y, dot);
        dot = Ops::dot4(Ops::template levels<false>(b & 0x0f0f0f0fU), q0.z, dot);
        dot = Ops::dot4(Ops::template levels<true>((b >> 2U) & 0x0f0f0f0fU), q0.w, dot);
        dot = Ops::dot4(Ops::template levels<false>(c & 0x0f0f0f0fU), q1.x, dot);
        dot = Ops::dot4(Ops::template levels<true>((c >> 2U) & 0x0f0f0f0fU), q1.y, dot);
        dot = Ops::dot4(Ops::template levels<false>(d & 0x0f0f0f0fU), q1.z, dot);
        dot = Ops::dot4(Ops::template levels<true>((d >> 2U) & 0x0f0f0f0fU), q1.w, dot);
        return dot;
    }
    template <class Ops>
    __device__ static __forceinline__ int dot_group(const Words& w, const uint4 (&q)[4]) {
        int dot = dot_half<Ops>(w.a.x, w.a.y, w.a.z, q[0], q[1], 0);
        return dot_half<Ops>(w.a.w, w.b.x, w.b.y, q[2], q[3], dot);
    }
    // Sixteen signed level bytes (4 packed words) for K-subtile K16 in 0..3 (ascending column order).
    template <class Ops, unsigned K16>
    __device__ static __forceinline__ K16Words fragment(const Words& w, bool upper = false) {
        static_assert(K16 < 4U);
        unsigned c0 = 0U, c1 = 0U;
        if constexpr (K16 == 0U) {
            c0 = upper ? w.a.z : w.a.x;
            c1 = upper ? fourth(w.a.x, w.a.y, w.a.z) : w.a.y;
        } else if constexpr (K16 == 1U) {
            c0 = w.a.z;
            c1 = fourth(w.a.x, w.a.y, w.a.z);
        } else if constexpr (K16 == 2U) {
            c0 = upper ? w.b.y : w.a.w;
            c1 = upper ? fourth(w.a.w, w.b.x, w.b.y) : w.b.x;
        } else {
            c0 = w.b.y;
            c1 = fourth(w.a.w, w.b.x, w.b.y);
        }
        return {{Ops::template levels<false>(c0 & 0x0f0f0f0fU), Ops::template levels<true>((c0 >> 2U) & 0x0f0f0f0fU),
                 Ops::template levels<false>(c1 & 0x0f0f0f0fU), Ops::template levels<true>((c1 >> 2U) & 0x0f0f0f0fU)}};
    }
};

template <class Ops>
__device__ __forceinline__ int group_dot(const unsigned* w, const uint4* q) {
    int dot = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const uint4 a = load_ro(q + i);
        dot = Ops::dot4(w[4 * i], a.x, dot);
        dot = Ops::dot4(w[4 * i + 1], a.y, dot);
        dot = Ops::dot4(w[4 * i + 2], a.z, dot);
        dot = Ops::dot4(w[4 * i + 3], a.w, dot);
    }
    return dot;
}

#if defined(__HIP_DEVICE_COMPILE__)
#define STRIX_RLUT_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#else
#define STRIX_RLUT_SCHED_BARRIER() ((void)0)
#endif

// Grid (panels / (4 * burst) rounded up, groups). A wave owns `burst`
// consecutive panels of 32 / L output rows of one expert and walks them
// once per Chunk pairs, so the route lists and the input rows of a chunk
// are resolved once for several tiles. A value depends on its pair and
// output row only, so any Chunk, burst and grouping give the same bits.
// An expert outside the bank poisons its pairs without a weight read.
template <class Ops, class Epilogue, unsigned Chunk>
__global__ __launch_bounds__(kThreads) void walk_a8(WalkA8 w) {
    using Format = typename Ops::Format;
    constexpr unsigned kTileBytes = Format::kTileBytes;
    constexpr unsigned M = Epilogue::kMatrices;
    constexpr bool shared_panel = Chunk > 4U;
    const unsigned panel0 = shared_panel ? blockIdx.x : Ops::uniform_panel((blockIdx.x * kWaves + threadIdx.x / kLanes) * w.burst);
    const unsigned lanes = 1U << w.lane_shift;
    const unsigned lane = threadIdx.x % kLanes, within = lane & (lanes - 1);
    const unsigned group = blockIdx.y;
    // Uniform PDL barrier before any early exit or predecessor-written read (routes / staged A8 codes).
    if constexpr (requires { Ops::pdl_wait(); }) Ops::pdl_wait();
    if (panel0 >= w.panels) return;
    const unsigned panel1 = panel0 + w.burst < w.panels ? panel0 + w.burst : w.panels;
    unsigned first = group, count = 1;
    if (w.pairs.count) {
        if (group >= *w.pairs.count) return;
        first = w.pairs.begins[group];
        count = w.pairs.begins[group + 1] - first;
    }
    if constexpr (requires { Ops::kSparseOnly; })
        if (count >= Ops::kWidePairs && w.pairs.experts[group] < w.experts) return;
    // Stripe hot experts over independent blocks. Each pair still owns the
    // complete K reduction, including the tail of a partially filled tile.
    unsigned start = 0, step_pairs = Chunk;
    if constexpr (shared_panel) {
        // Only block-uniform exits are allowed before the panel barrier.
        start = blockIdx.z * kWaves * Chunk;
        if (start >= count) return;
        step_pairs = gridDim.z * kWaves * Chunk;
    }
    const unsigned expert = w.pairs.experts[group];
    const unsigned row0 = (panel0 << (5U - w.lane_shift)) + (lane >> w.lane_shift);
    const unsigned panel_rows = kLanes >> w.lane_shift;
    if (expert >= w.experts) {
        if (!within && !start && (!shared_panel || threadIdx.x < kLanes))
            for (unsigned p = first; p < first + count; ++p)
                for (unsigned panel = panel0, row = row0; panel < panel1; ++panel, row += panel_rows)
                    w.out[std::size_t{w.pairs.destination(p)} * w.rows + row] = __int_as_float(0x7fc00000);
        return;
    }
    const std::size_t stride = std::size_t{w.ksteps} * kTileBytes;
    std::size_t tile0 = (std::size_t{expert} * w.panels + panel0) * stride;
    if constexpr (shared_panel) {
        Ops::template stage_panel<M>(w.tiles, tile0, stride);
        tile0 = 0;
        start += threadIdx.x / kLanes * Chunk;
    }
    const std::size_t tile_end = tile0 + std::size_t{panel1 - panel0} * stride;
    #pragma unroll 1
    for (unsigned base = start; base < count; base += step_pairs) {
        unsigned input[Chunk];
        #pragma unroll
        for (unsigned c = 0; c < Chunk; ++c) {
            // A short chunk repeats its first pair and stores nothing for the repeat.
            const unsigned p = first + base + (base + c < count ? c : 0U);
            input[c] = w.pairs.rows ? w.pairs.rows[p] : (w.pairs.pair_inputs ? p : 0U);
        }
        std::size_t tile = tile0;
        const auto load_tile = [](const std::uint8_t* ptr, unsigned ln) {
            if constexpr (shared_panel) return Format::load(ptr, ln);
            else return Format::load_global(ptr, ln);
        };
        // Ahead=2 raw word prefetch: prime the first tile once per chunk and overlap each tile's decode + dot4
        // with the next tile's global loads across both ksteps and consecutive panels.
        typename Format::Words pref[M];
        #pragma unroll
        for (unsigned m = 0; m < M; ++m) pref[m] = load_tile(w.tiles[m] + tile, lane);
        #pragma unroll 1
        for (unsigned panel = panel0, row = row0; panel < panel1; ++panel, row += panel_rows) {
            float sum[M][Chunk]{};
            #pragma unroll 1
            for (unsigned step = 0; step < w.ksteps; ++step, tile += kTileBytes) {
                typename Format::Words cur[M];
                #pragma unroll
                for (unsigned m = 0; m < M; ++m) cur[m] = pref[m];
                const std::size_t fetch_tile = tile + kTileBytes < tile_end ? tile + kTileBytes : tile;
                #pragma unroll
                for (unsigned m = 0; m < M; ++m) pref[m] = load_tile(w.tiles[m] + fetch_tile, lane);
                const unsigned g = step * lanes + within;
                if constexpr (Chunk == 1U) {
                    // Single pair (decode hot path): load the 64-byte activation group once and stream-decode
                    // each matrix into dot4 without materializing level[M][16] (saves up to 32 VGPRs).
                    const std::size_t at = std::size_t{input[0]} * w.groups + g;
                    const auto* qp = reinterpret_cast<const uint4*>(w.codes + at * kGroup);
                    const uint4 q[4]{load_ro(qp), load_ro(qp + 1), load_ro(qp + 2), load_ro(qp + 3)};
                    const float x = load_ro(w.steps + at);
                    #pragma unroll
                    for (unsigned m = 0; m < M; ++m) {
                        const float sc = Ops::widen(half_bits(cur[m].f)) * kUnit;
                        const int dot = Format::template dot_group<Ops>(cur[m], q);
                        sum[m][0] = fmaf(static_cast<float>(dot), sc * x, sum[m][0]);
                        STRIX_RLUT_SCHED_BARRIER();
                    }
                } else {
                    // Multi-pair chunk: process one matrix at a time with a single 16-word level buffer and
                    // keep q loads serialized per c so Gated (M = 2) stays <= 96 VGPRs (full occ = 16).
                    #pragma unroll
                    for (unsigned m = 0; m < M; ++m) {
                        unsigned level[16];
                        Format::template levels<Ops>(cur[m], level);
                        const float sc = Ops::widen(half_bits(cur[m].f)) * kUnit;
                        // Keep wide CUDA accumulators statically indexed in registers.
                        if constexpr (Chunk > 4) {
                            #pragma unroll
                            for (unsigned c = 0; c < Chunk; ++c) {
                                const std::size_t at = std::size_t{input[c]} * w.groups + g;
                                const auto* q = reinterpret_cast<const uint4*>(w.codes + at * kGroup);
                                sum[m][c] = fmaf(static_cast<float>(group_dot<Ops>(level, q)), sc * load_ro(w.steps + at), sum[m][c]);
                            }
                        } else {
                            #pragma unroll 1
                            for (unsigned c = 0; c < Chunk; ++c) {
                                const std::size_t at = std::size_t{input[c]} * w.groups + g;
                                const auto* q = reinterpret_cast<const uint4*>(w.codes + at * kGroup);
                                sum[m][c] = fmaf(static_cast<float>(group_dot<Ops>(level, q)), sc * load_ro(w.steps + at), sum[m][c]);
                            }
                        }
                        STRIX_RLUT_SCHED_BARRIER();
                    }
                }
            }
            #pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                reduce<Ops, 1>(sum[m], lanes);
                reduce<Ops, 2>(sum[m], lanes);
                reduce<Ops, 4>(sum[m], lanes);
                reduce<Ops, 8>(sum[m], lanes);
                reduce<Ops, 16>(sum[m], lanes);
            }
            if (!within) {
                #pragma unroll
                for (unsigned c = 0; c < Chunk; ++c)
                    if (base + c < count)
                        w.out[std::size_t{w.pairs.destination(first + base + c)} * w.rows + row] = Epilogue::value(sum[0][c], sum[M - 1][c]);
            }
        }
    }
}

template <class Ops, class Runtime>
typename Runtime::Error launch_stage_a8(const StageA8Launch& a, typename Runtime::Stream stream) {
    if (!a.valid()) return Runtime::invalid;
    const unsigned groups = a.columns / kGroup;
    stage_a8<Ops><<<typename Runtime::Grid((groups + kWaves - 1) / kWaves, a.rows), kThreads, 0, stream>>>(
        StageA8{a.x.data(), a.codes.data(), a.steps.data(), groups, a.begins, a.count});
    return Runtime::last_error();
}

template <class Runtime>
unsigned runtime_cu_count() {
    if constexpr (requires { Runtime::multiprocessor_count(); }) return Runtime::multiprocessor_count();
    else return 0U;
}

// Chunk 1 for a step of a few rows, where almost every expert holds one
// pair. Chunk 4 for small grouped windows. Chunk 32 (kWmmaChunk) dispatches
// the bit-exact tiled integer WMMA walk when supported by Ops/Runtime,
// otherwise use the backend's register tile for dense lists or Chunk 4.
template <class Ops, class Runtime, class Epilogue>
typename Runtime::Error launch_walk_a8(const BasicWalkA8Launch<typename Ops::Format::Shape>& a, typename Runtime::Stream stream) {
    if (!a.valid(Epilogue::kMatrices)) return Runtime::invalid;
    if (a.chunk == kWmmaChunk) {
        if constexpr (requires { Ops::template launch_wmma_a8<Epilogue, Runtime>(a, stream); }) {
            if constexpr (requires { Runtime::has_wmma_iu8(); }) {
                if (Runtime::has_wmma_iu8()) return Ops::template launch_wmma_a8<Epilogue, Runtime>(a, stream);
            } else {
                return Ops::template launch_wmma_a8<Epilogue, Runtime>(a, stream);
            }
        }
    }
    const auto s = a.shape;
    const unsigned panels = s.rows / (kLanes / s.lanes());
    // Target up to kBurstTiles tiles per matrix per wave, trimmed when a smaller burst avoids a large tail bubble.
    const unsigned ksteps = s.groups() / s.lanes();
    const unsigned burst = select_walk_burst(panels, ksteps, a.pairs.groups, runtime_cu_count<Runtime>());
    const WalkA8 w{{a.tiles[0].data(), a.tiles[Epilogue::kMatrices - 1].data()}, a.codes.data(), a.steps.data(),
                   a.out.data(),
                   {a.pairs.count, a.pairs.experts, a.pairs.begins, a.pairs.rows, a.pairs.output_slots, a.pairs.pair_inputs},
                   s.rows, s.experts, static_cast<unsigned>(std::countr_zero(s.lanes())), ksteps,
                   panels, s.groups(), burst};
    const typename Runtime::Grid grid(1 + (panels - 1) / (kWaves * burst), a.pairs.groups);
    const auto dispatch_walk = [&](auto chunk_tag, typename Runtime::Grid g, std::size_t smem, const WalkA8& args) {
        constexpr unsigned C = decltype(chunk_tag)::value;
        if constexpr (requires { Runtime::launch_pdl(walk_a8<Ops, Epilogue, C>, g, kThreads, smem, stream, args); }) {
            return Runtime::launch_pdl(walk_a8<Ops, Epilogue, C>, g, kThreads, smem, stream, args);
        } else {
            walk_a8<Ops, Epilogue, C><<<g, kThreads, smem, stream>>>(args);
            return Runtime::last_error();
        }
    };
    if constexpr (requires { Ops::kWidePairs; }) {
        if (a.chunk == kWmmaChunk && a.pairs.count) {
            if constexpr (requires { Ops::template launch_imma<Epilogue>(w, grid, stream); }) {
                if (a.allow_imma && Ops::template supports_imma<Epilogue>(w))
                    return Ops::template launch_imma<Epilogue>(w, grid, stream);
            }
        }
        if (a.chunk == kWmmaChunk && a.pairs.count && a.pairs.pairs / a.pairs.groups >= Ops::kWidePairs) {
            const std::size_t bytes = std::size_t{ksteps} * Ops::Format::kTileBytes * Epilogue::kMatrices;
            // Bound shared memory per block. Larger K panels keep the scalar walk.
            if (bytes <= Ops::kPanelBytes) {
                auto wide_grid = grid;
                wide_grid.x = panels;
                auto wide = w;
                wide.burst = 1;
                const unsigned tiles = a.pairs.pairs / a.pairs.groups / Ops::kWidePairs;
                wide_grid.z = tiles < 8U ? tiles : 8U;
                return dispatch_walk(std::integral_constant<unsigned, Ops::kWidePairs>{}, wide_grid, bytes, wide);
            }
        }
    }
    if (a.chunk == 1) return dispatch_walk(std::integral_constant<unsigned, 1U>{}, grid, 0U, w);
    return dispatch_walk(std::integral_constant<unsigned, 4U>{}, grid, 0U, w);
}

template <class Ops, class Runtime>
typename Runtime::Error launch_combine_pairs(const CombineLaunch& a, typename Runtime::Stream stream) {
    if (!a.valid()) return Runtime::invalid;
    moe_core::rot_lut325::combine_pairs<Ops><<<typename Runtime::Grid(1 + (a.width - 1) / kThreads, a.rows), kThreads, 0,
                                               stream>>>(a.projected.data(), a.coefficients.data(), a.inverse,
                                                         a.out.data(), a.top_k, a.width, a.shared);
    return Runtime::last_error();
}

template <class Ops, class Runtime>
typename Runtime::Error launch_scatter_pairs(const ScatterPairsLaunch& a, typename Runtime::Stream stream) {
    if (!a.valid()) return Runtime::invalid;
    moe_core::rot_lut325::scatter_pairs<Ops><<<typename Runtime::Grid(1 + (a.width - 1) / kThreads, a.max_pairs), kThreads, 0,
                                               stream>>>(a.projected.data(), a.slots, a.group_count, a.begins,
                                                         a.out.data(), a.max_pairs, a.width);
    return Runtime::last_error();
}

}  // namespace strix::core::rot_lut325::device
