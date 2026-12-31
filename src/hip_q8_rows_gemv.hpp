#pragma once

#include "core/lowprec_hip/iu8_wmma.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/levers.hpp"
#include "strix/hip_dense_trellis.hpp"
#include "strix/compact_prefill_storage.hpp"

// T-row Q8_0 projections for known-prefix windows (T = 1..8) and prompt
// windows (T = 16, 32, 64; see project_wide_rows_kernel).
//
// Exact path: every row reproduces the wave8 virtual256 single-row arithmetic.
// Lane l owns leaves 8l..8l+7 of each 256-wide chunk (eight ascending FMA
// chains), then the lane tree (16, 8, 4, 2, 1) and the leaf tree (4, 2, 1);
// every addition keeps its lower/upper operands. A wave decodes the Q8 blocks
// of Outs outputs once and applies them to all rows. The tree runs as a
// reduce-scatter: each exchange halves the values a lane carries, so all
// Outs x Rows trees cost about two full exchanges instead of five.
//
// Activations: for large T >= 4 projections whose rows fit kStageBytes they are
// staged in LDS once per (persistent) block; otherwise each lane loads its
// leaves directly (they stay cache-resident). Weights are prefetched two
// 256-column chunks ahead.
//
// Dense A8 path (numerical profile dense-a8-v1, different numerics): see
// launch_dense_a8; every row count shares one per-row contract.
//
// T may be any count up to 8 (3/5/6/7 pad the tree to a power of two), or a
// multiple of the wide batch (16, 32, 64) above 8.
//
// Q6P32: when every segment's Q8_0 tensor has a registered Q6P32 copy (see
// strix/q6p_registry.hpp), the rows <= 8 kernels (exact and dense A8) read that copy
// instead. It decodes the same int8 codes and scales, so the arithmetic and the
// output bits are unchanged.
// A Site supplies Input (uint16_t BF16 or float), rows, input[] (or
// row_input(r)), segments, width, outputs, the coefficient/fma/add arithmetic of
// its R1 kernel and store(out, row, value); it may override outs, sub, prefetch,
// short_k_q8 (the direct K=512 schedule, default on), dense_a8_outs,
// dense_a8_width (an exact fixed-width contract), and a8_family
// (the dense A8 scratch family). The including
// translation unit owns the arithmetic flags (the dense A8 kernels disable contraction
// themselves and use explicit FMAs and round-to-nearest divisions).

#include <hip/hip_fp16.h>
#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include "strix/hip/legacy_launch.hpp"
#include "strix/decode_projection_group.hpp"
#include "strix/env_flags.hpp"
#include "strix/core/pack_residency.hpp"
#include "strix/core/q8_grouped_rows.hpp"
#include "strix/core/q8_lane_policy.hpp"
#include "strix/projection_role_policy.hpp"
#include "strix/prompt_tail_plan.hpp"
#include "core/gemv_rows.hpp"
#include "core/lowprec_hip/q8_a8_geometry.hpp"
#include "core/lowprec_hip/q8_wmma_operand.hpp"
#if defined(STRIX_Q8_ROWS_ROT_LUT)
#include "core/lowprec_hip/iu4r_row_dot.hpp"
#include "strix/hip_rot_lut_binding.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <span>
#include <vector>

#include "hip_q6p_weights.hpp"
#include "hip/weight/ggml_sources.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/decode_head_rows.hpp"
#include "strix/hip_gsq_a8_groups.hpp"
#include "moe_core/dense_a8_small_layout.hpp"
#include "strix/known_window_cohort.hpp"
#include "core/iu4_onfly.hpp"
#include "core/iu4_plan.hpp"
#include "core/lowprec_hip/iu4r_rotate.hpp"
#include "core/w4a16.hpp"
#include "strix/onfly_i4.hpp"

namespace strix {
// Launches that drop the AQL barrier bit for kernels proven independent of the one queued
// just before them (default on; STRIX_ANYORDER=0 keeps every launch barrier-ordered).
inline bool strix_any_order_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_ANYORDER", true);
    return enabled;
}
}  // namespace strix

namespace strix::q8_rows {

constexpr unsigned kWaves = 8U, kThreads = 32U * kWaves, kMaxSegments = 5U;
constexpr std::uint32_t kStageBytes = 48U * 1024U, kLdsBytes = 64U * 1024U;

// Output index -> weight matrix and its row; segments share one input width.
struct Segments {
    const unsigned char* weights[kMaxSegments];
    std::uint32_t first[kMaxSegments + 1U];
    unsigned count;
    // ggml type per segment; 0 = Q8_0 (every incumbent site). Other types: dense A8 GSQ form only.
    std::uint32_t types[kMaxSegments];
};

inline Segments segments(std::initializer_list<std::pair<const void*, std::uint32_t>> parts) {
    Segments result{};
    for (const auto& [weights, outputs] : parts) {
        result.weights[result.count] = static_cast<const unsigned char*>(weights);
        result.first[result.count + 1U] = result.first[result.count] + outputs;
        ++result.count;
    }
    return result;
}

// Measured defaults: two outputs per wave; direct T <= 2 takes four (FP32) or
// one output with a one-chunk prefetch (BF16).
template <class Site, bool Staged> constexpr bool narrow_bf16() {
    return !Staged && Site::rows <= 2U && sizeof(typename Site::Input) == 2U;
}
template <class Site, bool Staged> constexpr unsigned outs_of() {
    if constexpr (requires { Site::outs; }) return Site::outs;
    else if constexpr (narrow_bf16<Site, Staged>()) return 1U;
    else return !Staged && Site::rows <= 2U ? 4U : 2U;
}
#ifndef STRIX_Q8_ROWS_PREFETCH
#define STRIX_Q8_ROWS_PREFETCH 2U
#endif
template <class Site, bool Staged> constexpr unsigned prefetch_of() {
    if constexpr (requires { Site::prefetch; }) return Site::prefetch;
    else return narrow_bf16<Site, Staged>() ? 1U : STRIX_Q8_ROWS_PREFETCH;
}
constexpr unsigned log2u(unsigned v) { return v <= 1U ? 0U : 1U + log2u(v / 2U); }
// Trees reduce a power-of-two number of (output, row) pairs; spare pairs stay zero.
constexpr unsigned pow2u(unsigned v) { return v <= 1U ? 1U : 2U * pow2u((v + 1U) / 2U); }

__device__ __forceinline__ const unsigned char* segment_row(const Segments& s, std::uint32_t out, std::uint32_t width,
    unsigned& m, std::uint32_t& row) {
    ::strix::decode::locate(s.first, s.count, out, m, row);  // decode step plan: projection group index
    return s.weights[m] + static_cast<std::uint64_t>(row) * (width / 32U) * 34U;
}
template <unsigned Outs>
__device__ __forceinline__ void group_rows(const Segments& s, std::uint32_t g, std::uint32_t outputs, std::uint32_t width,
    const unsigned char* (&w)[Outs]) {
#pragma unroll
    for (unsigned o = 0; o < Outs; ++o) {
        unsigned m; std::uint32_t row;
        w[o] = segment_row(s, min(g * Outs + o, outputs - 1U), width, m, row);
    }
}

// Lane ^ D: shared exact exchange for distance 16; retain the existing row-local DPP.
template <unsigned D> __device__ __forceinline__ float lane_xor(float v) {
    if constexpr (D == 16U) return strix::hip_wave32_dpp::xor32<16U>(v);
    else return __int_as_float(STRIX_HIP_MOV_DPP_ROW_SHARE_XMASK(__float_as_int(v), 0x160 | static_cast<int>(D), 0xf, 0xf, false));
}

// v holds pairs x leaves values (index pair * L + leaf). Lane steps 16..1 split the
// highest remaining index bit (lower lane keeps the lower half); leaf stages then
// pair leaf i with i + L/2, ... either across the lanes that split that bit or in
// registers. Result: v[0] on lanes with lane % (32 >> log2(pairs)) == 0, for pair
// lane >> (5 - log2(pairs)).
template <class Tree, unsigned N, unsigned Step = 0U, unsigned Count = N>
__device__ __forceinline__ void scatter(float (&v)[N], unsigned lane) {
    if constexpr (Step < 5U) {
        constexpr unsigned D = 16U >> Step;
        if constexpr (Count > 1U) {
            constexpr unsigned H = Count / 2U;
            const bool upper = (lane & D) != 0U;
#pragma unroll
            for (unsigned j = 0; j < H; ++j) {
                const float low = lane_xor<D>(v[j]), high = lane_xor<D>(v[j + H]);
                v[j] = Tree::add(upper ? high : v[j], upper ? v[j + H] : low);
            }
        } else v[0] = Tree::add(v[0], lane_xor<D>(v[0]));
        scatter<Tree, N, Step + 1U, (Count > 1U ? Count / 2U : 1U)>(v, lane);
    }
}
template <class Tree, unsigned N, unsigned L, unsigned Bit = log2u(L)>
__device__ __forceinline__ void leaves(float (&v)[N]) {
    if constexpr (Bit > 0U) {
        constexpr unsigned b = Bit - 1U, pairs_bits = log2u(N / L), total = pairs_bits + log2u(L);
        constexpr unsigned kept_bits = total > 5U ? total - 5U : 0U, step = pairs_bits + (log2u(L) - 1U - b);
        if constexpr (b >= kept_bits) {
            constexpr unsigned D = 16U >> step;
#pragma unroll
            for (unsigned j = 0; j < (1U << kept_bits); ++j) v[j] = Tree::add(v[j], lane_xor<D>(v[j]));
        } else {
#pragma unroll
            for (unsigned j = 0; j < (1U << kept_bits); ++j)
                if (!(j & (1U << b))) v[j] = Tree::add(v[j], v[j + (1U << b)]);
        }
        leaves<Tree, N, L, b>(v);
    }
}
template <class Tree, unsigned N, unsigned L>
__device__ __forceinline__ void reduce(float (&v)[N], unsigned lane) {
    static_assert(N / L <= 32U && (N & (N - 1U)) == 0U);
    scatter<Tree, N>(v, lane);
    leaves<Tree, N, L>(v);
}
// Reduction of the wide (Rows > 8) kernels: the same reduce-scatter and leaf tree, every
// addition with the same operands in the same order. Only the data movement differs: the
// distance-16 exchange is one VALU v_permlanex16_b32 (lane L reads lane L ^ 16) instead of
// a ds_bpermute through LDS, and the two halves of a step are exec-masked blocks of adds
// instead of per-element selects of operands.
template <unsigned D> __device__ __forceinline__ float lane_xor_wide(float v) {
    if constexpr (D == 16U)
        return __uint_as_float(STRIX_HIP_EXCHANGE16(__float_as_uint(v), __float_as_uint(v), false, false));
    else return lane_xor<D>(v);
}
template <class Tree, unsigned N, unsigned Step = 0U, unsigned Count = N>
__device__ __forceinline__ void scatter_wide(float (&v)[N], unsigned lane) {
    if constexpr (Step < 5U) {
        constexpr unsigned D = 16U >> Step;
        if constexpr (Count > 1U) {
            constexpr unsigned H = Count / 2U;
            const bool upper = (lane & D) != 0U;
            // Lower lanes: add(own v[j], partner's v[j]); upper lanes: add(partner's v[j + H],
            // own v[j + H]). Both exchanges, then one exec-masked add per half (no selects).
            constexpr unsigned B = H < 8U ? H : 8U;  // pairs per exec-masked group (register pressure)
#pragma unroll
            for (unsigned j0 = 0; j0 < H; j0 += B) {
                float low[B], high[B];
#pragma unroll
                for (unsigned j = 0; j < B; ++j) { low[j] = lane_xor_wide<D>(v[j0 + j]); high[j] = lane_xor_wide<D>(v[j0 + j + H]); }
                if (!upper) {
#pragma unroll
                    for (unsigned j = 0; j < B; ++j) v[j0 + j] = Tree::add(v[j0 + j], low[j]);
                } else {
#pragma unroll
                    for (unsigned j = 0; j < B; ++j) v[j0 + j] = Tree::add(high[j], v[j0 + j + H]);
                }
            }
        } else v[0] = Tree::add(v[0], lane_xor_wide<D>(v[0]));
        scatter_wide<Tree, N, Step + 1U, (Count > 1U ? Count / 2U : 1U)>(v, lane);
    }
}
template <class Tree, unsigned N, unsigned L, unsigned Bit = log2u(L)>
__device__ __forceinline__ void leaves_wide(float (&v)[N]) {
    if constexpr (Bit > 0U) {
        constexpr unsigned b = Bit - 1U, pairs_bits = log2u(N / L), total = pairs_bits + log2u(L);
        constexpr unsigned kept_bits = total > 5U ? total - 5U : 0U, step = pairs_bits + (log2u(L) - 1U - b);
        if constexpr (b >= kept_bits) {
            constexpr unsigned D = 16U >> step;
#pragma unroll
            for (unsigned j = 0; j < (1U << kept_bits); ++j) v[j] = Tree::add(v[j], lane_xor_wide<D>(v[j]));
        } else {
#pragma unroll
            for (unsigned j = 0; j < (1U << kept_bits); ++j)
                if (!(j & (1U << b))) v[j] = Tree::add(v[j], v[j + (1U << b)]);
        }
        leaves_wide<Tree, N, L, b>(v);
    }
}
template <class Tree, unsigned N, unsigned L>
__device__ __forceinline__ void reduce_wide(float (&v)[N], unsigned lane) {
    static_assert(N / L <= 32U && (N & (N - 1U)) == 0U);
    scatter_wide<Tree, N>(v, lane);
    leaves_wide<Tree, N, L>(v);
}
template <unsigned Pairs, class Store>
__device__ __forceinline__ void store_pairs(float value, unsigned lane, Store&& store) {
    constexpr unsigned bits = log2u(Pairs);
    if (!(lane & ((32U >> bits) - 1U))) store(lane >> (5U - bits), value);
}

template <class Input> __device__ __forceinline__ void load8(const Input* p, float (&x)[8]) {
    if constexpr (sizeof(Input) == 2U) {
        const auto q = *reinterpret_cast<const uint4*>(p);
        const unsigned w[4]{q.x, q.y, q.z, q.w};
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) { x[2U * i] = __uint_as_float(w[i] << 16U); x[2U * i + 1U] = __uint_as_float(w[i] & 0xffff0000U); }
    } else {
        const auto a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
}
// load8 split into the 16/32-byte load and the unpack (same values).
template <class Input> struct Raw8 {
    uint4 q[sizeof(Input) / 2U];
    __device__ __forceinline__ void load(const Input* p) {
#pragma unroll
        for (unsigned i = 0; i < sizeof(Input) / 2U; ++i) q[i] = reinterpret_cast<const uint4*>(p)[i];
    }
    // Uniform base + 32-bit byte offset: lets the compiler use the SGPR-base form.
    __device__ __forceinline__ void load(const Input* p, std::uint32_t bytes) {
#pragma unroll
        for (unsigned i = 0; i < sizeof(Input) / 2U; ++i)
            q[i] = *reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned char*>(p) + (bytes + 16U * i));
    }
    __device__ __forceinline__ void unpack(float (&x)[8]) const {
        if constexpr (sizeof(Input) == 2U) {
            const unsigned w[4]{q[0].x, q[0].y, q[0].z, q[0].w};
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) { x[2U * i] = __uint_as_float(w[i] << 16U); x[2U * i + 1U] = __uint_as_float(w[i] & 0xffff0000U); }
        } else {
            const unsigned w[8]{q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) x[i] = __uint_as_float(w[i]);
        }
    }
};
extern __shared__ __align__(16) unsigned char q8_rows_lds[];
inline unsigned compute_units() {
    static const unsigned units = [] {
        int device = 0, count = 0;
        if (hipGetDevice(&device) != hipSuccess ||
            hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || count <= 0)
            return 40U;
        return static_cast<unsigned>(count);
    }();
    return units;
}
// Staging pays off for T >= 4 when the weight stream dwarfs every resident
// block's copy of the rows; otherwise direct loads win.
template <class Site> std::uint32_t staged_bytes(const Site& site) {
    const auto bytes = static_cast<std::uint64_t>(Site::rows) * site.width * sizeof(typename Site::Input);
    if constexpr (requires { Site::stage_single_row; }) {
        static_assert(Site::stage_single_row && Site::rows == 1U && sizeof(typename Site::Input) == 2U);
        return bytes <= kStageBytes ? static_cast<std::uint32_t>(bytes) : 0U;
    }
    const auto weights = static_cast<std::uint64_t>(site.outputs) * (site.width / 32U) * 34U;
    return Site::rows >= 4U && bytes <= kStageBytes && weights >= 8U * bytes * compute_units() ? static_cast<std::uint32_t>(bytes) : 0U;
}

template<unsigned Outs> using Q8Fetch = ::strix::weight::hip::Q8Fetch<Outs>;

// Q6P32 segments: weights[m] is the Q6P32 copy of a tensor with exactly the
// segment's outputs as rows.
__device__ __forceinline__ q6p::Row segment_row_q6(const Segments& s, std::uint32_t out, std::uint32_t width) {
    unsigned m;
    std::uint32_t row;
    ::strix::decode::locate(s.first, s.count, out, m, row);
    return q6p::row_of(s.weights[m], width, row);
}
template<unsigned Outs> using Q6Fetch = ::strix::weight::hip::Q6Fetch<Outs>;

template <bool Q6> struct RowsFormat;
template <> struct RowsFormat<false> : ::strix::weight::hip::Q8RowsSource {
    using Row = const unsigned char*;
    template <unsigned Outs> using Fetch = Q8Fetch<Outs>;
    template <unsigned Outs> __device__ static void rows(const Segments& s, std::uint32_t g, std::uint32_t outputs,
        std::uint32_t width, Row (&w)[Outs]) { group_rows(s, g, outputs, width, w); }
};
template <> struct RowsFormat<true> : ::strix::weight::hip::Q6RowsSource {
    using Row = q6p::Row;
    template <unsigned Outs> using Fetch = Q6Fetch<Outs>;
    template <unsigned Outs> __device__ static void rows(const Segments& s, std::uint32_t g, std::uint32_t outputs,
        std::uint32_t width, Row (&w)[Outs]) {
#pragma unroll
        for (unsigned o = 0; o < Outs; ++o) w[o] = q6p::uniform(segment_row_q6(s, min(g * Outs + o, outputs - 1U), width));
    }
};

// The resident planes4 source changes only weight addresses. The project's leaf
// chains, reduction and store remain those of project_rows_kernel.
struct RowsPlanes4Format : ::strix::weight::hip::Q8RowsSource {
    using Row = ::strix::weight::hip::Q8Planes4Row;
    template<unsigned Outs> using Fetch = ::strix::weight::hip::Q8Planes4Fetch<Outs>;
    template<unsigned Outs> __device__ static std::uint64_t codes(const Fetch<Outs>& f, unsigned o, std::uint32_t) {
        return f.codes[o];
    }
    template<unsigned Outs> __device__ static unsigned scale(const Fetch<Outs>& f, unsigned o) {
        return f.scale[o];
    }
    template<unsigned Outs> __device__ static void rows(const Segments& s, std::uint32_t g, std::uint32_t outputs,
        std::uint32_t width, Row (&w)[Outs], unsigned packed_segments) {
#pragma unroll
        for (unsigned o = 0; o < Outs; ++o) {
            unsigned m; std::uint32_t row;
            ::strix::decode::locate(s.first, s.count, min(g * Outs + o, outputs - 1U), m, row);
            const q8_decode::Matrix matrix{width / 32U, s.first[m + 1U] - s.first[m]};
            if (!(packed_segments & (1U << m))) {
                w[o] = {s.weights[m] + static_cast<std::uint64_t>(row) * matrix.blocks * 34U, nullptr, 0U};
                continue;
            }
            const auto offsets = matrix.planes_block(row, 0U);
            const unsigned first = row & ~(q8_decode::Matrix::tile_rows - 1U);
            w[o] = {s.weights[m] + offsets.codes, s.weights[m] + offsets.scale,
                    min(q8_decode::Matrix::tile_rows, matrix.rows - first)};
        }
    }
};

// Head input (strix/decode_head_rows.hpp): a Site with head_input reads, for the output group that starts at
// first_out, the input row of its head; every other Site reads site.input[r] (the same load as before).
template <class Site> constexpr bool head_input_of() { return requires { Site::head_input; }; }
template <class Site>
__device__ __forceinline__ const typename Site::Input* direct_input(const Site& site, unsigned r, std::uint32_t first_out) {
    using Input = typename Site::Input;
    if constexpr (head_input_of<Site>())
        return static_cast<const Input*>(site.input[r]) +
               ::strix::decode::head_input_offset(first_out, site.head_outputs, site.input_stride);
    else return static_cast<const Input*>(site.input[r]);
}
// Paired store (strix/decode_projection_group.hpp pair_unit): a Site with pair_first, pair_half and
// store_pair(unit, row, value, next) walks the units from pair_first interleaved (gate j, up j adjacent), so the
// store of an even paired unit receives its partner's value (`next`) and can apply a GLU to both: one launch for
// gate + up + GLU. Every unit keeps its row, operands and tree (the tree adds lane l to lane l ^ D at every level
// whatever the unit's slot in the wave), so each value is bitwise the one-member launch's. Direct form only;
// launch() takes no other path for such a Site. Other Sites compile to the same code.
template <class Site> constexpr bool paired_store_of() {
    return requires(const Site& s, std::uint32_t u, float v) { s.pair_first; s.pair_half; s.store_pair(u, 0U, v, v); };
}

using ShortQ8 = core::gemv_rows::ShortQ8;
template <class Site> struct ShortQ8Site : Site {
    static constexpr unsigned short_k_threads = ShortQ8::lanes * ShortQ8::waves;
};
template <class Site> constexpr unsigned rows_threads_of() {
    if constexpr (requires { Site::short_k_threads; }) return Site::short_k_threads;
    else return kThreads;
}
template <class Site> constexpr bool short_k_q8_of() {
    if constexpr (requires { Site::short_k_q8; }) return Site::short_k_q8 && ShortQ8::row_count(Site::rows);
    else return false;
}
// The direct K=512 schedule keeps every lane's ascending-K partials and the R1 reduction tree, so its outputs equal
// the generic rows kernel's bit for bit at rows 1/2/4/8 (tests/hip_q8_rows_projection_tests.hip
// shared_down_short_k_fixture: digest equal with the switch on and off). STRIX_Q8_ROWS_SHORT_K=0 keeps the generic form.
inline bool short_k_q8_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_Q8_ROWS_SHORT_K", true);
    return enabled;
}

template <class Site>
__device__ __forceinline__ void project_short_q8_rows(const Site& site) {
    using Input = typename Site::Input;
    constexpr unsigned Batch = Site::rows < ShortQ8::row_batch ? Site::rows : ShortQ8::row_batch;
    const unsigned lane = threadIdx.x % ShortQ8::lanes;
    const auto out = blockIdx.x * ShortQ8::waves + threadIdx.x / ShortQ8::lanes;
    if (out >= site.outputs) return;

    // Admission guarantees a single complete Q8_0 segment. Fetch both chunks
    // before visiting any activation row and keep the coefficients wave-local.
    const unsigned char* weights[1]{site.segments.weights[0] +
        static_cast<std::uint64_t>(out) * (ShortQ8::width / 32U) * 34U};
    const unsigned base = ShortQ8::leaves * lane;
    Q8Fetch<1U> packed[ShortQ8::chunks];
#pragma unroll
    for (unsigned k = 0; k < ShortQ8::chunks; ++k) packed[k].load(weights, base + k * ShortQ8::chunk);
    float coefficient[ShortQ8::chunks][ShortQ8::leaves];
#pragma unroll
    for (unsigned k = 0; k < ShortQ8::chunks; ++k)
#pragma unroll
        for (unsigned leaf = 0; leaf < ShortQ8::leaves; ++leaf)
            coefficient[k][leaf] = Site::coefficient(packed[k].scale[0], static_cast<std::int8_t>(packed[k].codes[0] >> (8U * leaf)));

    // Unroll pointer indexing so each row pointer remains a direct kernel
    // parameter. Only a pair's leaves feed each reduction, even for R8.
#pragma unroll
    for (unsigned first = 0; first < Site::rows; first += Batch) {
        float partial[Batch * ShortQ8::leaves]{};
#pragma unroll
        for (unsigned r = 0; r < Batch; ++r) {
            const auto* input = static_cast<const Input*>(site.input[first + r]) + base;
            float activation[ShortQ8::chunks][ShortQ8::leaves];
            load8(input, activation[0]);
            load8(input + ShortQ8::chunk, activation[1]);
            ShortQ8::accumulate(partial + r * ShortQ8::leaves, coefficient, activation,
                [](float& acc, float c, float x) { Site::fma(acc, c, x); });
        }
        reduce_wide<Site, Batch * ShortQ8::leaves, ShortQ8::leaves>(partial, lane);
        // The reduce-scatter places each row on its group's first lane. Keep
        // the gate and output pointers statically indexed in those stores too.
#pragma unroll
        for (unsigned r = 0; r < Batch; ++r)
            if (lane == r * (ShortQ8::lanes / Batch)) site.store(out, first + r, partial[0]);
    }
}

// Staged: every block copies all rows to LDS once, then loops over output groups.
// Direct: one output group per wave.
template <class Site>
struct RowsPlanes4Site : Site {
    static constexpr bool planes4 = true;
    unsigned packed_segments;
};

template <class Site, unsigned Outs, bool Staged, bool Q6 = false>
__global__ __launch_bounds__(rows_threads_of<Site>()) void project_rows_kernel(Site site) {
    if constexpr (requires { Site::short_k_threads; }) {
        static_assert(Outs == 1U && !Staged && !Q6 && short_k_q8_of<Site>());
        project_short_q8_rows(site);
        return;
    }
    static_assert(!head_input_of<Site>() || (!Staged && !Q6), "head input: direct non-Q6 form only");
    static_assert(!paired_store_of<Site>() || (!Staged && !Q6 && Outs % 2U == 0U),
                  "paired store: direct Q8_0 form, an even number of outputs per wave");
    using Input = typename Site::Input;
    using Format = std::conditional_t<requires { Site::planes4; }, RowsPlanes4Format, RowsFormat<Q6>>;
    constexpr unsigned Rows = Site::rows, Pairs = Outs * Rows, N = pow2u(Pairs) * 8U, Depth = prefetch_of<Site, Staged>();
    const unsigned lane = threadIdx.x & 31U;
    const std::uint32_t width = site.width, groups = (site.outputs + Outs - 1U) / Outs;
    if constexpr (Staged) {
        const std::uint32_t vectors = width * static_cast<std::uint32_t>(sizeof(Input)) / 16U;
        for (std::uint32_t i = threadIdx.x; i < Rows * vectors; i += kThreads)
            reinterpret_cast<uint4*>(q8_rows_lds)[i] = static_cast<const uint4*>(site.input[i / vectors])[i % vectors];
        __syncthreads();
    }
    for (std::uint32_t g = blockIdx.x * kWaves + threadIdx.x / 32U; g < groups; g += Staged ? gridDim.x * kWaves : groups) {
        typename Format::Row w[Outs];
        if constexpr (paired_store_of<Site>()) {
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) {
                unsigned m; std::uint32_t row;
                w[o] = segment_row(site.segments, ::strix::decode::pair_unit(min(g * Outs + o, site.outputs - 1U), site.pair_first,
                    site.pair_half), width, m, row);
            }
        } else if constexpr (requires { Site::planes4; }) {
            Format::rows(site.segments, g, site.outputs, width, w, site.packed_segments);
        } else if constexpr (requires { site.feature_offset(0U); }) {
            // A subset of whole 256-feature chunks of a wider resident row.
            static_assert(!Staged && !Q6);
            Format::rows(site.segments, g, site.outputs, site.resident_width, w);
        } else Format::rows(site.segments, g, site.outputs, width, w);
        const auto feature = [&](unsigned at) {
            if constexpr (requires { site.feature_offset(at); }) return site.feature_offset(at);
            else return at;
        };
        float v[N]{};
        typename Format::template Fetch<Outs> next[Depth];
#pragma unroll
        for (unsigned d = 0; d < Depth; ++d) if (8U * lane + 256U * d < width) next[d].load(w, feature(8U * lane + 256U * d));
        for (std::uint32_t base = 8U * lane; base < width; base += 256U) {
            const auto current = next[0];
#pragma unroll
            for (unsigned d = 1; d < Depth; ++d) next[d - 1U] = next[d];
            if (base + 256U * Depth < width) next[Depth - 1U].load(w, feature(base + 256U * Depth));
            float coefficient[Outs][8];
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) {
                const std::uint64_t codes = Format::codes(current, o, base);
#pragma unroll
                for (unsigned l = 0; l < 8U; ++l)
                    coefficient[o][l] = Site::coefficient(Format::scale(current, o), static_cast<std::int8_t>(codes >> (8U * l)));
            }
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                float x[8];
                if constexpr (Staged) load8(reinterpret_cast<const Input*>(q8_rows_lds) + r * width + base, x);
                else load8(direct_input(site, r, g * Outs) + feature(base), x);
#pragma unroll
                for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                    for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Rows + r) * 8U + l], coefficient[o][l], x[l]);
            }
        }
        reduce<Site, N, 8U>(v, lane);
        if constexpr (paired_store_of<Site>()) {
            constexpr unsigned delta = ::strix::decode::paired_output_lane_delta(32U, pow2u(Pairs), Rows);
            const float partner = __shfl_down(v[0], delta);
            store_pairs<pow2u(Pairs)>(v[0], lane, [&](unsigned pair, float value) {
                const auto unit = g * Outs + pair / Rows;
                if (pair < Pairs && unit < site.outputs) site.store_pair(unit, pair % Rows, value, partner);
            });
        } else
            store_pairs<pow2u(Pairs)>(v[0], lane, [&](unsigned pair, float value) {
                if (pair < Pairs && g * Outs + pair / Rows < site.outputs) site.store(g * Outs + pair / Rows, pair % Rows, value);
            });
    }
}

template <class Site>
void launch_planes4_rows(const RowsPlanes4Site<Site>& site, hipStream_t stream) {
    constexpr unsigned outs = outs_of<Site, false>();
    const dim3 grid((site.outputs + outs * kWaves - 1U) / (outs * kWaves));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_rows_kernel<RowsPlanes4Site<Site>, outs, false>),
        grid, dim3(kThreads), 0, stream, site);
}

#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
template <class Site>
void launch_decode_layout_probe(const Site& site, q8_decode::Layout layout, hipStream_t stream) {
    constexpr unsigned outs = outs_of<Site, false>();
    const dim3 grid((site.outputs + outs * kWaves - 1U) / (outs * kWaves)), block(kThreads);
    if (layout == q8_decode::Layout::planes4) {
        launch_planes4_rows(RowsPlanes4Site<Site>{site, (1U << site.segments.count) - 1U}, stream);
    } else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_rows_kernel<Site, outs, false>),
            grid, block, 0, stream, site);
}
#endif

// Stepped: the block stages the rows in LDS one window of 256 * Span columns at
// a time (core/gemv_rows.hpp: stage_window + stepped, double buffered), and its
// eight waves share every window. Unlike Staged it has no bound on Rows * width,
// so windows whose rows do not fit kStageBytes also read their rows once per
// block instead of once per wave. Every (output, row, leaf) accumulator visits
// the same columns in the same order with the same products as the direct form.
template <class Site, unsigned Outs, unsigned Span>
__global__ __launch_bounds__(kThreads) void project_rows_stepped_kernel(Site site) {
    using Input = typename Site::Input;
    using Format = RowsFormat<false>;
    constexpr unsigned Rows = Site::rows, Pairs = Outs * Rows, N = pow2u(Pairs) * 8U, Depth = prefetch_of<Site, true>();
    constexpr unsigned Columns = 256U * Span, Vectors = Columns * static_cast<unsigned>(sizeof(Input)) / 16U;
    const unsigned lane = threadIdx.x & 31U;
    const std::uint32_t width = site.width, groups = (site.outputs + Outs - 1U) / Outs;
    const std::uint32_t total = width * static_cast<std::uint32_t>(sizeof(Input)) / 16U, steps = (width + Columns - 1U) / Columns;
    const std::uint32_t g = blockIdx.x * kWaves + threadIdx.x / 32U;
    const bool valid = g < groups;
    auto* lds = reinterpret_cast<uint4*>(q8_rows_lds);
    typename Format::Row w[Outs];
    // A tail wave names a valid weight row; it never loads or stores through it.
    Format::rows(site.segments, valid ? g : groups - 1U, site.outputs, width, w);
    float v[N]{};
    typename Format::template Fetch<Outs> next[Depth];
    if (valid) {
#pragma unroll
        for (unsigned d = 0; d < Depth; ++d) if (8U * lane + 256U * d < width) next[d].load(w, 8U * lane + 256U * d);
    }
    strix::core::gemv_rows::stepped<2U>(steps,
        [&](unsigned step, unsigned buffer) {
            strix::core::gemv_rows::stage_window<Rows, Vectors, kThreads>(lds + buffer * (Rows * Vectors),
                [&](unsigned r) { return static_cast<const uint4*>(site.input[r]); }, step, total,
                strix::core::gemv_rows::RowRuns{Vectors});
        },
        [&](unsigned step, unsigned buffer) {
            if (!valid) return;
            const Input* window = reinterpret_cast<const Input*>(lds + buffer * (Rows * Vectors));
            // For Pairs >= 12 (Rows = 6..8 with Outs = 2), unrolling Span and scheduling across rows
            // inflates live ranges past 256 VGPRs (68..392 B/lane spills on stock FP32 sites) and
            // past the 192-VGPR gfx1151 occupancy cliff. Rolling Span and fencing per-row FMA groups
            // kills all spills and keeps every 6..8-row site <= 180 VGPRs while preserving Outs = 2
            // LDS reuse and leaving Rows <= 5 untouched.
            constexpr bool kFence = Pairs >= 12U;
            if constexpr (kFence) {
#pragma nounroll
                for (unsigned s = 0; s < Span; ++s) {
                    const std::uint32_t local = 256U * s + 8U * lane, base = step * Columns + local;
                    if (base >= width) break;
                    const auto current = next[0];
#pragma unroll
                    for (unsigned d = 1; d < Depth; ++d) next[d - 1U] = next[d];
                    if (base + 256U * Depth < width) next[Depth - 1U].load(w, base + 256U * Depth);
                    float coefficient[Outs][8];
#pragma unroll
                    for (unsigned o = 0; o < Outs; ++o) {
                        const std::uint64_t codes = Format::codes(current, o, base);
#pragma unroll
                        for (unsigned l = 0; l < 8U; ++l)
                            coefficient[o][l] = Site::coefficient(Format::scale(current, o), static_cast<std::int8_t>(codes >> (8U * l)));
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (unsigned r = 0; r < Rows; ++r) {
                        float x[8];
                        load8(window + r * Columns + local, x);
#pragma unroll
                        for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                            for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Rows + r) * 8U + l], coefficient[o][l], x[l]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            } else {
#pragma unroll
                for (unsigned s = 0; s < Span; ++s) {
                    const std::uint32_t local = 256U * s + 8U * lane, base = step * Columns + local;
                    if (base >= width) break;
                    const auto current = next[0];
#pragma unroll
                    for (unsigned d = 1; d < Depth; ++d) next[d - 1U] = next[d];
                    if (base + 256U * Depth < width) next[Depth - 1U].load(w, base + 256U * Depth);
                    float coefficient[Outs][8];
#pragma unroll
                    for (unsigned o = 0; o < Outs; ++o) {
                        const std::uint64_t codes = Format::codes(current, o, base);
#pragma unroll
                        for (unsigned l = 0; l < 8U; ++l)
                            coefficient[o][l] = Site::coefficient(Format::scale(current, o), static_cast<std::int8_t>(codes >> (8U * l)));
                    }
#pragma unroll
                    for (unsigned r = 0; r < Rows; ++r) {
                        float x[8];
                        load8(window + r * Columns + local, x);
#pragma unroll
                        for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                            for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Rows + r) * 8U + l], coefficient[o][l], x[l]);
                    }
                }
            }
        });
    if (valid) {
        reduce<Site, N, 8U>(v, lane);
        store_pairs<pow2u(Pairs)>(v[0], lane, [&](unsigned pair, float value) {
            if (pair < Pairs && g * Outs + pair / Rows < site.outputs) site.store(g * Outs + pair / Rows, pair % Rows, value);
        });
    }
}

// Wide windows (Rows > 8, e.g. 16/32/64 prompt rows): the rows are split into
// Rows / Sub batches and each wave runs the exact chains of Outs outputs x Sub
// rows (Outs * Sub = 16 pairs: 128 accumulators, the R8 register footprint). The
// 8 waves of a block take 8 output groups of one batch and consecutive blocks
// take the batches of the same output groups, so they read the same weight bytes
// at about the same time: DRAM serves each weight byte about once per window and
// the other batches hit L2. Per (output, row) pair the arithmetic is the single-
// row kernel's: leaf l of lane L is the ascending-k chain Site::fma over features
// 8L + l + 256k, then the lane tree (16..1) and the leaf tree (4, 2, 1) of
// reduce(); the reduce-scatter order of a pair does not depend on how many pairs
// share the wave, so any (Outs, Sub) split gives the R1 bits.
//
// Kernels (see launch): sites with fused_fma and Rows % 16 == 0 default to the VOPD
// kernels below (shared coefficients, 4 outputs x 4 rows per wave, pinned-register
// VOPD FMA blocks); others, and FP32 inputs narrower than 1024, use this per-wave
// kernel with Sub = 8, Outs = 2 (Sub = 16, Outs = 1 also fits 128 accumulators but
// reads every activation once per output and is slower). A site may set
// `static constexpr unsigned sub`; the STRIX_Q8_ROWS_WIDE_* variables override the
// choice for tuning.
template <class Site> constexpr unsigned wide_sub_of() {
    if constexpr (requires { Site::sub; }) return Site::sub; else return 8U;
}
template <class Site> constexpr unsigned wide_prefetch_of() {
    if constexpr (requires { Site::prefetch; }) return Site::prefetch; else return STRIX_Q8_ROWS_PREFETCH;
}
// Row r's activations: a site may address rows itself (row_input(r), e.g. base +
// r * stride for a uniformly strided arena) instead of carrying one pointer per row.
template <class Site> __device__ __forceinline__ const typename Site::Input* row_input(const Site& site, unsigned r) {
    if constexpr (requires { site.row_input(r); }) return site.row_input(r);
    else return static_cast<const typename Site::Input*>(site.input[r]);
}
// A Site window of Site::rows rows run by a kernel of P > Site::rows rows: rows Site::rows..P - 1 read the last row again
// and are never stored, so every stored row keeps its own FMA chains and trees (the per-row contract: the bits of R1).
template <class Site, unsigned P> struct PaddedRows : Site {
    static_assert(P > Site::rows);
    static constexpr unsigned rows = P;
    __device__ const typename Site::Input* row_input(unsigned r) const {
        return ::strix::q8_rows::row_input(static_cast<const Site&>(*this), r < Site::rows ? r : Site::rows - 1U);
    }
    __device__ void store(std::uint32_t o, unsigned r, float value) const {
        if (r < Site::rows) Site::store(o, r, value);
    }
};
// Narrowest FP32 input whose 6- and 7-row windows take the padded 8-row VOPD kernel. Measured (gfx1151, cold weights,
// median of 24, projection shapes 1536..8192 wide): project_rows_kernel R6 / R7 cost 1.1x..1.7x the padded R8 VOPD
// call (8192 -> 3072: R6 254 / R7 259 us vs 151 us), the stepped kernel at 6144 -> 2560 R6 176 / R7 217 us vs 93 us;
// 1024-wide inputs lose (1024 -> 8192: R6 63 vs 77 us).
constexpr std::uint32_t kPaddedMinWidth = 1536U;
template <class Site>
__device__ __forceinline__ const typename Site::Input* wide_row_input(const Site& site, unsigned r, std::uint32_t first_out) {
    if constexpr (head_input_of<Site>())
        return row_input(site, r) + ::strix::decode::head_input_offset(first_out, site.head_outputs, site.input_stride);
    else return row_input(site, r);
}
template <class Site, unsigned Outs, unsigned Sub>
__global__ __launch_bounds__(kThreads) void project_wide_rows_kernel(Site site) {
    using Input = typename Site::Input;
    constexpr unsigned Rows = Site::rows, Batches = Rows / Sub, Pairs = Outs * Sub, N = pow2u(Pairs) * 8U;
    constexpr unsigned Depth = Outs >= 4U ? 1U : wide_prefetch_of<Site>();
    static_assert(Rows > 8U && Rows % Sub == 0U && Pairs <= 32U);
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const std::uint32_t width = site.width, groups = (site.outputs + Outs - 1U) / Outs;
    const std::uint32_t g = blockIdx.x / Batches * kWaves + wave;
    const unsigned first = blockIdx.x % Batches * Sub;
    if (g >= groups) return;
    const unsigned char* w[Outs];
    group_rows(site.segments, g, site.outputs, width, w);
    const Input* x_row[Sub];
#pragma unroll
    for (unsigned r = 0; r < Sub; ++r) x_row[r] = wide_row_input(site, first + r, g * Outs);
    float v[N]{};
    Q8Fetch<Outs> next[Depth];
#pragma unroll
    for (unsigned d = 0; d < Depth; ++d) if (8U * lane + 256U * d < width) next[d].load(w, 8U * lane + 256U * d);
    for (std::uint32_t base = 8U * lane; base < width; base += 256U) {
        // The chunk's activations are requested before the weight prefetch: loads
        // retire in order, so waiting for them must not wait for the prefetch.
        Raw8<Input> raw[Sub];
#pragma unroll
        for (unsigned r = 0; r < Sub; ++r) raw[r].load(x_row[r] + base);
        const auto current = next[0];
#pragma unroll
        for (unsigned d = 1; d < Depth; ++d) next[d - 1U] = next[d];
        if constexpr (Outs < 8U) {
            if (base + 256U * Depth < width) next[Depth - 1U].load(w, base + 256U * Depth);
        }
        if constexpr (Sub <= 2U) {
            float x[Sub][8];
#pragma unroll
            for (unsigned r = 0; r < Sub; ++r) raw[r].unpack(x[r]);
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) {
                float coef[8];
#pragma unroll
                for (unsigned l = 0; l < 8U; ++l)
                    coef[l] = Site::coefficient(current.scale[o], static_cast<std::int8_t>(current.codes[o] >> (8U * l)));
#pragma unroll
                for (unsigned r = 0; r < Sub; ++r)
#pragma unroll
                    for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Sub + r) * 8U + l], coef[l], x[r][l]);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            float coefficient[Outs][8];
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                for (unsigned l = 0; l < 8U; ++l)
                    coefficient[o][l] = Site::coefficient(current.scale[o], static_cast<std::int8_t>(current.codes[o] >> (8U * l)));
#pragma unroll
            for (unsigned r = 0; r < Sub; ++r) {
                float x[8];
                raw[r].unpack(x);
#pragma unroll
                for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                    for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Sub + r) * 8U + l], coefficient[o][l], x[l]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if constexpr (Outs >= 8U) {
            if (base + 256U * Depth < width) next[Depth - 1U].load(w, base + 256U * Depth);
        }
    }
    reduce_wide<Site, N, 8U>(v, lane);
    store_pairs<pow2u(Pairs)>(v[0], lane, [&](unsigned pair, float value) {
        if (pair < Pairs && g * Outs + pair / Sub < site.outputs) site.store(g * Outs + pair / Sub, first + pair % Sub, value);
    });
}

// Chunk-staged wide kernel: the 8 waves of a block take 8 output groups of one
// row batch (consecutive blocks take the batches of the same output groups, so
// their weight reads meet in L2). Each 256-feature chunk of the batch's Sub rows
// is copied to LDS once per block, double-buffered with one barrier per chunk;
// the copy of chunk k + 1 is requested before the weight prefetch and lands in
// LDS after chunk k's FMAs. Waves past the last output group still copy and hit
// every barrier (their clamped weight rows are read but never stored).
// Barrier ordering LDS only: __syncthreads() also waits for every outstanding
// global load (the weight prefetch) and invalidates L0 each chunk.
__device__ __forceinline__ void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
// Workgroup barrier ordering LDS only (fences on the local address space): the
// compiler knows it, so it waits for LDS traffic only and keeps it in program order.
__device__ __forceinline__ void lds_fence_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <class Input, unsigned Sub> constexpr unsigned stage_vectors() { return Sub * 256U * sizeof(Input) / 16U; }
template <class Site, unsigned Outs, unsigned Sub>
__global__ __launch_bounds__(kThreads) void project_wide_rows_staged_kernel(Site site) {
    using Input = typename Site::Input;
    constexpr unsigned Rows = Site::rows, Batches = Rows / Sub, Pairs = Outs * Sub, N = pow2u(Pairs) * 8U;
    constexpr unsigned Depth = (Outs >= 4U || Sub >= 8U) ? 1U : wide_prefetch_of<Site>(), Vectors = stage_vectors<Input, Sub>(), RowVectors = Vectors / Sub;
    constexpr unsigned PerThread = (Vectors + kThreads - 1U) / kThreads;
    static_assert(Rows > 8U && Rows % Sub == 0U && Pairs <= 32U && kThreads % RowVectors == 0U);
    // Staged as FP32 (BF16 rows widened once per block, the exact bit shift of load8).
    __shared__ float4 stage[2][Sub * 64U];
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const std::uint32_t width = site.width, groups = (site.outputs + Outs - 1U) / Outs, chunks = (width + 255U) / 256U;
    const std::uint32_t g = blockIdx.x / Batches * kWaves + wave;
    const unsigned first = blockIdx.x % Batches * Sub;
    // Thread t copies vectors t + kThreads * j; their rows are wave-uniform.
    const Input* source[PerThread];
#pragma unroll
    for (unsigned j = 0; j < PerThread; ++j) {
        const unsigned i = threadIdx.x + kThreads * j;
        const unsigned row = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(i / RowVectors)));
        source[j] = row_input(site, first + (row < Sub ? row : 0U)) + (i % RowVectors) * (16U / sizeof(Input));
    }
    uint4 staged[PerThread]{};
    const auto fetch = [&](std::uint32_t k) {
#pragma unroll
        for (unsigned j = 0; j < PerThread; ++j) {
            const unsigned i = threadIdx.x + kThreads * j;
            const std::uint32_t feature = 256U * k + (i % RowVectors) * (16U / sizeof(Input));
            if ((Vectors % kThreads == 0U || i < Vectors) && feature < width)
                staged[j] = *reinterpret_cast<const uint4*>(source[j] + 256U * k);
        }
    };
    const auto commit = [&](std::uint32_t k) {
#pragma unroll
        for (unsigned j = 0; j < PerThread; ++j) {
            const unsigned i = threadIdx.x + kThreads * j;
            if (Vectors % kThreads == 0U || i < Vectors) {
                if constexpr (sizeof(Input) == 2U) {
                    const uint4 q = staged[j];
                    stage[k & 1U][2U * i] = make_float4(__uint_as_float(q.x << 16U), __uint_as_float(q.x & 0xffff0000U),
                        __uint_as_float(q.y << 16U), __uint_as_float(q.y & 0xffff0000U));
                    stage[k & 1U][2U * i + 1U] = make_float4(__uint_as_float(q.z << 16U), __uint_as_float(q.z & 0xffff0000U),
                        __uint_as_float(q.w << 16U), __uint_as_float(q.w & 0xffff0000U));
                } else stage[k & 1U][i] = make_float4(__uint_as_float(staged[j].x), __uint_as_float(staged[j].y),
                    __uint_as_float(staged[j].z), __uint_as_float(staged[j].w));
            }
        }
    };
    const unsigned char* w[Outs];
    group_rows(site.segments, g < groups ? g : groups - 1U, site.outputs, width, w);
    float v[N]{};
    Q8Fetch<Outs> next[Depth];
#pragma unroll
    for (unsigned d = 0; d < Depth; ++d) if (8U * lane + 256U * d < width) next[d].load(w, 8U * lane + 256U * d);
    fetch(0U);
    commit(0U);
    __syncthreads();
    // Full chunks run unconditionally (a lane-dependent branch around the FMAs makes the
    // compiler copy every accumulator each iteration); only a partial last chunk masks lanes.
    const auto step = [&](std::uint32_t k, auto tail) {
        const std::uint32_t base = 8U * lane + 256U * k;
        if (k + 1U < chunks) fetch(k + 1U);
        const auto current = next[0];
#pragma unroll
        for (unsigned d = 1; d < Depth; ++d) next[d - 1U] = next[d];
        if (base + 256U * Depth < width) next[Depth - 1U].load(w, base + 256U * Depth);
        if (!decltype(tail)::value || base < width) {
            const float4* chunk = stage[k & 1U];
            if constexpr (Sub <= 2U) {
                float x[Sub][8];
#pragma unroll
                for (unsigned r = 0; r < Sub; ++r) {
                    const float4 lo = chunk[r * 64U + 2U * lane], hi = chunk[r * 64U + 2U * lane + 1U];
                    x[r][0] = lo.x; x[r][1] = lo.y; x[r][2] = lo.z; x[r][3] = lo.w;
                    x[r][4] = hi.x; x[r][5] = hi.y; x[r][6] = hi.z; x[r][7] = hi.w;
                }
#pragma unroll
                for (unsigned o = 0; o < Outs; ++o) {
                    float coef[8];
#pragma unroll
                    for (unsigned l = 0; l < 8U; ++l)
                        coef[l] = Site::coefficient(current.scale[o], static_cast<std::int8_t>(current.codes[o] >> (8U * l)));
#pragma unroll
                    for (unsigned r = 0; r < Sub; ++r)
#pragma unroll
                        for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Sub + r) * 8U + l], coef[l], x[r][l]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                float coefficient[Outs][8];
#pragma unroll
                for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                    for (unsigned l = 0; l < 8U; ++l)
                        coefficient[o][l] = Site::coefficient(current.scale[o], static_cast<std::int8_t>(current.codes[o] >> (8U * l)));
#pragma unroll
                for (unsigned r = 0; r < Sub; ++r) {
                    const float4 lo = chunk[r * 64U + 2U * lane], hi = chunk[r * 64U + 2U * lane + 1U];
                    const float x[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                    for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                        for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Sub + r) * 8U + l], coefficient[o][l], x[l]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        if (k + 1U < chunks) commit(k + 1U);
        lds_barrier();
    };
    const std::uint32_t full = width / 256U;
    for (std::uint32_t k = 0; k < full; ++k) step(k, std::false_type{});
    if (full < chunks) step(full, std::true_type{});
    if (g >= groups) return;
    reduce_wide<Site, N, 8U>(v, lane);
    store_pairs<pow2u(Pairs)>(v[0], lane, [&](unsigned pair, float value) {
        if (pair < Pairs && g * Outs + pair / Sub < site.outputs) site.store(g * Outs + pair / Sub, first + pair % Sub, value);
    });
}

// Shared-coefficient wide kernel. The waves of a block take row batches of ONE output
// group, so they need the same coefficients: each 256-feature chunk's Outs x 256
// coefficients are decoded once per block (every thread decodes Per of them with
// Site::coefficient) into LDS, double-buffered with one barrier per chunk, and every
// wave reads its lane's 8 per output with two conflict-free ds_load_b128. The FMA
// chains, lane tree and leaf tree are those of project_wide_rows_kernel (the
// coefficient bits are the same; only the thread that computes them differs). Weights
// are fetched once per block instead of once per wave and the decode costs
// Outs * 256 / threads per thread and chunk instead of Outs * 8.
//
// Vopd (sites with fused_fma, Outs = Sub = 4): the 128 FMAs of a chunk run as the
// generated pinned-register VOPD block of hip_q8_rows_vopd.inc (every FMA reads its
// three operands from three VGPR banks; the compiler's own allocation puts two of them
// in one bank for most FMAs, which costs an extra cycle each).
#include "hip_q8_rows_vopd.inc"
// Sites whose Site::fma compiles to the fused v_fmac_f32 (d = fma(c, x, d)) may take the
// hand-paired VOPD blocks; the projection test compares them bitwise with R1.
template <class Site> constexpr bool fused_fma_of() {
    if constexpr (requires { Site::fused_fma; }) return Site::fused_fma; else return false;
}
template <class Site, unsigned Sub, unsigned W = kWaves> constexpr unsigned coef_waves() {
    return Site::rows / Sub < W ? Site::rows / Sub : W;
}
__device__ __forceinline__ std::uint32_t umin(std::uint32_t a, std::uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned uniform(unsigned v) {
    return static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}
// Producer side shared by the coefficient kernels: thread t decodes features
// pf..pf + Per - 1 of output po of every chunk (po is wave-uniform).
template <class Site, unsigned Outs, unsigned Per> struct CoefProducer {
    using Codes = std::conditional_t<Per == 2U, std::uint16_t, std::conditional_t<Per == 4U, std::uint32_t, std::uint64_t>>;
    struct Fetch { unsigned scale; Codes codes; };
    const unsigned char* pw;
    unsigned po, pf;
    std::uint32_t width;
    // Chunk k's block of this thread (features past the width reuse the last ones; never consumed).
    __device__ __forceinline__ Fetch fetch(std::uint32_t k) const {
        const std::uint32_t f = umin(256U * k + pf, width - Per);
        Fetch result;
        ::strix::weight::hip::Q8RowsSource::load(pw,f,result.scale,result.codes);
        return result;
    }
    // Coefficient of feature f at quad (f / 4) % 2 * 32 + f / 8 of its output: lane L
    // reads leaves 0..3 at quad L and 4..7 at quad 32 + L.
    __device__ __forceinline__ void produce(const Fetch& in, float4* buffer) const {
        float c[Per];
#pragma unroll
        for (unsigned i = 0; i < Per; ++i) c[i] = Site::coefficient(in.scale, static_cast<std::int8_t>(in.codes >> (8U * i)));
        float* target = reinterpret_cast<float*>(buffer + po * 64U);
        const auto slot = [&](unsigned f) { return ((f / 4U) % 2U * 32U + f / 8U) * 4U + f % 4U; };
        if constexpr (Per == 2U) {
#pragma unroll
            for (unsigned i = 0; i < 2U; ++i) target[slot(pf + i)] = c[i];
        } else {
#pragma unroll
            for (unsigned i = 0; i < Per; i += 4U)
                *reinterpret_cast<float4*>(target + slot(pf + i)) = make_float4(c[i], c[i + 1U], c[i + 2U], c[i + 3U]);
        }
    }
};
// Producer of the 4-output VOPD kernels with Waves = 4, 2 or 1 waves per block: lane L
// of wave w decodes features 8L..8L+7 of outputs w * G .. w * G + G - 1 (G = 4 / Waves),
// so every weight row pointer stays wave-uniform; same slots as CoefProducer.
// Q6: the segments hold Q6P32 copies (q6_site): the 8 codes and the scale of the same
// features come from the copy's group (q6p::load_group / codes8), so the coefficients,
// the FMAs and the tree are those of the Q8_0 form over the copy's values.
template <class Site, unsigned Waves, bool Q6 = false> struct VopdProducer {
    static constexpr unsigned G = 4U / Waves;
    struct Fetch { unsigned scale[G]; std::uint64_t codes[G]; };
    std::conditional_t<Q6, q6p::Row, const unsigned char*> pw[G];
    unsigned po, pf;
    std::uint32_t width;
    __device__ __forceinline__ void init(const Site& site, std::uint32_t g, unsigned wave, unsigned lane) {
        po = wave * G; pf = 8U * lane; width = site.width;
#pragma unroll
        for (unsigned j = 0; j < G; ++j) {
            const std::uint32_t out = min(g * 4U + po + j, site.outputs - 1U);
            if constexpr (Q6) pw[j] = q6p::uniform(segment_row_q6(site.segments, out, width));
            else {
                unsigned m; std::uint32_t row;
                pw[j] = segment_row(site.segments, out, width, m, row);
            }
        }
    }
    __device__ __forceinline__ Fetch fetch(std::uint32_t k) const {
        const std::uint32_t f = umin(256U * k + pf, width - 8U);
        Fetch result;
#pragma unroll
        for (unsigned j = 0; j < G; ++j) {
            if constexpr (Q6) {
                const auto group = q6p::load_group(pw[j], f);
                result.scale[j] = group.scale;
                result.codes[j] = q6p::codes8(group.qs, group.qh, q6p::shift_of(f));
            } else ::strix::weight::hip::Q8RowsSource::load(pw[j],f,result.scale[j],result.codes[j]);
        }
        return result;
    }
    __device__ __forceinline__ void produce(const Fetch& in, float4* buffer) const {
#pragma unroll
        for (unsigned j = 0; j < G; ++j) {
            float c[8];
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) c[i] = Site::coefficient(in.scale[j], static_cast<std::int8_t>(in.codes[j] >> (8U * i)));
            float4* target = buffer + (po + j) * 64U;
            target[pf / 8U] = make_float4(c[0], c[1], c[2], c[3]);
            target[32U + pf / 8U] = make_float4(c[4], c[5], c[6], c[7]);
        }
    }
};
template <class Site, unsigned Outs, unsigned Sub, unsigned W, bool Vopd, bool Q6 = false>
__global__ __launch_bounds__((32U * coef_waves<Site, Sub, W>())) void project_wide_rows_coef_kernel(Site site) {
    using Input = typename Site::Input;
    constexpr unsigned Rows = Site::rows, Batches = Rows / Sub, Waves = coef_waves<Site, Sub, W>(), Threads = 32U * Waves;
    constexpr unsigned Blocks = Batches / Waves, Pairs = Outs * Sub, N = pow2u(Pairs) * 8U, Per = Outs * 256U / Threads;
    static_assert((Rows > 8U || Vopd) && Rows % Sub == 0U && Batches % Waves == 0U && Pairs <= 32U);
    static_assert(Vopd || Per == 2U || Per == 4U || Per == 8U, "each thread decodes 2, 4 or 8 coefficients per chunk");
    static_assert(!Vopd || (Outs == 4U && Sub == 4U && fused_fma_of<Site>()));
    static_assert(!Q6 || Vopd, "Q6P32 copies: VOPD producer only");
    using Producer = std::conditional_t<Vopd, VopdProducer<Site, Waves, Q6>, CoefProducer<Site, Outs, (Per < 2U ? 2U : Per > 8U ? 8U : Per)>>;
    __shared__ float4 coef[2][Outs * 64U];
    const unsigned lane = threadIdx.x & 31U, wave = uniform(threadIdx.x / 32U);
    const std::uint32_t width = site.width, chunks = (width + 255U) / 256U, full = width / 256U;
    const std::uint32_t g = blockIdx.x / Blocks;
    const unsigned first = ((blockIdx.x % Blocks) * Waves + wave) * Sub;
    Producer producer;
    if constexpr (Vopd) producer.init(site, g, wave, lane);
    else {
        producer.po = uniform(threadIdx.x * Per / 256U);
        producer.pf = threadIdx.x * Per % 256U;
        producer.width = width;
        unsigned m; std::uint32_t row;
        producer.pw = segment_row(site.segments, min(g * Outs + producer.po, site.outputs - 1U), width, m, row);
    }
    const Input* x_row[Sub];
#pragma unroll
    for (unsigned r = 0; r < Sub; ++r) x_row[r] = wide_row_input(site, first + r, g * Outs);
    float v[N]{};
    typename Producer::Fetch ring[2]{producer.fetch(umin(1U, chunks - 1U)), producer.fetch(umin(2U, chunks - 1U))};
    producer.produce(producer.fetch(0U), coef[0]);
    lds_fence_barrier();
    // Full chunks run unconditionally; only a partial last chunk masks lanes past the width
    // (they load a valid vector and skip the FMAs).
    const auto step = [&](std::uint32_t k, auto tail) {
        const std::uint32_t base = 8U * lane + 256U * k;
        const std::uint32_t at = (decltype(tail)::value ? umin(base, width - 8U) : base) * static_cast<std::uint32_t>(sizeof(Input));
        Raw8<Input> raw[Sub];
#pragma unroll
        for (unsigned r = 0; r < Sub; ++r) raw[r].load(x_row[r], at);
        const auto current = ring[0];
        ring[0] = ring[1];
        ring[1] = producer.fetch(umin(k + 3U, chunks - 1U));
        float4 cv[Outs][2];
        if constexpr (!Vopd) {
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) { cv[o][0] = coef[k & 1U][o * 64U + lane]; cv[o][1] = coef[k & 1U][o * 64U + 32U + lane]; }
        }
        if (k + 1U < chunks) producer.produce(current, coef[(k + 1U) & 1U]);
        if (!decltype(tail)::value || base < width) {
            if constexpr (Vopd) {
                constexpr unsigned Words = sizeof(Input) * 2U;
                unsigned w[4U * Words];
#pragma unroll
                for (unsigned r = 0; r < 4U; ++r)
#pragma unroll
                    for (unsigned i = 0; i < Words; ++i) {
                        const uint4 q = raw[r].q[i / 4U];
                        w[r * Words + i] = i % 4U == 0U ? q.x : i % 4U == 1U ? q.y : i % 4U == 2U ? q.z : q.w;
                    }
                // The block reads this lane's coefficient quads itself (LDS byte address).
                vopd_chunk(v, w, static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(&coef[k & 1U][lane])));
            } else {
                float coefficient[Outs][8];
#pragma unroll
                for (unsigned o = 0; o < Outs; ++o) {
                    coefficient[o][0] = cv[o][0].x; coefficient[o][1] = cv[o][0].y; coefficient[o][2] = cv[o][0].z; coefficient[o][3] = cv[o][0].w;
                    coefficient[o][4] = cv[o][1].x; coefficient[o][5] = cv[o][1].y; coefficient[o][6] = cv[o][1].z; coefficient[o][7] = cv[o][1].w;
                }
#pragma unroll
                for (unsigned r = 0; r < Sub; ++r) {
                    float x[8];
                    raw[r].unpack(x);
#pragma unroll
                    for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                        for (unsigned l = 0; l < 8U; ++l) Site::fma(v[(o * Sub + r) * 8U + l], coefficient[o][l], x[l]);
                }
            }
        }
        lds_fence_barrier();
    };
    for (std::uint32_t k = 0; k < full; ++k) step(k, std::false_type{});
    if (full < chunks) step(full, std::true_type{});
    if constexpr (Rows > 8U) reduce_wide<Site, N, 8U>(v, lane); else reduce<Site, N, 8U>(v, lane);
    store_pairs<pow2u(Pairs)>(v[0], lane, [&](unsigned pair, float value) {
        if (pair < Pairs && g * Outs + pair / Sub < site.outputs) site.store(g * Outs + pair / Sub, first + pair % Sub, value);
    });
}

// BF16 VOPD kernel with the next chunk's activation rows prefetched (4 outputs x 4
// rows per wave, 4 waves per block). Loads retire in order, so a wave waiting for its
// activations also waits for every weight load issued before them: the next chunk's
// rows are requested at the top of each step, before that step's weight prefetch,
// which gives the DRAM weight loads two steps instead of one. The two raw buffers sit
// in v192..v207 and v208..v223 (vopd_chunk / vopd_chunk_b1). Same arithmetic as
// project_wide_rows_coef_kernel (and the same producer).
template <class Site, unsigned Waves = (Site::rows / 4U < 4U ? Site::rows / 4U : 4U)>
__global__ __launch_bounds__(32U * Waves) void project_wide_rows_vopd_bf16_kernel(Site site) {
    static_assert(sizeof(typename Site::Input) == 2U && Site::rows % (4U * Waves) == 0U && fused_fma_of<Site>());
    constexpr unsigned Outs = 4U, Sub = 4U, Blocks = Site::rows / Sub / Waves;
    __shared__ float4 coef[2][Outs * 64U];
    const unsigned lane = threadIdx.x & 31U, wave = uniform(threadIdx.x / 32U);
    const std::uint32_t width = site.width, chunks = (width + 255U) / 256U;
    const std::uint32_t g = blockIdx.x / Blocks;
    const unsigned first = ((blockIdx.x % Blocks) * Waves + wave) * Sub;
    VopdProducer<Site, Waves> producer;
    producer.init(site, g, wave, lane);
    const std::uint16_t* x_row[Sub];
#pragma unroll
    for (unsigned r = 0; r < Sub; ++r) x_row[r] = row_input(site, first + r);
    const auto load_rows = [&](unsigned (&w)[16], std::uint32_t k) {
        const std::uint32_t bytes = umin(8U * lane + 256U * k, width - 8U) * 2U;
#pragma unroll
        for (unsigned r = 0; r < Sub; ++r) {
            const uint4 q = *reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned char*>(x_row[r]) + bytes);
            w[4U * r] = q.x; w[4U * r + 1U] = q.y; w[4U * r + 2U] = q.z; w[4U * r + 3U] = q.w;
        }
    };
    float v[128]{};
    unsigned wa[16], wb[16];
    load_rows(wa, 0U);
    typename VopdProducer<Site, Waves>::Fetch ring[2]{producer.fetch(umin(1U, chunks - 1U)), producer.fetch(umin(2U, chunks - 1U))};
    producer.produce(producer.fetch(0U), coef[0]);
    lds_fence_barrier();
    const auto step = [&](std::uint32_t k, unsigned (&now)[16], unsigned (&later)[16], auto odd) {
        if (k + 1U < chunks) load_rows(later, k + 1U);
        const auto current = ring[0];
        ring[0] = ring[1];
        ring[1] = producer.fetch(umin(k + 3U, chunks - 1U));
        if (k + 1U < chunks) producer.produce(current, coef[(k + 1U) & 1U]);
        if (8U * lane + 256U * k < width) {
            const auto lds = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(&coef[k & 1U][lane]));
            if constexpr (decltype(odd)::value) vopd_chunk_b1(v, now, lds); else vopd_chunk(v, now, lds);
        }
        lds_fence_barrier();
    };
    std::uint32_t k = 0;
    for (; k + 1U < chunks; k += 2U) { step(k, wa, wb, std::false_type{}); step(k + 1U, wb, wa, std::true_type{}); }
    if (k < chunks) step(k, wa, wb, std::false_type{});
    if constexpr (Site::rows > 8U) reduce_wide<Site, 128U, 8U>(v, lane); else reduce<Site, 128U, 8U>(v, lane);
    store_pairs<16U>(v[0], lane, [&](unsigned pair, float value) {
        if (g * Outs + pair / Sub < site.outputs) site.store(g * Outs + pair / Sub, first + pair % Sub, value);
    });
}

// Lane-output prompt kernel (16/32/64 rows, widths that are whole 256-feature chunks). The same
// chains and tree as above, mapped differently: lane L of a wave owns outputs o0 = L, o1 = 32 + L of a
// 64-output group and four rows, and runs every leaf of their 8 (output, row) pairs itself. The 256
// leaves lambda = 8 L' + l (chain over features lambda + 256 k, k ascending) reduce in the fixed order of
// lambda's bits 7 (lane tree level 16), 6, 5, 4, 3 (level 1), then 2, 1, 0 (leaf tree), each addition
// Site::add(lower lambda, upper lambda). A wave takes the leaves in 16 subsets q = 0..15 of 16 chains
// lambda = j + 16 m (j = bitrev4(q), m = 0..15): a subset's chains run over all chunks, then its four
// first levels (lambda bits 7..4 = m bits 3..0) reduce in registers to one value, and the subsets'
// values form the last four levels (lambda bits 3..0 = j bits = q bits 0..3 reversed): subset q is the
// q-th leaf of that tree, so the tree streams with a binary-counter stack of four values per pair.
// Every addition is a register addition with known operands; nothing crosses lanes.
//
// x(r, f) is the same in every lane: the rows are packed per call into an FP32 scratch in step order
// (lane_pack_rows_kernel) and read as scalar operands, so each dual-issued pair is the two outputs of
// one (row, chain) sharing an SGPR (hip_q8_rows_lane_vopd.inc). The coefficients of a step (64
// outputs x 16 chains) are decoded with Site::coefficient once per block into LDS (double-buffered,
// one barrier per step) from weights repacked in step order (lane_pack_weights_kernel; cached per site
// type, see lane_weights). A block's W waves take the same outputs and consecutive row groups.
constexpr unsigned kLaneOutputs = 64U, kLaneRows = 4U;
__host__ __device__ constexpr unsigned bitrev4(unsigned q) {
    return ((q & 1U) << 3U) | ((q & 2U) << 1U) | ((q & 4U) >> 1U) | ((q & 8U) >> 3U);
}
#include "hip_q8_rows_lane_vopd.inc"
// Repacked weights of output group G (64 outputs; outputs past the last are zero): codes
// [G][q][k][o][m] (feature bitrev4(q) + 16 m + 256 k of output 64 G + o) and FP16 scale bits
// [G][k][o][b] (block 8 k + b, the block of chains m = 2 b, 2 b + 1).
template <class Site>
__global__ __launch_bounds__(256) void lane_pack_weights_kernel(Site site, unsigned char* codes, std::uint16_t* scales, std::uint32_t groups) {
    const std::uint32_t width = site.width, chunks = width / 256U;
    const std::uint64_t t = static_cast<std::uint64_t>(blockIdx.x) * 256U + threadIdx.x;
    if (t >= static_cast<std::uint64_t>(groups) * chunks * kLaneOutputs * 16U) return;
    const unsigned q = static_cast<unsigned>(t % 16U), o = static_cast<unsigned>(t / 16U % kLaneOutputs);
    const std::uint32_t k = static_cast<std::uint32_t>(t / (16U * kLaneOutputs) % chunks), G = static_cast<std::uint32_t>(t / (16U * kLaneOutputs * chunks));
    const std::uint32_t out = G * kLaneOutputs + o;
    unsigned word[4]{};
    std::uint16_t scale[8]{};
    if (out < site.outputs) {
        unsigned m; std::uint32_t row;
        const unsigned char* w = segment_row(site.segments, out, width, m, row);
        const unsigned j = bitrev4(q);
#pragma unroll
        for (unsigned c = 0; c < 16U; ++c) {
            const std::uint32_t f = j + 16U * c + 256U * k;
            word[c / 4U] |= static_cast<unsigned>(::strix::weight::hip::Q8RowsSource::code_at(w,f)) << (8U * (c % 4U));
        }
        if (q == 0U)
#pragma unroll
            for (unsigned b = 0; b < 8U; ++b) scale[b] = ::strix::weight::hip::Q8RowsSource::scale_at(w,8U*k+b);
    }
    *reinterpret_cast<uint4*>(codes + ((static_cast<std::uint64_t>(G) * 16U + q) * chunks + k) * 1024U + o * 16U) =
        make_uint4(word[0], word[1], word[2], word[3]);
    if (q == 0U) {
        auto* s = reinterpret_cast<uint4*>(scales + ((static_cast<std::uint64_t>(G) * chunks + k) * kLaneOutputs + o) * 8U);
        *s = make_uint4(scale[0] | static_cast<unsigned>(scale[1]) << 16U, scale[2] | static_cast<unsigned>(scale[3]) << 16U,
            scale[4] | static_cast<unsigned>(scale[5]) << 16U, scale[6] | static_cast<unsigned>(scale[7]) << 16U);
    }
}
// Rows as FP32 in step order: x[g][q][k][h][r][mm] = row 4 g + r, feature bitrev4(q) + 16 (8 h + mm) + 256 k
// (BF16 widened with the exact shift of load8).
template <class Site>
__global__ __launch_bounds__(256) void lane_pack_rows_kernel(Site site, float* x) {
    using Input = typename Site::Input;
    const std::uint32_t width = site.width, chunks = width / 256U;
    const std::uint32_t t = blockIdx.x * 256U + threadIdx.x;
    if (t >= Site::rows * width) return;
    if constexpr (requires { Site::grouped_rows; })
        x += static_cast<std::uint64_t>(blockIdx.y) * Site::rows * width;
    const unsigned mm = t % 8U, r = t / 8U % 4U, h = t / 32U % 2U;
    const std::uint32_t k = t / 64U % chunks, q = t / (64U * chunks) % 16U, g = t / (1024U * chunks);
    const std::uint32_t f = bitrev4(q) + 16U * (8U * h + mm) + 256U * k;
    const Input value = row_input(site, 4U * g + r)[f];
    if constexpr (sizeof(Input) == 2U) x[t] = __uint_as_float(static_cast<unsigned>(value) << 16U);
    else x[t] = value;
}
// LDS stage of two steps: [t][h][quad][o][4] coefficients, so lane L reads c(o, 8 h + 4 quad .. + 3) of
// o = L and o = 32 + L of step t with conflict-free ds_load_b128 (byte offsets 4096 t + 2048 h + 1024 quad
// + 512 (o / 32)). The chunk count is even, so a stage's two steps belong to one subset.
// Stage: steps per LDS stage (2, 4 or 8; one barrier per stage; 8 uses all 64 KB of LDS). Exp: 2 scalar-cache prefetch of the next pair's
// x (the default), else timing ablations (wrong results): 1 every wave reads rows 0..3, 4 / 8 no scalar /
// LDS operand loads, 16 no producer and barrier, 32 no producer, 64 no barrier.
template <class Site, unsigned W, unsigned Stage, unsigned Exp>
__global__ __launch_bounds__(32U * W) void project_wide_rows_lane_kernel(Site site, const unsigned char* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, const float* __restrict__ xs) {
    constexpr unsigned Threads = 32U * W, Per = 16U * kLaneOutputs / Threads, Blocks = Site::rows / (kLaneRows * W);
    static_assert(Site::rows % (kLaneRows * W) == 0U && (Per == 2U || Per == 4U || Per == 8U) && fused_fma_of<Site>());
    static_assert(Stage == 2U || Stage == 4U || Stage == 8U);
    __shared__ float4 coef[2][256U * Stage];
    const unsigned lane = threadIdx.x & 31U, wave = uniform(threadIdx.x / 32U);
    const std::uint32_t chunks = site.width / 256U, steps = 16U * chunks;
    const std::uint32_t G = blockIdx.x / Blocks, g = blockIdx.x % Blocks * W + wave;
    // Producer: thread t decodes chains pm .. pm + Per - 1 of output po in every step.
    const unsigned po = threadIdx.x / (16U / Per), pm = threadIdx.x % (16U / Per) * Per;
    const unsigned char* pcodes = codes + static_cast<std::uint64_t>(G) * 16U * chunks * 1024U + po * 16U + pm;
    const std::uint16_t* pscales = scales + (static_cast<std::uint64_t>(G) * chunks * kLaneOutputs + po) * 8U + pm / 2U;
    using Codes = std::conditional_t<Per == 2U, std::uint16_t, std::conditional_t<Per == 4U, std::uint32_t, std::uint64_t>>;
    using Scales = std::conditional_t<Per == 2U, std::uint16_t, std::conditional_t<Per == 4U, std::uint32_t, std::uint64_t>>;
    struct Fetch { Codes codes; Scales scales; };
    const auto fetch = [&](std::uint32_t s) {
        const std::uint32_t at = s < steps ? s : steps - 1U;
        Fetch result;
        ::strix::weight::hip::Q8RowsSource::load_lane(pcodes,pscales,at,chunks,result.codes,result.scales);
        return result;
    };
    const auto produce = [&](const Fetch& in, unsigned buffer, unsigned t) {
        float c[Per];
#pragma unroll
        for (unsigned i = 0; i < Per; ++i)
            c[i] = Site::coefficient(static_cast<unsigned>(in.scales >> (16U * (i / 2U))) & 0xffffU,
                static_cast<std::int8_t>(static_cast<std::uint64_t>(in.codes) >> (8U * i)));
        float* target = reinterpret_cast<float*>(coef[buffer] + 256U * t);
#pragma unroll
        for (unsigned i = 0; i < Per; i += (Per < 4U ? Per : 4U)) {
            const unsigned m = pm + i;
            float* at = target + ((m / 8U * 2U + m % 8U / 4U) * kLaneOutputs + po) * 4U + m % 4U;
            if constexpr (Per == 2U) *reinterpret_cast<float2*>(at) = make_float2(c[0], c[1]);
            else *reinterpret_cast<float4*>(at) = make_float4(c[i], c[i + 1U], c[i + 2U], c[i + 3U]);
        }
    };
    // Step s reads its rows' x values at xs + ((g * steps + s) * 2 + h) * 32 (scalar loads in the steps).
    if constexpr (requires { Site::grouped_rows; })
        xs += static_cast<std::uint64_t>(blockIdx.y) * Site::rows * site.width;
    const float* xw = xs + static_cast<std::uint64_t>((Exp & 1U) ? 0U : g) * steps * 64U;
    float acc[128];
    float stack[8][4], result[8];
    // Stage u (steps Stage u ..) is in buffer u % 2; the fetches of the next two stages are in flight.
    Fetch ring[2U * Stage];
#pragma unroll
    for (unsigned t = 0; t < 2U * Stage; ++t) ring[t] = fetch(Stage + t);
#pragma unroll
    for (unsigned t = 0; t < Stage; ++t) produce(fetch(t), 0U, t);
    lds_fence_barrier();
    for (std::uint32_t s = 0, q = 0, k = 0; s < steps; s += 2U) {
        // Steps s, s + 1 read stage buffer s / Stage % 2 (written before the last barrier); the next stage
        // goes to the other buffer, whose readers (the previous stage) all passed that barrier.
        const std::uint32_t u = s / Stage, t0 = s % Stage;
        const auto* xp = static_cast<const void*>(xw + static_cast<std::uint64_t>(s) * 64U);
        const auto lds = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(&coef[u & 1U][256U * t0 + lane]));
        const auto* xn = static_cast<const void*>(xw + static_cast<std::uint64_t>(s + 2U < steps ? s + 2U : s) * 64U);
        if constexpr ((Exp & 4U) != 0U) lane_steps_nox(acc, xp, xn, lds);
        else if constexpr ((Exp & 8U) != 0U) lane_steps_noc(acc, xp, xn, lds);
        else if constexpr ((Exp & 2U) != 0U) { if (k == 0U) lane_steps_first_prefetch(acc, xp, xn, lds); else lane_steps_prefetch(acc, xp, xn, lds); }
        else if (k == 0U) lane_steps_first(acc, xp, xn, lds); else lane_steps(acc, xp, xn, lds);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
        if constexpr (requires { site.capture_partial(acc[0]); }) {
#pragma unroll
            for (unsigned p = 0; p < 128U; ++p) site.capture_partial(acc[p]);
        }
#endif
        if (t0 + 2U == Stage) {
            if (s + 2U < steps && !(Exp & 48U))
#pragma unroll
                for (unsigned t = 0; t < Stage; ++t) produce(ring[t], (u + 1U) & 1U, t);
#pragma unroll
            for (unsigned t = 0; t < Stage; ++t) { ring[t] = ring[Stage + t]; ring[Stage + t] = fetch((u + 3U) * Stage + t); }
            if constexpr (!(Exp & 80U)) lds_barrier();
        }
        k += 2U;
        if (k == chunks) {
            // Subset q: levels lambda bits 7..4 in registers, then leaf q of the bits 3..0 tree. Sites that
            // declare their tree addition's operand order run the first levels as dual-issued additions.
            if constexpr (requires { Site::tree_upper_src0; }) {
#ifdef STRIX_Q8_ROWS_LANE_FLIP_TREE
                // Negative control for the fixture: the opposite operand order.
                if constexpr (!Site::tree_upper_src0) lane_tree_upper_first(acc); else lane_tree_lower_first(acc);
#else
                if constexpr (Site::tree_upper_src0) lane_tree_upper_first(acc); else lane_tree_lower_first(acc);
#endif
            } else {
#pragma unroll
                for (unsigned p = 0; p < 8U; ++p) {
                    float* c = acc + 16U * p;
#pragma unroll
                    for (unsigned h = 8U; h > 0U; h /= 2U)
#pragma unroll
                        for (unsigned m = 0; m < h; ++m) c[m] = Site::add(c[m], c[m + h]);
                }
            }
#pragma unroll
            for (unsigned p = 0; p < 8U; ++p) {
                float v = acc[16U * p];
                bool carry = true;
#pragma unroll
                for (unsigned b = 0; b < 4U; ++b)
                    if (carry) {
                        if ((q >> b) & 1U) v = Site::add(stack[p][b], v);
                        else { stack[p][b] = v; carry = false; }
                    }
                if (carry) result[p] = v;
            }
            k = 0U; ++q;
        }
    }
#pragma unroll
    for (unsigned p = 0; p < 8U; ++p) {
        const std::uint32_t out = G * kLaneOutputs + (p / 4U) * 32U + lane;
        if (out < site.outputs) site.store(out, kLaneRows * g + p % 4U, result[p]);
    }
}

// Dense A8 (numerical profile dense-a8-v1): Q8_0 weights x per-32 int8 activations.
//
// Quantizer, row r, block b (x = the BF16/FP32 activations as FP32):
//   any x non-finite      -> delta = NaN (0x7fc00000), codes 0
//   amax = max |x|; tiny = 0 < amax < 2^-119
//   delta = amax == 0 || tiny ? 1 : amax / 127          (IEEE division, round to nearest even)
//   code  = tiny ? 0 : clamp(rint(x / delta), -127, 127)
// Projection, row r, output n, blocks in ascending order:
//   acc = +0
//   acc = fma(float(d_w[n][b]) * delta[r][b], float(sum_k q_w[n][b][k] * code[r][b][k]), acc)
//   y   = isnan(acc) ? 0x7fc00000 : acc, then the site's store
// The int32 block dot is exact in any order (|sum| < 2^20, so its float is exact); the FP32
// product, the FMA and the ascending block chain are the contract. Every form below runs
// that chain, so a row gets the same bits from R1 decode, a 2..8-row window (dot4 form)
// and a 16/32/64-row prompt window (iu8 WMMA form).
//
// One quantizer launch per projection launch writes the rows' codes (int8 [row][feature])
// and deltas (FP32 [block * pitch + row]) into a scratch slot of the site's family. Sites of at
// most kDenseA8Rows rows use the pitch-64 slots; prompt sites of up to kDenseA8WideRows rows (one
// launch per 256 prompt rows: each weight byte streams once per 256 rows, not per 64) use the
// pitch-256 slots. The site's coefficient/fma/add are not used; its store receives y.
constexpr std::uint32_t kDenseA8Families = 4U;
constexpr std::uint64_t kDenseA8CodeBytes = std::uint64_t{kDenseA8Rows} * kDenseA8MaxWidth;
constexpr std::uint64_t kDenseA8SlotBytes = kDenseA8CodeBytes + std::uint64_t{kDenseA8MaxWidth / 32U} * kDenseA8Rows * 4U;
constexpr std::uint64_t kDenseA8WideCodeBytes = std::uint64_t{kDenseA8WideRows} * kDenseA8MaxWidth;
constexpr std::uint64_t kDenseA8WideSlotBytes = kDenseA8WideCodeBytes + std::uint64_t{kDenseA8MaxWidth / 32U} * kDenseA8WideRows * 4U;
template <unsigned Rows> constexpr std::uint32_t dense_a8_pitch() { return Rows <= kDenseA8Rows ? kDenseA8Rows : kDenseA8WideRows; }
constexpr std::uint32_t kDenseA8CanonicalNan = 0x7fc00000U;
// Widths the dense A8 forms accept: whole 64-feature block pairs (dword-aligned Q8 rows).

struct DenseA8Slot { std::int8_t* codes; float* deltas; };
inline unsigned char* dense_a8_pool() {
    static unsigned char* const pool = [] {
        void* p = nullptr;
        if (hipMalloc(&p, kDenseA8SlotBytes * 2U * kDenseA8Families) != hipSuccess)
            throw std::runtime_error("q8_rows: dense A8 scratch allocation failed");
        return static_cast<unsigned char*>(p);
    }();
    return pool;
}
// Allocates the scratch before any launch (e.g. ahead of stream capture).
inline void dense_a8_reserve() { static_cast<void>(dense_a8_pool()); }
// Two slots per family, alternating per launch: projections are barrier-ordered, so a
// quantizer launched any-order overlaps at most the projection of the other slot.
inline DenseA8Slot dense_a8_slot(unsigned family) {
    static std::atomic<unsigned> turn[kDenseA8Families]{};
    family %= kDenseA8Families;
    const unsigned slot = family * 2U + (turn[family].fetch_add(1U, std::memory_order_relaxed) & 1U);
    auto* base = dense_a8_pool() + slot * kDenseA8SlotBytes;
    return {reinterpret_cast<std::int8_t*>(base), reinterpret_cast<float*>(base + kDenseA8CodeBytes)};
}
// Pitch-256 slots (prompt sites of more than 64 rows), allocated on first use.
inline DenseA8Slot dense_a8_wide_slot(unsigned family) {
    static unsigned char* const pool = [] {
        void* p = nullptr;
        if (hipMalloc(&p, kDenseA8WideSlotBytes * 2U * kDenseA8Families) != hipSuccess)
            throw std::runtime_error("q8_rows: dense A8 wide scratch allocation failed");
        return static_cast<unsigned char*>(p);
    }();
    static std::atomic<unsigned> turn[kDenseA8Families]{};
    family %= kDenseA8Families;
    const unsigned slot = family * 2U + (turn[family].fetch_add(1U, std::memory_order_relaxed) & 1U);
    auto* base = pool + slot * kDenseA8WideSlotBytes;
    return {reinterpret_cast<std::int8_t*>(base), reinterpret_cast<float*>(base + kDenseA8WideCodeBytes)};
}
template <class Site> constexpr unsigned a8_family_of() {
    if constexpr (requires { Site::a8_family; }) return Site::a8_family; else return 0U;
}

__device__ __forceinline__ float dense_a8_canonical(float v) { return v != v ? __uint_as_float(kDenseA8CanonicalNan) : v; }
template <unsigned D> __device__ __forceinline__ int lane_xor_int(int v) {
    return STRIX_HIP_MOV_DPP_ROW_SHARE_XMASK(v, 0x160 | static_cast<int>(D), 0xf, 0xf, false);
}

// One block's quarter (8 features; the block's four lanes form one DPP quad): codes packed
// little-endian into two words, and the block's delta.
__device__ __forceinline__ void dense_a8_quantize8(const float (&x)[8], unsigned (&word)[2], float& delta) {
#pragma clang fp contract(off)
    int bad = 0;
    float amax = 0.0F;
#pragma unroll
    for (unsigned l = 0; l < 8U; ++l) { bad |= !isfinite(x[l]); amax = fmaxf(amax, fabsf(x[l])); }
    bad |= lane_xor_int<1U>(bad); bad |= lane_xor_int<2U>(bad);
    amax = fmaxf(amax, lane_xor<1U>(amax)); amax = fmaxf(amax, lane_xor<2U>(amax));
    const bool tiny = amax > 0.0F && amax < 0x1p-119F;
    delta = bad ? __uint_as_float(kDenseA8CanonicalNan) : amax == 0.0F || tiny ? 1.0F : __fdiv_rn(amax, 127.0F);
    word[0] = word[1] = 0U;
#pragma unroll
    for (unsigned l = 0; l < 8U; ++l) {
        const float rounded = bad || tiny ? 0.0F : rintf(__fdiv_rn(x[l], delta));
        const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
        word[l / 4U] |= (static_cast<unsigned>(code) & 0xffU) << (8U * (l % 4U));
    }
}
// Four threads per block, 8 features each; rows * width / 8 is a multiple of four, so the
// grid tail drops whole quads.
template <class Site>
__global__ __launch_bounds__(kThreads) void dense_a8_quantize_kernel(Site site, std::int8_t* codes, float* deltas) {
    const std::uint32_t width = site.width, groups = width / 8U;
    const std::uint32_t item = blockIdx.x * kThreads + threadIdx.x;
    if (item >= Site::rows * groups) return;
    const unsigned r = item / groups;
    const std::uint32_t g = item % groups;
    float x[8];
    load8(row_input(site, r) + 8U * g, x);
    unsigned word[2];
    float delta;
    dense_a8_quantize8(x, word, delta);
    *reinterpret_cast<uint2*>(codes + static_cast<std::uint64_t>(r) * width + 8U * g) = make_uint2(word[0], word[1]);
    if (!(g & 3U)) deltas[(g / 4U) * dense_a8_pitch<Site::rows>() + r] = delta;
}

// Producer-side quantizer: the 32 lanes of a full wave hold one block's activations (lane =
// feature). Same values as dense_a8_quantize8; `code` and `delta` point at the slot entries of
// this lane's feature and of the block (only lane 0 writes the delta).
__device__ __forceinline__ void dense_a8_quantize_lane(float x, std::int8_t* code, float* delta) {
#pragma clang fp contract(off)
    const bool bad = __ballot(!isfinite(x)) != 0;
    float amax = fabsf(x);
#pragma unroll
    for (int d = 16; d != 0; d /= 2) amax = fmaxf(amax, strix::hip_wave32_dpp::xor32(amax, d));
    const bool tiny = amax > 0.0F && amax < 0x1p-119F;
    const float scale = bad ? __uint_as_float(kDenseA8CanonicalNan) : amax == 0.0F || tiny ? 1.0F : __fdiv_rn(amax, 127.0F);
    const float rounded = bad || tiny ? 0.0F : rintf(__fdiv_rn(x, scale));
    *code = static_cast<std::int8_t>(static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded))));
    if ((threadIdx.x & 31U) == 0U) *delta = scale;
}

using DenseA8Dword4=::strix::weight::hip::DenseA8Dword4;
// Nine dwords from the block's dword-aligned start: an even block starts at its scale and
// its codes sit two bytes in; an odd block starts two bytes before its scale (the previous
// block's last codes) and its codes are dwords 1..8. Q8 rows hold an even block count, so
// neither reads outside the row.
template <class Site> constexpr bool mall_nontemporal_of() {
    if constexpr (requires { Site::mall_nontemporal; }) return Site::mall_nontemporal;
    else return false;
}
template <class Site> struct MallNontemporalSite : Site {
    static constexpr bool mall_nontemporal = true;
};
template <bool Q6, class Site, class Launch>
void launch_dense_a8_cache_policy(const Site& site, Launch&& launch) {
    if constexpr (!Q6 && requires { Site::allow_mall_nontemporal; }) {
        static const bool enabled = strix::envcfg::flag("STRIX_EXPERIMENTAL_MALL_SHARED_DOWN_NT", false);
        if (enabled) {
            launch(MallNontemporalSite<Site>{site});
            return;
        }
    }
    launch(site);
}
template<unsigned Outs,bool Nontemporal=false> using DenseA8Weights=::strix::weight::hip::Q8SignedSource::Weights<Outs,Nontemporal>;
template<unsigned Outs> using DenseA8Q6Weights=::strix::weight::hip::Q6SignedSource::Weights<Outs>;
using DenseA8Dword2=::strix::weight::hip::DenseA8Dword2;
// Program order of one wave's LDS accesses (the chain slots are wave-private).
__device__ __forceinline__ void wave_lds_order() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// 1..8 rows (R1 decode included). A wave owns Outs outputs at a time; lane l takes block
// 32s + l of every 32-block superchunk s (whole blocks: eight dot4 per row, no lane
// reduction) and writes (d_w * delta, float(dot)) of each (output, row) pair to its wave's
// LDS slots; lane p < Pairs then runs pair p's chain over the superchunk's blocks in
// ascending order. Weights stream two superchunks ahead through the wave's whole sequence
// of (output group, superchunk) steps.
//
// The grid is persistent (no more blocks than are resident, waves loop over output groups),
// so a kernel queued after it without a barrier can start alongside it. Staged (small rows x
// width): each block quantizes the rows into LDS once (codes [row][feature], deltas
// [block * Rows + row]); otherwise the rows come pre-quantized from the scratch slot.
// Q6: the segments hold Q6P32 copies (q6_site); the same codes and scales, so the same bits.
template <class Site> constexpr unsigned dense_a8_outs_of() {
    if constexpr (requires { Site::dense_a8_outs; }) return Site::dense_a8_outs;
    else return Site::rows <= 2U ? 1U : 2U;
}
template <unsigned Rows> constexpr std::uint64_t dense_a8_stage_bytes(std::uint64_t width) { return Rows * width + Rows * (width / 32U) * 4U; }
template <class Site> constexpr unsigned dense_a8_width_of() {
    if constexpr (requires { Site::dense_a8_width; }) return Site::dense_a8_width;
    else return 0U;
}
template <class Site> constexpr unsigned dense_a8_chain_blocks_of() {
    constexpr auto width = dense_a8_width_of<Site>();
    static_assert(!width || (width % 64U == 0U && width <= 8192U));
    return width && width < 1024U ? width / 32U : 32U;
}
template <class Site, unsigned Outs, bool Staged, bool Q6 = false>
__global__ __launch_bounds__(kThreads) void project_rows_dense_a8_kernel(Site site, const std::int8_t* codes, const float* deltas) {
#pragma clang fp contract(off)
    constexpr unsigned Rows = Site::rows, Pairs = Outs * Rows, Depth = 2U;
    static_assert(Rows <= 8U && Pairs <= 16U);
    constexpr unsigned ChainBlocks = dense_a8_chain_blocks_of<Site>();
    __shared__ float2 chain[kWaves][Pairs][ChainBlocks + 1U];
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const std::uint32_t width = dense_a8_width_of<Site>() ? dense_a8_width_of<Site>() : site.width;
    const std::uint32_t blocks = width / 32U, supers = (blocks + 31U) / 32U;
    const std::uint32_t groups = (site.outputs + Outs - 1U) / Outs, first = blockIdx.x * kWaves + wave;
    const std::uint32_t step = gridDim.x * kWaves;
    const std::uint32_t steps = first < groups ? (groups - first + step - 1U) / step * supers : 0U;
    // Block 32s + l has the parity of l: byte selectors and scale half of the nine dwords.
    const unsigned odd = lane & 1U, select = odd ? 0x07060504U : 0x05040302U, shift = odd ? 16U : 0U;
    // Lanes past the last block repeat it; the chain never reads their slots.
    constexpr bool planes4 = requires { Site::planes4; };
    using Weights = std::conditional_t<planes4, ::strix::weight::hip::Q8Planes4SignedWeights<Outs>,
        std::conditional_t<Q6, DenseA8Q6Weights<Outs>, DenseA8Weights<Outs, mall_nontemporal_of<Site>()>>>;
    const auto fetch = [&](std::uint32_t t, Weights& into) {
        const std::uint32_t g = first + t / supers * step;
        using Format = std::conditional_t<planes4, RowsPlanes4Format, RowsFormat<Q6>>;
        typename Format::Row w[Outs];
        if constexpr (planes4) {
            Format::rows(site.segments, g, site.outputs, width, w, site.packed_segments);
        } else if constexpr (Q6) {
            // Rows straight from the kernel argument (global pointers; each lane reads its own block).
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) w[o] = segment_row_q6(site.segments, std::min<std::uint32_t>(g * Outs + o, site.outputs - 1U), width);
        } else group_rows(site.segments, g, site.outputs, width, w);
        into.load(w, std::min<std::uint32_t>(32U * (t % supers) + lane, blocks - 1U));
    };
    Weights next[Depth];
#pragma unroll
    for (unsigned d = 0; d < Depth; ++d) if (d < steps) fetch(d, next[d]);
    auto* stage = reinterpret_cast<std::int8_t*>(q8_rows_lds);
    auto* stage_delta = reinterpret_cast<float*>(q8_rows_lds + Rows * width);
    if constexpr (Staged) {
        for (std::uint32_t item = threadIdx.x; item < Rows * (width / 8U); item += kThreads) {
            const unsigned r = item / (width / 8U);
            const std::uint32_t g = item % (width / 8U);
            float x[8];
            load8(row_input(site, r) + 8U * g, x);
            unsigned word[2];
            float delta;
            dense_a8_quantize8(x, word, delta);
            *reinterpret_cast<uint2*>(stage + r * width + 8U * g) = make_uint2(word[0], word[1]);
            if (!(g & 3U)) stage_delta[(g / 4U) * Rows + r] = delta;
        }
        __syncthreads();
    }
    float acc = 0.0F;
    std::uint32_t s = 0, g = first;
    for (std::uint32_t t = 0; t < steps; ++t) {
        const std::uint32_t b = min(32U * s + lane, blocks - 1U);
        int4 x[Rows][2];
        float delta[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const auto* a = reinterpret_cast<const int4*>((Staged ? stage : codes) + static_cast<std::uint64_t>(r) * width + 32U * b);
            x[r][0] = a[0]; x[r][1] = a[1];
            delta[r] = Staged ? stage_delta[b * Rows + r] : deltas[b * kDenseA8Rows + r];
        }
        const auto current = next[0];
#pragma unroll
        for (unsigned d = 1; d < Depth; ++d) next[d - 1U] = next[d];
        if (t + Depth < steps) fetch(t + Depth, next[Depth - 1U]);
        wave_lds_order();
#pragma unroll
        for (unsigned o = 0; o < Outs; ++o) {
            int q[8];
            float dw;
            if constexpr (Q6 || planes4) {
                current.codes(o, q);
                dw = __half2float(__ushort_as_half(static_cast<unsigned short>(current.d[o])));
            } else {
#pragma unroll
                for (unsigned k = 0; k < 8U; ++k) q[k] = static_cast<int>(__builtin_amdgcn_perm(current.d[o][k + 1U], current.d[o][k], select));
                dw = __half2float(__ushort_as_half(static_cast<unsigned short>((current.d[o][0] >> shift) & 0xffffU)));
            }
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const int a[8]{x[r][0].x, x[r][0].y, x[r][0].z, x[r][0].w, x[r][1].x, x[r][1].y, x[r][1].z, x[r][1].w};
                int dot = 0;
#pragma unroll
                for (unsigned k = 0; k < 8U; ++k) dot = STRIX_HIP_SUDOT4(true, a[k], true, q[k], dot, false);
                if (lane < ChainBlocks)
                    chain[wave][o * Rows + r][lane] = make_float2(dw * delta[r], static_cast<float>(dot));
            }
        }
        wave_lds_order();
        if (lane < Pairs) {
            const std::uint32_t count = min(ChainBlocks, blocks - 32U * s);
#pragma unroll
            for (unsigned j = 0; j < ChainBlocks; ++j)
                if (j < count) { const float2 c = chain[wave][lane][j]; acc = __builtin_fmaf(c.x, c.y, acc);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
                    if constexpr (requires { site.capture_partial(acc); }) site.capture_partial(acc);
#endif
                }
        }
        if (++s == supers) {
            if (lane < Pairs) {
                const std::uint32_t out = g * Outs + lane / Rows;
                if (out < site.outputs) site.store(out, lane % Rows, dense_a8_canonical(acc));
            }
            acc = 0.0F; s = 0; g += step;
        }
    }
}

#include "core/lowprec_hip/bound_q8_a8.hpp"

// Persistent grids never exceed the blocks that are resident at once.
template <auto Kernel, unsigned Threads> unsigned resident_blocks(std::uint32_t lds_bytes) {
    static std::atomic<std::uint64_t> cached{0};
    const auto hit = cached.load(std::memory_order_relaxed);
    if (hit && hit >> 32U == lds_bytes) return static_cast<unsigned>(hit);
    int per_unit = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_unit, Kernel, static_cast<int>(Threads), lds_bytes) != hipSuccess ||
        per_unit <= 0)
        per_unit = 1;
    const auto blocks = static_cast<unsigned>(per_unit) * compute_units();
    cached.store(static_cast<std::uint64_t>(lds_bytes) << 32U | blocks, std::memory_order_relaxed);
    return blocks;
}

// The Q6P32 copy of every segment, or false when any segment has none (or its
// registered shape differs from the segment's outputs x width).
template <class Site> bool q6_site(const Site& site, Site& result) {
    if (!q6p::registered_count()) return false;
    result = site;
    for (unsigned m = 0; m < site.segments.count; ++m) {
        const auto seg_rows = site.segments.first[m + 1U] - site.segments.first[m];
        const auto t = q6p::find_q6p32_slice(site.segments.weights[m], seg_rows, site.width, true);
        if (!t) return false;
        result.segments.weights[m] = t->base;
    }
    return true;
}
// A decode-window replacement is selected for the whole site so the step, drafter, and verifier read one weight image.
template <class Site> bool q6_decode_window_site(const Site& site) {
    if (!q6p::registered_count()) return false;
    for (unsigned m = 0; m < site.segments.count; ++m) {
        const auto seg_rows = site.segments.first[m + 1U] - site.segments.first[m];
        const auto t = q6p::find_q6p32_slice(site.segments.weights[m], seg_rows, site.width, false);
        if (!t || !t->lossy || !t->replace_decode_windows) return false;
    }
    return true;
}

// Rows > 8 tuning overrides: STRIX_Q8_ROWS_WIDE_KERNEL = 0 (one output group per wave,
// project_wide_rows_kernel), 1 (shared coefficients, C++ FMA chains) or 2 (default:
// the VOPD kernels where the site allows them); STRIX_Q8_ROWS_WIDE_SUB = 2/4/8/16 rows
// per wave for kernels 0 and 1; STRIX_Q8_ROWS_WIDE_STAGE=1 the LDS-staged kernel.
inline unsigned wide_sub() { static const unsigned sub = strix::env_number<unsigned>("STRIX_Q8_ROWS_WIDE_SUB", 0U); return sub; }
inline unsigned wide_kernel() { static const unsigned kernel = strix::env_number<unsigned>("STRIX_Q8_ROWS_WIDE_KERNEL", 2U); return kernel; }
inline bool wide_stage() { static const bool stage = strix::env_number<unsigned>("STRIX_Q8_ROWS_WIDE_STAGE", 0U) == 1U; return stage; }
// STRIX_Q8_ROWS_STEPPED: 0 = off, 1 = every window that the whole-row staging cannot hold
// (three or more rows), unset = the measured geometry admission of stepped_span().
inline int stepped_policy() { static const int policy = strix::envcfg::integer("STRIX_Q8_ROWS_STEPPED", -1); return policy; }
// Columns of a stepped window in units of 256 (512 columns: 16 KiB of FP32 rows at eight rows, double buffered).
constexpr unsigned kSteppedSpan = 2U;
// Columns per staged window in units of 256 (0 = not admitted). The window of
// every row, double buffered, must fit the LDS; rows must be 16-byte aligned.
template <class Site> unsigned stepped_span(const Site& site) {
    constexpr unsigned Span = kSteppedSpan;
    if (stepped_policy() == 0 || Site::rows < 3U || Site::rows > 8U) return 0U;
    if (2U * Site::rows * 256U * Span * sizeof(typename Site::Input) > strix::core::gemv_rows::lds_limit) return 0U;
    for (unsigned r = 0; r < Site::rows; ++r)
        if (reinterpret_cast<std::uintptr_t>(site.input[r]) % 16U) return 0U;
    if (stepped_policy() == 1) return Span;
    // Measured admission (cold weights, the decode regime, gfx1151): FP32 rows of the output
    // projection roles it was measured on (strix/projection_role_policy.hpp kQ8SteppedMeasured)
    // at 3, 6 and 7 rows (4 and 8 keep the VOPD kernels; 5 rows and BF16 rows measured no gain).
    return sizeof(typename Site::Input) == 4U && strix::projection_role::q8_stepped_measured(site.width, site.outputs) &&
        (Site::rows == 3U || Site::rows == 6U || Site::rows == 7U) ? Span : 0U;
}
inline unsigned narrow_vopd() { static const unsigned vopd = strix::env_number<unsigned>("STRIX_Q8_ROWS_VOPD", 1U); return vopd; }
// STRIX_Q8_ROWS_WIDE_FP32_MIN: narrowest FP32 input the wide (T >= 16) VOPD coefficient kernel takes.
// 512 includes the shared down projection (640 wide): 130 -> 100 us per T=64 call after reduce_wide.
inline unsigned wide_fp32_min_width() { static const unsigned w = strix::env_number<unsigned>("STRIX_Q8_ROWS_WIDE_FP32_MIN", 512U); return w; }
inline unsigned narrow_fp32_min_width() { static const unsigned w = strix::env_number<unsigned>("STRIX_Q8_ROWS_VOPD_FP32_MIN", 1024U); return w; }
// Rows <= 8 whose quantized activations and chain slots fit one block's LDS quantize them in
// the projection kernel (no quantizer launch; measured faster in 8-row MTP windows even at one
// block per CU). STRIX_DENSE_A8_STAGE=0 never stages, =1 stages only up to kDenseA8StageBytes.
inline unsigned dense_a8_stage_mode() {
    static const unsigned mode = [] { const char* v = ::strix::levers::raw("STRIX_DENSE_A8_STAGE"); return v ? static_cast<unsigned>(std::atoi(v)) : 2U; }();
    return mode;
}
constexpr std::uint64_t kDenseA8StageBytes = 24U * 1024U;
// GSQ-RCO dense A8 (opt-in by typed segments): the dense A8 quantizer and ascending
// per-block FMA chain with segments of other GGUF types (gsq_a8_groups.hpp dense_group / dense_entry).
// A one-scale type's block (32 weights) enters the chain as (s * delta, float(I)) exactly like Q8_0;
// halves / min types as (v, 1) with v = (s0 * delta) * float(I0) + (s1 * delta) * float(I1) or
// (s0 * delta) * float(I) - (s1 * delta) * float(S). Q8_0 segments of a typed site keep their Q8 bits.
// Lane l takes block 32s + l of every 32-block superchunk (as project_rows_dense_a8_kernel) and the
// chain runs over the superchunk in ascending order; R1 and 2..8-row windows give a row the same bits.
// Dense A8 admits Q8_0 and, with STRIX_GSQ_Q20_A8=1 (GSQ-RCO files), the GSQ dense types.
inline bool gsq_dense_enabled() {
    static const bool on = [] { const char* v = ::strix::levers::raw("STRIX_GSQ_Q20_A8"); return v && v[0] == '1' && !v[1]; }();
    return on;
}
inline bool dense_a8_type(std::uint32_t type) { return type == 8U || (gsq_dense_enabled() && gsq_a8::dense_type(type)); }
inline std::uint32_t segment_type(std::uint32_t type) { return type == 8U ? 0U : type; }
inline bool gsq_segments(const Segments& s) {
    for (unsigned m = 0; m < s.count; ++m) if (s.types[m] != 0U && s.types[m] != 8U) return true;
    return false;
}
template <class F>
__device__ __forceinline__ void gsq_dense_dispatch(std::uint32_t type, F&& f) {
    switch (type) {
    case 2U: f.template operator()<2U>(); break;
    case 6U: f.template operator()<6U>(); break;
    case 11U: f.template operator()<11U>(); break;
    case 12U: f.template operator()<12U>(); break;
    case 13U: f.template operator()<13U>(); break;
    case 14U: f.template operator()<14U>(); break;
    case 20U: f.template operator()<20U>(); break;
    case 23U: f.template operator()<23U>(); break;
    case 42U: f.template operator()<42U>(); break;
    default: f.template operator()<8U>(); break;
    }
}
template <class Site, unsigned Outs>
__global__ __launch_bounds__(kThreads) void project_rows_dense_a8_gsq_kernel(Site site, const std::int8_t* codes, const float* deltas) {
#pragma clang fp contract(off)
    constexpr unsigned Rows = Site::rows, Pairs = Outs * Rows;
    static_assert(Rows <= 8U && Pairs <= 16U);
    constexpr unsigned ChainBlocks = 32U;
    __shared__ float2 chain[kWaves][Pairs][ChainBlocks + 1U];
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const std::uint32_t width = site.width, blocks = width / 32U, supers = (blocks + 31U) / 32U;
    const std::uint32_t groups = (site.outputs + Outs - 1U) / Outs;
    for (std::uint32_t g = blockIdx.x * kWaves + wave; g < groups; g += gridDim.x * kWaves) {
        float acc = 0.0F;
        for (std::uint32_t s = 0; s < supers; ++s) {
            const std::uint32_t b = min(32U * s + lane, blocks - 1U);
            int a[Rows][8];
            float delta[Rows];
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const auto* p = reinterpret_cast<const int4*>(codes + static_cast<std::uint64_t>(r) * width + 32U * b);
                const int4 x0 = p[0], x1 = p[1];
                a[r][0] = x0.x; a[r][1] = x0.y; a[r][2] = x0.z; a[r][3] = x0.w;
                a[r][4] = x1.x; a[r][5] = x1.y; a[r][6] = x1.z; a[r][7] = x1.w;
                delta[r] = deltas[b * kDenseA8Rows + r];
            }
            wave_lds_order();
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) {
                const std::uint32_t out = min(g * Outs + o, site.outputs - 1U);
                unsigned m;
                std::uint32_t local;
                ::strix::decode::locate(site.segments.first, site.segments.count, out, m, local);
                const std::uint32_t type = site.segments.types[m] ? site.segments.types[m] : 8U;
                const unsigned char* row = site.segments.weights[m] +
                    static_cast<std::uint64_t>(local) * gsq_a8::dense_row_bytes(type, width);
                gsq_dense_dispatch(type, [&]<std::uint32_t T>() {
                    const auto x = gsq_a8::dense_group<T>(row, b);
#pragma unroll
                    for (unsigned r = 0; r < Rows; ++r) {
                        const float2 e = gsq_a8::dense_entry<T>(x, a[r], delta[r]);
                        if (lane < ChainBlocks) chain[wave][o * Rows + r][lane] = e;
                    }
                });
            }
            wave_lds_order();
            if (lane < Pairs) {
                const std::uint32_t count = min(ChainBlocks, blocks - 32U * s);
#pragma unroll
                for (unsigned j = 0; j < ChainBlocks; ++j)
                    if (j < count) { const float2 c = chain[wave][lane][j]; acc = __builtin_fmaf(c.x, c.y, acc); }
            }
        }
        if (lane < Pairs) {
            const std::uint32_t out = g * Outs + lane / Rows;
            if (out < site.outputs) site.store(out, lane % Rows, dense_a8_canonical(acc));
        }
    }
}
template <class Site> void launch_dense_a8_gsq(const Site& site, const DenseA8Slot& slot, hipStream_t stream) {
    constexpr unsigned Outs = dense_a8_outs_of<Site>();
    const unsigned groups = (site.outputs + Outs - 1U) / Outs;
    constexpr auto kernel = project_rows_dense_a8_gsq_kernel<Site, Outs>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(std::min((groups + kWaves - 1U) / kWaves, resident_blocks<kernel, kThreads>(0U))), dim3(kThreads), 0,
        stream, site, slot.codes, slot.deltas);
}

// Dense A8. Rows <= 8 whose activations fit LDS: one persistent launch that quantizes them
// per block (the 6144-wide 3..8-row inputs do not fit; windows quantize those in their
// producers, launch_dense_a8_quantized). Otherwise one quantizer launch into the family's
// scratch slot (any-order when the caller allows it; it writes only the slot no queued
// projection reads) and one barrier-ordered projection launch (dot4 rows <= 8, WMMA
// 16/32/64).
#include "moe_core/dense_a8_small.inc"
// (hip_q8_rows_iu4.hpp: its core includes are at the top of this file)
#include "core/lowprec_hip/bound_w4a16.hpp"
#if defined(STRIX_Q8_ROWS_ROT_LUT)
#include "core/lowprec_hip/bound_rot_lut.hpp"
#endif

template <class Site> void launch_dense_a8(const Site& site, hipStream_t stream, bool any_order) {
    static_assert(Site::rows <= 8U || (Site::rows % 16U == 0U && Site::rows <= kDenseA8WideRows));
    if constexpr (dense_a8_width_of<Site>())
        if (site.width != dense_a8_width_of<Site>())
            throw std::invalid_argument("q8_rows: dense A8 fixed-width contract differs");
    if (!dense_a8_width(site.width))
        throw std::invalid_argument("q8_rows: dense A8 requires a width that is a positive multiple of 64, at most 8192");
    if (gsq_segments(site.segments)) {
        if constexpr (Site::rows <= 8U) {
            const auto slot = dense_a8_slot(a8_family_of<Site>());
            const auto items = Site::rows * (site.width / 8U);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_a8_quantize_kernel<Site>, dim3((items + kThreads - 1U) / kThreads), dim3(kThreads), 0, stream,
                site, slot.codes, slot.deltas);
            launch_dense_a8_gsq(site, slot, stream);
            return;
        } else throw std::invalid_argument("q8_rows: GSQ dense A8 supports 1..8 rows");
    }
    for (unsigned m = 0; m < site.segments.count; ++m)
        if (reinterpret_cast<std::uintptr_t>(site.segments.weights[m]) % 4U)
            throw std::invalid_argument("q8_rows: dense A8 requires dword-aligned Q8 weights");
    const auto run = [&](auto kernel, unsigned blocks, unsigned threads, std::uint32_t bytes, bool unordered, const std::int8_t* codes,
                         const float* deltas, const auto& args) {
        if (unordered)
            STRIX_HIP_EXT_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(threads), bytes, stream, nullptr, nullptr, hipExtAnyOrderLaunch, args,
                codes, deltas);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(threads), bytes, stream, args, codes, deltas);
    };
    // Rows <= 8 read the segments' Q6P32 copies when every one has a copy (same bits).
    Site q6 = site;
    const bool use_q6 = Site::rows <= 8U && q6_site(site, q6);
    if constexpr (Site::rows >= 2U && Site::rows <= 8U) {
        const bool small = dense_a8_small_enabled();
        // The tile reads the Q8_0 segments: it was timed against dot4 on those, not on Q6P32 copies.
        if (small || (!use_q6 && dense_a8_row_tile<Site>())) {
            const auto slot = dense_a8_slot(a8_family_of<Site>());
            const auto items = Site::rows * (site.width / 8U);
            // Match the existing direct path: the dependent projection is ordered.
            if (any_order)
                STRIX_HIP_EXT_LAUNCH_GGL(Rdna3Layout, dense_a8_quantize_kernel<Site>, dim3((items + kThreads - 1U) / kThreads),
                    dim3(kThreads), 0, stream, nullptr, nullptr, hipExtAnyOrderLaunch, site, slot.codes, slot.deltas);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_a8_quantize_kernel<Site>, dim3((items + kThreads - 1U) / kThreads),
                dim3(kThreads), 0, stream, site, slot.codes, slot.deltas);
            if (small) launch_dense_a8_small(site, slot, stream);
            else { dense_a8_row_tile_note_active(Site::rows); launch_dense_a8_projection(site, slot, stream); }
            return;
        }
    }
    if constexpr (Site::rows <= 8U) {
        constexpr unsigned Outs = dense_a8_outs_of<Site>();
        const unsigned groups = (site.outputs + Outs - 1U) / Outs;
        const auto stage = dense_a8_stage_bytes<Site::rows>(site.width);
        const auto chain = static_cast<std::uint64_t>(kWaves) * Outs * Site::rows * (dense_a8_chain_blocks_of<Site>() + 1U) * 8U;
        const unsigned mode = dense_a8_stage_mode();
        if (mode && stage + chain <= (mode == 2U ? kLdsBytes : kDenseA8StageBytes)) {
            const auto bytes = static_cast<std::uint32_t>(stage);
            const auto staged = [&]<bool Q6>() {
                launch_dense_a8_cache_policy<Q6>(Q6 ? q6 : site, [&]<class ProjectionSite>(const ProjectionSite& args) {
                    constexpr auto kernel = project_rows_dense_a8_kernel<ProjectionSite, Outs, true, Q6>;
                    run(kernel, std::min((groups + kWaves - 1U) / kWaves, resident_blocks<kernel, kThreads>(bytes)),
                        kThreads, bytes, any_order, nullptr, nullptr, args);
                });
            };
            if (use_q6) staged.template operator()<true>(); else staged.template operator()<false>();
            return;
        }
    }
    const auto slot = Site::rows > kDenseA8Rows ? dense_a8_wide_slot(a8_family_of<Site>()) : dense_a8_slot(a8_family_of<Site>());
    const auto items = Site::rows * (site.width / 8U);
    const auto quantizer_blocks = dim3((items + kThreads - 1U) / kThreads);
    if (any_order)
        STRIX_HIP_EXT_LAUNCH_GGL(Rdna3Layout, dense_a8_quantize_kernel<Site>, quantizer_blocks, dim3(kThreads), 0, stream, nullptr, nullptr,
            hipExtAnyOrderLaunch, site, slot.codes, slot.deltas);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_a8_quantize_kernel<Site>, quantizer_blocks, dim3(kThreads), 0, stream, site, slot.codes, slot.deltas);
    if constexpr (Site::rows <= 8U) {
        constexpr unsigned Outs = dense_a8_outs_of<Site>();
        const unsigned groups = (site.outputs + Outs - 1U) / Outs;
        const auto direct = [&]<bool Q6>() {
            launch_dense_a8_cache_policy<Q6>(Q6 ? q6 : site, [&]<class ProjectionSite>(const ProjectionSite& args) {
                constexpr auto kernel = project_rows_dense_a8_kernel<ProjectionSite, Outs, false, Q6>;
                run(kernel, std::min((groups + kWaves - 1U) / kWaves, resident_blocks<kernel, kThreads>(0U)),
                    kThreads, 0U, false, slot.codes, slot.deltas, args);
            });
        };
        if (use_q6) direct.template operator()<true>(); else direct.template operator()<false>();
    } else launch_dense_a8_projection(site, slot, stream);
}


// Projection only, from a slot its producer filled (dense_a8_quantize_lane): codes
// [row][width], deltas [block * kDenseA8Rows + row] for rows 0..Site::rows-1.
// 16/32 rows (cohort windows of several sessions): the WMMA projection from the same pitch-64 slot.
template <class Site> void launch_dense_a8_quantized(const Site& site, const DenseA8Slot& slot, hipStream_t stream) {
    static_assert(Site::rows <= 8U || (Site::rows % 16U == 0U && Site::rows <= kDenseA8Rows));
    if constexpr (dense_a8_width_of<Site>())
        if (site.width != dense_a8_width_of<Site>())
            throw std::invalid_argument("q8_rows: dense A8 fixed-width contract differs");
    if (!dense_a8_width(site.width))
        throw std::invalid_argument("q8_rows: dense A8 requires a width that is a positive multiple of 64, at most 8192");
    for (unsigned m = 0; m < site.segments.count; ++m)
        if (reinterpret_cast<std::uintptr_t>(site.segments.weights[m]) % 4U)
            throw std::invalid_argument("q8_rows: dense A8 requires dword-aligned Q8 weights");
#if defined(STRIX_Q8_ROWS_ROT_LUT)
    if (launch_rot_lut_rows(site, stream)) return;
#endif
    if constexpr (Site::rows <= 8U && iu4_group_of<Site>() != 0U) {
        if (launch_iu4_rows(site, stream, false, &slot)) return;
        if constexpr (iu4_partial_segments_of<Site>()) {
            Site rest = site;
            if (launch_iu4_partial(site, stream, false, &slot, rest)) { launch_dense_a8_quantized(rest, slot, stream); return; }
        }
    }
    if (gsq_segments(site.segments)) {
        if constexpr (Site::rows <= 8U) { launch_dense_a8_gsq(site, slot, stream); return; }
        else throw std::invalid_argument("q8_rows: GSQ dense A8 supports 1..8 rows");
    }
    if constexpr (Site::rows >= 2U && Site::rows <= 8U) {
        if (dense_a8_small_enabled()) { launch_dense_a8_small(site, slot, stream); return; }
        if (dense_a8_row_tile<Site>()) {
            dense_a8_row_tile_note_active(Site::rows);
            launch_dense_a8_projection(site, slot, stream);
            return;
        }
    }
    if constexpr (Site::rows > 8U) { launch_dense_a8_projection(site, slot, stream); return; } else {
    constexpr unsigned Outs = dense_a8_outs_of<Site>();
    const unsigned groups = (site.outputs + Outs - 1U) / Outs;
    const auto project = [&]<bool Q6>(const Site& selected) {
        launch_dense_a8_cache_policy<Q6>(selected, [&]<class ProjectionSite>(const ProjectionSite& args) {
            constexpr auto kernel = project_rows_dense_a8_kernel<ProjectionSite, Outs, false, Q6>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel,
                dim3(std::min((groups + kWaves - 1U) / kWaves, resident_blocks<kernel, kThreads>(0U))),
                dim3(kThreads), 0, stream, args, slot.codes, slot.deltas);
        });
    };
    Site q6;
    if (q6_site(site, q6)) project.template operator()<true>(q6); else project.template operator()<false>(site);
    }
}

// Lane-output prompt kernel (project_wide_rows_lane_kernel): STRIX_Q8_ROWS_LANE=0 keeps the VOPD
// kernels above. Its repacked weights are keyed by the weight pointers and shape (the image depends on
// nothing else): weights are immutable until their backing is retired. Images stay resident under one process budget
// (strix/core/pack_residency.hpp: the capacity owner's grant, else the free-memory share at first use;
// STRIX_Q8_ROWS_LANE_RESIDENT_MIB requests a cap, 0 = off),
// so a decode round, which visits every layer once, repacks nothing after its first
// use; images past the budget use two scratch slots per site type, where a prefill block runs a site's
// launches of one layer back to back (one repack per (layer, block)). Code that rewrites weight bytes in
// place (the projection probes) calls invalidate_lane_weights() first. Model residency retires the device ranges.
inline bool lane_enabled() { static const bool on = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE", 1U) != 0U; return on; }
inline std::atomic<unsigned>& lane_epoch() { static std::atomic<unsigned> epoch{0U}; return epoch; }
inline void invalidate_lane_weights() { lane_epoch().fetch_add(1U, std::memory_order_relaxed); }
template <class Site> constexpr bool allow_lane_of() {
    if constexpr (requires { Site::allow_lane; }) return Site::allow_lane;
    else return true;
}
template <class Site> constexpr bool lane_site() {
    return allow_lane_of<Site>() && Site::rows >= 16U && Site::rows % 16U == 0U && fused_fma_of<Site>();
}
// Even chunk counts (two steps per asm block), at least 32 output groups and at least 32 rows: the shared rule and
// its measured regimes are in strix/core/q8_lane_policy.hpp (STRIX_Q8_ROWS_LANE_MIN_OUTPUTS, STRIX_Q8_ROWS_LANE_MIN_ROWS;
// 16-row decode windows take the VOPD kernels, same bits).
template <class Site> bool lane_admits(const Site& site) {
    namespace lane = strix::core::q8_lane;
    static const unsigned min_outputs = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_MIN_OUTPUTS", lane::kMinOutputs);
    static const unsigned min_rows = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_MIN_ROWS", lane::kMinRows);
    return lane::admits(lane_enabled(), Site::rows, site.width, site.outputs, min_rows, min_outputs);
}
struct LaneBuffer {
    void* base = nullptr;
    std::uint64_t bytes = 0;
    // Grows to `need` bytes; the previous allocation may still be read by queued kernels.
    void reserve(std::uint64_t need) {
        if (need <= bytes) return;
        if (base) { if (hipDeviceSynchronize() != hipSuccess || hipFree(base) != hipSuccess) throw std::runtime_error("q8_rows: lane scratch release"); }
        base = nullptr; bytes = 0;
        if (hipMalloc(&base, need) != hipSuccess) throw std::runtime_error("q8_rows: lane scratch allocation");
        bytes = need;
    }
};
struct LaneWeights { const unsigned char* codes; const std::uint16_t* scales; };
// What a repacked image depends on (lane_pack_weights_kernel reads only these and the weight bytes).
struct LaneKey {
    const unsigned char* weights[kMaxSegments]{};
    std::uint32_t first[kMaxSegments + 1U]{}, width = 0, outputs = 0;
    unsigned count = 0;
    bool operator==(const LaneKey& o) const {
        bool same = width == o.width && outputs == o.outputs && count == o.count;
        for (unsigned m = 0; same && m < count; ++m) same = weights[m] == o.weights[m] && first[m + 1U] == o.first[m + 1U];
        return same;
    }
    bool uses(strix::core::PackWeightRange range) const noexcept {
        for (unsigned m = 0; m < count; ++m)
            if (range.contains(weights[m])) return true;
        return false;
    }
};
template <class Site> LaneWeights lane_weights(const Site& site, hipStream_t stream) {
    struct Slot {
        LaneBuffer buffer;
        std::optional<LaneKey> key;
        unsigned epoch = ~0U;
        std::uint64_t used = 0;
    };
    using Retirement = strix::core::PackWeightRetirement;
    struct Cache {
        Slot slots[2];
        strix::core::ResidentPackTable<LaneKey> resident;
        std::uint64_t clock = 0;
        Retirement retirement{this, [](void* opaque, strix::core::PackWeightRange range) noexcept {
            auto& cache = *static_cast<Cache*>(opaque);
            const auto uses = [&](const LaneKey& key) noexcept { return key.uses(range); };
            cache.resident.retire_if(uses);
            for (auto& slot : cache.slots)
                if (slot.key && uses(*slot.key)) slot.key.reset();
        }};
    };
    static Cache cache;
    const auto lock = Retirement::lock_cache();
    auto& slots = cache.slots;
    auto& resident = cache.resident;
    auto& clock = cache.clock;
    const std::uint32_t groups = (site.outputs + kLaneOutputs - 1U) / kLaneOutputs, chunks = site.width / 256U;
    const std::uint64_t code_bytes = static_cast<std::uint64_t>(groups) * kLaneOutputs * site.width;
    const std::uint64_t image_bytes = code_bytes + static_cast<std::uint64_t>(groups) * chunks * kLaneOutputs * 8U * 2U;
    const auto split = [&](void* base) {
        return LaneWeights{static_cast<const unsigned char*>(base),
            reinterpret_cast<const std::uint16_t*>(static_cast<const unsigned char*>(base) + code_bytes)};
    };
    LaneKey key;
    key.width = site.width; key.outputs = site.outputs; key.count = site.segments.count;
    for (unsigned m = 0; m < key.count; ++m) { key.weights[m] = site.segments.weights[m]; key.first[m + 1U] = site.segments.first[m + 1U]; }
    const unsigned epoch = lane_epoch().load(std::memory_order_relaxed);
    auto& budget = strix::core::q8_lane_residency_budget();
    auto& arena = strix::core::q8_lane_residency_arena();
    const auto eager = [&] {
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &capture) != hipSuccess) { (void)hipGetLastError(); return false; }
        return capture == hipStreamCaptureStatusNone;
    };
    if (resident.has_stale(epoch) && eager()) {
        if (hipDeviceSynchronize() != hipSuccess) throw std::runtime_error("q8_rows: lane resident release");
        for (const auto& e : resident.take_stale(epoch, budget)) {
            const auto address = reinterpret_cast<std::uintptr_t>(e.base);
            if (arena.owns(address)) arena.release(address, e.bytes);
            else if (hipFree(e.base) != hipSuccess) throw std::runtime_error("q8_rows: lane resident release");
        }
    }
    if (void* hit = resident.find(key, epoch)) return split(hit);
    for (auto& s : slots)
        if (s.buffer.base && s.epoch == epoch && s.key && *s.key == key) { s.used = ++clock; return split(s.buffer.base); }
    void* base = nullptr;
    if (!budget.resolved() && !budget.owner_managed() && eager()) {
        // No capacity owner bound (every engine except a DeepSeek pair rank): the incumbent first-use share.
        std::size_t free_bytes = 0, total_bytes = 0;
        if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) { (void)hipGetLastError(); free_bytes = 0; }
        static const std::uint64_t request =
            strix::env_number<std::uint64_t>("STRIX_Q8_ROWS_LANE_RESIDENT_MIB", strix::core::PackResidencyBudget::kAuto);
        budget.resolve_first_use(free_bytes, request);
    }
    if (budget.can_admit(image_bytes) && eager()) {
        // Capture and allocation failure use the same scratch path as a capacity decline. Images go into shared slabs
        // (strix/core/pack_residency.hpp PackSlabArena): one allocation per slab, not one per image.
        std::uintptr_t at = arena.take(image_bytes);
        if (at == 0U) {
            if (const auto slab = arena.slab_for(image_bytes, budget.budget()); slab != 0U) {
                void* p = nullptr;
                if (hipMalloc(&p, slab) == hipSuccess) {
                    arena.add(reinterpret_cast<std::uintptr_t>(p), slab);
                    at = arena.take(image_bytes);
                } else {
                    (void)hipGetLastError();
                }
            }
        }
        if (at != 0U) {
            if (budget.admit(image_bytes)) {
                base = reinterpret_cast<void*>(at);
                resident.add(key, base, image_bytes, epoch);
            } else {
                arena.release(at, image_bytes);
            }
        }
    }
    if (!base) {
        Slot& s = slots[0].used <= slots[1].used ? slots[0] : slots[1];
        s.buffer.reserve(image_bytes);
        s.key = key; s.epoch = epoch; s.used = ++clock;
        base = s.buffer.base;
    }
    const auto result = split(base);
    const std::uint64_t threads = static_cast<std::uint64_t>(groups) * chunks * kLaneOutputs * 16U;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, lane_pack_weights_kernel<Site>, dim3(static_cast<unsigned>((threads + 255U) / 256U)), dim3(256U), 0, stream, site,
        const_cast<unsigned char*>(result.codes), const_cast<std::uint16_t*>(result.scales), groups);
    return result;
}
template <class Site, unsigned W> void launch_lane_waves(const Site& site, hipStream_t stream) {
    static LaneBuffer rows;
    const auto weights = lane_weights(site, stream);
    rows.reserve(static_cast<std::uint64_t>(Site::rows) * site.width * 4U);
    auto* x = static_cast<float*>(rows.base);
    // Barrier-ordered: the packed rows are shared by every launch of this site type.
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, lane_pack_rows_kernel<Site>, dim3((Site::rows * site.width + 255U) / 256U), dim3(256U), 0, stream, site, x);
    const unsigned blocks = (site.outputs + kLaneOutputs - 1U) / kLaneOutputs * (Site::rows / (kLaneRows * W));
    // STRIX_Q8_ROWS_LANE_STAGE = 2 | 4 | 8 (default) steps per barrier; STRIX_Q8_ROWS_LANE_PREFETCH=0 drops the
    // scalar-cache prefetch; STRIX_Q8_ROWS_LANE_EXP: timing ablations of builds with -DSTRIX_Q8_ROWS_LANE_ABLATIONS.
    static const unsigned stage = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_STAGE", 8U), prefetch = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_PREFETCH", 1U);
    static const unsigned exp = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_EXP", 0U);
    const auto run = [&]<unsigned Exp>() {
        if (stage == 2U)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wide_rows_lane_kernel<Site, W, 2U, Exp>), dim3(blocks), dim3(32U * W), 0, stream, site,
                weights.codes, weights.scales, x);
        else if (stage == 4U)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wide_rows_lane_kernel<Site, W, 4U, Exp>), dim3(blocks), dim3(32U * W), 0, stream, site,
                weights.codes, weights.scales, x);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wide_rows_lane_kernel<Site, W, 8U, Exp>), dim3(blocks), dim3(32U * W), 0, stream, site,
                weights.codes, weights.scales, x);
    };
#ifdef STRIX_Q8_ROWS_LANE_ABLATIONS
    if constexpr (Site::rows == 64U) {
        switch (exp) {
        case 1U: run.template operator()<3U>(); return;
        case 4U: run.template operator()<4U>(); return;
        case 16U: run.template operator()<18U>(); return;
        case 32U: run.template operator()<34U>(); return;
        case 64U: run.template operator()<66U>(); return;
        default: break;
        }
    }
#else
    static_cast<void>(exp);
#endif
    if (prefetch) run.template operator()<2U>(); else run.template operator()<0U>();
}
// STRIX_Q8_ROWS_LANE_WAVES = 8 | 16 (default): waves per block (4 rows each) when the launch has rows for them.
template <class Site> void launch_lane(const Site& site, hipStream_t stream) {
    static const unsigned waves = strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_WAVES", 16U);
    if constexpr (Site::rows >= 64U) {
        if (waves == 8U) { launch_lane_waves<Site, 8U>(site, stream); return; }
    }
    launch_lane_waves<Site, (Site::rows / kLaneRows < 16U ? Site::rows / kLaneRows : 16U)>(site, stream);
}

// The caller validated width % 32 == 0 and 16-byte aligned rows. any_order drops the
// packet's barrier bit: the caller guarantees the projection neither reads nor writes what
// the previously queued kernel touches, so it may start while that kernel still runs.
// a8 selects the dense A8 profile arithmetic (launch_dense_a8).
// Paired-store Sites (paired_store_of): the interleaved walk exists in the direct Q8_0 form only, so this overload
// launches that form and nothing else (no A8 / Q6P32 / staged / VOPD / IU4 path is instantiated for them).
template <class Site>
    requires(paired_store_of<Site>())
void launch(const Site& site, bool a8, hipStream_t stream, bool any_order = false) {
    constexpr unsigned Outs = outs_of<Site, false>();
    if (a8) throw std::invalid_argument("q8_rows paired store: no dense A8 form");
    if (site.pair_first % 2U != 0U || site.pair_first + 2U * site.pair_half != site.outputs)
        throw std::invalid_argument("q8_rows paired store: pair_first even and pair_first + 2 pair_half == outputs");
    const unsigned blocks = ((site.outputs + Outs - 1U) / Outs + kWaves - 1U) / kWaves;
    constexpr auto kernel = project_rows_kernel<Site, Outs, false>;
    if (any_order)
        STRIX_HIP_EXT_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(kThreads), 0U, stream, nullptr, nullptr, hipExtAnyOrderLaunch, site);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(kThreads), 0U, stream, site);
}
template <class Site> void launch(const Site& site, bool a8, hipStream_t stream, bool any_order = false) {
    static_assert(!head_input_of<Site>(), "q8_rows: head-input Sites launch through launch_heads");
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    if constexpr (Site::rows <= 8U && requires { Site::dense_trellis_inputs; }) {
        if (hip_dense_trellis_active() && hip_dense_trellis_permitted()) {
            Site remaining = site;
            remaining.segments = {}; remaining.outputs = 0U;
            if constexpr (requires { site.compact_segments; }) remaining.compact_segments = 0U;
            bool replaced = false;
            for (unsigned m = 0; m < site.segments.count; ++m) {
                HipDenseTrellisRows views{};
                if constexpr (requires { site.compact_segments; })
                    views.compact_output = compact_prefill_segment(site.compact_segments, m);
                for (unsigned r = 0; r < Site::rows; ++r) {
                    views.input[r] = static_cast<const std::uint16_t*>(site.input[r]);
                    views.output[r] = site.output[m][r];
                }
                const auto outputs = site.segments.first[m + 1U] - site.segments.first[m];
                if (project_hip_dense_trellis_registered(site.segments.weights[m], views, Site::rows, site.width, outputs, stream)) {
                    replaced = true;
                } else {
                    const auto n = remaining.segments.count++;
                    if constexpr (requires { site.compact_segments; })
                        remaining.compact_segments |= static_cast<unsigned>(views.compact_output) << n;
                    remaining.segments.weights[n] = site.segments.weights[m];
                    remaining.segments.first[n + 1U] = remaining.segments.first[n] + outputs;
                    remaining.outputs += outputs;
                    for (unsigned r = 0; r < Site::rows; ++r) remaining.output[n][r] = site.output[m][r];
                }
            }
            if (replaced) {
                if (remaining.outputs) launch(remaining, a8, stream, any_order);
                return;
            }
        }
    }
#endif
#if defined(STRIX_Q8_ROWS_ROT_LUT)
    if (launch_rot_lut_rows(site, stream)) return;
#endif
    if constexpr (Site::rows <= 8U && iu4_group_of<Site>() != 0U) {
        if (launch_iu4_rows(site, stream, any_order, nullptr)) return;
        if constexpr (iu4_partial_segments_of<Site>()) {
            Site rest = site;  // the uncopied segments; disjoint outputs, same inputs as the INT4 launch
            if (launch_iu4_partial(site, stream, any_order, nullptr, rest)) { launch(rest, a8, stream, any_order); return; }
        }
    }
    if (a8) { launch_dense_a8(site, stream, any_order); return; }
    const auto start = [&](auto kernel, unsigned blocks, unsigned threads, std::uint32_t bytes, const auto& args) {
        if (any_order)
            STRIX_HIP_EXT_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(threads), bytes, stream, nullptr, nullptr, hipExtAnyOrderLaunch, args);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(threads), bytes, stream, args);
    };
    const auto groups_for = [&](unsigned outs, unsigned waves) { return ((site.outputs + outs - 1U) / outs + waves - 1U) / waves; };
    // Decode-window replacements extend Q6P32 dispatch to FP32 VOPD and bypass the BF16 VOPD body.
    // Other Q6P32 registrations retain their existing row-kernel admission.
    Site q6;
    [[maybe_unused]] const bool lossy = Site::rows <= 8U && q6_decode_window_site(site) && q6_site(site, q6);
    // Verify windows of 4 and 8 rows: the 4-output x 4-row VOPD kernels with 1 or 2 waves per
    // block. Default: FP32 inputs of width >= 1024 (GDN and QSA output projections), which are
    // compute-bound at T = 4/8. BF16 inputs are at DRAM bandwidth there and the staged
    // project_rows_kernel overlaps better with the window's concurrent kernels in decode, so
    // they take VOPD only with STRIX_Q8_ROWS_VOPD=2. STRIX_Q8_ROWS_VOPD=0 disables both; the
    // A8 path is unaffected.
    if constexpr (fused_fma_of<Site>() && (Site::rows == 4U || Site::rows == 8U)) {
        if (!a8 && narrow_vopd() != 0U) {
            constexpr unsigned waves = Site::rows / 4U;
            const unsigned blocks = (site.outputs + 3U) / 4U;
            if constexpr (sizeof(typename Site::Input) == 2U) {
                if (narrow_vopd() == 2U && !lossy) {
                    constexpr auto kernel = project_wide_rows_vopd_bf16_kernel<Site>;
                    start(kernel, blocks, 32U * waves, 0U, site);
                    return;
                }
            } else if (site.width >= narrow_fp32_min_width()) {
                if (lossy) start(project_wide_rows_coef_kernel<Site, 4U, 4U, 4U, true, true>, blocks, 32U * waves, 0U, q6);
                else start(project_wide_rows_coef_kernel<Site, 4U, 4U, 4U, true>, blocks, 32U * waves, 0U, site);
                return;
            }
        }
    }
    if constexpr (short_k_q8_of<Site>()) {
        if (site.width == ShortQ8::width && site.segments.count == 1U && site.segments.types[0] == 0U &&
            site.segments.first[1] == site.outputs && short_k_q8_enabled() && !lossy && !q6_site(site, q6)) {
            using Short = ShortQ8Site<Site>;
            start(project_rows_kernel<Short, 1U, false>, groups_for(1U, ShortQ8::waves),
                  Short::short_k_threads, 0U, Short{site});
            return;
        }
    }
    // Verify windows of 3, 5, 6 and 7 rows, FP32 inputs from kPaddedMinWidth up: the 4- or 8-row VOPD kernel over
    // PaddedRows (the last row read again for the missing rows, never stored); it also replaces the stepped kernel there.
    // STRIX_Q8_ROWS_VOPD=0 disables this with the 4/8-row path.
    if constexpr (fused_fma_of<Site>() && sizeof(typename Site::Input) == 4U &&
                  (Site::rows == 3U || Site::rows == 5U || Site::rows == 6U || Site::rows == 7U)) {
        if (!a8 && narrow_vopd() != 0U && site.width >= std::max(kPaddedMinWidth, narrow_fp32_min_width())) {
            constexpr unsigned P = Site::rows < 4U ? 4U : 8U;
            constexpr unsigned waves = P / 4U;
            PaddedRows<Site, P> padded{};
            static_cast<Site&>(padded) = lossy ? q6 : site;
            if (lossy) start(project_wide_rows_coef_kernel<PaddedRows<Site, P>, 4U, 4U, 4U, true, true>, (site.outputs + 3U) / 4U, 32U * waves, 0U, padded);
            else start(project_wide_rows_coef_kernel<PaddedRows<Site, P>, 4U, 4U, 4U, true>, (site.outputs + 3U) / 4U, 32U * waves, 0U, padded);
            return;
        }
    }
    if constexpr (Site::rows > 8U) {
        if constexpr (lane_site<Site>()) {
            if (wide_kernel() == 2U && !wide_stage() && lane_admits(site)) { launch_lane(site, stream); return; }
        }
        // Default: the VOPD kernels (4 outputs x 4 rows per wave, 4-wave blocks), FP32 inputs from
        // wide_fp32_min_width() up; narrower ones keep the per-wave kernel.
        if constexpr (fused_fma_of<Site>() && Site::rows % 16U == 0U) {
            if (wide_kernel() == 2U && !wide_stage()) {
                if constexpr (sizeof(typename Site::Input) == 2U) {
                    constexpr auto kernel = project_wide_rows_vopd_bf16_kernel<Site>;
                    start(kernel, (site.outputs + 3U) / 4U * (Site::rows / 16U), 128U, 0U, site);
                    return;
                } else if (site.width >= wide_fp32_min_width()) {
                    constexpr auto kernel = project_wide_rows_coef_kernel<Site, 4U, 4U, 4U, true>;
                    start(kernel, (site.outputs + 3U) / 4U * (Site::rows / 16U), 128U, 0U, site);
                    return;
                }
            }
        }
        const auto wide = [&]<unsigned Sub>() {
            constexpr unsigned Outs = 16U / Sub;
            if (wide_stage()) {
                constexpr auto kernel = project_wide_rows_staged_kernel<Site, Outs, Sub>;
                start(kernel, groups_for(Outs, kWaves) * (Site::rows / Sub), kThreads, 0U, site);
            } else if (wide_kernel() == 1U) {
                constexpr unsigned waves = coef_waves<Site, Sub>();
                constexpr auto kernel = project_wide_rows_coef_kernel<Site, Outs, Sub, kWaves, false>;
                start(kernel, (site.outputs + Outs - 1U) / Outs * (Site::rows / Sub / waves), 32U * waves, 0U, site);
            } else {
                constexpr auto kernel = project_wide_rows_kernel<Site, Outs, Sub>;
                start(kernel, groups_for(Outs, kWaves) * (Site::rows / Sub), kThreads, 0U, site);
            }
        };
        switch (wide_sub()) {
        case 2U: wide.template operator()<2U>(); break;
        case 4U: wide.template operator()<4U>(); break;
        case 8U: wide.template operator()<8U>(); break;
        case 16U: wide.template operator()<16U>(); break;
        default: wide.template operator()<wide_sub_of<Site>()>(); break;
        }
    } else if (const auto bytes = staged_bytes(site)) {
        // The staging choice keeps the Q8_0 rule so both formats run the same organization.
        constexpr unsigned Outs = outs_of<Site, true>();
        if (q6_site(site, q6)) {
            constexpr auto kernel = project_rows_kernel<Site, Outs, true, true>;
            start(kernel, std::min(groups_for(Outs, kWaves), resident_blocks<kernel, kThreads>(bytes)), kThreads, bytes, q6);
        } else {
            constexpr auto kernel = project_rows_kernel<Site, Outs, true>;
            start(kernel, std::min(groups_for(Outs, kWaves), resident_blocks<kernel, kThreads>(bytes)), kThreads, bytes, site);
        }
    } else {
        constexpr unsigned Outs = outs_of<Site, false>();
        // Measured: direct Q6P32 windows wider than four rows take one output per wave
        // (GDN/QSA out at T=8: 129 -> 101 us cold); the per-output arithmetic is unchanged.
        constexpr unsigned Q6Outs = Site::rows > 4U ? 1U : Outs;
        if (q6_site(site, q6)) start(project_rows_kernel<Site, Q6Outs, false, true>, groups_for(Q6Outs, kWaves), kThreads, 0U, q6);
        else {
            bool stepped = false;
            if constexpr (Site::rows >= 3U && Site::rows <= 8U) {
                // Windows the whole-row staging cannot hold: one LDS window of the rows per block.
                if (stepped_span(site)) {
                    constexpr unsigned Span = kSteppedSpan, StagedOuts = outs_of<Site, true>();
                    start(project_rows_stepped_kernel<Site, StagedOuts, Span>, groups_for(StagedOuts, kWaves), kThreads,
                          2U * Site::rows * 256U * Span * static_cast<std::uint32_t>(sizeof(typename Site::Input)), site);
                    stepped = true;
                }
            }
            if (!stepped) start(project_rows_kernel<Site, Outs, false>, groups_for(Outs, kWaves), kThreads, 0U, site);
        }
    }
}

// Row groups in one launch (grouped-rows sites: Site::grouped_rows, the site addresses row r of group blockIdx.y
// itself; plan and admission in strix/core/q8_grouped_rows.hpp). Each group is the window launch() would project
// with the BF16 VOPD wide kernel for a site of Site::rows rows: the same kernel body, block shape and per-row chains
// and trees, so every stored value has the bits of the per-group launches; only the launch count changes. Declines
// (returns false, nothing launched) wherever launch() would pick another form, so the caller keeps its walk.
template <class Site> constexpr bool grouped_vopd_site() {
    if constexpr (requires { Site::grouped_rows; })
        return Site::grouped_rows && Site::rows > 8U && Site::rows % 16U == 0U && sizeof(typename Site::Input) == 2U &&
            fused_fma_of<Site>() && !paired_store_of<Site>() && !head_input_of<Site>() && !short_k_q8_of<Site>();
    else return false;
}
template <class Site>
    requires(grouped_vopd_site<Site>())
bool launch_grouped_rows(const Site& site, std::uint32_t groups, bool a8, hipStream_t stream) {
    // bound_count() is a std::uint64_t: only "any bound" matters, so no narrowing (-Wshorten-64-to-32).
    std::uint64_t bound = 0U;
#if defined(STRIX_Q8_ROWS_ROT_LUT)
    bound = hip_rot_lut::bound_count();
#endif
    if (!::strix::core::q8_grouped_rows::admits(a8, lane_admits(site), wide_kernel(), wide_stage(), bound != 0U ? 1U : 0U, groups))
        return false;
    constexpr auto kernel = project_wide_rows_vopd_bf16_kernel<Site>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3((site.outputs + 3U) / 4U * (Site::rows / 16U), groups), dim3(128U), 0U, stream, site);
    return true;
}

// Prefer the alternate weight view for narrow decode. Other schedules and
// externally prepared weights keep the ordinary operands and launch policy.
template <class Site>
void launch_resident_q8_rows(const Site& site, const std::array<std::uintptr_t, kMaxSegments>& planes4,
    bool a8, hipStream_t stream, const DenseA8Slot* quantized = nullptr) {
    if constexpr (Site::rows <= 2U) {
        if ((!a8 || Site::rows == 1U) && std::ranges::any_of(planes4, [](auto address) { return address != 0U; }) &&
            !q6p::registered_count() && !q6p::iu4::count() &&
            !q6p::iu4::tap_active() && !gsq_segments(site.segments)) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
            if constexpr (requires { Site::dense_trellis_inputs; }) {
                if (hip_dense_trellis_active() && hip_dense_trellis_permitted()) {
                    launch(site, a8, stream);
                    return;
                }
            }
#endif
            RowsPlanes4Site<Site> packed{site, 0U};
            for (unsigned segment = 0U; segment < site.segments.count; ++segment) {
                const auto address = planes4[segment];
                if (address) {
                    packed.segments.weights[segment] = reinterpret_cast<const unsigned char*>(address);
                    packed.packed_segments |= 1U << segment;
                }
            }
            if (packed.packed_segments) {
                if (quantized) launch_dense_a8_quantized(packed, *quantized, stream);
                else if (a8) launch_dense_a8(packed, stream, false);
                else if constexpr (requires { Site::stage_single_row; }) {
                    const auto bytes = staged_bytes(packed);
                    if (bytes) {
                        constexpr auto kernel = project_rows_kernel<RowsPlanes4Site<Site>, outs_of<Site, true>(), true>;
                        const auto groups = (site.outputs + kWaves - 1U) / kWaves;
                        const auto blocks = std::min(groups, resident_blocks<kernel, kThreads>(bytes));
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(blocks), dim3(kThreads), bytes, stream, packed);
                    } else launch_planes4_rows(packed, stream);
                } else launch_planes4_rows(packed, stream);
                return;
            }
        }
    }
    if (quantized) launch_dense_a8_quantized(site, *quantized, stream);
    else launch(site, a8, stream);
}

// Head rows (strix/decode_head_rows.hpp): the H GEMVs of a head-input Site in ONE launch of the direct kernel (no
// Q6P32 copy / A8 / IU4 / staging), so every output has the same loads, products and tree as the per-head launches
// (bitwise). Site: head_input, head_outputs, input_stride (elements between two heads' input rows), one segment of
// heads * head_outputs rows. Rows 1..8 (verify windows): every (output, row) accumulator visits the same columns in
// the same order with the same products whatever Rows and Outs are, and the reduce-scatter adds the same operands in
// the same lane order for any number of pairs, so a row of an R-row launch has the bits of the one-row launch while
// the weight is read once for all R rows.
template <class Site> void launch_heads(const Site& site, hipStream_t stream) {
    static_assert(head_input_of<Site>() && Site::rows >= 1U &&
                      (Site::rows <= 8U || (Site::rows % 16U == 0U && Site::rows <= 32U)),
                  "q8_rows heads: 1..8, 16 or 32 rows, head-input Site");
    const ::strix::decode::HeadRows plan{site.outputs / (site.head_outputs ? site.head_outputs : 1U), site.head_outputs,
                                         site.input_stride};
    if (plan.heads * site.head_outputs != site.outputs || site.width % 32U != 0U)
        throw std::invalid_argument("q8_rows heads: outputs must be heads x head_outputs, width a multiple of 32");
    if constexpr (Site::rows > 8U) {
        if constexpr (fused_fma_of<Site>() && sizeof(typename Site::Input) == 4U && Site::rows % 16U == 0U) {
            if (wide_kernel() == 2U && !wide_stage() && narrow_vopd() != 0U && site.width >= 128U &&
                ::strix::decode::head_rows_refusal(plan, site.width, 4U) == nullptr) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wide_rows_coef_kernel<Site, 4U, 4U, 4U, true>),
                                     dim3((site.outputs + 3U) / 4U * (Site::rows / 16U)), dim3(128U), 0, stream, site);
                return;
            }
        }
        if (::strix::decode::head_rows_refusal(plan, site.width, 2U) == nullptr) {
            const unsigned blocks = ((site.outputs + 1U) / 2U + kWaves - 1U) / kWaves * (Site::rows / 8U);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wide_rows_kernel<Site, 2U, 8U>), dim3(blocks),
                                 dim3(kThreads), 0, stream, site);
            return;
        }
        if (const char* refusal = ::strix::decode::head_rows_refusal(plan, site.width, 1U))
            throw std::invalid_argument(refusal);
        const unsigned blocks = (site.outputs + kWaves - 1U) / kWaves * (Site::rows / 16U);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_wide_rows_kernel<Site, 1U, 16U>), dim3(blocks),
                             dim3(kThreads), 0, stream, site);
        return;
    } else {
        constexpr unsigned Outs = outs_of<Site, false>();
        if (const char* refusal = ::strix::decode::head_rows_refusal(plan, site.width, Outs))
            throw std::invalid_argument(refusal);
        const unsigned blocks = ((site.outputs + Outs - 1U) / Outs + kWaves - 1U) / kWaves;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_rows_kernel<Site, Outs, false>), dim3(blocks),
                             dim3(kThreads), 0, stream, site);
    }
}

#include "core/lowprec_hip/bound_q8_a8_g64.hpp"
#include "hip_dense_f16_wmma.hpp"

// Prequantized A8 rows. Each lane owns whole blocks l, l+32, ... and reduces
// with descending XOR distances. The store lane is part of the arithmetic contract.
namespace block_a8 {
constexpr unsigned wave = 32, q8_waves = kWaves;
constexpr unsigned q8_stage_groups = 128, q8_wave_outputs = 4, q8_staged_outputs = q8_waves * q8_wave_outputs;
static_assert(q8_staged_outputs == 32U && q8_stage_groups % wave == 0);

struct Q8Raw { unsigned short d; int q[8]; };
__device__ __forceinline__ Q8Raw load_q8(const std::uint8_t* __restrict__ row, unsigned g) {
    Q8Raw raw;
    const std::uint8_t* block = row + g * 34U;
    __builtin_memcpy(&raw.d, block, 2);
    __builtin_memcpy(raw.q, block + 2, 32);
    return raw;
}
__device__ __forceinline__ int dot32(const int* q, const int4& x0, const int4& x1) {
    int d = 0;
    d = STRIX_HIP_SUDOT4(true, q[0], true, x0.x, d, false);
    d = STRIX_HIP_SUDOT4(true, q[1], true, x0.y, d, false);
    d = STRIX_HIP_SUDOT4(true, q[2], true, x0.z, d, false);
    d = STRIX_HIP_SUDOT4(true, q[3], true, x0.w, d, false);
    d = STRIX_HIP_SUDOT4(true, q[4], true, x1.x, d, false);
    d = STRIX_HIP_SUDOT4(true, q[5], true, x1.y, d, false);
    d = STRIX_HIP_SUDOT4(true, q[6], true, x1.z, d, false);
    d = STRIX_HIP_SUDOT4(true, q[7], true, x1.w, d, false);
    return d;
}

template <unsigned MaxRows, unsigned W, class Site, class View>
__device__ __forceinline__ void finish(const View& v, float* out, unsigned bx, float (&acc)[W][MaxRows]) {
    static_assert(Site::lane_zero || W * MaxRows <= wave);
    const unsigned l = threadIdx.x % wave, rows = v.rows;
    const unsigned o0 = (bx * q8_waves + threadIdx.x / wave) * W;
    constexpr unsigned block_outputs = q8_waves * W;
    __shared__ float tile[MaxRows][block_outputs];  // the block's outputs, for their A8
#pragma unroll
    for (unsigned w = 0; w < W; ++w)
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r) {
            float total = acc[w][r];
            for (int d = 16; d; d >>= 1) total = total + __shfl_xor(total, d, wave);
            if (l == (Site::lane_zero ? 0U : w * MaxRows + r) && r < rows && o0 + w < v.count) {
                float* y = out + static_cast<std::size_t>(r) * v.out_stride + o0 + w;
                *y = v.accumulate ? *y + total : total;
            }
            if constexpr (block_outputs % 32U == 0U)
                if (v.a8_codes && l == 0 && r < rows) tile[r][threadIdx.x / wave * W + w] = total;
        }
    if constexpr (block_outputs % 32U == 0U) {
        if (!v.a8_codes) return;  // uniform over the launch; every wave of the block is valid (count % block_outputs == 0)
        __syncthreads();
        constexpr unsigned per_row = block_outputs / 32U;
        for (unsigned j = threadIdx.x / wave; j < rows * per_row; j += q8_waves) {
            const unsigned r = j / per_row, g = j % per_row, o = bx * block_outputs + 32U * g + l;
            const std::size_t gi = static_cast<std::size_t>(r) * (v.count / 32U) + o / 32U;
            Site::quantize(tile[r][32U * g + l], l, v.a8_codes + static_cast<std::size_t>(r) * v.count + o, v.a8_deltas + gi, v.a8_sums + gi);
        }
    }
}

template <unsigned MaxRows, unsigned W, class Site, class View>
__device__ __forceinline__ void direct(const View& v, const std::uint8_t* __restrict__ weight,
                                       const std::int8_t* __restrict__ codes, const float* __restrict__ deltas,
                                       float* __restrict__ out, unsigned bx) {
    const unsigned wave_index = bx * q8_waves + threadIdx.x / wave, l = threadIdx.x % wave;
    const unsigned o0 = wave_index * W;
    if (o0 >= v.count) return;
    constexpr unsigned block_bytes = Site::block_bytes;
    const unsigned* table = v.table;
    const unsigned rows = v.rows, groups = v.width / 32U;
    const auto row_bytes = Site::stride(v);
    const unsigned grp = o0 / v.per_group;
    const signed char* xg = reinterpret_cast<const signed char*>(codes) + static_cast<std::size_t>(grp) * v.width;
    const float* dg = deltas + static_cast<std::size_t>(grp) * groups;
    const std::uint8_t* wbase = weight + v.k_offset / 32U * block_bytes;
    const std::uint8_t* wrow[W];
#pragma unroll
    for (unsigned w = 0; w < W; ++w) wrow[w] = wbase + static_cast<std::size_t>(v.first + min(o0 + w, v.count - 1U)) * row_bytes;
    float acc[W][MaxRows];
#pragma unroll
    for (unsigned w = 0; w < W; ++w)
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r) acc[w][r] = 0.0F;
    Q8Raw current[W];
    if (l < groups)
#pragma unroll
        for (unsigned w = 0; w < W; ++w) current[w] = Site::load(wrow[w], l, table);
    for (unsigned g = l; g < groups; g += wave) {
        const bool more = g + wave < groups;
        Q8Raw next[W];
        if (more)
#pragma unroll
            for (unsigned w = 0; w < W; ++w) next[w] = Site::load(wrow[w], g + wave, table);
        int4 x0[MaxRows], x1[MaxRows];
        float delta[MaxRows];
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r)
            if (r < rows) {
                const auto* x = reinterpret_cast<const int4*>(xg + static_cast<std::size_t>(r) * v.x_stride + 32U * g);
                x0[r] = x[0]; x1[r] = x[1];
                delta[r] = dg[static_cast<std::size_t>(r) * (v.x_stride / 32U) + g];
            }
#pragma unroll
        for (unsigned w = 0; w < W; ++w) {
            const float scale = Site::scale(current[w].d);
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < rows) acc[w][r] = acc[w][r] + static_cast<float>(dot32(current[w].q, x0[r], x1[r])) * (scale * delta[r]);
        }
        if (more)
#pragma unroll
            for (unsigned w = 0; w < W; ++w) current[w] = next[w];
    }
    finish<MaxRows, W, Site>(v, out, bx, acc);
}

// Stage activation blocks in multiples of a wave to preserve lane ownership.
template <unsigned max_rows, class Site, class View>
__device__ __forceinline__ void staged(const View& v, const std::uint8_t* __restrict__ weight,
                                       const std::int8_t* __restrict__ codes, const float* __restrict__ deltas,
                                       float* __restrict__ out) {
    __shared__ int4 xs[max_rows * q8_stage_groups * 2];
    __shared__ float ds[max_rows * q8_stage_groups];
    const unsigned w = threadIdx.x / wave, l = threadIdx.x % wave, o0 = blockIdx.x * q8_staged_outputs;
    constexpr unsigned block_bytes = Site::block_bytes;
    const unsigned* table = v.table;
    const unsigned rows = v.rows, groups = v.width / 32U;
    const auto row_bytes = Site::stride(v);
    const unsigned grp = o0 / v.per_group;
    const signed char* xg = reinterpret_cast<const signed char*>(codes) + static_cast<std::size_t>(grp) * v.width;
    const float* dg = deltas + static_cast<std::size_t>(grp) * groups;
    const std::uint8_t* wbase = weight + v.k_offset / 32U * block_bytes;
    float acc[q8_wave_outputs][max_rows];
#pragma unroll
    for (unsigned j = 0; j < q8_wave_outputs; ++j)
#pragma unroll
        for (unsigned r = 0; r < max_rows; ++r) acc[j][r] = 0.0F;
    for (unsigned c0 = 0; c0 < groups; c0 += q8_stage_groups) {
        const unsigned cg = groups - c0 < q8_stage_groups ? groups - c0 : q8_stage_groups;
        __syncthreads();
        for (unsigned i = threadIdx.x; i < rows * cg * 2U; i += blockDim.x) {
            const unsigned r = i / (cg * 2U), q = i % (cg * 2U);
            xs[r * q8_stage_groups * 2U + q] =
                reinterpret_cast<const int4*>(xg + static_cast<std::size_t>(r) * v.x_stride + 32U * c0)[q];
        }
        for (unsigned i = threadIdx.x; i < rows * cg; i += blockDim.x) {
            const unsigned r = i / cg, q = i % cg;
            ds[r * q8_stage_groups + q] = dg[static_cast<std::size_t>(r) * (v.x_stride / 32U) + c0 + q];
        }
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < q8_wave_outputs; ++j) {
            const unsigned o = o0 + w * q8_wave_outputs + j;
            const std::uint8_t* wrow = wbase + static_cast<std::size_t>(v.first + (o < v.count ? o : v.count - 1U)) * row_bytes;
            unsigned g = c0 + l;
            Q8Raw current;
            if (g < c0 + cg) current = Site::load(wrow, g, table);
            for (; g < c0 + cg; g += wave) {
                const bool more = g + wave < c0 + cg;
                Q8Raw next;
                if (more) next = Site::load(wrow, g + wave, table);
                const float scale = Site::scale(current.d);
                const unsigned q = g - c0;
#pragma unroll
                for (unsigned r = 0; r < max_rows; ++r)
                    if (r < rows) {
                        const int4 x0 = xs[r * q8_stage_groups * 2U + 2U * q], x1 = xs[r * q8_stage_groups * 2U + 2U * q + 1U];
                        acc[j][r] = acc[j][r] + static_cast<float>(dot32(current.q, x0, x1)) * (scale * ds[r * q8_stage_groups + q]);
                    }
                if (more) current = next;
            }
        }
    }
    finish<max_rows, q8_wave_outputs, Site>(v, out, blockIdx.x, acc);
}
} // namespace block_a8

} // namespace strix::q8_rows
