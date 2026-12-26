#pragma once
// Shared GPU-resident grouped MoE dispatch for planar and ragged-compact MXFP4+E8M0
// two-matrix (W1 -> clamped squared-ReLU -> W2) expert layers on Wave32 RDNA3/3.5 HIP.
//
// Zero host synchronization and zero per-expert launch loop:
//   1. Reuses strix::moe_core::expert_rows::enqueue (device_plan::PackedPlan) for GPU
//      histogram, exclusive prefix scans, and stable ascending-token assignment scatter.
//   2. Builds device-side W1/W2 work queues (strix::moe_core::device_plan::ItemQueue)
//      partitioned into bounded assignment windows so intermediate FP16/FP32 scratch
//      stays constant regardless of prompt length.
//   3. Runs one grouped W1 WMMA launch and one grouped W2 WMMA launch per window via
//      strix::moe_core::device_plan::run_items and f16_dense_tall::Storage<TC>.
//   4. Combines per-assignment W2 outputs in deterministic ascending expert-ID order
//      with zero unordered atomics (bit-identical accumulation order across single-pass,
//      multi-window, and split-range execution).

#include "moe_core/expert_rows_plan.hpp"
#include "strix/moe/ragged_compact.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

#if defined(__HIPCC__)
#include "core/f16_dense_tall.hpp"
#include "moe_core/device_plan.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <cmath>
#include <hip/hip_runtime.h>
#endif

namespace strix::moe_core::grouped_mxfp4 {

inline constexpr unsigned kMinTileM = 32U;
inline constexpr unsigned kMaxTileM = 128U;
inline constexpr unsigned kTileCols = 4U;            // 16 * 4 = 64 output columns per CTA
inline constexpr unsigned kDefaultWindowCapRows = 6144U;
inline constexpr unsigned kMaxCompactAliveLds = 7168U;
inline constexpr unsigned kMaxCompactW2ScaleCols = 224U;
inline constexpr unsigned kInvalidSlot = 0xFFFFFFFFU;

// Work item for one tile of one expert in a grouped W1 or W2 launch.
// Satisfies strix::moe_core::device_plan::ItemQueue<WorkItem> / run_items().
struct WorkItem {
    std::uint32_t expert_local;  // expert index inside the resident layer slice [0, local_experts)
    std::uint32_t row_begin;     // start offset in csr.rows[]
    std::uint32_t rows;          // live rows in this tile: 1 <= rows <= tile_m
    std::uint32_t h_begin;       // start row in window H buffer [0, h_cap_rows)
    std::uint32_t y_begin;       // start row in window Y buffer [0, h_cap_rows)
    std::uint32_t out_dim;       // logical output width (W1: alive or hidden; W2: latent)
    std::uint32_t out_pad;       // padded output width (W1 compact: alive_pad128; else out_dim)
    std::uint32_t in_pad;        // padded input width (W1: latent; W2 compact: alive_pad128; W2 planar: hidden)
    std::uint32_t cta_begin;     // starting virtual CTA index in 1D ItemQueue
    std::uint32_t gx;            // column blocks = ceil(out_pad / (16 * TC))
    std::uint32_t gy;            // always 1 (one tile fits in one CTA's 16 * Waves rows)
};

// Per-window device metadata written by build_work_queue_kernel.
struct WindowMeta {
    std::uint32_t w1_items;
    std::uint32_t w1_ctas;
    std::uint32_t w2_items;
    std::uint32_t w2_ctas;
    std::uint32_t p_lo;  // first packed assignment index covered by this window
    std::uint32_t p_hi;  // exclusive end packed assignment index covered by this window
};

// Resident planar MXFP4+E8M0 layer slice view (two-matrix experts: W1, W2).
struct PlanarLayerView {
    const std::uint8_t* base = nullptr;  // [local_experts][expert_stride]
    std::size_t expert_stride = 0;
    std::uint32_t latent = 0;            // W1 input / W2 output
    std::uint32_t hidden = 0;            // W1 output / W2 input
    std::uint32_t local_experts = 0;
    std::uint32_t first_expert = 0;
};

// Choose tile height (rows per CTA = 16 * Waves) from expected assignments per local expert.
[[nodiscard]] constexpr unsigned select_tile_m(unsigned rows, unsigned top_k, unsigned local_experts) noexcept {
    if (local_experts == 0U || rows == 0U || top_k == 0U) return 64U;
    const std::uint64_t assigns = std::uint64_t{rows} * top_k;
    if (assigns <= std::uint64_t{local_experts} * 16U) return 32U;
    if (assigns <= std::uint64_t{local_experts} * 48U) return 64U;
    return 128U;
}

// Bounded intermediate H/Y window height (rows). Guarantees win_stride = cap - tile_m >= kMaxTileM.
[[nodiscard]] constexpr unsigned window_cap_rows(unsigned max_rows, unsigned top_k,
                                                 unsigned cap_limit = kDefaultWindowCapRows) noexcept {
    const std::uint64_t max_assigns = std::uint64_t{max_rows} * top_k;
    const unsigned min_cap = kMaxTileM * 2U;
    const unsigned eff_limit = cap_limit < min_cap ? min_cap : cap_limit;
    const std::uint64_t bounded = max_assigns < eff_limit ? max_assigns : eff_limit;
    return static_cast<unsigned>(bounded < min_cap ? min_cap : bounded);
}

struct WindowPlan {
    unsigned max_range_assigns = 0;
    unsigned win_stride = 0;
    unsigned n_windows = 1;
    unsigned max_tiles_win = 0;
};

// Host-side window schedule (zero device sync). Every tile in [0, A_local) lands in
// exactly one window [win_lo, win_hi), and every row within that tile satisfies
// 0 <= (p - win_lo) < h_cap_rows.
[[nodiscard]] constexpr WindowPlan plan_windows(unsigned rows, unsigned top_k, unsigned local_experts,
                                                unsigned tile_m, unsigned h_cap_rows) noexcept {
    WindowPlan wp{};
    if (rows == 0U || top_k == 0U || local_experts == 0U || tile_m == 0U || h_cap_rows <= tile_m) {
        return wp;
    }
    const unsigned k_eff = top_k < local_experts ? top_k : local_experts;
    wp.max_range_assigns = rows * k_eff;
    wp.win_stride = (wp.max_range_assigns <= h_cap_rows) ? wp.max_range_assigns : (h_cap_rows - tile_m);
    wp.n_windows = wp.win_stride == 0U ? 1U : ((wp.max_range_assigns + wp.win_stride - 1U) / wp.win_stride);
    const unsigned max_tiles_total = expert_rows::tile_capacity(rows, top_k, local_experts, tile_m);
    const unsigned win_bound = local_experts + (wp.win_stride + tile_m - 1U) / tile_m + 1U;
    wp.max_tiles_win = max_tiles_total < win_bound ? max_tiles_total : win_bound;
    return wp;
}

#if defined(__HIPCC__)

namespace detail {

namespace f16t = ::strix::core::f16_dense_tall;
namespace rc = ::strix::moe::ragged;

using U4 = f16t::U4;
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Half16 = f16t::Half16;
using Float8 = f16t::Float8;
using GlobalH16 = const Half16 __attribute__((address_space(1)));

__device__ __forceinline__ float e2m1_2x(std::uint32_t nib) {
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3U)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float e8m0_half(std::uint8_t e) {
    return (e == 0U) ? 0.0f : (0.5f * __uint_as_float(std::uint32_t(e) << 23U));
}

__device__ __forceinline__ std::uint16_t e2m1_f16_bits(std::uint32_t nib) {
    static constexpr std::uint16_t kE2m1F16[8] = {
        0x0000U, 0x3800U, 0x3C00U, 0x3E00U, 0x4000U, 0x4200U, 0x4400U, 0x4600U
    };
    return std::uint16_t(kE2m1F16[nib & 7U] | ((nib & 8U) ? 0x8000U : 0U));
}

__device__ __forceinline__ std::uint32_t mxfp4_pair_f16(std::uint32_t word, unsigned byte, float sc) {
    const std::uint32_t t = word >> (8U * byte);
    const _Float16 h0 = static_cast<_Float16>(e2m1_2x(t & 0xFU) * sc);
    const _Float16 h1 = static_cast<_Float16>(e2m1_2x((t >> 4U) & 0xFU) * sc);
    return __builtin_bit_cast(std::uint32_t, Half2{h0, h1});
}

__device__ __forceinline__ float clamp_relu2(float v, float clamp) {
    if (clamp >= 0.0f) {
        v = fmaxf(v, 0.0f);
        if (clamp > 0.0f) v = clamp * tanhf(v / clamp);
        v *= v;
    }
    return v;
}

// Decode 64 MXFP4 nibbles (8 dwords) + 2 E8M0 scales (s0 for q=0..3, s1 for q=4..7) into nb[8] FP16 pairs.
struct Mxfp4Raw64 {
    std::uint32_t w[8];
    std::uint8_t s0;
    std::uint8_t s1;
};

__device__ __forceinline__ void decode_mxfp4_64(const Mxfp4Raw64& raw, U4* nb) {
    Mxfp4Raw64 r = raw;
#pragma unroll
    for (unsigned q = 0U; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
    const bool f0 = (r.s0 >= 115U && r.s0 <= 139U);
    const bool f1 = (r.s1 >= 115U && r.s1 <= 139U);
    if (f0) {
        const std::uint32_t sh0 = std::uint32_t((r.s0 - 112U) << 10U);
        const Half2 s2_0 = __builtin_bit_cast(Half2, sh0 | (sh0 << 16U));
#pragma unroll
        for (unsigned q = 0U; q < 4U; ++q) {
            U4 h;
#pragma unroll
            for (unsigned p = 0U; p < 4U; ++p) {
                const std::uint32_t t = r.w[q] >> (8U * p);
                const std::uint32_t bits = std::uint32_t(e2m1_f16_bits(t & 0xFU)) |
                                           (std::uint32_t(e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
                h[p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * s2_0);
            }
            nb[q] = h;
        }
    } else {
        const float sc0 = e8m0_half(r.s0);
#pragma unroll
        for (unsigned q = 0U; q < 4U; ++q) {
            U4 h;
#pragma unroll
            for (unsigned p = 0U; p < 4U; ++p) h[p] = mxfp4_pair_f16(r.w[q], p, sc0);
            nb[q] = h;
        }
    }
    if (f1) {
        const std::uint32_t sh1 = std::uint32_t((r.s1 - 112U) << 10U);
        const Half2 s2_1 = __builtin_bit_cast(Half2, sh1 | (sh1 << 16U));
#pragma unroll
        for (unsigned q = 4U; q < 8U; ++q) {
            U4 h;
#pragma unroll
            for (unsigned p = 0U; p < 4U; ++p) {
                const std::uint32_t t = r.w[q] >> (8U * p);
                const std::uint32_t bits = std::uint32_t(e2m1_f16_bits(t & 0xFU)) |
                                           (std::uint32_t(e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
                h[p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * s2_1);
            }
            nb[q] = h;
        }
    } else {
        const float sc1 = e8m0_half(r.s1);
#pragma unroll
        for (unsigned q = 4U; q < 8U; ++q) {
            U4 h;
#pragma unroll
            for (unsigned p = 0U; p < 4U; ++p) h[p] = mxfp4_pair_f16(r.w[q], p, sc1);
            nb[q] = h;
        }
    }
}

// Planar (and compact W1) row-major MXFP4+E8M0 column staging policy.
struct PlanarCols {
    const std::uint8_t* weight;
    const std::uint8_t* scale;
    unsigned in;
    unsigned valid_rows;  // clamp row index to valid_rows - 1 (handles compact W1 tail padding)
    using Raw = Mxfp4Raw64;

    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * tile + col;
        const unsigned o = o0 < valid_rows ? o0 : (valid_rows > 0U ? valid_rows - 1U : 0U);
        const unsigned g64 = unit >> 2U;
        const unsigned groups64 = in >> 6U;
        const std::size_t off64 = std::size_t(o) * groups64 + g64;
        const auto* wp = reinterpret_cast<const U4*>(weight + off64 * 32U);
        const U4 w0 = *wp;
        const U4 w1 = *(wp + 1);
        Raw r;
        r.w[0] = w0[0]; r.w[1] = w0[1]; r.w[2] = w0[2]; r.w[3] = w0[3];
        r.w[4] = w1[0]; r.w[5] = w1[1]; r.w[6] = w1[2]; r.w[7] = w1[3];
        const std::size_t s_off = off64 * 2U;
        r.s0 = scale[s_off];
        r.s1 = scale[s_off + 1U];
        return r;
    }

    __device__ __forceinline__ void stage_decode(const Raw& raw, U4* nb) const {
        decode_mxfp4_64(raw, nb);
    }
};

// Ragged-compact W2 MXFP4+E8M0 column staging policy with LDS alive_grp + scale cache.
template <unsigned TC>
struct CompactW2Cols {
    unsigned count;
    unsigned row_bytes;
    unsigned s_stride;
    unsigned s_w2_s_cols;
    const std::uint8_t* w2_w_base;
    const std::uint8_t* w2_s_base;
    const std::uint8_t* s_alive_grp;
    const std::uint8_t* s_w2_s;

    struct Raw {
        std::uint32_t w[8];
        std::uint16_t row_idx;
        unsigned k0;
        unsigned o;
    };

    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * tile + col;
        const unsigned o = o0 < count ? o0 : count - 1U;
        const unsigned k0 = unit * 16U;
        const std::uint8_t* w_row = w2_w_base + std::size_t(o) * row_bytes;
        Raw r;
        r.k0 = k0;
        r.o = o;
        r.row_idx = static_cast<std::uint16_t>(16U * (tile % TC) + col);
#pragma unroll
        for (unsigned b = 0U; b < 2U; ++b) {
            const unsigned byte = (k0 >> 1U) + 16U * b;
            U4 v{};
            if (byte < row_bytes) v = *reinterpret_cast<const U4*>(w_row + byte);
#pragma unroll
            for (unsigned j = 0U; j < 4U; ++j) r.w[4U * b + j] = v[j];
        }
        return r;
    }

    __device__ __forceinline__ void stage_decode(const Raw& raw, U4* nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0U; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        const std::uint8_t* row_lds = s_w2_s + std::size_t(r.row_idx) * s_w2_s_cols;
        const std::uint8_t* row_glb = w2_s_base + std::size_t(r.o) * s_stride;
        const auto scale = [&](unsigned g) __attribute__((always_inline)) -> float {
            return e8m0_half(g < s_w2_s_cols ? row_lds[g] : __ldg(row_glb + g));
        };
#pragma unroll
        for (unsigned q = 0U; q < 8U; ++q) {
            const auto* gp = reinterpret_cast<const std::uint32_t*>(s_alive_grp + r.k0 + 8U * q);
            const std::uint32_t g0 = f16t::detail::uni(gp[0]);
            const std::uint32_t g1 = f16t::detail::uni(gp[1]);
            U4 h;
            if ((g0 & 0xFFU) == (g1 >> 24U)) {
                const float sc = scale(g0 & 0xFFU);
#pragma unroll
                for (unsigned p = 0U; p < 4U; ++p) h[p] = mxfp4_pair_f16(r.w[q], p, sc);
            } else {
#pragma unroll
                for (unsigned p = 0U; p < 4U; ++p) {
                    const std::uint32_t g = (p < 2U ? g0 : g1) >> (16U * (p & 1U));
                    const std::uint32_t t = r.w[q] >> (8U * p);
                    const _Float16 h0 = static_cast<_Float16>(e2m1_2x(t & 0xFU) * scale(g & 0xFFU));
                    const _Float16 h1 = static_cast<_Float16>(e2m1_2x((t >> 4U) & 0xFU) * scale((g >> 8U) & 0xFFU));
                    h[p] = __builtin_bit_cast(std::uint32_t, Half2{h0, h1});
                }
            }
            nb[q] = h;
        }
    }
};

// Shared pipelined FP16-WMMA mainloop for grouped work-queue CTAs.
// Every output runs the exact ascending K16 WMMA chain from +0.
// Requires in > 0, in % 64 == 0, 32 * Waves >= 16 * TC, TC >= 2.
template <unsigned TC, unsigned Waves, class Cols, class LoadA, class PutOut>
__device__ __forceinline__ void wmma_tile_body(unsigned in, unsigned nr, unsigned cblock,
                                               const Cols& cols, f16t::Storage<TC>& lds,
                                               LoadA&& load_a, PutOut&& put_out) {
    static_assert(TC == 4U && 32U * Waves >= 16U * TC);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wave = tid >> 5U;
    const unsigned c = lane & 15U;
    const unsigned row0 = wave * 16U;
    const unsigned units = f16t::detail::uni(in) >> 4U;  // in / 16
    const bool stager = tid < 16U * TC;
    const unsigned stile = cblock * TC + (stager ? (tid >> 4U) : 0U);
    const unsigned scol = tid & 15U;
    const bool idle = f16t::detail::uni(row0 >= nr ? 1U : 0U) != 0U;

    Float8 acc[TC] = {};
    U4 nb[8];
    if (stager) {
        cols.stage_decode(cols.stage_load(stile, scol, 0U), nb);
    }
    Half16 a_cur{};
    if (!idle) {
        a_cur = load_a(0U);
    }

    for (unsigned u0 = 0U; u0 < units; u0 += 4U) {
        const bool more = (u0 + 4U) < units;
        __syncthreads();
        if (stager) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; ++i) {
                *reinterpret_cast<U4*>(&lds.w[tid][4U * i]) = nb[i];
            }
        }
        __syncthreads();
        typename Cols::Raw sraw{};
        if (stager && more) {
            sraw = cols.stage_load(stile, scol, u0 + 4U);
        }
        asm volatile("" ::: "memory");
        f16t::detail::sched_fence();
        if (!idle) {
#pragma unroll
            for (unsigned kk = 0U; kk < 4U; ++kk) {
                const Half16 a = a_cur;
                if (kk + 1U < 4U || more) {
                    a_cur = load_a(u0 + kk + 1U);
                }
                f16t::detail::sched_fence();
                f16t::detail::Frag b[3];
                b[0] = f16t::detail::staged_fragment(&lds.w[16U * 0U + c][kk * 8U]);
                b[1] = f16t::detail::staged_fragment(&lds.w[16U * 1U + c][kk * 8U]);
                f16t::detail::sched_fence();
#pragma unroll
                for (unsigned t = 0U; t < TC; ++t) {
                    if (t + 2U < TC) {
                        b[(t + 2U) % 3U] = f16t::detail::staged_fragment(&lds.w[16U * (t + 2U) + c][kk * 8U]);
                    }
                    acc[t] = STRIX_HIP_WMMA_F16(a, __builtin_bit_cast(Half16, b[t % 3U]), acc[t]);
                    f16t::detail::sched_fence();
                }
            }
        }
        if (stager && more) {
            cols.stage_decode(sraw, nb);
        }
    }

    if (!idle) {
#pragma unroll
        for (unsigned t = 0U; t < TC; ++t) {
            const unsigned col = 16U * (cblock * TC + t) + c;
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned r = row0 + 2U * j + (lane >> 4U);
                if (r < nr) put_out(r, col, acc[t][j]);
            }
        }
    }
}

}  // namespace detail

// ============================================================================
// Device kernels
// ============================================================================

// Convert FP32 input activations [rows, width] -> FP16 [rows, width] once per layer.
template <int = 0>
__global__ __launch_bounds__(256) void f32_to_f16_rows_kernel(const float* __restrict__ src,
                                                              _Float16* __restrict__ dst,
                                                              std::size_t n_vec4) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[idx];
    const detail::Half4 h = {
        static_cast<_Float16>(v.x),
        static_cast<_Float16>(v.y),
        static_cast<_Float16>(v.z),
        static_cast<_Float16>(v.w),
    };
    reinterpret_cast<detail::Half4*>(dst)[idx] = h;
}

// Invert CSR packed assignments -> inv_slot[row * top_k + slot] = packed index p (or kInvalidSlot).
template <int = 0>
__global__ __launch_bounds__(256) void invert_assignments_kernel(
    expert_rows::Tables tables,
    const std::uint32_t* __restrict__ routed_ids,
    const moe::ragged::ExpertMeta* __restrict__ compact_meta,
    unsigned top_k,
    unsigned layer_first_expert,
    unsigned* __restrict__ inv_slot) {
    if (*tables.failure != 0U) return;
    const unsigned total = tables.begins[*tables.tile_count];
    const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;
    const unsigned row = tables.rows[p];
    const unsigned slot = tables.slots[p];
    const std::size_t idx = std::size_t(row) * top_k + slot;
    if (compact_meta != nullptr) {
        const unsigned lid = routed_ids[idx] - layer_first_expert;
        inv_slot[idx] = (compact_meta[lid].alive_count > 0U) ? p : kInvalidSlot;
    } else {
        inv_slot[idx] = p;
    }
}

// Build device-resident W1/W2 WorkItem queues for window [win_lo, win_hi) directly from CSR tables.
template <unsigned TC>
__global__ __launch_bounds__(64) void build_work_queue_kernel(
    expert_rows::Tables tables,
    const moe::ragged::ExpertMeta* __restrict__ compact_meta,
    unsigned layer_first_expert,
    unsigned latent,
    unsigned hidden,
    unsigned win_lo,
    unsigned win_hi,
    WorkItem* __restrict__ w1_items,
    WorkItem* __restrict__ w2_items,
    WindowMeta* __restrict__ out_meta) {
    if (threadIdx.x != 0U || blockIdx.x != 0U) return;
    if (*tables.failure != 0U) {
        *out_meta = WindowMeta{0U, 0U, 0U, 0U, 0U, 0U};
        return;
    }
    const unsigned nt = *tables.tile_count;
    // Binary search for t_first = first tile with begins[t] >= win_lo.
    unsigned lo = 0U, hi = nt;
    while (lo < hi) {
        const unsigned mid = (lo + hi) >> 1U;
        if (tables.begins[mid] < win_lo) lo = mid + 1U;
        else hi = mid;
    }
    const unsigned t_first = lo;
    // Binary search for t_end = first tile >= t_first with begins[t] >= win_hi.
    hi = nt;
    while (lo < hi) {
        const unsigned mid = (lo + hi) >> 1U;
        if (tables.begins[mid] < win_hi) lo = mid + 1U;
        else hi = mid;
    }
    const unsigned t_end = lo;

    constexpr unsigned kColsPerCta = 16U * TC;
    const unsigned w2_gx = (latent + kColsPerCta - 1U) / kColsPerCta;
    const unsigned planar_w1_gx = (hidden + kColsPerCta - 1U) / kColsPerCta;

    unsigned n1 = 0U, cta1 = 0U;
    unsigned n2 = 0U, cta2 = 0U;
    for (unsigned t = t_first; t < t_end; ++t) {
        const unsigned lid = tables.experts[t] - layer_first_expert;
        const unsigned b = tables.begins[t];
        const unsigned m = tables.begins[t + 1U] - b;
        const unsigned local_off = b - win_lo;
        if (compact_meta != nullptr) {
            const unsigned alive = compact_meta[lid].alive_count;
            if (alive == 0U) continue;
            const unsigned alive_pad = (alive + 63U) & ~63U;
            const unsigned w1_gx = (alive_pad + kColsPerCta - 1U) / kColsPerCta;
            w1_items[n1++] = WorkItem{lid, b, m, local_off, local_off, alive, alive_pad, latent, cta1, w1_gx, 1U};
            w2_items[n2++] = WorkItem{lid, b, m, local_off, local_off, latent, latent, alive_pad, cta2, w2_gx, 1U};
            cta1 += w1_gx;
            cta2 += w2_gx;
        } else {
            w1_items[n1++] = WorkItem{lid, b, m, local_off, local_off, hidden, hidden, latent, cta1, planar_w1_gx, 1U};
            w2_items[n2++] = WorkItem{lid, b, m, local_off, local_off, latent, latent, hidden, cta2, w2_gx, 1U};
            cta1 += planar_w1_gx;
            cta2 += w2_gx;
        }
    }
    const unsigned p_lo = (t_first < t_end) ? tables.begins[t_first] : 0U;
    const unsigned p_hi = (t_first < t_end) ? tables.begins[t_end] : 0U;
    *out_meta = WindowMeta{n1, cta1, n2, cta2, p_lo, p_hi};
}

// Grouped Planar W1: reads z_f16[csr_rows[row_begin + r], :] -> writes clamped squared-ReLU to h_f16[h_begin + r, :].
template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void planar_w1_grouped_kernel(
    device_plan::ItemQueue<WorkItem> queue,
    PlanarLayerView view,
    const unsigned* __restrict__ csr_rows,
    const _Float16* __restrict__ z_f16,
    _Float16* __restrict__ h_f16,
    unsigned h_stride,
    float clamp) {
    __shared__ detail::f16t::Storage<TC> lds;
    device_plan::run_items(queue, [&](const WorkItem& it, unsigned cblock, unsigned, unsigned) {
        const std::uint8_t* eb = view.base + std::size_t(it.expert_local) * view.expert_stride;
        const std::size_t w1_w_bytes = std::size_t(view.hidden) * (view.latent >> 1U);
        const detail::PlanarCols cols{eb, eb + w1_w_bytes, it.in_pad, it.out_dim};

        const unsigned tid = threadIdx.x;
        const unsigned c = tid & 15U;
        const unsigned row0 = (tid >> 5U) * 16U;
        const unsigned xr = (row0 + c < it.rows) ? (row0 + c) : 0U;
        const unsigned src_tok = csr_rows[it.row_begin + xr];
        const _Float16* x_row = z_f16 + std::size_t(src_tok) * it.in_pad;

        const auto load_a = [&](unsigned unit) __attribute__((always_inline)) -> detail::Half16 {
            return *reinterpret_cast<detail::GlobalH16*>(reinterpret_cast<std::uintptr_t>(x_row + unit * 16U));
        };
        const auto put_out = [&](unsigned r, unsigned col, float v) __attribute__((always_inline)) {
            if (col < it.out_dim) {
                h_f16[std::size_t(it.h_begin + r) * h_stride + col] =
                    static_cast<_Float16>(detail::clamp_relu2(v, clamp));
            }
        };
        detail::wmma_tile_body<TC, Waves>(it.in_pad, it.rows, cblock, cols, lds, load_a, put_out);
    });
}

// Grouped Planar W2: reads h_f16[h_begin + r, :] -> writes FP32 y_f32[y_begin + r, :].
template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void planar_w2_grouped_kernel(
    device_plan::ItemQueue<WorkItem> queue,
    PlanarLayerView view,
    const _Float16* __restrict__ h_f16,
    float* __restrict__ y_f32,
    unsigned h_stride,
    unsigned latent) {
    __shared__ detail::f16t::Storage<TC> lds;
    device_plan::run_items(queue, [&](const WorkItem& it, unsigned cblock, unsigned, unsigned) {
        const std::uint8_t* eb = view.base + std::size_t(it.expert_local) * view.expert_stride;
        const std::size_t w1_w_bytes = std::size_t(view.hidden) * (view.latent >> 1U);
        const std::size_t w1_s_bytes = std::size_t(view.hidden) * (view.latent >> 5U);
        const std::size_t w2_w_bytes = std::size_t(view.latent) * (view.hidden >> 1U);
        const detail::PlanarCols cols{
            eb + w1_w_bytes + w1_s_bytes,
            eb + w1_w_bytes + w1_s_bytes + w2_w_bytes,
            it.in_pad,
            it.out_dim,
        };

        const unsigned tid = threadIdx.x;
        const unsigned c = tid & 15U;
        const unsigned row0 = (tid >> 5U) * 16U;
        const unsigned xr = (row0 + c < it.rows) ? (row0 + c) : 0U;
        const _Float16* h_row = h_f16 + std::size_t(it.h_begin + xr) * h_stride;

        const auto load_a = [&](unsigned unit) __attribute__((always_inline)) -> detail::Half16 {
            return *reinterpret_cast<detail::GlobalH16*>(reinterpret_cast<std::uintptr_t>(h_row + unit * 16U));
        };
        const auto put_out = [&](unsigned r, unsigned col, float v) __attribute__((always_inline)) {
            if (col < latent) {
                y_f32[std::size_t(it.y_begin + r) * latent + col] = v;
            }
        };
        detail::wmma_tile_body<TC, Waves>(it.in_pad, it.rows, cblock, cols, lds, load_a, put_out);
    });
}

// Grouped Compact W1: reads z_f16[csr_rows[row_begin + r], :] -> writes clamped squared-ReLU
// into h_f16[h_begin + r, 0..alive) and zeros tail columns [alive, alive_pad128).
template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void compact_w1_grouped_kernel(
    device_plan::ItemQueue<WorkItem> queue,
    moe::ragged::CompactLayerView view,
    const unsigned* __restrict__ csr_rows,
    const _Float16* __restrict__ z_f16,
    _Float16* __restrict__ h_f16,
    unsigned h_stride,
    float clamp) {
    __shared__ detail::f16t::Storage<TC> lds;
    device_plan::run_items(queue, [&](const WorkItem& it, unsigned cblock, unsigned, unsigned) {
        const moe::ragged::ExpertMeta m = view.meta[it.expert_local];
        if (m.alive_count == 0U) return;
        const detail::PlanarCols cols{
            view.w1_w + m.w1_w_offset,
            view.w1_s + m.w1_s_offset,
            it.in_pad,
            m.alive_count,
        };

        const unsigned tid = threadIdx.x;
        const unsigned c = tid & 15U;
        const unsigned row0 = (tid >> 5U) * 16U;
        const unsigned xr = (row0 + c < it.rows) ? (row0 + c) : 0U;
        const unsigned src_tok = csr_rows[it.row_begin + xr];
        const _Float16* x_row = z_f16 + std::size_t(src_tok) * it.in_pad;

        const auto load_a = [&](unsigned unit) __attribute__((always_inline)) -> detail::Half16 {
            return *reinterpret_cast<detail::GlobalH16*>(reinterpret_cast<std::uintptr_t>(x_row + unit * 16U));
        };
        const auto put_out = [&](unsigned r, unsigned col, float v) __attribute__((always_inline)) {
            if (col < it.out_pad) {
                const float act = (col < it.out_dim) ? detail::clamp_relu2(v, clamp) : 0.0f;
                h_f16[std::size_t(it.h_begin + r) * h_stride + col] = static_cast<_Float16>(act);
            }
        };
        detail::wmma_tile_body<TC, Waves>(it.in_pad, it.rows, cblock, cols, lds, load_a, put_out);
    });
}

// Grouped Compact W2: caches s_alive_grp and s_w2_s in LDS (30,720 B < 32 KiB @ TC=4),
// reads h_f16[h_begin + r, 0..alive_pad128) -> writes FP32 y_f32[y_begin + r, 0..latent).
template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void compact_w2_grouped_kernel(
    device_plan::ItemQueue<WorkItem> queue,
    moe::ragged::CompactLayerView view,
    const _Float16* __restrict__ h_f16,
    float* __restrict__ y_f32,
    unsigned h_stride,
    unsigned latent) {
    constexpr unsigned kMaxW2ScalesLds = 16U * TC * kMaxCompactW2ScaleCols;
    static_assert(sizeof(detail::f16t::Storage<TC>) + kMaxCompactAliveLds + kMaxW2ScalesLds <= 32768U,
                  "compact_w2_grouped_kernel LDS budget exceeded");
    __shared__ detail::f16t::Storage<TC> lds;
    __shared__ alignas(16) std::uint8_t s_alive_grp[kMaxCompactAliveLds];
    __shared__ std::uint8_t s_w2_s[kMaxW2ScalesLds];

    device_plan::run_items(queue, [&](const WorkItem& it, unsigned cblock, unsigned, unsigned) {
        const moe::ragged::ExpertMeta m = view.meta[it.expert_local];
        const unsigned alive = m.alive_count;
        if (alive == 0U) return;
        const unsigned in_pad = it.in_pad;
        const unsigned row_bytes = m.padded_count >> 1U;
        const unsigned G = view.geom.group_size;
        const unsigned s_stride = view.geom.hidden / G;
        const unsigned lds_s_cols = (s_stride < kMaxCompactW2ScaleCols) ? s_stride : kMaxCompactW2ScaleCols;

        for (unsigned i = threadIdx.x; i < in_pad; i += 32U * Waves) {
            const unsigned k = m.alive_offset + (i < alive ? i : alive - 1U);
            s_alive_grp[i] = view.alive_grp ? view.alive_grp[k] : std::uint8_t(view.alive_idx[k] / G);
        }
        if (lds_s_cols > 0U) {
            const unsigned n_rows = 16U * TC;
            const unsigned total = n_rows * lds_s_cols;
            const std::uint8_t* w2s_base = view.w2_s + m.w2_s_offset;
            for (unsigned i = threadIdx.x; i < total; i += 32U * Waves) {
                const unsigned r = i / lds_s_cols;
                const unsigned g = i - r * lds_s_cols;
                const unsigned o0 = 16U * (cblock * TC) + r;
                const unsigned o = o0 < latent ? o0 : latent - 1U;
                s_w2_s[i] = w2s_base[std::size_t(o) * s_stride + g];
            }
        }
        __syncthreads();

        const detail::CompactW2Cols<TC> cols{
            latent,
            row_bytes,
            s_stride,
            lds_s_cols,
            view.w2_w + m.w2_w_offset,
            view.w2_s + m.w2_s_offset,
            s_alive_grp,
            s_w2_s,
        };

        const unsigned tid = threadIdx.x;
        const unsigned c = tid & 15U;
        const unsigned row0 = (tid >> 5U) * 16U;
        const unsigned xr = (row0 + c < it.rows) ? (row0 + c) : 0U;
        const _Float16* h_row = h_f16 + std::size_t(it.h_begin + xr) * h_stride;

        const auto load_a = [&](unsigned unit) __attribute__((always_inline)) -> detail::Half16 {
            return *reinterpret_cast<detail::GlobalH16*>(reinterpret_cast<std::uintptr_t>(h_row + unit * 16U));
        };
        const auto put_out = [&](unsigned r, unsigned col, float v) __attribute__((always_inline)) {
            if (col < latent) {
                y_f32[std::size_t(it.y_begin + r) * latent + col] = v;
            }
        };
        detail::wmma_tile_body<TC, Waves>(in_pad, it.rows, cblock, cols, lds, load_a, put_out);
    });
}

// Deterministic weighted reduction in ascending global expert-ID order (zero atomics).
// Identical floating-point addition order across single-window, multi-window, and split-range passes.
template <unsigned TopK>
__global__ __launch_bounds__(256) void combine_ordered_kernel(
    const float* __restrict__ y_f32,
    const std::uint32_t* __restrict__ routed_ids,
    const float* __restrict__ routed_wts,
    const unsigned* __restrict__ inv_slot,
    const WindowMeta* __restrict__ meta,
    unsigned win_lo,
    unsigned range_begin,
    unsigned range_end,
    float* __restrict__ dst,
    unsigned latent,
    float routed_scale,
    bool accum) {
    static_assert(TopK > 0U && TopK <= 32U);
    const unsigned p_lo = meta->p_lo;
    const unsigned p_hi = meta->p_hi;
    if (accum && p_lo >= p_hi) return;

    const unsigned t = blockIdx.y;
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ unsigned s_gid[TopK];
    __shared__ unsigned s_pos[TopK];
    __shared__ float s_wt[TopK];
    __shared__ unsigned ord_pos[TopK];
    __shared__ float ord_wt[TopK];
    __shared__ unsigned s_n;

    if (threadIdx.x < TopK) {
        const unsigned s = threadIdx.x;
        const std::size_t idx = std::size_t(t) * TopK + s;
        s_gid[s] = routed_ids[idx];
        s_wt[s] = routed_wts[idx];
        s_pos[s] = inv_slot[idx];
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        unsigned n = 0U;
        unsigned gids[TopK];
        unsigned poss[TopK];
        float wts[TopK];
        for (unsigned s = 0U; s < TopK; ++s) {
            const unsigned g = s_gid[s];
            const unsigned p = s_pos[s];
            if (g >= range_begin && g < range_end && p != kInvalidSlot && p >= p_lo && p < p_hi) {
                unsigned ins = n;
                while (ins > 0U && gids[ins - 1U] > g) {
                    gids[ins] = gids[ins - 1U];
                    poss[ins] = poss[ins - 1U];
                    wts[ins] = wts[ins - 1U];
                    --ins;
                }
                gids[ins] = g;
                poss[ins] = p - win_lo;
                wts[ins] = s_wt[s] * routed_scale;
                ++n;
            }
        }
        for (unsigned i = 0U; i < n; ++i) {
            ord_pos[i] = poss[i];
            ord_wt[i] = wts[i];
        }
        s_n = n;
    }
    __syncthreads();

    if (col >= latent) return;
    const unsigned n = s_n;
    if (accum && n == 0U) return;
    float sum = accum ? dst[std::size_t(t) * latent + col] : 0.0f;
    for (unsigned i = 0U; i < n; ++i) {
        const float contrib = y_f32[std::size_t(ord_pos[i]) * latent + col] * ord_wt[i];
        sum += contrib;
    }
    dst[std::size_t(t) * latent + col] = sum;
}

// ============================================================================
// Workspace & host launchers
// ============================================================================

struct Workspace {
    unsigned max_rows = 0;
    unsigned max_experts = 0;
    unsigned max_top_k = 0;
    unsigned latent = 0;
    unsigned hidden = 0;
    unsigned h_cap_rows = 0;
    unsigned max_tiles = 0;

    unsigned* d_plan_buf = nullptr;
    unsigned* d_inv_slot = nullptr;
    WorkItem* d_w1_items = nullptr;
    WorkItem* d_w2_items = nullptr;
    WindowMeta* d_meta = nullptr;
    _Float16* d_z_f16 = nullptr;
    _Float16* d_h_f16 = nullptr;
    float* d_y_f32 = nullptr;
};

inline void free_workspace(Workspace& ws) noexcept {
    auto release = [](auto*& p) {
        if (p != nullptr) {
            (void)hipFree(p);
            p = nullptr;
        }
    };
    release(ws.d_plan_buf);
    release(ws.d_inv_slot);
    release(ws.d_w1_items);
    release(ws.d_w2_items);
    release(ws.d_meta);
    release(ws.d_z_f16);
    release(ws.d_h_f16);
    release(ws.d_y_f32);
    ws = Workspace{};
}

template <unsigned Experts, unsigned TopK>
inline hipError_t allocate_workspace(Workspace& ws, unsigned max_rows, unsigned latent, unsigned hidden,
                                     unsigned h_cap_limit = kDefaultWindowCapRows) {
    free_workspace(ws);
    if (max_rows == 0U || max_rows > 65535U || latent == 0U || hidden == 0U ||
        (latent % 64U) != 0U || (hidden % 64U) != 0U) {
        return hipErrorInvalidValue;
    }
    const unsigned h_cap = window_cap_rows(max_rows, TopK, h_cap_limit);
    const unsigned max_tiles = expert_rows::tile_capacity(max_rows, TopK, Experts, kMinTileM);
    const std::size_t plan_words = expert_rows::words<Experts, TopK>(max_rows, kMinTileM);
    if (max_tiles == 0U || plan_words == 0U) return hipErrorInvalidValue;

    auto alloc = [](auto** p, std::size_t bytes) -> hipError_t {
        return hipMalloc(reinterpret_cast<void**>(p), bytes);
    };
    hipError_t err = hipSuccess;
    if ((err = alloc(&ws.d_plan_buf, plan_words * sizeof(unsigned))) != hipSuccess ||
        (err = alloc(&ws.d_inv_slot, std::size_t(max_rows) * TopK * sizeof(unsigned))) != hipSuccess ||
        (err = alloc(&ws.d_w1_items, std::size_t(max_tiles) * sizeof(WorkItem))) != hipSuccess ||
        (err = alloc(&ws.d_w2_items, std::size_t(max_tiles) * sizeof(WorkItem))) != hipSuccess ||
        (err = alloc(&ws.d_meta, sizeof(WindowMeta))) != hipSuccess ||
        (err = alloc(&ws.d_z_f16, std::size_t(max_rows) * latent * sizeof(_Float16))) != hipSuccess ||
        (err = alloc(&ws.d_h_f16, std::size_t(h_cap) * hidden * sizeof(_Float16))) != hipSuccess ||
        (err = alloc(&ws.d_y_f32, std::size_t(h_cap) * latent * sizeof(float))) != hipSuccess) {
        free_workspace(ws);
        return err;
    }

    ws.max_rows = max_rows;
    ws.max_experts = Experts;
    ws.max_top_k = TopK;
    ws.latent = latent;
    ws.hidden = hidden;
    ws.h_cap_rows = h_cap;
    ws.max_tiles = max_tiles;
    return hipSuccess;
}

inline hipError_t enqueue_f32_to_f16_rows(const float* src, _Float16* dst,
                                          unsigned rows, unsigned width, hipStream_t stream) {
    if (rows == 0U || width == 0U || (width % 4U) != 0U) return hipErrorInvalidValue;
    const std::size_t n_vec4 = std::size_t(rows) * (width >> 2U);
    STRIX_HIP_LAUNCH_GGL(
        Rdna3Layout, f32_to_f16_rows_kernel<>,
        dim3(static_cast<unsigned>((n_vec4 + 255U) / 256U)), dim3(256U), 0, stream,
        src, dst, n_vec4);
    return hipGetLastError();
}

namespace detail {

template <unsigned Experts, unsigned TopK, bool Compact>
inline hipError_t enqueue_range_impl(
    Workspace& ws,
    const std::uint32_t* d_routed_ids,
    const float* d_routed_wts,
    const _Float16* d_z_f16,
    float* d_out_mixed,
    unsigned rows,
    expert_rows::OwnerRange range,
    unsigned layer_first_expert,
    const PlanarLayerView* planar_view,
    const moe::ragged::CompactLayerView* compact_view,
    float clamp,
    float routed_scale,
    bool accum_initial,
    hipStream_t stream) {
    if (rows == 0U || rows > ws.max_rows || rows > 65535U ||
        ws.max_experts != Experts || ws.max_top_k != TopK ||
        !d_routed_ids || !d_routed_wts || !d_z_f16 || !d_out_mixed ||
        !expert_rows::admits(range, Experts) || layer_first_expert > range.first) {
        return hipErrorInvalidValue;
    }
    if constexpr (Compact) {
        if (!compact_view || compact_view->geom.group_size != 32U ||
            compact_view->geom.latent != ws.latent || compact_view->geom.hidden != ws.hidden ||
            compact_view->geom.hidden > kMaxCompactAliveLds ||
            (compact_view->geom.hidden / compact_view->geom.group_size) > kMaxCompactW2ScaleCols ||
            (compact_view->geom.align_pad % 32U) != 0U ||
            (range.end - layer_first_expert) > compact_view->geom.n_experts) {
            return hipErrorInvalidValue;
        }
    } else {
        if (!planar_view || !planar_view->base ||
            planar_view->latent != ws.latent || planar_view->hidden != ws.hidden ||
            (range.end - layer_first_expert) > planar_view->local_experts) {
            return hipErrorInvalidValue;
        }
    }

    const unsigned local_e = range.count();
    const unsigned tile_m = select_tile_m(rows, TopK, local_e);

    // 1. GPU histogram, prefix scan, and stable ascending-token scatter via shared expert_rows planner.
    expert_rows::Tables tables{};
    hipError_t err = expert_rows::enqueue<Experts, TopK>(
        d_routed_ids, rows, ws.max_rows, tile_m, kMinTileM,
        ws.d_plan_buf, tables, stream, range);
    if (err != hipSuccess) return err;

    // 2. Inverse permutation (row, slot) -> packed index p (or kInvalidSlot for empty compact experts).
    const unsigned max_assigns = rows * TopK;
    const moe::ragged::ExpertMeta* meta_ptr = Compact ? compact_view->meta : nullptr;
    STRIX_HIP_LAUNCH_GGL(
        Rdna3Layout, invert_assignments_kernel<>,
        dim3((max_assigns + 255U) / 256U), dim3(256U), 0, stream,
        tables, d_routed_ids, meta_ptr, TopK, layer_first_expert, ws.d_inv_slot);
    if ((err = hipGetLastError()) != hipSuccess) return err;

    // 3. Process in bounded assignment windows (1 window for typical prefill chunks, zero host sync).
    const WindowPlan wp = plan_windows(rows, TopK, local_e, tile_m, ws.h_cap_rows);
    constexpr unsigned kColsPerCta = 16U * kTileCols;
    const unsigned grid_w1 = wp.max_tiles_win * ((ws.hidden + kColsPerCta - 1U) / kColsPerCta);
    const unsigned grid_w2 = wp.max_tiles_win * ((ws.latent + kColsPerCta - 1U) / kColsPerCta);

    const device_plan::ItemQueue<WorkItem> q_w1{ws.d_w1_items, &ws.d_meta->w1_items, &ws.d_meta->w1_ctas};
    const device_plan::ItemQueue<WorkItem> q_w2{ws.d_w2_items, &ws.d_meta->w2_items, &ws.d_meta->w2_ctas};

    auto launch_w1_w2 = [&](auto waves_tag) -> hipError_t {
        constexpr unsigned W = decltype(waves_tag)::value;
        if constexpr (Compact) {
            STRIX_HIP_LAUNCH_GGL(
                Rdna3Layout, (compact_w1_grouped_kernel<kTileCols, W>),
                dim3(grid_w1), dim3(32U * W), 0, stream,
                q_w1, *compact_view, tables.rows, d_z_f16, ws.d_h_f16, ws.hidden, clamp);
            hipError_t e1 = hipGetLastError();
            if (e1 != hipSuccess) return e1;
            STRIX_HIP_LAUNCH_GGL(
                Rdna3Layout, (compact_w2_grouped_kernel<kTileCols, W>),
                dim3(grid_w2), dim3(32U * W), 0, stream,
                q_w2, *compact_view, ws.d_h_f16, ws.d_y_f32, ws.hidden, ws.latent);
            return hipGetLastError();
        } else {
            STRIX_HIP_LAUNCH_GGL(
                Rdna3Layout, (planar_w1_grouped_kernel<kTileCols, W>),
                dim3(grid_w1), dim3(32U * W), 0, stream,
                q_w1, *planar_view, tables.rows, d_z_f16, ws.d_h_f16, ws.hidden, clamp);
            hipError_t e1 = hipGetLastError();
            if (e1 != hipSuccess) return e1;
            STRIX_HIP_LAUNCH_GGL(
                Rdna3Layout, (planar_w2_grouped_kernel<kTileCols, W>),
                dim3(grid_w2), dim3(32U * W), 0, stream,
                q_w2, *planar_view, ws.d_h_f16, ws.d_y_f32, ws.hidden, ws.latent);
            return hipGetLastError();
        }
    };

    for (unsigned w = 0U; w < wp.n_windows; ++w) {
        const unsigned win_lo = w * wp.win_stride;
        const unsigned win_hi = (w + 1U == wp.n_windows) ? (wp.max_range_assigns + 1U) : (win_lo + wp.win_stride);

        STRIX_HIP_LAUNCH_GGL(
            Rdna3Layout, (build_work_queue_kernel<kTileCols>),
            dim3(1U), dim3(64U), 0, stream,
            tables, meta_ptr, layer_first_expert, ws.latent, ws.hidden,
            win_lo, win_hi, ws.d_w1_items, ws.d_w2_items, ws.d_meta);
        if ((err = hipGetLastError()) != hipSuccess) return err;

        if (tile_m == 32U) {
            err = launch_w1_w2(std::integral_constant<unsigned, 2U>{});
        } else if (tile_m == 64U) {
            err = launch_w1_w2(std::integral_constant<unsigned, 4U>{});
        } else {
            err = launch_w1_w2(std::integral_constant<unsigned, 8U>{});
        }
        if (err != hipSuccess) return err;

        const bool accum = accum_initial || (w > 0U);
        STRIX_HIP_LAUNCH_GGL(
            Rdna3Layout, (combine_ordered_kernel<TopK>),
            dim3((ws.latent + 255U) / 256U, rows), dim3(256U), 0, stream,
            ws.d_y_f32, d_routed_ids, d_routed_wts, ws.d_inv_slot, ws.d_meta,
            win_lo, range.first, range.end, d_out_mixed, ws.latent, routed_scale, accum);
        if ((err = hipGetLastError()) != hipSuccess) return err;
    }

    return hipSuccess;
}

}  // namespace detail

template <unsigned Experts, unsigned TopK>
inline hipError_t enqueue_planar_range(
    Workspace& ws,
    const std::uint32_t* d_routed_ids,
    const float* d_routed_wts,
    const _Float16* d_z_f16,
    float* d_out_mixed,
    unsigned rows,
    expert_rows::OwnerRange range,
    unsigned layer_first_expert,
    const PlanarLayerView& view,
    float clamp,
    float routed_scale,
    bool accum_initial,
    hipStream_t stream) {
    return detail::enqueue_range_impl<Experts, TopK, false>(
        ws, d_routed_ids, d_routed_wts, d_z_f16, d_out_mixed, rows, range, layer_first_expert,
        &view, nullptr, clamp, routed_scale, accum_initial, stream);
}

template <unsigned Experts, unsigned TopK>
inline hipError_t enqueue_compact_range(
    Workspace& ws,
    const std::uint32_t* d_routed_ids,
    const float* d_routed_wts,
    const _Float16* d_z_f16,
    float* d_out_mixed,
    unsigned rows,
    expert_rows::OwnerRange range,
    unsigned layer_first_expert,
    const moe::ragged::CompactLayerView& view,
    float clamp,
    float routed_scale,
    bool accum_initial,
    hipStream_t stream) {
    return detail::enqueue_range_impl<Experts, TopK, true>(
        ws, d_routed_ids, d_routed_wts, d_z_f16, d_out_mixed, rows, range, layer_first_expert,
        nullptr, &view, clamp, routed_scale, accum_initial, stream);
}

#endif  // defined(__HIPCC__)

}  // namespace strix::moe_core::grouped_mxfp4
