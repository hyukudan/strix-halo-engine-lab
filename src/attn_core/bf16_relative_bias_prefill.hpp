#pragma once
// TURBO prefill attention with relative bias and sinks: 64 query rows per head (4 waves x 16),
// 16-key tiles, BF16 WMMA for Q K^T and P V, online softmax in exp2 units, sink applied as sigmoid(lse - sink).
//
// Design: BLOCK_Q 64 / BLOCK_N 16 / 4 waves; Q pre-scaled by
// scale * log2(e) and rounded to BF16, P rounded to BF16 for the P V product, the unmasked far loop over the key blocks
// that no row of the tile can bias or mask, the masked near loop with the -inf guard (m_ref), and the sink as a
// multiplicative sigmoid(lse - sink) in the epilogue. Adapted to our operands: FP32 queries, the shared BF16 KV cache
// (contiguous slots or BF16 pages), the [row][head][backward distance] FP32 bias image (zero beyond its extent, as
// RelativeBiasRows) instead of the sheared table, our sliding-window mask (distance < window) and an un-gated FP32
// output (the output gate stays in the output projection). Not ported: the hybrid far path through an external SDPA
// (page gathering and a near-region merge) and the input preparation kernels.
//
// Lossy relative to EXACT (BF16 Q and P, different summation order): TURBO only, switch STRIX_HIP_TURBO_PREFILL_ATTN
// (default off). admit_tier refuses the switch outside --profile turbo.
//
// Register schedule (gfx1151 ISA; every item keeps the bits of the statement above):
//   row max / row sum   the 16-lane reductions exchange lanes with register DPP (hip_wave32_dpp::xor32, DppExchange
//                       named: the serving binaries build with STRIX_DPP_REDUCE=0) in the same pairing and order as
//                       the shuffle form they replace: no LDS-routed permute and no wait per level;
//   near loop           the staging thread index, the K fragment column and the lane values of the softmax rows
//                       (column, half-wave, bias offset) are opaque to the loop optimizer, so the masked loop keeps
//                       one induction instead of one strength-reduced address chain per fragment and forms the row
//                       positions, bias offsets and P slots where a row uses them (held across the loop they pushed
//                       the kernel over 256 registers and into scratch on every block);
//   bias index          the per-lane part of the bias address is formed once per tile;
//   rescale             the O rows are multiplied by alpha only when a row maximum moved (x * 1 == x).
// With the ROCm 7.2.4 compiler the four (SlotKv | PagedKv) x (1 | 3 heads) instances of dim 128 hold no scratch
// (243 to 252 registers). No device timing of this schedule exists yet: the serving presets that pin the switch off
// keep doing so until a device A/B says otherwise.

#include "attn_core/kv_head_group.hpp"
#include "strix/env_flags.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace strix::attn_core::turbo_prefill {

inline constexpr unsigned kBlockQ = 64U;   // reference BLOCK_Q
inline constexpr unsigned kBlockN = 16U;   // reference BLOCK_N
inline constexpr unsigned kWaves = 4U;     // reference num_warps
inline constexpr unsigned kThreads = kWaves * 32U;
inline constexpr const char* kSwitch = "STRIX_HIP_TURBO_PREFILL_ATTN";
inline constexpr const char* kKvGroupSwitch = "STRIX_HIP_TURBO_PREFILL_KV_GROUP";

inline bool requested() { return env_flag_default_off(kSwitch); }

inline std::atomic<bool>& admitted_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline std::atomic<bool>& kv_group_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

// Called by the profile resolver once the tier is known (CLI, server and gate share it). The KV-group switch is a
// placement of the TURBO kernel (bit-identical to per-head dispatch), so it is admitted only together with it: an
// inert KV-group request is refused instead of silently ignored.
inline bool admit_tier(bool turbo_profile) {
    const bool on = requested();
    const bool grouped = envcfg::flag(kKvGroupSwitch, false, EnvFlagMatch::exact);
    if (on && !turbo_profile) throw std::invalid_argument(std::string(kSwitch) + "=1 requires --profile turbo");
    if (grouped && !on)
        throw std::invalid_argument(std::string(kKvGroupSwitch) + "=1 requires " + kSwitch + "=1 and --profile turbo");
    admitted_flag().store(on, std::memory_order_relaxed);
    kv_group_flag().store(grouped, std::memory_order_relaxed);
    return on;
}

inline bool enabled() { return admitted_flag().load(std::memory_order_relaxed); }
inline bool kv_group_requested() { return kv_group_flag().load(std::memory_order_relaxed); }

// The geometry the launch binds: query heads per KV head and head dim come from the adapter's prefill policy.
struct KvGroupPlacement {
    unsigned per_kv = 1U;
    unsigned dim = 0U;
    bool requested = false;
    bool gfx1151 = false;
    bool instantiated = false;  // a grouped kernel exists for this (dim, per_kv)
    // The query heads one block runs: per_kv when the grouped kernel applies, else 1 (per-head dispatch).
    [[nodiscard]] constexpr unsigned group() const {
        return instantiated ? relative_prefill_kv_group(requested, gfx1151, dim, per_kv) : 1U;
    }
};

// The receipt line of one placement (no trailing newline). Off keeps the incumbent text; on names the effective
// group derived from the geometry, or the per-head decline with the geometry that caused it.
inline std::string receipt_line(const KvGroupPlacement& p) {
    const std::string base = "attention route: turbo prefill (" + std::string(kSwitch) +
                             "=1, 64-row BF16 tiles, bias image)";
    if (!p.requested) return base;
    const std::string geometry = std::to_string(p.per_kv) + " query heads per KV head, head dim " +
                                 std::to_string(p.dim);
    const unsigned g = p.group();
    if (g > 1U)
        return "attention route: turbo prefill, KV group " + std::to_string(g) + " (" + geometry + ", " +
               kKvGroupSwitch + "=1)";
    return base + ", KV group 1: " + kKvGroupSwitch + "=1 declined (" + geometry +
           (p.gfx1151 ? ", gfx1151" : ", not gfx1151") + "; per-head dispatch)";
}

// One receipt line the first time the path binds a prefill launch (CLI, server and tests share it).
inline void receipt_once(const KvGroupPlacement& p) {
    static std::atomic<bool> printed{false};
    if (!printed.exchange(true, std::memory_order_relaxed)) std::fprintf(stderr, "%s\n", receipt_line(p).c_str());
}

// First key block of the masked near loop for the tile whose first query position is `first_pos`. Full attention
// (window 0): blocks below it hold keys with key + max(extent, 1) <= first_pos for every row of the tile (no bias, no
// causal mask: the reference far loop). Sliding window: the block of window_lo(first_pos) (the reference `lo`).
constexpr unsigned near_start_block(unsigned first_pos, unsigned extent, unsigned window) {
    if (window != 0U) return (first_pos >= window ? first_pos - window + 1U : 0U) / kBlockN;
    const unsigned e = extent == 0U ? 1U : extent;
    return first_pos + 1U > e ? (first_pos + 1U - e) / kBlockN : 0U;
}

// One past the last key of the tile at q0 (the reference `hi`), and its block bound (cdiv(hi, BLOCK_N)).
constexpr unsigned tile_key_end(unsigned first_position, unsigned rows, unsigned q0) {
    const unsigned end = first_position + rows, tile = first_position + q0 + kBlockQ;
    return tile < end ? tile : end;
}
constexpr unsigned end_block(unsigned key_end) { return (key_end + kBlockN - 1U) / kBlockN; }

}  // namespace strix::attn_core::turbo_prefill

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/cache_rows.hpp"
#include "attn_core/paged_prepared_kv.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include "attn_core/wmma_frag.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/hip_wave32_dpp.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <span>
#include <type_traits>

namespace strix::attn_core::turbo_prefill {

struct Args {
    const float* queries;  // [row][head][Dim] FP32
    float* output;         // [row][head][Dim] FP32, un-gated
    const float* bias;     // [row][head][extent] FP32, natural units (nullptr or extent 0: no bias)
    const float* sinks;    // [row][head] FP32, natural units (nullptr: no sink)
    unsigned* failure;
    unsigned rows, heads, extent, first_position, window;
    float scale_log2;
};

// KV rows of the shared BF16 cache: contiguous slots (wrapped = position % slots).
struct SlotKv {
    const std::uint16_t* keys;
    const std::uint16_t* values;
    unsigned kv_heads, slots;
    bool wrapped;
    template <unsigned Dim>
    __device__ __forceinline__ const std::uint16_t* row(unsigned pos, bool value, unsigned kvh) const {
        const unsigned slot = wrapped ? pos % slots : pos;
        return (value ? values : keys) + (std::size_t(slot) * kv_heads + kvh) * Dim;
    }
};

// KV rows of BF16 pages (attn::kv_grouped_rows layout).
struct PagedKv {
    attn::kv_grouped_rows::Pages pages;
    unsigned kv_heads, ring;
    template <unsigned Dim>
    __device__ __forceinline__ const std::uint16_t* row(unsigned pos, bool value, unsigned kvh) const {
        namespace g = attn::kv_grouped_rows;
        const g::Row<kv::Form::bf16> layout{kv_heads, Dim};
        const auto* r = pages.row(g::physical_slot(pos, ring), value, layout.bytes());
        return reinterpret_cast<const std::uint16_t*>(layout.codes(r, kvh));
    }
};

namespace detail {

template <unsigned Dim, unsigned Heads>
struct Smem {
    tile::U4 k[kBlockN * (Dim / 8U)];                          // swizzled [key][Dim]
    alignas(16) std::uint16_t vt[Dim * kBlockN];               // [d][key]
    alignas(16) std::uint16_t p[Heads * kWaves][kBlockN * kBlockN]; // per wave [row][key], WMMA operand (edge rows zero)
    alignas(16) std::uint16_t pu[Heads * kWaves][kBlockN * kBlockN]; // per wave [row][key], P of the row's own block
    alignas(16) std::uint16_t pl[Heads * kWaves][kBlockN * kBlockN]; // per wave [row][key], P of the window start block
    float ml[Heads * kWaves][kBlockN];                              // per wave [row], m of the window start block
};

// Row plan (chunk invariance). The P V WMMA result of a row depends on V at the keys where the row's P is zero
// (with K and V equal elsewhere, only V beyond the chunk end changed the bits; K did not), and those keys hold real V
// or the zero fill depending on where the scheduler cut the prompt (hi and lo of the tile). So a row's edge blocks
// (the block of its own position, and with a window the block of its first key when that is not block aligned) leave
// the WMMA (the row is a zero row there: exact) and keep their BF16 P in LDS; after the key loop an FP32 FMA chain in
// key order adds P V of those blocks (zero P adds exactly zero, whatever V holds). Every block in which the row's keys
// are all valid stays in the WMMA. Every choice depends on the row's position alone.
// Kind 0: none; 1: own block (the last block with a valid key); 2: window start block (the first one).
// In terms of the block's first key (no per-row loop invariant: the key loop is register bound).
__device__ __forceinline__ unsigned edge_kind(unsigned pos, unsigned window, unsigned key_begin) {
    const unsigned rel = pos - key_begin;  // wraps (huge) for blocks past pos
    if (rel < kBlockN) return 1U;
    return window != 0U && pos >= window && rel - window < kBlockN - 1U ? 2U : 0U;  // first key in (key_begin, +16)
}
__device__ __forceinline__ unsigned window_first(unsigned pos, unsigned window) {
    return window != 0U && pos + 1U > window ? pos + 1U - window : 0U;
}
__device__ __forceinline__ float bf16_lo(unsigned w) { return __builtin_bit_cast(float, w << 16U); }
__device__ __forceinline__ float bf16_hi(unsigned w) { return __builtin_bit_cast(float, w & 0xFFFF0000U); }

// Reductions over the 16 lanes of a half-wave (one query row). The exchange is the shared wave32 one
// (strix/hip_wave32_dpp.hpp): a register DPP instruction on gfx1151, the HIP shuffle elsewhere, the same bits either
// way, so the tree and its order are the ones of the shuffle form. The shuffle form costs an LDS round trip
// (ds_bpermute and its wait) per exchange: 64 per key block of the softmax, on a loop that holds 16 WMMAs.
// The exchange names DppExchange: a target built with STRIX_DPP_REDUCE=0 (everything that links strix_hip_runtime,
// so every serving binary) would otherwise compile the shuffle form here (128 ds_bpermute in the kernel, and one
// more register spilled in each paged instance).
template <unsigned D> __device__ __forceinline__ float lane_xor(float x) {
    return hip_wave32_dpp::xor32<D, hip_wave32_dpp::DppExchange>(x);
}
__device__ __forceinline__ float row_max16(float x) {
    x = fmaxf(x, lane_xor<8>(x));
    x = fmaxf(x, lane_xor<4>(x));
    x = fmaxf(x, lane_xor<2>(x));
    return fmaxf(x, lane_xor<1>(x));
}
__device__ __forceinline__ float row_sum16(float x) {
    x += lane_xor<8>(x);
    x += lane_xor<4>(x);
    x += lane_xor<2>(x);
    return x + lane_xor<1>(x);
}

// Stage K (swizzled; WithKeys) and V^T of keys [key_begin, key_begin + 16); keys outside [lo, hi) read as zero.
template <unsigned Dim, unsigned Heads, bool WithKeys = true, class Kv>
__device__ __forceinline__ void stage(Smem<Dim, Heads>& s, const Kv& kv, unsigned kvh, unsigned key_begin,
                                      unsigned lo, unsigned hi, unsigned thread) {
    constexpr unsigned pieces = Dim / 8U;
#pragma unroll
    for (unsigned i = thread; i < kBlockN * pieces; i += Heads * kThreads) {
        const unsigned key = i / pieces, piece = i % pieces, pos = key_begin + key;
        tile::U4 kp{0, 0, 0, 0}, vp{0, 0, 0, 0};
        if (pos >= lo && pos < hi) {
            if constexpr (WithKeys) kp = *reinterpret_cast<const tile::U4*>(kv.template row<Dim>(pos, false, kvh) + 8U * piece);
            vp = *reinterpret_cast<const tile::U4*>(kv.template row<Dim>(pos, true, kvh) + 8U * piece);
        }
        if constexpr (WithKeys) s.k[tile::piece_slot(key, piece, pieces)] = kp;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            s.vt[(8U * piece + 2U * j) * kBlockN + key] = static_cast<std::uint16_t>(vp[j]);
            s.vt[(8U * piece + 2U * j + 1U) * kBlockN + key] = static_cast<std::uint16_t>(vp[j] >> 16U);
        }
    }
}

}  // namespace detail

template <unsigned Dim, unsigned Group, class Kv, unsigned Heads = 1U>
__global__ __launch_bounds__(Heads * kThreads) void bf16_relative_bias_prefill_kernel(Args a, Kv kv) {
    static_assert(Dim % 16U == 0U && Dim <= 256U);
    static_assert(Group % Heads == 0U);
    constexpr unsigned chunks = Dim / 16U, pieces = Dim / 8U;
    constexpr float kLog2e = 1.4426950408889634F, kLn2 = 0.6931471805599453F;
    __shared__ detail::Smem<Dim, Heads> sm;

    const unsigned q0 = blockIdx.y * kBlockQ;
    if (q0 >= a.rows) return;
    // wave in an SGPR: the per-wave block skip and the edge/body branches below are scalar branches.
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));
    const unsigned lane = threadIdx.x & 31U, half = lane >> 4U, col = lane & 15U;
    const unsigned head = blockIdx.x * Heads + wave / kWaves;
    const unsigned kvh = blockIdx.x / (Group / Heads);
    const unsigned row0 = q0 + 16U * (wave % kWaves);

    // A operand: lane holds query row col, d 16c..16c+15, pre-scaled and rounded to BF16 (reference q_scaled).
    tile::Frag qf[chunks];
    {
        const unsigned r = row0 + col;
        const bool ok = r < a.rows;
        const float* q = a.queries + (std::size_t(ok ? r : 0U) * a.heads + head) * Dim;
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c) {
            unsigned w[8];
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const float x0 = ok ? q[16U * c + 2U * j] * a.scale_log2 : 0.0F;
                const float x1 = ok ? q[16U * c + 2U * j + 1U] * a.scale_log2 : 0.0F;
                w[j] = tile::pack2<tile::Operand::bf16>(x0, x1);
            }
            __builtin_memcpy(&qf[c], w, sizeof(w));
        }
    }

    const unsigned first_pos = a.first_position + q0;
    const unsigned hi = tile_key_end(a.first_position, a.rows, q0);
    const unsigned lo = a.window != 0U ? (first_pos >= a.window ? first_pos - a.window + 1U : 0U) : 0U;
    const unsigned near_begin = near_start_block(first_pos, a.bias ? a.extent : 0U, a.window);
    const unsigned blocks = end_block(hi);

    // Bias rows of this tile from a scalar base: a 32-bit in-tile offset per row (fewer VGPRs than 64-bit row pointers).
    const float* const bias_tile = a.bias ? a.bias + std::size_t(q0) * a.heads * a.extent : nullptr;
    // Row qrow = row0 + 2 e + half of the tile is at ((qrow - q0) * heads + head) * extent: one lane offset and one
    // scalar step per accumulator row (eight per-row offsets held across the masked loop went to scratch).
    const unsigned bias_lane = ((row0 - q0 + half) * a.heads + head) * a.extent, bias_step = 2U * a.heads * a.extent;
    float m[8], l[8];
    tile::Acc o[chunks];
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) { m[e] = -INFINITY; l[e] = 0.0F; }
#pragma unroll
    for (unsigned c = 0; c < chunks; ++c) o[c] = tile::acc_zero();

    const auto step = [&](unsigned blk, auto near_tag, bool edges) {
        constexpr bool near = decltype(near_tag)::value;
        const unsigned key_begin = blk * kBlockN;
        // The masked loop holds the mask, bias and edge state of its rows besides the operands: the LDS addresses of
        // this lane (the staging slots; the swizzled K pieces, two per chunk) are formed here, per block, from opaque
        // copies of the thread and the column instead of living in registers across the loop (they pushed it into
        // scratch: 29 to 33 spilled registers, reloaded in every block).
        unsigned thread = threadIdx.x, kcol = col;
        if constexpr (near) {
            __asm__ volatile("" : "+v"(thread));
            __asm__ volatile("" : "+v"(kcol));
        }
        __syncthreads();
        detail::stage<Dim>(sm, kv, kvh, key_begin, lo, hi, thread);
        __syncthreads();
        tile::Acc s = tile::acc_zero();
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c)
            s = tile::mma<tile::Operand::bf16>(qf[c], tile::frag_swz(sm.k, kcol, c, pieces), s);
        // The same for the row state of the softmax: from loop-invariant lane values the optimizer forms the eight
        // row positions, the eight bias offsets and the eight P slots of the lane once and holds them across the key
        // loop (24 registers beside the operands, the last of them in scratch). From per-block copies they are formed
        // where a row uses them and die with it.
        unsigned pcol = col, phalf = half, bias_at = bias_lane;
        if constexpr (near) {
            __asm__ volatile("" : "+v"(pcol));
            __asm__ volatile("" : "+v"(phalf));
            __asm__ volatile("" : "+v"(bias_at));
        }
        const unsigned key = key_begin + pcol;
        float alpha[8];
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            float x = s[e];
            unsigned edge = 0U;
            if constexpr (near) {
                const unsigned qrow = row0 + 2U * e + phalf, pos = a.first_position + qrow;
                if (edges) edge = qrow < a.rows ? detail::edge_kind(pos, a.window, key_begin) : 0U;
                const bool valid = qrow < a.rows && key < hi && key <= pos && (a.window == 0U || pos - key < a.window);
                if (valid && a.bias && pos - key < a.extent)
                    x += bias_tile[bias_at + e * bias_step + (pos - key)] * kLog2e;
                x = valid ? x : -INFINITY;
            }
            const float m_new = fmaxf(m[e], detail::row_max16(x));
            const float m_ref = near && m_new == -INFINITY ? 0.0F : m_new;
            alpha[e] = exp2f(m[e] - m_ref);
            const float p = exp2f(x - m_ref);
            l[e] = l[e] * alpha[e] + detail::row_sum16(p);
            m[e] = m_new;
            const std::uint16_t pb = tile::to_bf16(p);
            const unsigned slot = (2U * e + phalf) * kBlockN + pcol;
            sm.p[wave][slot] = edge != 0U ? std::uint16_t{0} : pb;
            if (near && edges) {
                if (edge == 1U) sm.pu[wave][slot] = pb;
                if (edge == 2U) {
                    sm.pl[wave][slot] = pb;
                    if (pcol == 0U) sm.ml[wave][2U * e + phalf] = m_ref;
                }
            }
        }
        // o *= alpha only in a block where some row of the wave moved its running maximum: with every alpha equal to
        // 1 the products are o itself (x * 1 is x, bit for bit), and past the first blocks of a long prefix that is
        // nearly every block (chunks * 8 multiplies beside 2 * chunks WMMAs). Wave-uniform branch.
        bool rescale = false;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) rescale = rescale || alpha[e] != 1.0F;
        if (__any(rescale)) {
#pragma unroll
            for (unsigned c = 0; c < chunks; ++c)
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) o[c][e] *= alpha[e];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        const tile::Frag pf = tile::frag32(&sm.p[wave][pcol * kBlockN]);
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c)
            o[c] = tile::mma<tile::Operand::bf16>(pf, tile::frag32(&sm.vt[(16U * c + pcol) * kBlockN]), o[c]);
    };
    using Far = std::false_type;
    using Near = std::true_type;
    if (a.window == 0U) {
        for (unsigned blk = 0; blk < near_begin; ++blk) step(blk, Far{}, false);
    }
    const unsigned wave_rows = row0 < a.rows ? (a.rows - row0 < 16U ? a.rows - row0 : 16U) : 0U;
    const unsigned wave_first = a.first_position + row0, wave_last = wave_first + wave_rows - 1U;
    // A wave parks edge P only in the blocks that hold an edge of one of its rows (wave-uniform), so every other
    // block runs the plain loop body.
    const unsigned own_lo = wave_first / kBlockN, own_hi = wave_last / kBlockN;
    const unsigned win_lo = detail::window_first(wave_first, a.window) / kBlockN;
    const unsigned win_hi = detail::window_first(wave_last, a.window) / kBlockN;
    for (unsigned blk = near_begin; blk < blocks; ++blk)
        step(blk, Near{}, wave_rows != 0U && ((blk >= own_lo && blk <= own_hi) ||
                                              (a.window != 0U && blk >= win_lo && blk <= win_hi)));

    // Edge products of the row plan (see edge_kind), one pass over the tile's own blocks and window start blocks:
    // o += (P V of the block, an FP32 FMA chain in key order) x scale, where scale is 1 for the own block (the last
    // block with a valid key, so m was final there) and exp2(m there - final m) for the window start block.
    const unsigned tile_last = first_pos + (a.rows - q0 < kBlockQ ? a.rows - q0 : kBlockQ) - 1U;
    const unsigned own_begin = first_pos / kBlockN, own_end = tile_last / kBlockN;
    const unsigned lo_begin = detail::window_first(first_pos, a.window) / kBlockN;
    const unsigned lo_end = detail::window_first(tile_last, a.window) / kBlockN;
    // Window start blocks first (merged with the own range when they meet: a block is visited once).
    const bool split = a.window != 0U && lo_end + 1U < own_begin;
    const unsigned edge_first = a.window != 0U ? lo_begin : own_begin;
    const unsigned edge_blocks = own_end + 1U - edge_first - (split ? own_begin - lo_end - 1U : 0U);
    for (unsigned i = 0; i < edge_blocks; ++i) {
        const unsigned blk = split && i > lo_end - lo_begin ? own_begin + (i - (lo_end - lo_begin + 1U)) : edge_first + i;
        __syncthreads();
        detail::stage<Dim, Heads, false>(sm, kv, kvh, blk * kBlockN, lo, hi, threadIdx.x);
        __syncthreads();
        if (wave_rows == 0U) continue;
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned r = 2U * e + half, qrow = row0 + r;
            const unsigned kind = qrow < a.rows ? detail::edge_kind(a.first_position + qrow, a.window, blk * kBlockN) : 0U;
            if (!__any(kind != 0U)) continue;
            const tile::U4* pr = reinterpret_cast<const tile::U4*>(&(kind == 2U ? sm.pl[wave] : sm.pu[wave])[r * kBlockN]);
            const tile::U4 p0 = pr[0], p1 = pr[1];
            unsigned pw[8] = {p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]};
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) pw[j] = kind != 0U ? pw[j] : 0U;
            const float scale = kind == 1U ? 1.0F : kind == 2U ? exp2f(sm.ml[wave][r] - m[e]) : 0.0F;
#pragma unroll
            for (unsigned c = 0; c < chunks; ++c) {
                __asm__ volatile("" ::: "memory");  // one V^T row live at a time (the key loop is register bound)
                const tile::U4* vr = reinterpret_cast<const tile::U4*>(&sm.vt[(16U * c + col) * kBlockN]);
                const tile::U4 v0 = vr[0], v1 = vr[1];
                const unsigned vw[8] = {v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]};
                float acc = 0.0F;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    acc = __builtin_fmaf(detail::bf16_lo(pw[j]), detail::bf16_lo(vw[j]), acc);
                    acc = __builtin_fmaf(detail::bf16_hi(pw[j]), detail::bf16_hi(vw[j]), acc);
                }
                o[c][e] = __builtin_fmaf(acc, scale, o[c][e]);
            }
        }
    }

    bool bad = false;
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned qrow = row0 + 2U * e + half;
        if (qrow >= a.rows) continue;
        const bool has = l[e] > 0.0F;
        const float inv = 1.0F / (has ? l[e] : 1.0F);
        float gate = 1.0F;
        if (a.sinks) {
            const float lse = has ? (m[e] + log2f(l[e])) * kLn2 : -INFINITY;
            const float sink = a.sinks[std::size_t(qrow) * a.heads + head];
            gate = 1.0F / (1.0F + exp2f(-(lse - sink) * kLog2e));
        }
        float* out = a.output + (std::size_t(qrow) * a.heads + head) * Dim;
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c) {
            const float y = o[c][e] * inv * gate;
            bad = bad || !std::isfinite(y);
            out[16U * c + col] = y;
        }
    }
    if (bad) atomicOr(a.failure, 1U);
}

// The incumbent prefill entry with this kernel in place of the flash: same K/V append (contiguous rows or BF16
// pages), same geometry admission (Policy = the incumbent prefill policy, which supplies Dim, Group and kScaleLog2),
// same finite scan for unchecked producers.
template <class Policy, bool ProducersCheckBiasAndSinks = false>
hipError_t append_turbo_prefill(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                const PreparedGqaAttentionRows& rows, const dense::PreparedBf16Cache& cache,
                                unsigned* failure, hipStream_t stream, bool kv_written = false,
                                attn::kv_grouped_rows::Pages pages = {}, kv::Form form = kv::Form::bf16) {
    constexpr unsigned dim = Policy::Shape::dim, group = Policy::Shape::group;
    const auto bound = dense::bind_prepared_bf16<Policy>(kv_heads, window, relative_extent, rows, cache, failure);
    if (!Policy::valid_geometry(bound) || !rows.output || (pages && form != kv::Form::bf16) ||
        (!pages && (!cache.keys || !cache.values)))
        return hipErrorInvalidValue;
    const unsigned heads = kv_heads * group;
    // The kernel addresses the bias rows of a tile with a 32-bit offset.
    if (relative_extent && std::uint64_t{kBlockQ} * heads * relative_extent > 0xFFFFFFFFULL) return hipErrorInvalidValue;
    if (!kv_written) {
        hipError_t status = hipSuccess;
        if (pages) {
            const paged_kv::Append store{pages, rows.keys, rows.values, rows.first_position, rows.count,
                                         kv_heads, dim, cache.slots, cache.wrapped, failure};
            if (!paged_kv::valid(store)) return hipErrorInvalidValue;
            status = paged_kv::enqueue<kv::Form::bf16>(store, stream, nullptr);
        } else {
            const unsigned width = kv_heads * dim;
            const attn::cache_rows::Rows layout{width, cache.wrapped ? cache.slots : 0U};
            status = attn_core::cache_rows::store_pair(
                {rows.keys, width, nullptr, rows.first_position, rows.count, layout, cache.keys, failure},
                {rows.values, width, nullptr, rows.first_position, rows.count, layout, cache.values, failure},
                stream);
        }
        if (status != hipSuccess) return status;
    }
    const Args args{rows.queries, rows.output, relative_extent ? rows.relative_logits : nullptr, rows.sinks,
                    failure, rows.count, heads, relative_extent, rows.first_position, window, Policy::kScaleLog2};
    KvGroupPlacement geometry{group, dim, kv_group_requested(), false, dim == 128U && group == 3U};
    if (geometry.requested)
        geometry.gfx1151 = hip::arch::target_from_name(hip::arch::detail::current_device_caps().arch) ==
                           hip::arch::Target::Gfx1151;
    const unsigned placement = geometry.group();
    receipt_once(geometry);
    const dim3 grid{heads / placement, (rows.count + kBlockQ - 1U) / kBlockQ, 1U};
    const auto launch = [&]<class Kv>(const Kv& kv) {
        if constexpr (dim == 128U && group == 3U) {
            if (placement == group) {
                bf16_relative_bias_prefill_kernel<dim, group, Kv, group><<<grid, group * kThreads, 0, stream>>>(args, kv);
                return;
            }
        }
        bf16_relative_bias_prefill_kernel<dim, group, Kv><<<grid, kThreads, 0, stream>>>(args, kv);
    };
    if (pages) {
        launch(PagedKv{pages, kv_heads, cache.wrapped ? cache.slots : 0U});
    } else {
        launch(SlotKv{cache.keys, cache.values, kv_heads, cache.slots, cache.wrapped});
    }
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    if constexpr (!ProducersCheckBiasAndSinks) {
        return enqueue_validate_prepared_finite(rows, heads, kv_heads, dim, relative_extent, failure, stream);
    }
    return hipSuccess;
}

}  // namespace strix::attn_core::turbo_prefill
#endif
