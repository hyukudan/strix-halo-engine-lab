#pragma once

#include "causal_prefill_order.hpp"
#include "masks.hpp"
// Shared FAST dense causal GQA flash-attention prefill core (f16/bf16 WMMA 16x16x16 -> FP32, FP32 online softmax).
// Tile helpers (operand rounding, fragments, WMMA call) come from flash_tile.hpp (namespace tile, canonical).
//
// Identity: FAST, opt-in per engine (gemma4: STRIX_G4_PREFILL_ATTN=flash). Nothing here runs unless an engine
// launches it. Lossy against exact attention: Q, K, V and the probabilities are Policy::kOp WMMA operands, the score and
// PV sums run in WMMA order, and the softmax is the online (running max) form with exp2. Judged on end metrics.
//
// Shape: one work-group = one KV head x Group query heads x Positions consecutive query positions (Group *
// Positions query rows, 16-row WMMA tiles). Every K/V tile of 16 keys is staged into LDS ONCE per work-group and
// reused by all its query rows (GQA: the whole KV group), instead of once per 16-row tile. Wave w = (row tile
// w / Split, head-dim slice w % Split): the slice's FP16 queries stay in registers as A fragments for the whole
// row tile, the wave computes the slice's partial scores Q[16][D/Split] . K[16][D/Split]^T and owns the output
// accumulators O[16][D/Split]. Per key tile:
//   1. stage: the prefetched K rows ([key][D], padded pitch) and V^T rows ([d][16 keys], the slot32 rows of
//      core/lds_rows.hpp: conflict-free PV fragment reads, plain [d][16] rows read 2-way) go to LDS;    barrier
//      the next tile's global loads are issued right away and land during the math;
//   2. QK on WMMA, the Split partials go to LDS as FP32;                                             barrier
//   3. every wave of the row tile sums the partials (fixed order), scales by scale*log2(e), applies the causal and
//      sliding-window mask, updates its running max/sum and builds the FP16 P fragment (the two half-waves split
//      the exponentials), rescales O by alpha and adds P[16][16] . V[16][D/Split] on WMMA;           barrier
// Split-K (splits > 1, grid z): work-group z walks its share of the block's key tiles and writes the unnormalised
// O, the running max m (log2 units) and sum l to a workspace; combine<P> merges the splits per (row, head):
// out = sum_z 2^(m_z - M) O_z / sum_z 2^(m_z - M) l_z. Fills the GPU when rows x KV heads give few work-groups.
// Key tiles outside [lo(first row), last row] are never visited (causal + window block skip); tiles a row tile
// cannot see are skipped per wave. Epilogue: O / l to the policy's FP32 output.
// LDS: 16 x (D + 8) x 2 (K) + D x 32 (V^T) + waves x 16 x 20 x 4 (partials) = 53,504 B at D512 / 16 waves.
//
// Policy P (all __device__ static unless noted):
//   using Args;  using Shape = dense::Shape<D, Group, Split, Positions>;  static constexpr float kScaleLog2;
//   static constexpr tile::Operand kOp;             operand type of Q/K/V/P (K/V stored in it)
//   bool valid(const Args&)                         geometry check (false: failure |= 2, nothing written)
//   unsigned rows(const Args&)                      query rows (consecutive positions) - also host
//   unsigned position(const Args&)                  absolute position of row 0
//   unsigned window(const Args&)                    sliding window (keys p-window+1 .. p), 0 = full causal
//   mask::Range key_range(const Args&)               optional fixed key range for all queries
//   unsigned row_key_last(const Args&, row)          optional last key a row of a fixed key range sees (a causal
//                                                    block: its own position); absent = the range's last key
//   const float* query(const Args&, row, head)      FP32 [D], 16-B aligned
//   float* out(const Args&, row, head)              FP32 [D]
//   const uint16_t* key(const Args&, pos, kv_head)  kOp [D] of key pos, 16-B aligned (finite for every pos of a
//                                                   visited 16-key tile; masked keys are multiplied by zero)
//   const uint16_t* value_t(const Args&, kv_head, d) kOp V^T row: element pos = V[pos][d]; 16-B aligned at pos%16==0
//   unsigned* failure(const Args&)                  bit 1 nonfinite output, bit 4 operand query overflow
// The denominator sums the operand-rounded p (what PV accumulates) in key order across both half-waves.
// Optional two-term operands (static constexpr unsigned kTerms = 2; absent or 1 = one term, the bytes above):
//   const uint16_t* key_lo(const Args&, pos, kv_head)   lo terms of key(), same layout (tile::to_operand2)
//   const uint16_t* value_t_lo(const Args&, kv_head, d) lo terms of value_t(), same layout
// Q, K, V and P are carried as hi + lo and every product runs as hi.hi + hi.lo + lo.hi into the same FP32 chain
// (lo.lo dropped): 3x the QK and PV WMMA. Per product, about 2u |ab| -> 3u^2 |ab| (f16 u = 2^-11: 2^-10 -> 2^-20.4)
// while the remainders are normal f16; below that a 2^-25 absolute floor, and no gain for |x| < 2^-14. The FP32
// chain adds about 2^-24 x sum |a_i b_i| per WMMA step, so cancellation is not covered. Bounds and a host model of
// these products in this order: two_term_model.hpp.
// The denominator sums hi + lo of p. LDS adds 16 x (D + 8) x 2 + D x 32 B; Q lo stays in registers.
// Optional kQueryTwo on a FP16 policy keeps K, V and P at one term.
// Only Q gains a residual fragment, with one extra MMA per score step.
// Optional occupancy override: static constexpr unsigned kWavesPerEu (waves per SIMD of flash_prefill<P>; absent = the
// VGPR budget rule of dense_flash_budget.hpp). For a policy whose launch measured slower at the rule's target.
// Optional score_bias(const Args&, row, head, query_pos, key_pos) supplies an additive logit in natural units.
// Only live, unmasked keys call this policy. Positions are absolute, including for a wrapped KV cache.
// Optional projected bias instead (DenseProjectedBias, not with score_bias): static constexpr unsigned kBiasWidth,
// kBiasMaxExtent and RelativeBiasProjection bias_projection(const Args&) (relative_bias.hpp; weights 16-B aligned,
// extent % 8 == 0, extent <= kBiasMaxExtent): the logit of backward distance d < extent is relative_bias_chain of the
// row's features and W[.][d], the bits of the producer's [row][head][distance] image. W is staged transposed in LDS
// (kBiasWidth x kBiasMaxExtent x 2 B); bit 1 of failure is set exactly when that image has a non-finite logit at any
// distance (relative_bias_bounded, else every distance is evaluated), as the producer's check did.
// Optional one-term traits (absent: the code paths above, unchanged; used by the MLA expanded-MHA prefill form):
//   float sink(const Args&, row, head)               learned sink logit (natural units): out = O / (l + 2^(z log2(e) - m)),
//                                                    the sink column of the softmax with no value (sparse_flash_wmma's rule)
//   static constexpr bool kRebaseSink = true;         opt in to rescaling if the sink mass overflows FP32
//   static constexpr bool kValueRows = true;          V given as rows instead of value_t:
//   const uint16_t* value(const Args&, pos, kv_head) kOp V[pos][0..D), 16-B aligned; staged transposed into the same LDS
//   static constexpr unsigned kRope;                  MLA decoupled rope key: K[pos][head] = key(pos, head)[0 .. D - kRope)
//   const uint16_t* rope_key(const Args&, pos)       followed by rope_key(pos)[0 .. kRope) shared by every head (16-B aligned)
// rows() is __host__ __device__. Launch: launch<P>(args, heads, stream, workspace, splits) - grid (row blocks, heads / Group, splits), longest
// blocks first; workspace_floats(rows, heads, D, splits) FP32 when splits > 1.
#include <hip/hip_runtime.h>
#include "strix/hip/legacy_launch.hpp"

#include <climits>
#include <cstdint>
#include <type_traits>

#include "cohort_decode_tiles.hpp"
#include "dense_flash_budget.hpp"
#include "dense_flash_keysplit.hpp"
#include "dense_flash_wave.hpp"
#include "flash_core.hpp"
#include "head_shape_members.hpp"
#include "relative_bias.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/long_context_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/legacy_launch.hpp"

namespace strix::attn_core::dense {

using tile::Acc;
using tile::Frag;
using tile::U4;

template <unsigned Dim, unsigned Group, unsigned Split, unsigned Positions = 16>
struct Shape {
    static_assert(Dim % (16 * Split) == 0, "head dim must split into 16-wide slices");
    static_assert(Positions % 16 == 0, "16 consecutive positions per row tile");
    static constexpr unsigned dim = Dim, group = Group, split = Split, positions = Positions;
    static constexpr unsigned tiles = Group * Positions / 16, waves = tiles * Split, threads = 32 * waves;
    static constexpr unsigned slice = Dim / Split, frags = slice / 16;
    static constexpr unsigned kpitch = Dim + 8, spitch = 20; // halfs / floats
    static constexpr unsigned pieces = 2 * Dim, per_thread = (pieces + threads - 1) / threads;
    static constexpr unsigned lds_bytes = 16 * kpitch * 2 + Dim * 16 * 2 + waves * 16 * spitch * 4;
    static_assert(threads <= 1024, "work-group too large");
    static_assert(lds_bytes <= 65536, "LDS budget");
};

// FP16 terms per operand of a policy: P::kTerms when declared, else 1.
template <class P, class = void> struct terms_of { static constexpr unsigned value = 1; };
template <class P> struct terms_of<P, std::void_t<decltype(P::kTerms)>> { static constexpr unsigned value = P::kTerms; };
// The optional traits (see the policy list above).
template <class P> concept DenseScoreBias = requires(const typename P::Args& a, float& z) {
    z = P::score_bias(a, 0U, 0U, 0U, 0U);
};
template <class P> concept DenseProjectedBias = requires(const typename P::Args& a, RelativeBiasProjection& z) {
    z = P::bias_projection(a);
    P::kBiasWidth;
    P::kBiasMaxExtent;
};
template <class P> constexpr unsigned projected_width() {
    if constexpr (DenseProjectedBias<P>) return P::kBiasWidth;
    else return 8U;
}
template <class P> constexpr unsigned projected_extent() {
    if constexpr (DenseProjectedBias<P>) return P::kBiasMaxExtent;
    else return 0U;
}
template <class P> concept DenseSink = requires(const typename P::Args& a, float& z) { z = P::sink(a, 0U, 0U); };
template <class P> concept DenseRebasedSink = DenseSink<P> && requires { P::kRebaseSink; } && P::kRebaseSink;
template <class P> concept DenseValueRows = requires { P::kValueRows; } && P::kValueRows;
// The marker makes prepared page policies visible to the HIP host pass too.
template <class P> concept DensePagedPieces = requires { requires P::kPagedPieces; } || requires(const typename P::Args& a) {
    P::read_kv_tile_pieces(a, 0U, 0U);
};
struct PagedTileCursor {
    std::uint8_t* block{};
    unsigned page = UINT_MAX;
};
template <class P> concept DenseCachedPagedInt8 = requires { requires P::kCacheInt8Pages; };
template <class P> concept DenseRopeKey = requires { P::kRope; };
template <class P> concept DenseCanonicalDecode = requires { P::kCanonicalDecode; } && P::kCanonicalDecode;
template <class P> concept DenseFarNear = requires { P::kFarNearPrefill; } && P::kFarNearPrefill;
// Output epilogue: P::output_epilogue(a, row, head, channel, value) runs after the final FP32 store of an output
// element (combine_body's merge; on a one-split flash, a pointwise epilogue runs inline from the writer's register
// without a fence or global reload, while a non-pointwise epilogue uses flash_output_epilogue). Must not alter P::out.
template <class P> concept DenseOutputEpilogue = requires(const typename P::Args& a, float v) {
    P::output_epilogue(a, 0U, 0U, 0U, v);
};
template <class P> concept DensePointwiseOutputEpilogue =
    DenseOutputEpilogue<P> && requires { P::kPointwiseOutputEpilogue; } && P::kPointwiseOutputEpilogue;
// In-flash split merge: P::merge_tickets(a) (host and device) is either null (the separate combine launch) or one
// counter per (row block, KV head) work-group column, zero before the launch. The last live split work-group of a
// column runs combine_body for the column's heads (the same ascending merge, the same bits) and returns its counter to
// zero; launch() then enqueues no combine.
template <class P> concept DenseFlashMerge = requires(const typename P::Args& a) {
    { P::merge_tickets(a) } -> std::convertible_to<unsigned*>;
};

// Linear BF16 decode with the query heads of one KV head staged together is the measured high-register shape: the
// compiled single-query members (head_members::SingleQueryAccumulator, from the model descriptors) on one head-dim
// slice and one 16-position row tile (kernel policy). Keep other shapes on their own schedules.
inline constexpr unsigned kSingleQuerySplit = 1U, kSingleQueryPositions = 16U;
template <class P>
concept DenseSingleQuerySplit = P::kOp == tile::Operand::bf16 && DenseValueRows<P> && DenseScoreBias<P> && DenseSink<P> &&
    head_members::SingleQueryAccumulator::contains(P::Shape::dim, P::Shape::group) &&
    P::Shape::split == kSingleQuerySplit && P::Shape::positions == kSingleQueryPositions &&
    !DensePagedPieces<P> && !DenseCanonicalDecode<P> && !DenseFarNear<P> && terms_of<P>::value == 1U &&
    !requires(typename P::Args a) { P::read_kv_tile(a, 0U, 0U, 0U); } &&
    !requires(typename P::Args a) { P::bind_device_step(a); } &&
    !requires { P::kCohortDecode; };

template <DenseSingleQuerySplit P>
struct SingleQueryAccumulatorPolicy : P {
    static constexpr bool kSingleQueryAccumulator = true;

    __host__ __device__ static bool valid(const typename P::Args& a) { return P::rows(a) == 1U && P::valid(a); }
};

template <class P> constexpr unsigned positions_per_block() {
    return DenseCanonicalDecode<P> ? 1U : P::Shape::positions;
}
// Test-only capture of the lane-score rescale (hip_dense_flash_bench): a policy that declares kRescaleProbe = true and
// __device__ static void probe(const Args&, unsigned key_tile, unsigned frag, bool rescale, float alpha, const Acc& in,
// const Acc& post, const Acc& incumbent) receives, per key tile and fragment, the incoming accumulator, the wave's
// rescale vote, this lane's alpha, the accumulator the kernel hands to the matrix unit (post) and what the unconditional
// multiply by the alpha factors yields (incumbent). Absent in every production policy: the probe code is discarded at
// compile time and the production machine code is unchanged.
template <class P> concept DenseRescaleProbe = requires { P::kRescaleProbe; } && P::kRescaleProbe;
template <class P> constexpr unsigned rope_of() {
    if constexpr (DenseRopeKey<P>) return P::kRope;
    else return 0U;
}

__device__ inline unsigned window_lo(unsigned p, unsigned window) { return window && p >= window ? p - window + 1U : 0U; }

struct SinkRebase {
    float half_scale = 1.0F;

    __device__ __forceinline__ void add(float log2_mass, float& denominator) {
        if (log2_mass < 128.0F) {
            denominator += __builtin_amdgcn_exp2f(log2_mass);
        } else {
            // The key mass is at most 2^32, so its contribution relative to the sink
            // rounds away in FP32 here. Two half exponents can preserve a finite
            // output even when the full reciprocal mass would underflow.
            half_scale = __builtin_amdgcn_exp2f(-0.5F * log2_mass);
        }
    }

    __device__ __forceinline__ float divide(float numerator, float denominator) const {
        return half_scale == 1.0F ? numerator / denominator : (numerator * half_scale) * half_scale;
    }
};

// block_x is the work-group's row-block index: blockIdx.x for flash_prefill; a lanes grid (prepared_bf16_attention.hpp)
// binds one single-block lane per blockIdx.x and passes 0. Far and near use one z slot each and
// select their record at compile time. Other policies use blockIdx.z.
template <class P, bool LongestFirst = false, bool FarOnly = false>
__device__ __forceinline__ void flash_body(typename P::Args a, float* ws, unsigned splits, unsigned seg_tiles,
                                           unsigned block_x) {
    using S = typename P::Shape;
    constexpr unsigned D = S::dim, KP = S::kpitch, SP = S::spitch, F = S::frags, T = S::threads;
    constexpr auto O = P::kOp;
    constexpr bool Two = terms_of<P>::value == 2U;
    constexpr bool QueryTwo = [] {
        if constexpr (requires { P::kQueryTwo; }) return P::kQueryTwo;
        return false;
    }();
    static_assert(!QueryTwo || (!Two && O == tile::Operand::f16));
    static_assert(terms_of<P>::value == 1U || Two, "kTerms is 1 or 2");
    static_assert(S::lds_bytes + (Two ? 16 * KP * 2 + D * 16 * 2 : 0) <= 65536, "LDS budget (two-term)");
    constexpr bool VRows = DenseValueRows<P>;
    // One head-dim slice per row tile: the QK scores stay in registers (no partial-sum LDS pass, one barrier less).
    constexpr bool kLaneScores = !Two && S::split == 1U;
    constexpr bool cohort = requires { P::kCohortDecode; };
    constexpr bool single_query = requires { P::kSingleQueryAccumulator; };
    static_assert(!single_query || (DenseSingleQuerySplit<P> && kLaneScores));
    static_assert(!cohort || (kLaneScores && VRows), "cohort decode uses one wave per query and row-major V");
    [[maybe_unused]] constexpr unsigned KR = rope_of<P>(), KN = D - KR;  // key columns from key() / from rope_key()
    static_assert(!Two || (!VRows && KR == 0U), "row-major V and the shared rope key are one-term traits");
    static_assert(KR % 8U == 0U && KR < D, "the rope key is whole 16-byte pieces");
    __shared__ __attribute__((aligned(16))) std::uint16_t ks[16 * KP];
    __shared__ __attribute__((aligned(16))) std::uint16_t vs[D * 16];
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) std::uint16_t ks_lo[Two ? 16 * KP : 8];
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) std::uint16_t vs_lo[Two ? D * 16 : 8];
    __shared__ __attribute__((aligned(16))) float part[S::waves * 16 * SP];
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5, rr = lane & 15U, hw = lane >> 4;
    const unsigned tile = wave / S::split, piece = wave % S::split;
    if (!P::valid(a) || (single_query && (!ws || splits <= 1U || block_x != 0U))) {
        if (!tid) atomicOr(P::failure(a), 2U);
        return;
    }
    constexpr unsigned positions = positions_per_block<P>();
    const unsigned rows = single_query ? 1U : P::rows(a), blocks = (rows + positions - 1U) / positions;
    const unsigned p0 = P::position(a), window = P::window(a);
    CausalPrefillTile tile_pos{blocks - 1U - block_x, blockIdx.y};
    if constexpr (LongestFirst && !requires { P::key_range(a); }) {
        if (window == 0U) tile_pos = longest_first_tile(blockIdx.y * blocks + block_x, blocks, gridDim.y);
    }
    const unsigned kvh = tile_pos.head, row_base = single_query ? 0U : tile_pos.row_block * positions;
    const unsigned block_rows = min(positions, rows - row_base);
    const unsigned pos_first = p0 + row_base, pos_last = pos_first + block_rows - 1U;
    const auto key_range = [&] {
        if constexpr (requires { P::key_range(a); }) return P::key_range(a);
        else return mask::Range{};
    };
    constexpr bool fixed_keys = requires { P::key_range(a); };
    const auto fixed = key_range();
    const unsigned key_begin = (fixed_keys ? fixed.begin : window_lo(pos_first, window)) & ~15U;
    const unsigned key_last = fixed_keys ? fixed.end - 1U : pos_last;
    const unsigned tiles_total = (key_last >> 4) - (key_begin >> 4) + 1U, share = (tiles_total + splits - 1U) / splits;
    unsigned kt_begin = key_begin + 16U * min(tiles_total, blockIdx.z * share);
    unsigned kt_end = key_begin + 16U * min(tiles_total, (blockIdx.z + 1U) * share); // exclusive
    if constexpr (requires { P::key_split_plan(a); }) {
        if (splits > 1U) {
            const auto plan = P::key_split_plan(a);
            kt_begin = plan.chunk_begin(blockIdx.z) & ~15U;
            kt_end = (plan.chunk_end(blockIdx.z) + 15U) & ~15U;
        }
    }
    bool write_partial = single_query || splits > 1U;
    const unsigned split_index = DenseFarNear<P> ? (FarOnly ? 0U : 1U) : blockIdx.z;
    if constexpr (DenseCanonicalDecode<P>) {
        static_assert(!fixed_keys && !DenseFarNear<P>);
        const auto plan = attn_split::decode_split_plan(pos_first, window, attn_split::kLongContextDecodeShape);
        if (blockIdx.z >= plan.splits) return;
        const auto span = attn_split::decode_tile_span(plan, blockIdx.z);
        kt_begin = span.begin;
        kt_end = span.end;
        write_partial = plan.splits > 1U;
    } else if constexpr (DenseFarNear<P>) {
        static_assert(!fixed_keys && (DenseScoreBias<P> || DenseProjectedBias<P>));
        const auto span = attn_split::far_near_tiles(pos_first, pos_last, P::bias_extent(a)).span(split_index);
        kt_begin = span.begin;
        kt_end = span.end;
    } else if (seg_tiles) { // chunkinv-attn-state-v1: segment z = absolute key tiles [z * seg_tiles, (z + 1) * seg_tiles)
        const unsigned lo = 16U * blockIdx.z * seg_tiles, hi = lo + 16U * seg_tiles, end = 16U * ((key_last >> 4) + 1U);
        kt_begin = max(key_begin, lo);
        kt_end = max(kt_begin, min(end, hi));
    }
    // Optional step_prologue(const Args&, kv_head, owner): the work-group's producer glue before its first query read;
    // owner = this split holds the newest key (the row it appends before staging that key's tile).
    if constexpr (requires { P::step_prologue(a, 0U, true); })
        P::step_prologue(a, kvh, kt_begin <= pos_last && pos_last < kt_end);
    // Cohort waves keep the one-row decode fragment coordinates while sharing LDS.
    const unsigned head = kvh * S::group + tile % S::group;
    const unsigned sub = single_query ? 0U : tile / S::group * (cohort ? 1U : 16U);
    bool wave_live = sub < block_rows;
    [[maybe_unused]] DecodeKeyPartition partition{};
    [[maybe_unused]] unsigned row_split = 0U;
    [[maybe_unused]] unsigned split_end = 0U;
    if constexpr (cohort) {
        kt_begin = a.first_tile * kDecodeKeyTileRows;
        kt_end = a.end_tile * kDecodeKeyTileRows;
        partition = decode_key_partition(pos_first + sub, window);
        wave_live = wave_live && a.first_tile < partition.end && partition.begin < a.end_tile;
        if (wave_live) {
            row_split = (max(a.first_tile, partition.begin) - partition.begin) / partition.share;
            split_end = partition.split_end(row_split) * kDecodeKeyTileRows;
        }
    }
    const unsigned tile_last = fixed_keys ? key_last : pos_first + min(sub + (cohort ? 0U : 15U), block_rows - 1U);
    const unsigned tile_lo = fixed_keys ? fixed.begin : window_lo(pos_first + sub, window);
    const unsigned my_row = row_base + sub + (cohort || single_query ? 0U : rr), my_pos = p0 + my_row;
    const unsigned my_lo = [&] {
        if constexpr (requires { P::row_key_range(a, my_row); })
            return P::row_key_range(a, my_row < rows ? my_row : rows - 1U).begin;
        else
            return fixed_keys ? fixed.begin : window_lo(my_pos, window);
    }();
    unsigned row_last = fixed_keys ? key_last : my_pos;
    if constexpr (requires { P::row_key_last(a, my_row); }) {
        static_assert(fixed_keys, "a per-row last key bounds a fixed key range");
        row_last = P::row_key_last(a, my_row < rows ? my_row : rows - 1U);
    }
    const unsigned my_last = row_last;
    const bool live = wave_live && (cohort || single_query ? rr == 0U : sub + rr < block_rows);
    const unsigned d0 = piece * S::slice;
    bool bad_half = false;
    Frag qf[F];
    [[maybe_unused]] Frag qf_lo[Two || QueryTwo ? F : 1];
    {
        const float* q = live ? P::query(a, my_row, head) + d0 : nullptr;
        constexpr unsigned short exponent = O == tile::Operand::f16 ? 0x7c00U : 0x7f80U;
#pragma unroll
        for (unsigned f = 0; f < F; ++f) {
            qf[f] = live ? tile::frag_from_f32<O>(q + 16U * f) : Frag{};
            if constexpr (Two || QueryTwo) qf_lo[f] = live ? tile::frag_lo_from_f32<O>(q + 16U * f) : Frag{};
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) bad_half |= (qf[f][i] & exponent) == exponent;
        }
    }
    // Compressed paged policies can carry codes and scales across prefetch
    // and expand just before staging the existing operands in LDS.
    using KvPrefetch = decltype([] {
        if constexpr (requires { typename P::KvPrefetchPiece; }) return typename P::KvPrefetchPiece{};
        else return U4{};
    }());
    const auto expand_kv = [](KvPrefetch piece) {
        if constexpr (requires { P::expand_kv_piece(piece); }) return P::expand_kv_piece(piece);
        else return piece;
    };
    KvPrefetch kreg[S::per_thread], vreg[S::per_thread];
    [[maybe_unused]] U4 klreg[Two ? S::per_thread : 1], vlreg[Two ? S::per_thread : 1];
    [[maybe_unused]] const unsigned read_begin = window_lo(pos_first, window);
    [[maybe_unused]] PagedTileCursor page_cursor;
    const auto fetch = [&](unsigned kt) {
        constexpr bool paged = requires { P::read_kv_tile(a, kt, kvh, pos_last + 1U); };
        constexpr bool packed = DensePagedPieces<P>;
        static_assert(!(paged || packed) || (VRows && !Two && KR == 0U));
        [[maybe_unused]] const auto page = [&] {
            if constexpr (DenseCachedPagedInt8<P>) return P::read_kv_tile_pieces(a, kt, kvh, page_cursor);
            else if constexpr (packed) return P::read_kv_tile_pieces(a, kt, kvh);
            else if constexpr (paged) return P::read_kv_tile(a, kt, kvh, pos_last + 1U);
            else return 0U;
        }();
        const auto load = [&]<bool Contiguous>() {
            [[maybe_unused]] const auto value = [&] {
                if constexpr (DenseCachedPagedInt8<P>) {
                    // The lane's V pieces have the same token (T is a multiple of 16).
                    return page.template int8_head<Contiguous>(tid % 16U, true);
                } else return 0U;
            }();
#pragma unroll
            for (unsigned i = 0; i < S::per_thread; ++i) {
                const unsigned idx = tid + i * T;
                if (S::pieces % T == 0 || idx < S::pieces) {
                    const unsigned key = idx / (D / 8U), c = idx % (D / 8U);
                    if constexpr (packed) {
                        kreg[i] = page.template piece<Contiguous>(key, 8U * c, false);
                    } else if constexpr (paged) {
                        kreg[i] = *reinterpret_cast<const U4*>(page.key(key) + 8U * c);
                    } else if constexpr (KR != 0U) {  // MLA: the head's own columns, then the rope key every head shares
                        const std::uint16_t* kp = 8U * c < KN ? P::key(a, kt + key, kvh) + 8U * c : P::rope_key(a, kt + key) + (8U * c - KN);
                        kreg[i] = *reinterpret_cast<const U4*>(kp);
                    } else {
                        const auto* k = P::key(a, kt + key, kvh);
                        if constexpr (DenseCanonicalDecode<P>) {
                            if (kt + key < read_begin || kt + key > pos_last) k = P::padding(a);
                        }
                        kreg[i] = *reinterpret_cast<const U4*>(k + 8U * c);
                    }
                    if constexpr (DenseCachedPagedInt8<P>) {
                        vreg[i] = value.prefetch(8U * (idx / 16U));
                    } else if constexpr (packed) {
                        vreg[i] = page.template piece<Contiguous>(idx % 16U, 8U * (idx / 16U), true);
                    } else if constexpr (VRows) {  // piece = 8 columns of one key row; consecutive threads = consecutive keys
                        const unsigned row = idx % 16U;
                        const auto* v = [&] {
                            if constexpr (paged) return page.value(row);
                            else if constexpr (DenseCanonicalDecode<P>) {
                                const auto pos = kt + row;
                                return pos < read_begin || pos > pos_last ? P::padding(a) : P::value(a, pos, kvh);
                            } else return P::value(a, kt + row, kvh);
                        }();
                        vreg[i] = *reinterpret_cast<const U4*>(v + 8U * (idx / 16U));
                    } else {
                        const unsigned d = idx >> 1, h = idx & 1U;
                        vreg[i] = *reinterpret_cast<const U4*>(P::value_t(a, kvh, d) + kt + 8U * h);
                    }
                    if constexpr (Two) {
                        const unsigned d = idx >> 1, h = idx & 1U;
                        klreg[i] = *reinterpret_cast<const U4*>(P::key_lo(a, kt + key, kvh) + 8U * c);
                        vlreg[i] = *reinterpret_cast<const U4*>(P::value_t_lo(a, kvh, d) + kt + 8U * h);
                    }
                }
            }
        };
        if constexpr (packed) {
            if (page.block) load.template operator()<true>();
            else load.template operator()<false>();
        } else {
            load.template operator()<true>();
        }
    };
    const auto stage = [&] {
#pragma unroll
        for (unsigned i = 0; i < S::per_thread; ++i) {
            const unsigned idx = tid + i * T;
            if (S::pieces % T == 0 || idx < S::pieces) {
                const unsigned key = idx / (D / 8U), c = idx % (D / 8U);
                *reinterpret_cast<U4*>(&ks[key * KP + 8U * c]) = expand_kv(kreg[i]);
                [[maybe_unused]] const unsigned d = idx >> 1, h = idx & 1U;
                if constexpr (VRows) {  // V[key][8 vc + e] -> the V^T row d = 8 vc + e, column key (same slot32 rows)
                    stage_value_piece(vs, idx % 16U, idx / 16U, expand_kv(vreg[i]));
                } else {
                    *reinterpret_cast<U4*>(&vs[8U * ::strix::core::lds_rows::slot32(d, h)]) = expand_kv(vreg[i]);
                }
                if constexpr (Two) {
                    *reinterpret_cast<U4*>(&ks_lo[key * KP + 8U * c]) = klreg[i];
                    *reinterpret_cast<U4*>(&vs_lo[8U * ::strix::core::lds_rows::slot32(d, h)]) = vlreg[i];
                }
            }
        }
    };
    constexpr float neg_inf = -__builtin_huge_valf();
    float maximum = neg_inf, denominator = 0.0F;
    // WMMA PV output slot e in half h is query row 2*e+h. With
    // one query only slot zero of the low half can reach the partial.
    // Pass its old value as C[0] and drop the other seven cells between
    // tiles. Each WMMA output uses only its corresponding C cell.
    std::conditional_t<single_query, float, Acc> acc[F];
#pragma unroll
    for (unsigned f = 0; f < F; ++f) {
        if constexpr (single_query) acc[f] = 0.0F;
        else acc[f] = tile::acc_zero();
    }
    const auto acc_component = [&](unsigned f, unsigned e) {
        if constexpr (single_query) return acc[f];
        else return acc[f][e];
    };
    // Projected bias: the weights transposed to [d][k] in LDS once per work-group, this lane's row features in registers.
    constexpr bool Proj = !FarOnly && DenseProjectedBias<P>;
    constexpr bool ImageBias = !FarOnly && DenseScoreBias<P>;
    constexpr unsigned BW = Proj ? projected_width<P>() : 8U;
    constexpr unsigned BE = Proj ? projected_extent<P>() : 0U;
    static_assert(!(Proj && DenseScoreBias<P>), "score_bias or the projected bias, not both");
    static_assert(BW % 8U == 0U, "projected bias rows are whole 16-byte pieces");
    static_assert(S::lds_bytes + (Proj ? BW * BE * 2U + 4U : 0U) +
                      (Two ? 16 * KP * 2 + D * 16 * 2 : 0) <= 65536,
                  "LDS budget (projected bias)");
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) std::uint16_t wl[Proj ? BW * BE : 8];
    [[maybe_unused]] __shared__ unsigned wl_top;
    [[maybe_unused]] float bx[BW] = {};
    [[maybe_unused]] unsigned bias_extent = 0U;
    [[maybe_unused]] const auto projected_bias = [&](unsigned d) __attribute__((always_inline)) {
        std::uint32_t pairs[BW / 2U];
#pragma unroll
        for (unsigned c = 0; c < BW / 8U; ++c) {
            const U4 w = *reinterpret_cast<const U4*>(&wl[d * BW + 8U * c]);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) pairs[4U * c + j] = w[j];
        }
        return relative_bias_chain<BW>(bx, pairs);
    };
    if constexpr (Proj) {
        const RelativeBiasProjection pr = P::bias_projection(a);
        bias_extent = pr.extent;
        if (tid == 0U) wl_top = 0U;
        __syncthreads();
        unsigned top = 0U;  // largest |w| as BF16 magnitude bits (>= 0x7f80 when a weight is not finite)
        const unsigned per_k = pr.extent / 8U;
        for (unsigned idx = tid; idx < BW * per_k; idx += T) {
            const unsigned k = idx / per_k, d = 8U * (idx % per_k);
            const U4 w = *reinterpret_cast<const U4*>(pr.weights + std::size_t{k} * pr.extent + d);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned lo = w[j] & 0xffffU, hi = w[j] >> 16U;
                wl[(d + 2U * j) * BW + k] = static_cast<std::uint16_t>(lo);
                wl[(d + 2U * j + 1U) * BW + k] = static_cast<std::uint16_t>(hi);
                top = max(top, max(lo & 0x7fffU, hi & 0x7fffU));
            }
        }
        if (top) atomicMax(&wl_top, top);
        if (live && pr.extent) {
            const float* f = pr.features + (std::size_t{my_row} * pr.heads + head) * BW;
#pragma unroll
            for (unsigned k = 0; k < BW; k += 4U) {
                const float4 piece4 = *reinterpret_cast<const float4*>(f + k);
                bx[k] = piece4.x;
                bx[k + 1U] = piece4.y;
                bx[k + 2U] = piece4.z;
                bx[k + 3U] = piece4.w;
            }
        }
        __syncthreads();
        // The producer flagged a non-finite logit at any distance, masked or not: one lane per (row, head) does too.
        if (pr.extent && (DenseFarNear<P> || blockIdx.z == 0U) && live && piece == 0U && hw == 0U &&
            !relative_bias_bounded<BW>(bx, ::strix::weight::scalar_float::u2f(wl_top << 16U))) {
            for (unsigned d = 0; d < pr.extent; ++d) {
                if (!::strix::attn::cache_rows::finite(projected_bias(d))) {
                    atomicOr(P::failure(a), 1U);
                    break;
                }
            }
        }
    }
    // Score bias of this lane's 8 keys of a tile, loaded one key tile ahead of its use (with the K/V prefetch of that
    // tile) so the global loads land during the barriers, staging and QK instead of after them. Same calls under the
    // same mask, same expression: the softmax bits are unchanged.
    [[maybe_unused]] float bias[8];
    const auto fetch_bias = [&](unsigned kt) __attribute__((always_inline)) {
        if constexpr (ImageBias) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned key = kt + 8U * hw + i;
                bias[i] = live && key >= my_lo && key <= my_pos ? P::score_bias(a, my_row, head, my_pos, key) : 0.0F;
            }
        } else if constexpr (Proj) {  // the same logits (score_bias of the image: 0 past the extent)
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned key = kt + 8U * hw + i;
                bias[i] = live && key >= my_lo && key <= my_pos && my_pos - key < bias_extent
                    ? projected_bias(my_pos - key) : 0.0F;
            }
        }
    };
    if (kt_begin < kt_end) {
        fetch(kt_begin);
        fetch_bias(kt_begin);
    }
    for (unsigned kt = kt_begin; kt < kt_end; kt += 16U) {
        stage();
        __syncthreads();
        if (kt + 16U < kt_end) fetch(kt + 16U);
        const bool active = wave_live && kt <= tile_last && kt + 15U >= tile_lo; // wave-uniform
        // Each half-wave owns 8 of the 16 keys of its row (j = 8 hw + i).
        float sc[8];
        if (active) {
            // Two independent WMMA chains (even / odd 16-wide steps) halve the dependent latency.
            Acc s = tile::acc_zero(), s1 = tile::acc_zero();
#pragma unroll
            for (unsigned f = 0; f < F; f += 2) {
                if constexpr (Two) {  // the small products first, then hi.hi, in each chain
                    const unsigned at = rr * KP + d0 + 16U * f;
                    const Frag kh = tile::frag32(&ks[at]);
                    s = tile::mma<O>(qf[f], tile::frag32(&ks_lo[at]), s);
                    s = tile::mma<O>(qf_lo[f], kh, s);
                    s = tile::mma<O>(qf[f], kh, s);
                    if (f + 1 < F) {
                        const Frag kh1 = tile::frag32(&ks[at + 16U]);
                        s1 = tile::mma<O>(qf[f + 1], tile::frag32(&ks_lo[at + 16U]), s1);
                        s1 = tile::mma<O>(qf_lo[f + 1], kh1, s1);
                        s1 = tile::mma<O>(qf[f + 1], kh1, s1);
                    }
                } else if constexpr (kLaneScores) {
                    // K as the A operand and Q as B: the same products in the same k order per score, with the
                    // accumulator holding query rr in this lane and keys 2 e + hw in its 8 registers.
                    const Frag k = tile::frag32(&ks[rr * KP + d0 + 16U * f]);
                    if constexpr (QueryTwo) s = tile::mma<O>(k, qf_lo[f], s);
                    s = tile::mma<O>(k, qf[f], s);
                    if (f + 1 < F) {
                        const Frag k1 = tile::frag32(&ks[rr * KP + d0 + 16U * f + 16U]);
                        if constexpr (QueryTwo) s1 = tile::mma<O>(k1, qf_lo[f + 1], s1);
                        s1 = tile::mma<O>(k1, qf[f + 1], s1);
                    }
                } else {
                    const Frag k = tile::frag32(&ks[rr * KP + d0 + 16U * f]);
                    if constexpr (QueryTwo) s = tile::mma<O>(qf_lo[f], k, s);
                    s = tile::mma<O>(qf[f], k, s);
                    if (f + 1 < F) {
                        const Frag k1 = tile::frag32(&ks[rr * KP + d0 + 16U * f + 16U]);
                        if constexpr (QueryTwo) s1 = tile::mma<O>(qf_lo[f + 1], k1, s1);
                        s1 = tile::mma<O>(qf[f + 1], k1, s1);
                    }
                }
            }
            s += s1;
            if constexpr (kLaneScores) {
                lane_score_order(s, hw, sc);
            } else {
                float* pw = part + wave * 16U * SP;
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) pw[(2U * e + hw) * SP + rr] = s[e];
            }
        }
        if constexpr (!kLaneScores) __syncthreads();
        if (active) {
            // Max and presence meet over lane ^ 16.
            if constexpr (!kLaneScores) {
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) sc[i] = 0.0F;
#pragma unroll
                for (unsigned p = 0; p < S::split; ++p) {
                    const float* pp = part + (tile * S::split + p) * 16U * SP + rr * SP + 8U * hw;
#pragma unroll
                    for (unsigned c = 0; c < 2; ++c) {
                        const float4 v = reinterpret_cast<const float4*>(pp)[c];
                        sc[4U * c] += v.x; sc[4U * c + 1] += v.y; sc[4U * c + 2] += v.z; sc[4U * c + 3] += v.w;
                    }
                }
            }
            float m = maximum;
            bool mine = false;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned key = kt + 8U * hw + i;
                const bool v = live && key >= my_lo && key <= my_last;
                sc[i] = v ? sc[i] * P::kScaleLog2 : neg_inf;
                if constexpr (ImageBias || Proj) {
                    if (v) sc[i] += bias[i] * 1.4426950408889634F;
                }
                m = sc[i] > m ? sc[i] : m;
                mine |= v;
            }
            {
                const float other = __shfl_xor(m, 16, 32);
                m = other > m ? other : m;
            }
            const bool present = mine || __shfl_xor(int(mine), 16, 32) != 0;
            // The online update is spelled out, not routed through online_step (flash_core.hpp): identical
            // math through the shared step adds 4-24 B of scratch per kernel on gfx1151 (remarks, R1-7).
            Frag pa;
            [[maybe_unused]] Frag pl;
            const float alpha = present ? __builtin_amdgcn_exp2f(maximum - m) : 1.0F;
            {
                float own[8];
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) own[i] = present ? __builtin_amdgcn_exp2f(sc[i] - m) : 0.0F;
                float sum = 0.0F;
                if constexpr (kLaneScores) {
                    pa = lane_probability_fragment<O>(own, hw, sum);
                } else {
#pragma unroll
                    for (unsigned j = 0; j < 16; ++j) {
                        const float other = __shfl_xor(own[j % 8U], 16, 32);
                        const float x = j / 8U == hw ? own[j % 8U] : other;
                        if constexpr (Two) {
                            const tile::Terms2 t = tile::to_operand2<O>(x);
                            sum += tile::operand_value<O>(t.hi) + tile::operand_value<O>(t.lo);
                            pa[j] = t.hi;
                            pl[j] = t.lo;
                        } else {
                            const std::uint16_t p = tile::to_operand<O>(x);
                            sum += tile::operand_value<O>(p);
                            pa[j] = p;
                        }
                    }
                }
                denominator = denominator * alpha + sum;
                maximum = m;
            }
            if constexpr (kLaneScores) {
                // Tiles where no row of the wave moved its maximum: every factor is exactly 1.0F (a NaN alpha votes
                // for the rescale) and c * 1.0F is c bit for bit: finite c including subnormals (IEEE denormal mode),
                // +-0, +-Inf, and a quiet NaN (gfx11 v_mul_f32 in IEEE mode returns the NaN operand quieted, sign and
                // payload kept); an accumulator only holds WMMA / FMA results, never a signalling NaN. So the rescale
                // and its shuffles are skipped. Native evidence against the incumbent kernel, the same output bytes
                // and failure word: hip_dense_flash_bench cases xn / xo / xt (NaN payloads in V, an FP32 PV overflow
                // followed by alpha 0 and tied maxima, subnormal products and signed zeros).
                const bool rescale = __any(alpha != 1.0F);
                constexpr unsigned pv_components = single_query ? 1U : 8U;
                float scale[pv_components] = {};
                if (DenseRescaleProbe<P> || rescale) {
#pragma unroll
                    for (unsigned e = 0; e < pv_components; ++e) scale[e] = __shfl(alpha, int(2U * e + hw), 32);
                }
#pragma unroll
                for (unsigned f = 0; f < F; ++f) {
                    Acc c;
                    if constexpr (single_query) {
                        c = tile::acc_zero();
                        c[0] = acc[f];
                    } else c = acc[f];
                    [[maybe_unused]] const Acc incoming = c;
                    if (rescale) {
#pragma unroll
                        for (unsigned e = 0; e < pv_components; ++e) c[e] *= scale[e];
                    }
                    if constexpr (DenseRescaleProbe<P>) {
                        static_assert(!single_query);
                        Acc incumbent = incoming;
#pragma unroll
                        for (unsigned e = 0; e < 8; ++e) incumbent[e] *= scale[e];
                        P::probe(a, kt >> 4U, f, rescale, alpha, incoming, c, incumbent);
                    }
                    Frag value = tile::frag_slot32(vs, d0 + 16U * f + rr);
                    if constexpr (cohort) {
                        // Decode originally reads +0 BF16 for keys beyond this query's
                        // range. Keep that operand, including in the last WMMA pair.
                        if (kt < tile_lo || kt + 15U > tile_last) {
#pragma unroll
                            for (unsigned i = 0; i < 16U; ++i)
                                if (kt + i < tile_lo || kt + i > tile_last) value[i] = 0U;
                        }
                    }
                    const Acc next = tile::mma<O>(pa, value, c);
                    if constexpr (single_query) acc[f] = next[0];
                    else acc[f] = next;
                }
            } else {
                float scale[8];
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) scale[e] = __shfl(alpha, int(2U * e + hw), 32);
#pragma unroll
                for (unsigned f = 0; f < F; ++f) {
                    Acc c = acc[f];
#pragma unroll
                    for (unsigned e = 0; e < 8; ++e) c[e] *= scale[e];
                    if constexpr (Two) {
                        const unsigned at = d0 + 16U * f + rr;
                        const Frag vh = tile::frag_slot32(vs, at);
                        c = tile::mma<O>(pa, tile::frag_slot32(vs_lo, at), c);
                        c = tile::mma<O>(pl, vh, c);
                        acc[f] = tile::mma<O>(pa, vh, c);
                    } else {
                        acc[f] = tile::mma<O>(pa, tile::frag_slot32(vs, d0 + 16U * f + rr), c);
                    }
                }
            }
        }
        if constexpr (cohort) {
            if (active && partition.splits > 1U && kt + 16U == split_end) {
                const unsigned heads = gridDim.y * S::group;
                float* row_ws = ws + std::size_t(my_row) * a.row_workspace;
                if (hw == 0U) {
                    float* o = row_ws + (std::size_t(row_split) * heads + head) * D + rr;
#pragma unroll
                    for (unsigned f = 0; f < F; ++f) o[16U * f] = acc[f][0];
                    if (rr == 0U) {
                        float* st = row_ws + std::size_t(partition.splits) * heads * D +
                                    (std::size_t(row_split) * heads + head) * 2U;
                        st[0] = maximum;
                        st[1] = denominator;
                    }
                }
                ++row_split;
                split_end = partition.split_end(row_split) * kDecodeKeyTileRows;
                maximum = neg_inf;
                denominator = 0.0F;
#pragma unroll
                for (unsigned f = 0; f < F; ++f) acc[f] = tile::acc_zero();
            }
        }
        if (kt + 16U < kt_end) fetch_bias(kt + 16U);
        __syncthreads();
    }
    if constexpr (cohort) {
        if (partition.splits > 1U) {
            if (bad_half) atomicOr(P::failure(a), 4U);
            return;
        }
    }
    bool bad_value = false;
    const unsigned heads = gridDim.y * S::group;
    if (!cohort && write_partial) {
        if (wave_live) {
            float* acc_ws = ws + ((std::size_t(split_index) * rows + row_base + sub) * heads + head) * D + d0;
#pragma unroll
            for (unsigned e = 0; e < (single_query ? 1U : 8U); ++e) {
                if (sub + 2U * e + hw >= block_rows) continue;
                float* o = acc_ws + std::size_t(2U * e + hw) * heads * D;
#pragma unroll
                for (unsigned f = 0; f < F; ++f) o[16U * f + rr] = acc_component(f, e);
            }
            if (live && piece == 0U && hw == 0U) {
                float* st = ws + std::size_t(splits) * rows * heads * D + ((std::size_t(split_index) * rows + my_row) * heads + head) * 2U;
                st[0] = maximum; st[1] = denominator;
            }
        }
        if (bad_half) atomicOr(P::failure(a), 4U);
        return;
    }
    if (wave_live) {
#pragma unroll
        for (unsigned e = 0; e < (single_query ? 1U : 8U); ++e) {
            const unsigned r = sub + (cohort ? 0U : 2U * e + hw);
            float total = __shfl(denominator, int(2U * e + hw), 32);
            [[maybe_unused]] const float row_max = DenseSink<P> ? __shfl(maximum, int(2U * e + hw), 32) : 0.0F;
            if (r < block_rows && (!cohort || (e == 0U && hw == 0U))) {
                [[maybe_unused]] SinkRebase rebase;
                if constexpr (DenseRebasedSink<P>)
                    rebase.add(P::sink(a, row_base + r, head) * 1.4426950408889634F - row_max, total);
                else if constexpr (DenseSink<P>)  // the sink column: 2^(z log2(e) - m), no value
                    total += __builtin_amdgcn_exp2f(P::sink(a, row_base + r, head) * 1.4426950408889634F - row_max);
                float* o = P::out(a, row_base + r, head) + d0;
#pragma unroll
                for (unsigned f = 0; f < F; ++f) {
                    float value;
                    if constexpr (DenseRebasedSink<P>) value = rebase.divide(acc_component(f, e), total);
                    else value = acc_component(f, e) / total;
                    bad_value |= (__builtin_bit_cast(unsigned, value) & 0x7f800000U) == 0x7f800000U;
                    o[16U * f + rr] = value;
                    if constexpr (DensePointwiseOutputEpilogue<P>) {
                        if constexpr (requires { P::output_epilogue_at(a, o, value); })
                            P::output_epilogue_at(a, o + 16U * f + rr, value);
                        else
                            P::output_epilogue(a, row_base + r, head, d0 + 16U * f + rr, value);
                    }
                }
            }
        }
    }
    if (bad_value) atomicOr(P::failure(a), 1U);
    if (bad_half) atomicOr(P::failure(a), 4U);
}
// Occupancy target (waves per SIMD): the highest whose VGPR budget holds the key loop without spills
// (dense_flash_budget.hpp; placement only, same bits). A score-bias policy also carries its lane's bias[8] of the next
// key tile across the loop (fetch_bias above). The far segment skips that image.
template <class P, bool FarOnly = false> constexpr unsigned waves_per_eu() {
    if constexpr (requires { P::kWavesPerEu; }) return P::kWavesPerEu;
    else return occupancy_target(P::Shape::frags, P::Shape::per_thread, terms_of<P>::value, P::Shape::waves,
                                 !FarOnly && DenseScoreBias<P> ? kScoreBiasVgprs : 0U);
}
template <class P, bool LongestFirst = false, bool FarOnly = false>
__global__ __launch_bounds__(P::Shape::threads)
    __attribute__((amdgpu_waves_per_eu(waves_per_eu<P, FarOnly>()))) void flash_prefill(
    typename P::Args a, float* ws, unsigned splits, unsigned seg_tiles) {
    if constexpr (requires { P::bind_device_step(a); }) {
        splits = P::bind_device_step(a);
        if (blockIdx.z >= splits) return;
    }
    flash_body<P, LongestFirst, FarOnly>(a, ws, splits, seg_tiles, blockIdx.x);
    if constexpr (DenseFlashMerge<P>) {
        if (splits > 1U && P::merge_tickets(a)) flash_merge_epilogue<P>(a, ws, splits, blockIdx.x);
    }
    if constexpr (DenseOutputEpilogue<P> && !DensePointwiseOutputEpilogue<P>) {
        if (splits == 1U || !ws) flash_output_epilogue<P>(a, blockIdx.x);
    }
}

// Split-K merge of one (row, head): D / 4 threads x 4 components, splits ascending. InFlash: `lane` is the thread's index in
// its D / 4 group (the in-flash merge runs several heads per work-group); otherwise the combine launch's threadIdx.x.
template <class P, bool InFlash = false>
__device__ __forceinline__ void combine_body(const typename P::Args& a, const float* ws, unsigned splits, unsigned row,
                                             unsigned head, unsigned heads, unsigned nonempty_splits = 0U,
                                             unsigned lane = 0U) {
    if constexpr (DensePagedPieces<P>) {
        if constexpr (P::kKvStoreCanSkip) {
            if (*P::failure(a) != 0U) return;
        }
    }
    constexpr unsigned D = P::Shape::dim;
    const unsigned rows = P::rows(a), d = (InFlash ? lane : threadIdx.x) * 4U;
    const float* st = ws + std::size_t(splits) * rows * heads * D;
    unsigned active_splits = nonempty_splits ? nonempty_splits : splits;
    if constexpr (DenseCanonicalDecode<P>) {
        const unsigned position = P::position(a) + row;
        active_splits = attn_split::decode_split_plan(position, P::window(a), attn_split::kLongContextDecodeShape).splits;
        if (active_splits <= 1U) return;
    }
    const auto partial = [&](unsigned z) {
        const float* record = st + ((std::size_t(z) * rows + row) * heads + head) * 2U;
        return attn_split::LseStats<float>{record[0], record[1]};
    };
    float m = -__builtin_huge_valf();
    for (unsigned z = 0; z < active_splits; ++z) m = partial(z).maximum_with(m);
    float l = 0.0F, o[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (unsigned z = 0; z < active_splits; ++z) {
        const auto stats = partial(z);
        if (!stats.present()) continue;
        const float w = __builtin_amdgcn_exp2f(stats.maximum - m);
        stats.add_mass(w, l);
        const std::size_t at = (std::size_t(z) * rows + row) * heads + head;
        const float4 v = *reinterpret_cast<const float4*>(ws + at * D + d);
        o[0] += w * v.x; o[1] += w * v.y; o[2] += w * v.z; o[3] += w * v.w;
    }
    [[maybe_unused]] SinkRebase rebase;
    if constexpr (DenseRebasedSink<P>) rebase.add(P::sink(a, row, head) * 1.4426950408889634F - m, l);
    else if constexpr (DenseSink<P>) l += __builtin_amdgcn_exp2f(P::sink(a, row, head) * 1.4426950408889634F - m);
    float* out = P::out(a, row, head) + d;
    bool bad = false;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        float value;
        if constexpr (DenseRebasedSink<P>) value = rebase.divide(o[i], l);
        else value = o[i] / l;
        bad |= (__builtin_bit_cast(unsigned, value) & 0x7f800000U) == 0x7f800000U;
        out[i] = value;
        if constexpr (DenseOutputEpilogue<P>) P::output_epilogue(a, row, head, d + i, value);
    }
    if (bad) atomicOr(P::failure(a), 1U);
}

// The in-flash merge (DenseFlashMerge): every live split work-group of a column releases its partials and counts in;
// the last one acquires the others' partials and merges each of the column's rows and heads with combine_body
// (the separate combine's function and order). Called by every thread of the work-group after flash_body.
// One-split flash with an output epilogue: every thread of the work-group, after flash_body, runs the epilogue of the
// work-group's stored output rows (rows x Group heads x D) from the stored values.
template <class P>
__device__ __forceinline__ void flash_output_epilogue(const typename P::Args& a, unsigned block_x) {
    using S = typename P::Shape;
    __threadfence();
    __syncthreads();
    constexpr unsigned positions = positions_per_block<P>(), D = S::dim;
    const unsigned rows = P::rows(a), first_row = block_x * positions;
    const unsigned block_rows = rows - first_row < positions ? rows - first_row : positions;
    for (unsigned i = threadIdx.x; i < block_rows * S::group * D; i += S::threads) {
        const unsigned row = first_row + i / (S::group * D), head = blockIdx.y * S::group + i / D % S::group;
        P::output_epilogue(a, row, head, i % D, P::out(a, row, head)[i % D]);
    }
}

template <class P>
__device__ __forceinline__ void flash_merge_epilogue(const typename P::Args& a, const float* ws, unsigned splits,
                                                     unsigned block_x) {
    using S = typename P::Shape;
    constexpr unsigned lanes = S::dim / 4U;
    static_assert(S::threads % lanes == 0U, "whole D / 4 groups per work-group");
    __shared__ unsigned last;
    unsigned* counter = P::merge_tickets(a) + std::size_t(block_x) * gridDim.y + blockIdx.y;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0U) last = atomicAdd(counter, 1U) == splits - 1U ? 1U : 0U;
    __syncthreads();
    if (last == 0U) return;
    __threadfence();
    if (threadIdx.x == 0U) *counter = 0U;
    constexpr unsigned positions = positions_per_block<P>();
    const unsigned heads = gridDim.y * S::group, rows = P::rows(a);
    const unsigned first_row = block_x * positions;
    const unsigned block_rows = rows - first_row < positions ? rows - first_row : positions;
    for (unsigned item = threadIdx.x / lanes; item < block_rows * S::group; item += S::threads / lanes)
        combine_body<P, true>(a, ws, splits, first_row + item / S::group, blockIdx.y * S::group + item % S::group,
                              heads, 0U, threadIdx.x % lanes);
}

// Split-K merge: one work-group per (row, head).
template <class P>
__global__ __launch_bounds__(P::Shape::dim / 4U) void combine(typename P::Args a, const float* ws, unsigned splits) {
    if constexpr (requires { P::bind_device_step(a); }) {
        splits = P::bind_device_step(a);
        if (splits <= 1U) return;
    }
    combine_body<P>(a, ws, splits, blockIdx.x, blockIdx.y, gridDim.y);
}
template <class P, bool CheckLaunch = false>
// Call cuts: the P.V WMMA rounds keys (2i, 2i+1) as a pair even when P of key 2i+1 is zero, so a call ending at an
// even absolute position gives its last row other bits than a run that also holds the next key's V (packed pad = 0
// here). The kernel cannot see that V; callers commit at chunk_contract::kWmmaKPairRows and recompute the open row
// (src/core/chunk_contract.hpp section 4). Every other row and every aligned call keep their bits.
// seg_tiles != 0 (identity dense-flash-absseg-v1/s<seg_tiles>, opt-in): split z covers the ABSOLUTE key tiles
// [z * seg_tiles, (z + 1) * seg_tiles), so a row's partials and their ascending combine do not depend on the call's
// rows or neighbouring queries (src/core/chunk_contract.hpp). The caller passes splits >= absolute_segment_count of the
// call's last key; segments a row cannot see stay empty and combine skips them. seg_tiles == 0: block share (default).
// CheckLaunch reports each enqueue status and skips combine after a failed prefill enqueue.
inline std::conditional_t<CheckLaunch, hipError_t, void> launch(
    const typename P::Args& a, unsigned heads, hipStream_t stream, float* ws = nullptr, unsigned splits = 1,
    unsigned seg_tiles = 0) {
    static_assert(!DenseFarNear<P>, "far and near use separate work-group bodies");
    using S = typename P::Shape;
    const unsigned rows = P::rows(a);
    if (!rows) {
        if constexpr (CheckLaunch) return hipSuccess;
        else return;
    }
    if (!ws) splits = 1;
    if (splits == 1U) seg_tiles = 0; // one segment: the direct path is bitwise the one-segment combine
    constexpr unsigned positions = positions_per_block<P>();
    const dim3 grid((rows + positions - 1U) / positions, heads / S::group, splits);
    if constexpr (!requires(typename P::Args args) { P::bind_device_step(args); } &&
                  !requires(typename P::Args args) { P::key_range(args); }) {
        if (grid.x > 1U && grid.y > 1U && splits == 1U && longest_first_prefill()) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_prefill<P, true>), grid, dim3(S::threads), 0, stream, a, ws, splits, seg_tiles);
            if constexpr (CheckLaunch) return hipGetLastError();
            else return;
        }
    }
    bool single_query = false;
    if constexpr (DenseSingleQuerySplit<P> && !requires { P::kSingleQueryAccumulator; } && !DenseRescaleProbe<P>) {
        static const bool enabled = envcfg::flag("STRIX_HIP_FLASH_SINGLE_QUERY_ACCUMULATOR", false);
        single_query = enabled && rows == 1U && splits > 1U;
        if (single_query) {
            using Single = SingleQueryAccumulatorPolicy<P>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flash_prefill<Single>, grid, dim3(S::threads), 0, stream, a, ws, splits, seg_tiles);
        }
    }
    if (!single_query) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flash_prefill<P>, grid, dim3(S::threads), 0, stream, a, ws, splits, seg_tiles);
    }
    if constexpr (CheckLaunch) {
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    if constexpr (DenseFlashMerge<P>) {
        if (P::merge_tickets(a)) splits = 1U;  // the last split work-group of each column merged in the flash
    }
    if (splits > 1U) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, combine<P>, dim3(rows, heads), dim3(S::dim / 4U), 0, stream, a, ws, splits);
        if constexpr (CheckLaunch) return hipGetLastError();
    }
    if constexpr (CheckLaunch) return hipSuccess;
}

} // namespace strix::attn_core::dense
