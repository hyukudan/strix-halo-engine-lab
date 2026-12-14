#pragma once

// Schedule forms of the HC out16 kernel (src/core/lowprec_hip/hc_out16.inc): the same arithmetic organised
// differently. Every form computes, for output (row, feature) of a stream, one FP32 WMMA accumulator that starts
// at zero and visits the rank's K16 chunks in ascending order with the same FP16 operands, so the forms differ in
// where the operands come from and how the CTA is laid out, never in a value.
//
//   RowTiles    16-row WMMA tiles per CTA: 2 (32 rows, the incumbent) or 4 (64 rows). A staged B fragment
//               (16 features x 16 K) then feeds RowTiles WMMAs, and the up weights of a 128-feature block are
//               read once per 16 * RowTiles rows.
//   PackedUp    the up operand is the FP16 image hcw_pack_up_kernel wrote (the rounding the kernel's in-loop Q8
//               decode applies, done once per model residency) instead of the Q8_0 blocks.
//   LdsBarrier  the two stage barriers order LDS traffic only (core/lds_barrier.hpp), so the next stage's
//               global loads stay in flight across them. The kernel's only global store is its final output
//               and no lane reads another lane's global write, which is that barrier's precondition.
//   Preload     (Out16PreloadForm, recompute epilogue of the 64-row CTA) the stream's BF16 input rows of the CTA
//               (rows x 128 features) are loaded as coalesced 16-byte vectors during that stream's K loop, one
//               vector per thread and stage issued after the low and up operands, and stored to an LDS stage the
//               epilogue reads. The epilogue then reads the same uint16 bits from LDS instead of issuing 2-byte
//               global loads after the K loop (one exposed DRAM latency per stream and row tile). The stage
//               schedule (two barriers per stage) is form 3's, and under it the B operand needs one buffer like the
//               A operand: every stage's leading barrier already orders its writes after the previous stage's reads.
//               The second B buffer's 10 KiB pay for the 16 KiB stage (31,744 B: 4 blocks per 128 KiB WGP, not 3).
//
// Host-pure: the index maps below are what the kernel uses, and tests/hc_out16_form_tests.cpp checks them.

#include <cstdint>

namespace strix::core::hc {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HC_OUT16_FN __host__ __device__
#else
#define STRIX_HC_OUT16_FN
#endif

template <unsigned RowTiles, bool PackedUp, bool LdsBarrier>
struct Out16Form {
    static_assert(RowTiles == 2U || RowTiles == 4U, "the out16 CTA holds two or four 16-row WMMA tiles");
    static constexpr unsigned row_tiles = RowTiles;
    static constexpr bool packed_up = PackedUp;
    static constexpr bool lds_barrier = LdsBarrier;
    static constexpr bool preload = false;  // Out16PreloadForm
    static constexpr unsigned b_buffers = 2U;  // B operand LDS buffers (Out16PreloadForm: 1)
    static constexpr unsigned threads = 128U, waves = 4U, lanes = 32U;
    static constexpr unsigned rows = 16U * RowTiles;
    static constexpr unsigned features = 128U;
    static constexpr unsigned feature_tiles = 2U;                    // 16-feature WMMA tiles per wave
    static constexpr unsigned k_step = 32U;                          // K values staged per stage
    static constexpr unsigned low_vector_halves = 8U;                // one 16-byte load
    static constexpr unsigned low_vectors_per_row = k_step / low_vector_halves;                  // 4
    static constexpr unsigned low_loads = rows * low_vectors_per_row / threads;                  // per thread and stage
    static constexpr unsigned up_vectors = k_step / low_vector_halves;                           // per thread and stage
    static_assert(low_loads * threads == rows * low_vectors_per_row && waves * lanes == threads &&
                  waves * feature_tiles * 16U == features);

    // Low (A operand) staging: load q of thread tid carries row low_row(tid, q), halves [8 * chunk, 8 * chunk + 8).
    STRIX_HC_OUT16_FN static constexpr unsigned low_row(unsigned tid, unsigned q) noexcept {
        return q * (threads / low_vectors_per_row) + tid / low_vectors_per_row;
    }
    STRIX_HC_OUT16_FN static constexpr unsigned low_chunk(unsigned tid) noexcept { return tid % low_vectors_per_row; }

    // Accumulator element e of WMMA tile (t, c) on a lane: the output row within the CTA and feature within the block.
    STRIX_HC_OUT16_FN static constexpr unsigned acc_row(unsigned t, unsigned e, unsigned lane) noexcept {
        return t * 16U + 2U * e + lane / 16U;
    }
    STRIX_HC_OUT16_FN static constexpr unsigned acc_feature(unsigned wave, unsigned c, unsigned lane) noexcept {
        return wave * lanes + c * 16U + lane % 16U;
    }

    // Grid of a call and the CTA's origin. Row groups run in bands of 16 groups: a band's CTAs visit its row groups
    // for one feature block before the next, so neighbouring CTAs share up weights (the incumbent Band16 order).
    static constexpr unsigned band = 16U;
    STRIX_HC_OUT16_FN static constexpr unsigned row_groups(unsigned count) noexcept { return (count + rows - 1U) / rows; }
    struct Origin {
        unsigned row0, feature_block;
    };
    STRIX_HC_OUT16_FN static constexpr Origin origin(unsigned block_x, unsigned block_y, unsigned groups,
                                                     unsigned feature_blocks) noexcept {
        const unsigned cta = block_x + groups * block_y;
        const unsigned base = cta / (band * feature_blocks) * band;
        const unsigned count = band < groups - base ? band : groups - base;
        const unsigned local = cta - base * feature_blocks;
        return {(base + local % count) * rows, local / count};
    }

    // Half index of the packed FP16 up operand hcw_pack_up_kernel wrote for (stream, feature, K16 chunk):
    // [feature / 16][k16][stream][feature % 16][16 K values]. `k16_chunks` is rank / 16, `streams` the stream count.
    STRIX_HC_OUT16_FN static constexpr std::uint64_t packed_up_half(unsigned stream, unsigned feature, unsigned k16,
                                                                    unsigned k16_chunks, unsigned streams) noexcept {
        return (((static_cast<std::uint64_t>(feature / 16U) * k16_chunks + k16) * streams + stream) * 16U + feature % 16U) *
               16U;
    }

    // LDS of the CTA: two B buffers of 128 features and one A buffer of `rows` rows, `pitch` halves per staged row.
    static constexpr std::uint64_t lds_bytes(unsigned pitch) noexcept {
        return (2ULL * features + rows) * pitch * 2ULL;
    }
    // WMMAs per wave and stage, and up-weight block reads per call row (the quantity the wider tile halves).
    static constexpr unsigned wmma_per_stage = 2U * feature_tiles * RowTiles;
};

// Form 4: form 3 (64-row CTA, packed up, LDS barriers) plus the stream-input preload. A separate type, so the plain
// forms keep their kernel names and statements.
template <unsigned RowTiles, bool PackedUp>
struct Out16PreloadForm : Out16Form<RowTiles, PackedUp, true> {
    using Base = Out16Form<RowTiles, PackedUp, true>;
    static_assert(RowTiles == 4U, "the preload is a form of the 64-row CTA's per-tile recompute epilogue");
    static constexpr bool preload = true;
    static constexpr unsigned b_buffers = 1U;
    static constexpr unsigned rows = Base::rows, features = Base::features, threads = Base::threads;

    // Input stage: rows x 128 BF16 values in 16-byte vectors of 8 features. Vector v of thread tid is CTA vector
    // v * threads + tid: row (v * threads + tid) / 16, features [8 * (tid % 16), +8). One stage's loads are whole
    // 256-byte row segments, consecutive threads on consecutive addresses.
    static constexpr unsigned input_vector_halves = 8U;
    static constexpr unsigned input_vectors_per_row = features / input_vector_halves;                    // 16
    static constexpr unsigned input_vectors = rows * input_vectors_per_row / threads;                    // per thread
    static constexpr unsigned input_halves = rows * features;
    static constexpr std::uint64_t input_bytes = std::uint64_t{input_halves} * 2ULL;
    static_assert(threads % input_vectors_per_row == 0U && input_vectors * threads == rows * input_vectors_per_row);
    // The kernel issues at most one vector per thread and stage (vector v at stage v), held as one vector value from
    // its load to the next stage's LDS write: no per-thread array, so nothing for the compiler to keep on the stack.
    // That needs a stream of at least input_vectors stages (Qwen4 rank 256: 8, Flash Next rank 320: 10).
    STRIX_HC_OUT16_FN static constexpr bool admits_rank_blocks(unsigned rank_blocks) noexcept {
        return rank_blocks >= input_vectors;
    }
    // Whether stage `stage` issues a vector (the last stages of a stream longer than input_vectors issue none).
    STRIX_HC_OUT16_FN static constexpr bool input_due(unsigned stage, unsigned rank_blocks) noexcept {
        return rank_blocks == input_vectors || stage < input_vectors;
    }
    STRIX_HC_OUT16_FN static constexpr unsigned input_row(unsigned tid, unsigned v) noexcept {
        return (v * threads + tid) / input_vectors_per_row;
    }
    STRIX_HC_OUT16_FN static constexpr unsigned input_chunk(unsigned tid) noexcept { return tid % input_vectors_per_row; }
    // LDS half of (row, feature). Unpadded 256-byte rows; the 16-byte chunk index is XORed with 2 on odd rows, so the
    // epilogue's read (lanes 0..15 row r, lanes 16..31 row r + 1, 32 bytes each) falls on disjoint banks and every
    // 16-byte vector stays contiguous and aligned.
    STRIX_HC_OUT16_FN static constexpr unsigned input_half(unsigned row, unsigned feature) noexcept {
        return row * features + (((feature / input_vector_halves) ^ ((row & 1U) << 1U)) * input_vector_halves) +
               feature % input_vector_halves;
    }

    // One B buffer, one A buffer and the input stage.
    static constexpr std::uint64_t lds_bytes(unsigned pitch) noexcept {
        return (std::uint64_t{b_buffers} * features + rows) * pitch * 2ULL + input_bytes;
    }
};

// The forms the launcher can select (STRIX_QPF2K_HC_OUT16_FORM). 0 is the incumbent kernel. Unset is
// kOut16ScheduleAuto: form 4 where all its conditions hold, else the incumbent (never form 3 or the Q8-decode forms,
// which have no device win over the incumbent on record).
enum class Out16Schedule : unsigned { incumbent = 0U, lds_barrier = 1U, packed_up = 2U, rows64 = 3U, preload = 4U };
inline constexpr unsigned kOut16ScheduleMax = 4U;
inline constexpr unsigned kOut16ScheduleAuto = 0xffffffffU;

struct Out16Selection {
    unsigned row_tiles = 2U;
    bool packed_up = false, lds_barrier = false, preload = false;
    constexpr bool operator==(const Out16Selection&) const = default;
    [[nodiscard]] constexpr bool incumbent() const noexcept {
        return row_tiles == 2U && !packed_up && !lds_barrier && !preload;
    }
};
// The form a call runs. The packed operand needs the residency image (`packed_image`); without it forms 2..4
// keep the Q8 decode. `fixed_layout` calls (the inverse-reuse and vec8 epilogues, which stage through the 32-row
// buffers) keep the incumbent. Form 4 is form 3 plus the input preload where `preload_admitted` (a recompute call
// whose stream rows admit 16-byte loads, Out16Vec8Stage::aligned_for_vec8, and whose geometry has at least
// Out16PreloadForm::input_vectors stages) and the packed image is held; otherwise it runs form 3.
[[nodiscard]] constexpr Out16Selection out16_selection(unsigned schedule, bool packed_image, bool fixed_layout,
                                                       bool preload_admitted = false) noexcept {
    if (schedule == kOut16ScheduleAuto)
        return packed_image && preload_admitted && !fixed_layout ? Out16Selection{4U, true, true, true} : Out16Selection{};
    if (schedule == 0U || schedule > kOut16ScheduleMax || fixed_layout) return {};
    return {schedule >= 3U ? 4U : 2U, schedule >= 2U && packed_image, true, schedule == 4U && packed_image && preload_admitted};
}

#undef STRIX_HC_OUT16_FN

}  // namespace strix::core::hc
