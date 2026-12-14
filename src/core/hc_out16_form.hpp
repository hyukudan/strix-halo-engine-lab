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
//               vector per thread and stage beside the low and up operands, and stored to an LDS stage the
//               epilogue reads. The epilogue then reads the same uint16 bits from LDS instead of issuing 2-byte
//               global loads after the K loop (one exposed DRAM latency per stream and row tile).
//   OneBarrier  (Out16PreloadForm) the A operand is double-buffered like the B operand, so one barrier per stage
//               orders every LDS hazard; a stream's first stage keeps a leading barrier because it overwrites the
//               input stage the previous stream's epilogue read. leading_barrier() / a_buffer() are the schedule
//               the kernel runs and tests/hc_out16_form_tests.cpp checks it race-free.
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
    // Traits of Out16PreloadForm; the plain forms keep the incumbent's statements (one A buffer, both barriers).
    static constexpr bool preload = false, one_barrier = false;
    static constexpr unsigned a_buffers = 1U;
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

    // Stage schedule: whether stage `stage` of stream `stream` starts with a barrier (before its LDS writes), and the
    // A buffer it stages into. Every stage also has the barrier between its LDS writes and its fragment reads.
    STRIX_HC_OUT16_FN static constexpr bool leading_barrier(unsigned, unsigned) noexcept { return true; }
    STRIX_HC_OUT16_FN static constexpr unsigned a_buffer(unsigned) noexcept { return 0U; }
};

// Forms 4 and 5: form 3 (64-row CTA, LDS barriers) plus the stream-input preload, and for form 5 the double-buffered
// A operand with one barrier per stage. A separate type, so the plain forms keep their kernel names and statements.
template <unsigned RowTiles, bool PackedUp, bool OneBarrier>
struct Out16PreloadForm : Out16Form<RowTiles, PackedUp, true> {
    using Base = Out16Form<RowTiles, PackedUp, true>;
    static_assert(RowTiles == 4U, "the preload is a form of the 64-row CTA's per-tile recompute epilogue");
    static constexpr bool preload = true, one_barrier = OneBarrier;
    static constexpr unsigned a_buffers = OneBarrier ? 2U : 1U;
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
    // Vectors each thread issues per stage of a stream of `rank_blocks` stages (the last stages may issue fewer).
    STRIX_HC_OUT16_FN static constexpr unsigned input_vectors_per_stage(unsigned rank_blocks) noexcept {
        return (input_vectors + rank_blocks - 1U) / rank_blocks;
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

    static constexpr std::uint64_t lds_bytes(unsigned pitch) noexcept {
        return (2ULL * features + std::uint64_t{a_buffers} * rows) * pitch * 2ULL + input_bytes;
    }
    // One barrier per stage: the leading barrier only where a stream's first stage overwrites the input stage.
    STRIX_HC_OUT16_FN static constexpr bool leading_barrier(unsigned stream, unsigned stage) noexcept {
        return !OneBarrier || (stage == 0U && stream != 0U);
    }
    STRIX_HC_OUT16_FN static constexpr unsigned a_buffer(unsigned stage) noexcept { return OneBarrier ? stage & 1U : 0U; }
};

// The forms the launcher can select (STRIX_QPF2K_HC_OUT16_FORM). 0 is the incumbent kernel and stays the default.
enum class Out16Schedule : unsigned {
    incumbent = 0U, lds_barrier = 1U, packed_up = 2U, rows64 = 3U, preload = 4U, preload_one_barrier = 5U
};
inline constexpr unsigned kOut16ScheduleMax = 5U;

struct Out16Selection {
    unsigned row_tiles = 2U;
    bool packed_up = false, lds_barrier = false;
    bool preload = false, one_barrier = false;
    constexpr bool operator==(const Out16Selection&) const = default;
    [[nodiscard]] constexpr bool incumbent() const noexcept {
        return row_tiles == 2U && !packed_up && !lds_barrier && !preload && !one_barrier;
    }
};
// The form a call runs. The packed operand needs the residency image (`packed_image`); without it forms 2..5
// keep the Q8 decode. `fixed_layout` calls (the inverse-reuse and vec8 epilogues, which stage through the 32-row
// buffers) keep the incumbent. Forms 4 and 5 are form 3 plus the input preload where `preload_admitted` (a recompute
// call whose stream rows admit 16-byte loads, Out16Vec8Stage::aligned_for_vec8) and the packed image is held;
// otherwise they run form 3.
[[nodiscard]] constexpr Out16Selection out16_selection(unsigned schedule, bool packed_image, bool fixed_layout,
                                                       bool preload_admitted = false) noexcept {
    if (schedule == 0U || schedule > kOut16ScheduleMax || fixed_layout) return {};
    const bool preload = schedule >= 4U && packed_image && preload_admitted;
    return {schedule >= 3U ? 4U : 2U, schedule >= 2U && packed_image, true, preload, preload && schedule == 5U};
}

#undef STRIX_HC_OUT16_FN

}  // namespace strix::core::hc
