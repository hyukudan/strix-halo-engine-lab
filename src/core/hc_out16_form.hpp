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

// The forms the launcher can select (STRIX_QPF2K_HC_OUT16_FORM). 0 is the incumbent kernel and stays the default.
enum class Out16Schedule : unsigned { incumbent = 0U, lds_barrier = 1U, packed_up = 2U, rows64 = 3U };
inline constexpr unsigned kOut16ScheduleMax = 3U;

struct Out16Selection {
    unsigned row_tiles = 2U;
    bool packed_up = false, lds_barrier = false;
    constexpr bool operator==(const Out16Selection&) const = default;
    [[nodiscard]] constexpr bool incumbent() const noexcept { return row_tiles == 2U && !packed_up && !lds_barrier; }
};
// The form a call runs. The packed operand needs the residency image (`packed_image`); without it forms 2 and 3
// keep the Q8 decode. `fixed_layout` calls (the inverse-reuse and vec8 epilogues, which stage through the 32-row
// buffers) keep the incumbent.
[[nodiscard]] constexpr Out16Selection out16_selection(unsigned schedule, bool packed_image, bool fixed_layout) noexcept {
    if (schedule == 0U || schedule > kOut16ScheduleMax || fixed_layout) return {};
    return {schedule >= 3U ? 4U : 2U, schedule >= 2U && packed_image, true};
}

#undef STRIX_HC_OUT16_FN

}  // namespace strix::core::hc
