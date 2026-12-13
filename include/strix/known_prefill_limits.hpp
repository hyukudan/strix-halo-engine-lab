#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>

namespace strix {
// Largest T of one tiled known-prompt prefill block (--known-prefix-prefill-rows). Every T-row
// prefill operator works in row groups or 64-bit row strides; production CSR uses multi-CTA scans.
inline constexpr std::uint32_t known_prefill_max_rows = 32768;
// Preserve historical extents when setup reserves a configured maximum T <= 8192.
inline constexpr std::uint32_t known_prefill_pool_rows(std::uint32_t rows) { return (std::max(8192U, rows) + 511U) / 512U * 512U; }
inline constexpr std::uint32_t known_prefill_stage_groups(std::uint32_t rows) {
    return (known_prefill_pool_rows(rows) + 63U) / 64U;
}
inline std::string known_prefill_rows_range() { return "16.." + std::to_string(known_prefill_max_rows); }
// STRIX_QPF2K_SCHED block plans (bit 4 merged tails, bit 16 balanced blocks). A row's arithmetic depends on the launches
// it lands in: dense projections of < 32-row launches take the dense A8 form, and the QSA part-1 input projections run
// a block's rows in 256/128-row FP16 launches but its last (rows mod 128) rows in 64/32/16-row dense A8 groups
// (hip_indexed_attention_launcher.hip enqueue_qsa_prefill_rows). A block whose rows are a multiple of 128 puts every row
// on the FP16 path whatever its size; the T blocks (T a multiple of 128) and the 1024/256 tails are such blocks, the 64
// and 16-row tails are not. So a plan is bitwise equal to the ladder when it only regroups the ladder's
// multiple-of-128 units into other multiple-of-128 blocks and leaves every other unit (and the serial suffix) as is.
inline constexpr std::uint64_t known_prefill_balanced_granule = 128U;
// The next balanced block for m remaining rows on a T-row owner (0: none; the rest runs as the ladder runs it).
inline std::uint64_t known_prefill_balanced_rows(std::uint64_t m, std::uint64_t t) {
    constexpr auto g = known_prefill_balanced_granule;
    if (m < g || t < g) return 0U;
    const auto k = (m + t - 1U) / t;
    return std::min({((m + k - 1U) / k + g - 1U) / g * g, t / g * g, m / g * g});
}
// Bit 16 eligibility: T a multiple of 128 and the ladder's multiple-of-128 units (T blocks, then leading tails) leave
// exactly m mod 128 rows to its other units (which then run identically after the balanced blocks).
inline bool known_prefill_balanced_eligible(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails) {
    constexpr auto g = known_prefill_balanced_granule;
    if (m < g || !t || t % g) return false;
    std::uint64_t rest = m % t;
    for (const auto rows : tails) {
        if (!rows || rest < rows) continue;
        if (rows % g) break;            // the first used unit off the 128 grid: it and the rest run as the ladder runs them
        rest %= rows;
    }
    return rest == m % g;
}
// Frame schedule (KnownPromptChunkRequest::frame_rows, the pair pipeline's seam frames): the rows the ladder runs in
// multiple-of-128 units instead run as blocks of `frame` rows of the T owner, the first one of `first` rows when set.
// It is the balanced plan with a chosen block size, so the same rule makes it bitwise equal to the ladder: only
// multiple-of-128 units are regrouped into multiple-of-128 blocks, and the rest runs as the ladder runs it.
inline bool known_prefill_frames_eligible(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails,
                                          std::uint64_t frame, std::uint64_t first) {
    constexpr auto g = known_prefill_balanced_granule;
    return frame != 0U && frame % g == 0U && frame <= t && first % g == 0U && first < frame &&
           known_prefill_balanced_eligible(m, t, tails);
}
// The next frame block for m remaining rows (0: none; the rest runs as the ladder runs it).
inline std::uint64_t known_prefill_frame_block(std::uint64_t m, std::uint64_t frame, std::uint64_t first, bool at_start) {
    constexpr auto g = known_prefill_balanced_granule;
    return std::min(at_start && first != 0U ? first : frame, m / g * g);
}
// Bit 4: on the m rows left after the T blocks (m < T), the ladder's leading tail units that are multiples of 128 rows
// merged into ONE partial block of the T owner; the first used unit off the 128 grid, the smaller ones and the serial
// suffix stay as the ladder runs them. Returns the merged rows, or 0 when fewer than two units would merge.
inline std::uint64_t known_prefill_merged_tail_rows(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails) {
    if (m >= t) return 0U;
    std::uint64_t merged = 0, units = 0;
    for (const auto rows : tails) {
        if (!rows || m < rows) continue;
        if (rows % known_prefill_balanced_granule) break;
        while (m >= rows) { m -= rows; merged += rows; ++units; }
    }
    return units >= 2U ? merged : 0U;
}
// STRIX_QPF2K_SCHED bit 256 (prompt packet): on the m rows left after the T blocks (m < T), EVERY ladder unit merged into
// one partial block of the T owner (one epoch for the whole remainder); only the serial suffix (< smallest unit) stays.
// Unlike bit 4 this absorbs the units off the 128-row grid, whose rows then take the T block's forms (FP16 QSA part 1,
// the >= 32-row dense form): it changes bits, so it is a FAST/TURBO schedule and never part of the exact ladder.
inline constexpr std::uint64_t known_prefill_sched_packet_bit = 256U;
// The T owner admits a partial block of a multiple of this many rows (hip_known_prefix_window: >= 16 rows, rows % 8 == 0).
inline constexpr std::uint64_t known_prefill_packet_granule = 16U;
// Returns the packet rows, or 0 when fewer than two units would merge (the ladder then runs as before).
inline std::uint64_t known_prefill_packet_rows(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails) {
    if (m >= t) return 0U;
    std::uint64_t merged = 0, units = 0;
    for (const auto rows : tails) {
        if (!rows || m < rows) continue;
        while (m >= rows) { m -= rows; merged += rows; ++units; }
    }
    return units >= 2U && merged % known_prefill_packet_granule == 0U ? merged : 0U;
}
// The partial T-owner block bits 4 / 256 run on the m rows left after the T blocks (0: none, the ladder runs them).
inline std::uint64_t known_prefill_tail_block_rows(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails,
                                                    bool merged, bool packet) {
    if (packet)
        if (const auto rows = known_prefill_packet_rows(m, t, tails)) return rows;
    return merged ? known_prefill_merged_tail_rows(m, t, tails) : 0U;
}
// Whether tail unit `rows` of the ladder for the m rows left after the T blocks is merged by bit 4 (S4 prunes its owner).
inline bool known_prefill_tail_merged(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails, std::uint32_t unit) {
    if (!known_prefill_merged_tail_rows(m, t, tails)) return false;
    for (const auto rows : tails) {
        if (!rows || m < rows) continue;
        if (rows % known_prefill_balanced_granule) return false;
        if (rows == unit) return true;
        m %= rows;
    }
    return false;
}
// Bit 256: whether tail unit `rows` is absorbed into the packet (every unit the ladder uses on m is); else bit 4's rule.
inline bool known_prefill_tail_absorbed(std::uint64_t m, std::uint64_t t, std::span<const std::uint32_t> tails,
                                        std::uint32_t unit, bool packet) {
    if (!packet || !known_prefill_packet_rows(m, t, tails)) return known_prefill_tail_merged(m, t, tails, unit);
    for (const auto rows : tails) {
        if (!rows || m < rows) continue;
        if (rows == unit) return true;
        m %= rows;
    }
    return false;
}
} // namespace strix
