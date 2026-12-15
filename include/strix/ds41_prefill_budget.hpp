#pragma once
// Sizes of the deepseek41 device prefill's context-scaled buffers, as host statements the device prefill allocates from
// (DevicePrefill's constructor) and the serve's admission budgets with (deepseek41_serve_sched.hpp): one definition, so
// an estimate cannot drift from the allocation it covers.
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "strix/attn/candidate_bits.hpp"
#include "strix/ds41_attention.hpp"

namespace strix::ds41::prefill_budget {

// Rows / positions of the buffers of a prefill of `max_rows` rows per run (0: max_positions) over `max_positions`
// positions, with windows of `window_rows` rows: a run pads to four more windows (row_split pads an exchange to the
// larger rank's rows).
[[nodiscard]] constexpr std::size_t run_rows(std::size_t max_rows, std::size_t max_positions, std::size_t window_rows) noexcept {
    return (max_rows != 0U ? max_rows : max_positions) + 4U * window_rows;
}
[[nodiscard]] constexpr std::size_t cache_positions(std::size_t max_positions, std::size_t window_rows) noexcept {
    return max_positions + 4U * window_rows;
}

// The candidate pool of the indexers (source layer writes, user layers read; one run, never across runs): one slot per
// attention window THIS RANK computes, each window_rows rows of candidate bits (strix/attn/candidate_bits.hpp).
struct CandidateTable {
    std::size_t slots = 0;         // windows of one rank (the local window number of a run indexes them)
    std::size_t window_words = 0;  // 32-bit words of one slot: window_rows x the row's words
    [[nodiscard]] constexpr std::size_t words() const noexcept { return slots * window_words; }
    [[nodiscard]] constexpr std::uint64_t bytes() const noexcept { return static_cast<std::uint64_t>(words()) * sizeof(::strix::attn::candidate_bits::Word); }
};
// Slots of one rank for runs of up to `total` rows (run_rows):
//   no row split: every window of the run (total / W + 1, as the table always held);
//   row split (window k of a run -> rank k % 2): a rank computes at most ceil(windows / 2) windows of a split run, and
//   every window of a run below `split_min` rows (that run is not split); a group pass numbers each member's windows
//   from its own first, so it never has more local windows than windows: at most group_rows_cap / W + group_members
//   (a member's last window may be partial). One spare slot as before; never more than the unsplit table.
[[nodiscard]] constexpr std::size_t candidate_slots(std::size_t total, std::size_t window_rows, std::size_t split_min, bool row_split,
                                                    std::size_t group_rows_cap = 0, std::size_t group_members = 0) noexcept {
    const std::size_t w = window_rows, full = total / w + 1U;
    if (!row_split) return full;
    const std::size_t split_windows = (total + 2U * w - 1U) / (2U * w);
    const std::size_t whole_windows = (std::min(total, split_min) + w - 1U) / w;
    const std::size_t group_windows = group_members != 0U ? group_rows_cap / w + group_members : 0U;
    return std::min(full, std::max(std::max(split_windows, whole_windows) + 1U, group_windows));
}
// positions: cache_positions (a row's count never exceeds it; the candidate source's ratio is at least 1).
[[nodiscard]] constexpr CandidateTable candidate_table(std::size_t total, std::size_t positions, std::size_t window_rows, std::size_t split_min,
                                                       bool row_split, std::size_t group_rows_cap = 0, std::size_t group_members = 0) noexcept {
    const auto row_words = static_cast<std::size_t>(::strix::attn::candidate_bits::words(positions / attn::kCandBlockSize + 1U));
    return {candidate_slots(total, window_rows, split_min, row_split, group_rows_cap, group_members), window_rows * row_words};
}
// The table before the bit rows and the local slots (one byte per block, a slot per window of the run): kept as the
// statement the saving is measured against.
[[nodiscard]] constexpr std::uint64_t legacy_candidate_bytes(std::size_t total, std::size_t positions, std::size_t window_rows) noexcept {
    return static_cast<std::uint64_t>(total / window_rows + 1U) * window_rows * ((positions + attn::kCandBlockSize) / attn::kCandBlockSize);
}


// ---- the buffers that grow with the conversation context (cache_positions), whatever the rows of a piece ----

// Compressed KV / index-key caches: one pair per layer that owns its KV, positions / ratio + 1 entries each.
inline constexpr std::size_t kCacheEntryBytes = attn::kKvEntryBytes + attn::kIdxEntryBytes;
[[nodiscard]] constexpr std::size_t cache_entries(std::size_t positions, unsigned ratio) noexcept { return positions / ratio + 1U; }
struct CacheOwners {
    std::uint32_t ratio2 = 3, ratio1 = 1;  // the released plan's KV owners: layers 2, 8, 14 (ratio 2) and 20 (ratio 1)
    constexpr bool operator==(const CacheOwners&) const = default;
};
[[nodiscard]] constexpr std::uint64_t cache_bytes(std::size_t positions, CacheOwners owners = {}) noexcept {
    return (std::uint64_t{owners.ratio2} * cache_entries(positions, 2U) + std::uint64_t{owners.ratio1} * cache_entries(positions, 1U)) * kCacheEntryBytes;
}
// The longest index row (entries of the smallest ratio among the owners; 1 with no owner).
[[nodiscard]] constexpr std::size_t max_count(std::size_t positions, CacheOwners owners = {}) noexcept {
    return owners.ratio1 != 0U ? cache_entries(positions, 1U) : owners.ratio2 != 0U ? cache_entries(positions, 2U) : 1U;
}
// Index scores (f32) and select keys (u32) of one attention lane: window_rows rows of max_count entries.
[[nodiscard]] constexpr std::uint64_t lane_bytes(std::size_t positions, std::size_t window_rows, std::size_t lanes, CacheOwners owners = {}) noexcept {
    return std::uint64_t{lanes} * window_rows * max_count(positions, owners) * (sizeof(float) + sizeof(std::uint32_t));
}

// ---- one piece's budget: four different quantities, none standing in for another ----
//   context:        the longest conversation the serve admits (--context): sizes the caches, the lanes and the
//                   candidate rows' length. It is NOT a prompt length and does not bound the rows of a piece.
//   capacity_rows:  the rows the prefill can hold in one run (PrefillOptions::max_rows): sizes every row buffer and
//                   the candidate slots. A prompt of at most this many rows may run whole.
//   prompt rows:    what a request brings; it selects whole / pieces inside the capacity and allocates nothing.
//   piece rows:     the normal piece of a prompt cut in pieces (16,384 for exact pieces), at most the capacity.
struct PieceShape {
    std::uint32_t capacity_rows = 0;
    std::uint32_t context = 0;
    std::uint32_t window_rows = 8, lanes = 4, split_min = 9;  // PrefillOptions' defaults
    bool row_split = true;                                    // the pair's default route (one rank's windows and rows);
                                                              // false: world 1, every row on this rank (352 KiB/row)
};
// Measured coefficients of the row buffers (deepseek41 shapes, row split, default window rows, no slabs): 272 KiB per
// row and 1,229 MiB of buffers that follow neither the rows nor the context (6.37 GiB at 16,384 rows and 11.69 GiB at
// 32,768 rows, context 49,152, while the residual streams still held every row: 80 KiB per row more). The 1,229 MiB
// were fitted with that context's caches and lanes inside (54 MiB); they stay, so the itemised terms only add.
inline constexpr std::uint64_t kRowScratchBytes = std::uint64_t{272} << 10U;
// Without the row split (world 1, or a two-rank run in the tensor-parallel form) the residual streams hold every row
// of the run: the 80 KiB per row the split's local-row streams save are allocated again (352 KiB per row).
inline constexpr std::uint64_t kRowStreamBytes = std::uint64_t{80} << 10U;
inline constexpr std::uint64_t kRowScratchUnsplitBytes = kRowScratchBytes + kRowStreamBytes;
[[nodiscard]] constexpr std::uint64_t row_scratch_bytes(bool row_split) noexcept {
    return row_split ? kRowScratchBytes : kRowScratchUnsplitBytes;
}
inline constexpr std::uint64_t kFixedScratchBytes = std::uint64_t{1229} << 20U;
struct PieceBudget {
    std::uint64_t rows = 0;        // capacity-scaled: (capacity + 4 windows) x row_scratch_bytes(row_split)
    std::uint64_t candidates = 0;  // capacity x context: candidate_table
    std::uint64_t caches = 0;      // context-scaled: cache_bytes
    std::uint64_t lanes = 0;       // context-scaled: lane_bytes
    std::uint64_t fixed = 0;       // kFixedScratchBytes
    [[nodiscard]] constexpr std::uint64_t context_scaled() const noexcept { return candidates + caches + lanes; }
    [[nodiscard]] constexpr std::uint64_t total() const noexcept { return rows + candidates + caches + lanes + fixed; }
};
[[nodiscard]] constexpr PieceBudget piece_budget(const PieceShape& s) noexcept {
    const std::size_t total = run_rows(s.capacity_rows, s.context, s.window_rows), positions = cache_positions(s.context, s.window_rows);
    PieceBudget b;
    b.rows = static_cast<std::uint64_t>(total) * row_scratch_bytes(s.row_split);
    b.candidates = candidate_table(total, positions, s.window_rows, s.split_min, s.row_split).bytes();
    b.caches = cache_bytes(positions);
    b.lanes = lane_bytes(positions, s.window_rows, s.lanes);
    b.fixed = kFixedScratchBytes;
    return b;
}

}  // namespace strix::ds41::prefill_budget
