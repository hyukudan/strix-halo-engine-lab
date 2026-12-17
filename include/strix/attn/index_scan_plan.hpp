#pragma once
// Cache-aware tile of a scalar index-score scan (backend-neutral planner; host and device).
//
// The shared kernel is src/attn_core/index_scan_tiled.hpp (adapters: DS41 Ds41IndexScan). A scalar index-score kernel gives each block `threads` x `keys_per_thread` key positions and a group of `rows`
// queries: every thread decodes its keys once and scores them against each query of the group. Each score is a
// function of (query row, key position) only, computed by the same expression whatever the tile, so the tile is a
// schedule choice: the stored scores, and therefore the selected key IDs, their ties and the candidate masks, are the
// same bits for every tile. The tile decides the traffic:
//   key bytes read     ceil(rows / tile.rows) x keys x key_bytes        (each row group rereads every key)
//   query bytes read   ceil(keys / (threads x tile.keys)) x rows x query_bytes   (each key block rereads every query)
// While the call's key set stays resident in the device cache the rereads of the keys are cache hits and the
// incumbent tile is kept: short and medium prompts take exactly today's launch. Above that (long contexts) the planner
// widens the row group first (fewer passes over the keys, the traffic that misses the cache) and then the keys per
// thread (fewer passes over the queries), as long as the grid still fills the device.
//
// No device size is compiled in: the cache bytes and compute units are the device's declared facts, read by the
// caller at run time. Scan bound: a block whose first key is at or past every row's causal count of its group does no
// work, and a row whose count does not reach the block is skipped (batch_scan_end / row_reaches).
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_INDEX_SCAN_HD __host__ __device__
#else
#define STRIX_INDEX_SCAN_HD
#endif

namespace strix::attn::index_scan {

// Device facts (from the device declaration / runtime query; 0 = unknown, which keeps the incumbent tile).
struct DeviceFacts {
    std::uint64_t cache_bytes = 0;  // last-level on-die cache that serves the scan's rereads (L2)
    unsigned units = 0;             // compute units the grid is spread over
};

// One call of the scan.
struct ScanShape {
    unsigned rows = 0;              // query rows of the call
    std::uint64_t keys = 0;         // active key positions (the call's largest causal count)
    unsigned key_bytes = 0;         // bytes of one key entry in its stored representation
    unsigned query_bytes = 0;       // bytes of one prepared query row
};

struct Tile {
    unsigned rows = 0;              // query rows per block
    unsigned keys = 0;              // keys per thread
    friend constexpr bool operator==(const Tile&, const Tile&) = default;
};

// The kernel family's admitted forms: rows in {base, 2 base, 4 base}, keys per thread in {1, 2}, and at most
// kMaxScoreWords score words buffered per thread (rows x keys: the LDS staging of the scores).
inline constexpr unsigned kMaxTileRowsFactor = 4U, kMaxTileKeys = 2U, kMaxScoreWords = 32U;
// The key set is "resident" while it takes at most cache_bytes / kResidentShare (room for the queries, the scores
// written and other streams' lines).
inline constexpr unsigned kResidentShare = 2U;
// Blocks per compute unit the widened grid keeps at least (occupancy floor); a wider tile below it is not taken.
inline constexpr unsigned kMinBlocksPerUnit = 2U;

STRIX_INDEX_SCAN_HD constexpr std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) { return (a + b - 1U) / b; }

STRIX_INDEX_SCAN_HD constexpr std::uint64_t blocks(const ScanShape& s, Tile t, unsigned threads) {
    return ceil_div(s.keys, std::uint64_t{threads} * t.keys) * ceil_div(s.rows, t.rows);
}
STRIX_INDEX_SCAN_HD constexpr std::uint64_t key_traffic(const ScanShape& s, Tile t) {
    return ceil_div(s.rows, t.rows) * s.keys * s.key_bytes;
}
STRIX_INDEX_SCAN_HD constexpr std::uint64_t query_traffic(const ScanShape& s, Tile t, unsigned threads) {
    return ceil_div(s.keys, std::uint64_t{threads} * t.keys) * s.rows * s.query_bytes;
}
STRIX_INDEX_SCAN_HD constexpr bool resident(const ScanShape& s, const DeviceFacts& f) {
    return f.cache_bytes == 0U || s.keys * s.key_bytes <= f.cache_bytes / kResidentShare;
}

// The tile of a call. `base_rows` is the incumbent row group (the kernel's query batch) and `threads` the block size.
STRIX_INDEX_SCAN_HD constexpr Tile plan(const ScanShape& s, const DeviceFacts& f, unsigned base_rows, unsigned threads) {
    Tile t{base_rows, 1U};
    if (s.rows == 0U || s.keys == 0U || base_rows == 0U || threads == 0U || f.units == 0U || resident(s, f)) return t;
    const std::uint64_t floor = std::uint64_t{f.units} * kMinBlocksPerUnit;
    const auto fits = [&](Tile c) { return c.rows * c.keys <= kMaxScoreWords && blocks(s, c, threads) >= floor; };
    // Wider row groups only while the call has rows to fill them (the last group would otherwise stay half empty).
    while (t.rows < base_rows * kMaxTileRowsFactor && t.rows < s.rows && fits(Tile{2U * t.rows, 1U})) t.rows *= 2U;
    if (t.keys < kMaxTileKeys && fits(Tile{t.rows, 2U})) t.keys = 2U;
    return t;
}

// The batch-local scan end of a row group: the largest causal count (pos + 1) / ratio of its rows, capped at the
// call's key bound. Keys at or past it are stored by no row of the group.
STRIX_INDEX_SCAN_HD constexpr std::uint64_t batch_scan_end(const std::uint64_t* pos, unsigned first, unsigned rows,
                                                          unsigned ratio, std::uint64_t max_keys) {
    std::uint64_t end = 0;
    for (unsigned r = first; r < first + rows; ++r) {
        const std::uint64_t c = (pos[r] + 1U) / ratio;
        end = c > end ? c : end;
    }
    return end < max_keys ? end : max_keys;
}
// Row `count` stores some key of the block starting at `block_first`.
STRIX_INDEX_SCAN_HD constexpr bool row_reaches(std::uint64_t count, std::uint64_t block_first) { return block_first < count; }

}  // namespace strix::attn::index_scan

#undef STRIX_INDEX_SCAN_HD
