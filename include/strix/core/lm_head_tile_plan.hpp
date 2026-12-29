#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_LM_TILE_HD __host__ __device__
#else
#define STRIX_LM_TILE_HD
#endif

namespace strix::core {

// All powers of two in the inclusive interval must be available.
struct LmHeadTileCaps {
    std::int64_t min_bm = 1;
    std::int64_t max_bm = 16;
};

struct LmHeadTile {
    int row_offset;
    int valid_rows;
    int physical_bm;
    std::uint64_t row_mask; // Bit i enables row_offset + i. Guard loads and stores.
};

// Compact indexed sequence: identical full scans followed by one final tile.
// Zero scans denotes invalid input. Out-of-range indices return an empty tile.
struct LmHeadTilePlan {
    int total_scans = 0;
    int wasted_lanes = 0;
    int full_bm = 0;
    LmHeadTile last{};

    [[nodiscard]] STRIX_LM_TILE_HD constexpr LmHeadTile operator[](std::int64_t i) const noexcept {
        if (i < 0 || i >= total_scans) return {};
        if (i == total_scans - 1) return last;
        return {static_cast<int>(i) * full_bm, full_bm, full_bm,
                ~std::uint64_t{0} >> (64 - full_bm)};
    }
};

[[nodiscard]] STRIX_LM_TILE_HD constexpr LmHeadTilePlan
plan_lm_head_tiles(std::int64_t rows, LmHeadTileCaps caps = {}) noexcept {
    const auto lo = caps.min_bm;
    const auto hi = caps.max_bm;
    if (rows < 1 || rows > 128 || lo < 1 || hi < lo || hi > 64 ||
        (lo & (lo - 1)) != 0 || (hi & (hi - 1)) != 0) return {};

    // At most hi rows per scan. Filling the prefix attains ceil(rows / hi)
    // and leaves a nonempty tail, so even a full 64-lane mask shifts safely.
    const int m = static_cast<int>(rows);
    const int bm = static_cast<int>(hi);
    const int prefix = (m - 1) / bm;
    const int offset = prefix * bm;
    const int valid = m - offset;
    int physical = static_cast<int>(lo);
    while (physical < valid) physical *= 2;
    return {prefix + 1, physical - valid, bm,
            {offset, valid, physical, ~std::uint64_t{0} >> (64 - valid)}};
}

} // namespace strix::core

#undef STRIX_LM_TILE_HD
