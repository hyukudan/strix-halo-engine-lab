#pragma once

#include <cstdint>
#include <optional>

namespace strix::ops::recur::gdn_projection_tile {

// The scan can publish history from the projection tile's retained halo.
// An explicit projection setting still controls whether the halo exists.
[[nodiscard]] constexpr bool projection_requested(std::optional<bool> projection, bool scan_history) noexcept {
    return projection.value_or(scan_history);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_TILE_HD __host__ __device__
#else
#define STRIX_GDN_TILE_HD
#endif

// First three rows wait for the preceding tile. Retain the last four rows
// for the next tile and for the persistent convolution history.
constexpr unsigned rows = 128U;
constexpr unsigned carry = 3U;
constexpr unsigned tail = 4U;
constexpr unsigned slots = carry + tail;

STRIX_GDN_TILE_HD constexpr std::uint32_t count(std::uint32_t total) {
    return total / rows + (total % rows != 0U);
}

STRIX_GDN_TILE_HD constexpr unsigned size(std::uint32_t total, std::uint32_t first) {
    return total - first < rows ? total - first : rows;
}

STRIX_GDN_TILE_HD constexpr unsigned tail_start(unsigned tile_rows) {
    return tile_rows < tail ? 0U : tile_rows - tail;
}

STRIX_GDN_TILE_HD constexpr unsigned edge_row(unsigned tile_rows, unsigned slot) {
    const unsigned row = slot < carry ? slot : tail_start(tile_rows) + slot - carry;
    return slot >= carry && row < carry ? tile_rows : row;
}

STRIX_GDN_TILE_HD constexpr std::uint64_t edge_index(std::uint32_t total, std::uint32_t row) {
    const unsigned local = row % rows;
    const unsigned tile_rows = size(total, row - local);
    return static_cast<std::uint64_t>(row / rows) * slots +
        (local < carry ? local : carry + local - tail_start(tile_rows));
}

// Block epilogue of the tiled projection (src/hip_dense_f16_tiled.hpp project_kernel). A block of block_rows x
// block_cols outputs holds block_rows / rows projection tiles and block_cols / head_cols heads. It stages one head
// (block_rows x head_cols BF16 values) at a time into its dead K-loop LDS arena (arena_bytes, no LDS of its own), and
// `waves` waves convolve it, an equal share of them per projection tile (block_wave), each block_rows / waves
// consecutive rows of its tile.
constexpr bool block_fits(unsigned block_rows, unsigned block_cols, unsigned head_cols, unsigned waves,
    unsigned arena_bytes) {
    return block_rows && head_cols && waves && block_rows % rows == 0U && block_cols % head_cols == 0U &&
        block_rows % waves == 0U && rows % (block_rows / waves) == 0U &&
        2ULL * block_rows * head_cols <= arena_bytes;
}

// Wide blocks: the plain BF16 input projection's incumbent form 4 (256 x 256 outputs, 16 waves, Lean, pinned WMMA
// operands, two blocks per WGP at <= 192 VGPRs). The q|k|v columns must end on a block boundary, so a block is all q|k|v
// heads or all z, and, when z columns exist, the site's vector z store must hold. Form 3 and the unpinned Lean form are
// not wide: their 256 x 256 conv epilogue spills (379 to 549 VGPRs on gfx1151), so they keep the 128 x 128 block (same
// values).
constexpr unsigned wide_cols = 256U;
constexpr bool wide_block(unsigned form, bool pinned, std::uint32_t qkv_width, std::uint32_t outputs, bool vector_z) {
    return form == 4U && pinned && qkv_width && qkv_width % wide_cols == 0U && qkv_width <= outputs &&
        (outputs == qkv_width || vector_z);
}

// Rows [begin, end) of a projection tile whose convolution the tile epilogue computes in wave `wave` of `waves`
// (GdnInputConvTileSite::finish): each wave owns rows / waves consecutive rows and reads its three halo rows from the
// tile's own LDS image; the tile's first `carry` rows are left to chunk preparation, which reads the preceding tile's
// tail from the edges (or the saved history). begin >= end: the wave has no row.
struct WaveRows {
    unsigned begin, end;
};
STRIX_GDN_TILE_HD constexpr WaveRows wave_rows(unsigned tile_rows, unsigned wave, unsigned waves) {
    const unsigned span = rows / waves, first = wave * span, last = first + span;
    return {first > carry ? first : carry, last < tile_rows ? last : tile_rows};
}

// Rows [0, prep_conv_rows) of a chunk of m valid rows starting at call row `first` that chunk preparation convolves
// itself when the projection ran the convolution: the first `carry` rows of a projection tile (chunks divide a tile,
// so only a chunk at a tile start has any).
STRIX_GDN_TILE_HD constexpr unsigned prep_conv_rows(std::uint32_t first, unsigned m) {
    return first % rows == 0U ? (m < carry ? m : carry) : 0U;
}

// A V segment [r0, r0 + segment) of such a chunk that preparation skips: every row of it is valid and was convolved and
// stored by the projection. A segment holding a padded row (>= m) still runs, so its padded rows are stored as zero.
STRIX_GDN_TILE_HD constexpr bool prep_skips_segment(unsigned r0, unsigned segment, unsigned conv_rows, unsigned m) {
    return r0 >= conv_rows && r0 + segment <= m;
}

// Wave `wave` of the `waves` waves convolving a block_rows-row image (block_fits): projection tile `tile` of the block
// goes to waves [tile * per, (tile + 1) * per), per = waves / (block_rows / rows), each running that tile's wave_rows
// as wave `wave` of `waves` (the returned fields). A one-tile image keeps every wave on tile 0.
struct BlockWave {
    unsigned tile, wave, waves;
};
STRIX_GDN_TILE_HD constexpr BlockWave block_wave(unsigned block_rows, unsigned waves, unsigned wave) {
    if (block_rows == rows) return {0U, wave, waves};
    const unsigned per = waves / (block_rows / rows);
    return {wave / per, wave % per, per};
}

#undef STRIX_GDN_TILE_HD

}  // namespace strix::ops::recur::gdn_projection_tile
