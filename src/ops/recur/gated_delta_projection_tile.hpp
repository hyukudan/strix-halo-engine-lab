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
// each of its waves convolves block_rows / waves consecutive rows of that head, never straddling a projection tile.
constexpr bool block_fits(unsigned block_rows, unsigned block_cols, unsigned head_cols, unsigned waves,
    unsigned arena_bytes) {
    return block_rows && head_cols && waves && block_rows % rows == 0U && block_cols % head_cols == 0U &&
        block_rows % waves == 0U && rows % (block_rows / waves) == 0U &&
        2ULL * block_rows * head_cols <= arena_bytes;
}

// Wide blocks (the projection's forms 3 / 4: 256 x 256 outputs, 16 waves, the incumbent form of the plain BF16 input
// projection) need the q|k|v columns to end on a block boundary, so a block is all q|k|v heads or all z, and, when z
// columns exist, the site's vector z store. Otherwise the conv tile keeps its 128 x 128 block (same values).
constexpr unsigned wide_cols = 256U;
constexpr bool wide_block(unsigned form, std::uint32_t qkv_width, std::uint32_t outputs, bool vector_z) {
    return (form == 3U || form == 4U) && qkv_width && qkv_width % wide_cols == 0U && qkv_width <= outputs &&
        (outputs == qkv_width || vector_z);
}

// The rows one wave convolves in a block starting at call row `first`: projection-tile-local rows [begin, end) of the
// tile starting at call row tile_first (begin == end: none). The first carry rows of every tile wait for preparation.
struct WaveRows {
    std::uint32_t tile_first;
    unsigned begin, end;
};
STRIX_GDN_TILE_HD constexpr WaveRows wave_rows(std::uint32_t total, std::uint32_t first, unsigned block_rows,
    unsigned waves, unsigned wave) {
    const unsigned span = block_rows / waves, at = wave * span, local = at % rows;
    const std::uint64_t start = first + static_cast<std::uint64_t>(at / rows) * rows;
    if (start >= total) return {first, 0U, 0U};
    const unsigned tile_rows = size(total, static_cast<std::uint32_t>(start));
    const unsigned begin = local > carry ? local : carry;
    const unsigned end = local + span < tile_rows ? local + span : tile_rows;
    return {static_cast<std::uint32_t>(start), begin, begin < end ? end : begin};
}

#undef STRIX_GDN_TILE_HD

}  // namespace strix::ops::recur::gdn_projection_tile
