#pragma once
// Workgroup mapping of the BF16 WMMA router logits of the prefill tiles (src/hip_router_fast_prefill.inc,
// router_fast::logits_presplit_kernel): the backend-neutral rules, shared by the HIP body, the launcher
// (src/hip_moe_route_launcher.hip, route_prefill) and the host test (tests/moe_core/router_wmma_tiles_host_test.cpp).
//
// Rows. The prefill rows of a router step are 8-row tiles: global row g is view g % 8 of tile g / 8.
// A workgroup forms kRowBlock rows x N experts (N = 64 or 128); a row block past the last row clamps its loads to the
// last row and stores nothing for it.
//
// Raster (router-bf16-wmma-v1, STRIX_QPF2K_ROUTER_WMMA=1). The default grid is (row blocks, expert blocks): every row
// block of expert block 0 runs before expert block 1 reads the same activations again (at 16384 rows, 64 MB of BF16
// activations in between: a second DRAM read). The raster grid is (expert blocks, row blocks): the expert blocks of
// one row block are dispatched back to back, so its activations come from DRAM once and from L2 for the other blocks.
// Each workgroup still computes the same logits with the same WMMA sequence: the raster changes no bit.

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROUTER_WMMA_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_ROUTER_WMMA_INLINE inline
#endif

namespace strix::moe_core::router_wmma {

inline constexpr std::uint32_t kTileRows = 8U, kRowBlock = 128U;

STRIX_ROUTER_WMMA_INLINE constexpr std::uint32_t row_view(std::uint32_t row) { return row % kTileRows; }
STRIX_ROUTER_WMMA_INLINE constexpr std::uint32_t row_tile(std::uint32_t row) { return row / kTileRows; }

struct Block {
    std::uint32_t row_block = 0, expert_block = 0;
};
// The (row block, expert block) of workgroup (x, y).
STRIX_ROUTER_WMMA_INLINE constexpr Block block(bool raster, std::uint32_t x, std::uint32_t y) {
    return raster ? Block{y, x} : Block{x, y};
}

struct Grid {
    std::uint32_t x = 0, y = 0;
};
// The launch grid of total_rows rows x experts experts in blocks of N experts.
STRIX_ROUTER_WMMA_INLINE constexpr Grid grid(bool raster, std::uint32_t total_rows, std::uint32_t experts, std::uint32_t n) {
    const std::uint32_t rows = (total_rows + kRowBlock - 1U) / kRowBlock, columns = experts / n;
    return raster ? Grid{columns, rows} : Grid{rows, columns};
}

}  // namespace strix::moe_core::router_wmma

#undef STRIX_ROUTER_WMMA_INLINE
