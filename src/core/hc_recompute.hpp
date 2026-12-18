#pragma once

#include "hc_geometry.hpp"

namespace strix::core::hc {

// The full-width projection reads the same K32-major, 64-column weight pack
// as the split-column projection. The CTA reloads each stream value once per
// row tile and distributes its staged FP16 operand to every output column.
//
// RowTiles 8 (STRIX_QPF2K_HC_PROJ_TILE=128) is the 64-row CTA twice over: 16 waves, 512 threads, and each wave keeps
// the 64-row CTA's accumulators (the same row tile height, column tiles and rows per lane) while one staged weight
// K step serves 128 rows, so the weight pack is streamed once per 128 rows instead of once per 64. It needs an even
// split of the stage's weight vectors over 512 threads (rank % 128 == 0: Qwen4's 256, not FlashNext's 320).
template <class Geometry, unsigned RowTiles>
struct RecomputeProjectionTile {
    static_assert(RowTiles == 1U || RowTiles == 2U || RowTiles == 4U || RowTiles == 8U);
    static constexpr unsigned threads = RowTiles == 1U ? 128U : RowTiles == 8U ? 512U : 256U;
    static constexpr unsigned waves = threads / 32U;
    static constexpr unsigned rows = 16U * RowTiles;
    static constexpr unsigned waves_per_row_tile = waves / RowTiles;
    static constexpr unsigned column_tiles = (Geometry::rank / 16U) / waves_per_row_tile;
    static constexpr unsigned rows_per_lane = rows / (waves * 4U);
    static constexpr unsigned weight_vectors_per_thread = Geometry::rank * 4U / threads;
    static constexpr unsigned weight_vectors_per_block = 64U * 4U;
    static_assert(waves_per_row_tile * column_tiles * 16U == Geometry::rank &&
                  rows_per_lane * waves * 4U == rows &&
                  weight_vectors_per_thread * threads == Geometry::rank * 4U);
    static_assert(Geometry::streams == 4U && Geometry::hidden % 256U == 0U &&
                  rows * Geometry::streams <= threads);
    // Shared memory of qpf2k_hc_projection_tile_kernel: double-buffered weight and row stages (FP16, stage_pitch
    // halves per row) and the per-row stream inverses. Qwen4: 16, 32, 64, 128 rows = 43,776, 46,592, 52,224 and
    // 63,488 B: two CTAs per 128 KiB WGP at every tile, under the 64 KiB per-CTA limit.
    static constexpr unsigned lds_bytes =
        2U * (Geometry::rank + rows) * Geometry::stage_pitch * 2U + rows * Geometry::streams * 4U;
    static_assert(lds_bytes <= 65536U, "one CTA's shared memory");

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr std::uint64_t weight_vector(unsigned vector, unsigned stage) noexcept {
        return (std::uint64_t{vector / weight_vectors_per_block} * Geometry::stages + stage) *
                   weight_vectors_per_block + vector % weight_vectors_per_block;
    }
};

// Row tiles of the full-width projection for STRIX_QPF2K_HC_PROJ_TILE rows (16, 32, 64, 128). 128 rows runs on a
// geometry whose weight stage splits evenly over 512 threads, else the 64-row CTA.
template <class Geometry>
constexpr bool recompute_projection_admits_wide() noexcept {
    return Geometry::rank * 4U % 512U == 0U && Geometry::rank / 16U % 2U == 0U;
}
template <class Geometry>
constexpr unsigned recompute_projection_row_tiles(unsigned tile_rows) noexcept {
    if (tile_rows <= 16U) return 1U;
    if (tile_rows == 32U) return 2U;
    if (tile_rows == 128U && recompute_projection_admits_wide<Geometry>()) return 8U;
    return 4U;
}
// Rows requested by STRIX_QPF2K_HC_PROJ_TILE. Unset: 128 (kRecomputeProjectionTileDefault) while the exact
// long-context defaults are on, 64 under the baseline, STRIX_QPF2K_DEFAULTS=0 and a GSQ owner. A set value is
// honoured as written (16, 32, 64, 128; =64 is the rollback to the incumbent CTA; anything else, 0 included, selects
// the five-column-block form). A geometry that does not admit the 128-row CTA (rank 320) runs 64
// (recompute_projection_row_tiles), so the default only changes Qwen4's rank 256. EXACT: the 128-row CTA keeps each
// accumulator's operands and K chain (Qwen4 32K, 5/5 mod32 checkpoints, same logits and state hash).
inline constexpr unsigned kRecomputeProjectionTileDefault = 128U;
inline constexpr unsigned kRecomputeProjectionTileIncumbent = 64U;
constexpr unsigned recompute_projection_tile_rows(bool set, int value, bool defaults_on) noexcept {
    if (!set) return defaults_on ? kRecomputeProjectionTileDefault : kRecomputeProjectionTileIncumbent;
    return value == 16 || value == 32 || value == 64 || value == 128 ? static_cast<unsigned>(value) : 0U;
}
// Blocks of the launch: from the row tiles that run, not the rows requested (128 falls back to 64 on rank 320).
constexpr unsigned recompute_projection_blocks(unsigned count, unsigned row_tiles) noexcept {
    return (count + 16U * row_tiles - 1U) / (16U * row_tiles);
}

constexpr bool recompute_page_pitch(std::uint64_t stride) noexcept {
    return stride % 4096U == 0U;
}

// Smallest row stride >= stream_bytes that is a multiple of `alignment` (0 and 1 mean none)
// and not a multiple of the 4 KiB page, so recompute reads the stream buffer directly (no
// mirror). The result is always a multiple of the requested alignment; a page-multiple
// alignment cannot be satisfied and returns 0. Planning and test helper: the row arena's
// own dealias policy lives in row_layout.hpp.
constexpr std::uint64_t recompute_non_page_pitch(std::uint64_t stream_bytes,
                                                 std::uint64_t alignment = 128U) noexcept {
    const std::uint64_t step = alignment ? alignment : 1U;
    if (recompute_page_pitch(step)) return 0U;
    std::uint64_t pitch = (stream_bytes + step - 1U) / step * step;
    while (recompute_page_pitch(pitch)) pitch += step;
    return pitch;
}

constexpr bool recompute_mirror_pitch(std::uint64_t stride, std::uint64_t stream_bytes) noexcept {
    return stride >= stream_bytes && stride % 16U == 0U && !recompute_page_pitch(stride);
}

// Coalesced 16-byte (8 x BF16) LDS staging contract for the recompute epilogue of
// qpf2k_hc_out16_kernel (32 rows x 128 features, 4 waves x 32 lanes = 128 threads).
// Reuses the dead bs[0] buffer (128 * 40 * 2 = 10,240 B >= 32 * 144 * 2 = 9,216 B):
// pitch = 144 u16 (288 B = 72 dwords = 8 banks mod 32) is 16-byte aligned for uint4
// ds_write_b128 and shifts odd rows by 8 banks so lanes 0..15 and 16..31 have zero
// LDS bank overlap on ds_load_u16.
struct Out16Vec8Stage {
    static constexpr unsigned rows = 32U;
    static constexpr unsigned features = 128U;
    static constexpr unsigned threads = 128U;
    static constexpr unsigned vec_elems = 8U;
    static constexpr unsigned vecs_per_row = features / vec_elems;  // 16
    static constexpr unsigned rows_per_iter = threads / vecs_per_row;  // 8
    static constexpr unsigned iters = rows / rows_per_iter;  // 4
    static constexpr unsigned pitch = 144U;  // u16 per row (288 B, 16B aligned, +8 bank shift)
    static constexpr std::uint64_t bytes = std::uint64_t{rows} * pitch * sizeof(std::uint16_t);
    static_assert(vecs_per_row * vec_elems == features && rows_per_iter * iters == rows);
    static_assert((pitch * sizeof(std::uint16_t)) % 16U == 0U);

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr unsigned load_row(unsigned tid, unsigned q) noexcept {
        return q * rows_per_iter + tid / vecs_per_row;
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr unsigned load_feature0(unsigned tid) noexcept {
        return (tid % vecs_per_row) * vec_elems;
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr unsigned read_row(unsigned t, unsigned e, unsigned lane) noexcept {
        return t * 16U + 2U * e + lane / 16U;
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr unsigned read_feature(unsigned wave, unsigned c, unsigned lane) noexcept {
        return wave * 32U + c * 16U + lane % 16U;
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    static constexpr bool aligned_for_vec8(std::uintptr_t base, std::uint64_t stride, unsigned hidden) noexcept {
        return base % 16U == 0U && stride % 16U == 0U && hidden % features == 0U;
    }
};

// Recompute on the FP16 down and out16 route. Auto needs a qualified default
// for the prompt geometry and tier. Fixed-layout geometries use their own policy.
constexpr bool prompt_recompute_enabled(unsigned mode, bool out16, bool fp16_operands,
                                        bool qualified_default) noexcept {
    return (mode == 1U || (mode == 2U && qualified_default)) && out16 && fp16_operands;
}

}  // namespace strix::core::hc
