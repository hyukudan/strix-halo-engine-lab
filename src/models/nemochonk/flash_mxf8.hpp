#pragma once

namespace strix::nemochonk::flash_fast_cuda::mxf8 {
inline constexpr unsigned tiles = 4;
inline constexpr unsigned rows_per_block = 8 * tiles;
inline constexpr unsigned max_rows = 65535U * rows_per_block; // CUDA grid.y

constexpr bool eligible(bool admitted, unsigned rows) {
    return admitted && rows > 8U && rows <= max_rows;
}

// The generic image contains trap stubs even on a compatible device.
constexpr const char *fallback(bool planar, int major, int minor, bool native_image) {
    if (!planar) return "requires TierStream planar MXFP4";
    if (major != 12 || minor != 0) return "requires compute capability 12.0";
    if (!native_image) return "loaded image lacks sm_120a MMA";
    return nullptr;
}
} // namespace strix::nemochonk::flash_fast_cuda::mxf8
