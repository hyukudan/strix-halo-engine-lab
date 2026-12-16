#pragma once

#include "strix/core/rot_lut325_launch.hpp"
#include "strix/env_flags.hpp"

namespace strix::hip_rot_lut325 {
// Budget and allocation must see the same cached policy for the lifetime of the banks.
[[nodiscard]] inline unsigned prefill_window_rows(unsigned rows) {
    static const int mode = envcfg::choice("STRIX_ROT_LUT_PREFILL_ROWS", {"256", "512", "1024", "2048", "4096"}, 0);
    return core::rot_lut325::prefill_window_rows(rows, 256U << mode);
}

inline constexpr int kBm64Mode = 5;

[[nodiscard]] inline int wmma_tile_mode() {
    static const int mode = envcfg::choice("STRIX_ROT_LUT_WMMA_M16", {"0", "1", "auto", "split", "split-auto", "bm64"}, 0);
    return mode;
}

[[nodiscard]] inline unsigned wmma_tile_rows() {
    return wmma_tile_mode() == kBm64Mode ? 64U : core::rot_lut325::kWmmaChunk;
}

}  // namespace strix::hip_rot_lut325
