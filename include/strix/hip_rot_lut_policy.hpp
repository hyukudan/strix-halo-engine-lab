#pragma once

#include "strix/core/rot_lut325_launch.hpp"
#include "strix/env_flags.hpp"

namespace strix::hip_rot_lut325 {
// Budget and allocation must see the same cached policy for the lifetime of the banks.
[[nodiscard]] inline unsigned prefill_window_rows(unsigned rows) {
    static const int mode = envcfg::choice("STRIX_ROT_LUT_PREFILL_ROWS", {"256", "512", "1024", "2048", "4096"}, -1);
    return core::rot_lut325::prefill_window_rows(rows, mode < 0 ? (rows >= 4096U ? 2048U : 256U) : 256U << mode);
}

inline constexpr int kBm64Mode = 5;
inline constexpr int kBm64GateUpMode = 6;

[[nodiscard]] inline constexpr bool bm64_mode(int mode) {
    return mode == kBm64Mode || mode == kBm64GateUpMode;
}

[[nodiscard]] inline int wmma_tile_mode() {
    static const int mode = envcfg::choice("STRIX_ROT_LUT_WMMA_M16", {"0", "1", "auto", "split", "split-auto", "bm64", "bm64-gu"}, kBm64GateUpMode);
    return mode;
}

[[nodiscard]] inline unsigned wmma_tile_rows() {
    // Preserve hot groups even in narrow passes. The device picks the
    // consumer from each descriptor's actual length, including the tail.
    return bm64_mode(wmma_tile_mode()) ? 64U : core::rot_lut325::kWmmaChunk;
}

}  // namespace strix::hip_rot_lut325
