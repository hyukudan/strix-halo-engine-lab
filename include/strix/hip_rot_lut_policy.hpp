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
    static const int mode = envcfg::choice("STRIX_ROT_LUT_WMMA_M16", {"0", "1", "auto", "split", "split-auto", "bm64", "bm64-gu"}, 0);
    return mode;
}

[[nodiscard]] inline unsigned wmma_tile_rows(unsigned pairs, unsigned routing_experts) {
    // Dividing the global capacity by the routing population gives the same
    // mean as scaling both quantities to the local expert bank.
    if (bm64_mode(wmma_tile_mode()) && !core::rot_lut325::prefer_m16(pairs, routing_experts)) return 64U;
    return core::rot_lut325::kWmmaChunk;
}

}  // namespace strix::hip_rot_lut325
