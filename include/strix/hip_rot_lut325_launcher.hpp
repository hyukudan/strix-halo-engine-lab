#pragma once

#include <hip/hip_runtime_api.h>
#include "strix/core/rot_lut325_launch.hpp"
#include "strix/env_flags.hpp"

namespace strix::hip_rot_lut325 {
// Budget and allocation must see the same cached policy for the lifetime of the banks.
[[nodiscard]] inline unsigned prefill_window_rows(unsigned rows) {
    static const int mode = envcfg::choice("STRIX_ROT_LUT_PREFILL_ROWS", {"256", "512", "1024", "2048", "4096"}, 0);
    return core::rot_lut325::prefill_window_rows(rows, 256U << mode);
}

[[nodiscard]] inline bool short_wmma_tiles(unsigned pairs, unsigned experts) {
    static const int mode = envcfg::choice("STRIX_ROT_LUT_WMMA_M16", {"0", "1", "auto"}, 0);
    return mode == 1 || (mode == 2 && core::rot_lut325::prefer_m16(pairs, experts));
}

// Asynchronous wave32 launch. A bad device expert index yields NaN in
// that slot without reading outside the bank.
[[nodiscard]] hipError_t launch(const core::rot_lut325::Launch& args, hipStream_t stream);

// Integer evaluation (core::rot_lut325::kIntegerIdentity), asynchronous.
// stage_a8 codes input rows once for every expert and matrix reading them.
// project_a8 writes the raw projections of one bank and swiglu_a8 the
// activation core::rot_lut325::swiglu of a gate and an up bank, one output
// row per pair. combine_pairs folds a row's pairs in slot order. A family
// with another activation instantiates the shared walk with its own trait.
[[nodiscard]] hipError_t stage_a8(const core::rot_lut325::StageA8Launch& args, hipStream_t stream);
[[nodiscard]] hipError_t project_a8(const core::rot_lut325::WalkA8Launch& args, hipStream_t stream);
[[nodiscard]] hipError_t swiglu_a8(const core::rot_lut325::WalkA8Launch& args, hipStream_t stream);
// The same walk with the clamped activation moe::declared_math::swiglu_clamped(gate, up, limit). The kernels hold
// core::rot_lut325::kSwigluClampLimit; any other limit returns hipErrorInvalidValue before a launch.
[[nodiscard]] hipError_t swiglu_clamped_a8(const core::rot_lut325::WalkA8Launch& args, float limit, hipStream_t stream);
[[nodiscard]] hipError_t combine_pairs(const core::rot_lut325::CombineLaunch& args, hipStream_t stream);
[[nodiscard]] hipError_t scatter_pairs(const core::rot_lut325::ScatterPairsLaunch& args, hipStream_t stream);
[[nodiscard]] hipError_t compact_pairs(const core::rot_lut325::CompactPairsLaunch& args, hipStream_t stream);
}  // namespace strix::hip_rot_lut325
