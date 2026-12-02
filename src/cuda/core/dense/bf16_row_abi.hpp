#pragma once

// CUDA operand ABI of the BF16 dense-row groups: 16-byte operands (vector loads), input width in multiples of eight
// floats, at most four projections per group, and the MMA3 tile (K32 x N16). The validation itself is the shared
// core::valid_bf16_row_group; this adapter only supplies the CUDA limits. Host-compilable (no CUDA headers).
#include "core/bf16_dense_row_plan.hpp"
#include "strix/core/rows.hpp"
#include "strix/exec/cohort_limits.hpp"

namespace strix::cuda_core {

inline constexpr std::size_t kMaxBf16RowProjections = 4;

using Bf16DenseRowGroup = core::Bf16DenseRowGroup;

inline constexpr core::Bf16GroupLimits kBf16GroupLimits{16U, 8U, kMaxBf16RowProjections, core::rows::kBlockIn,
                                                        core::rows::kTileOut};

namespace detail {

inline bool bf16_mma3_tile(unsigned in, unsigned out) { return core::bf16_tile_eligible(in, out, kBf16GroupLimits); }

inline bool valid_bf16_dense_row_group(const Bf16DenseRowGroup& group, unsigned rows, bool allow_round_bf16) {
    return core::valid_bf16_row_group(group, rows, allow_round_bf16, kBf16GroupLimits);
}

inline bool fused_bf16_rows_admitted(const Bf16DenseRowGroup& group, unsigned rows) {
    return rows >= core::rows::kMaxRows && rows <= exec::kCohortTableMaxRows &&
        valid_bf16_dense_row_group(group, rows, true) &&
        std::ranges::all_of(group.projections, [&](const auto& p) {
            return !p.round_separate && bf16_mma3_tile(group.input_width, p.outputs);
        }) && core::image_routes_order_free(group.input, group.input_width, rows, group.projections, true);
}

}  // namespace detail

}  // namespace strix::cuda_core
