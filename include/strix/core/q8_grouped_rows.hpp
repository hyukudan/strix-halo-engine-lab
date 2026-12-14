#pragma once
// Grouped row windows of the q8_rows BF16 VOPD wide kernel (backend-neutral plan; the launch lives in the backend's
// q8_rows family, q8_rows::launch_grouped_rows).
//
// A prefill call of N uniformly strided rows projected Rows rows per launch (the all-Q8 GDN beta / alpha gates:
// 64 rows per launch, 256 launches per 16384-row window, 64 blocks each) runs its whole Rows-row groups as one
// launch with the group on the grid's second axis. Group y, row r is the call's row y * Rows + r: the row the
// per-group walk's launch for tiles [y * Rows / 8, (y + 1) * Rows / 8) stores at its r. The kernel body, block
// shape and per-row chains and trees are those of the per-group launch, so every stored value keeps its bits; the
// rows after the last whole group keep the per-group walk (its 32 / 16 / 8-row launches).
//
// Admission mirrors the form the per-group launch would take for such a window (q8_rows::launch): the dense A8
// profile, the lane kernel, another wide kernel or the staged wide form, and a bound RotLUT pack (which replaces
// windows of up to 64 rows) each select another body, so the grouped launch declines and the walk runs unchanged.
#include <cstddef>
#include <cstdint>

namespace strix::core::q8_grouped_rows {

inline constexpr std::uint32_t kMaxGroups = 65535U;  // grid y extent
inline constexpr unsigned kVopdWideKernel = 2U;      // STRIX_Q8_ROWS_WIDE_KERNEL value of the VOPD wide kernels

constexpr bool admits(bool a8, bool lane, unsigned wide_kernel, bool wide_stage, unsigned rot_lut_bound,
    std::uint32_t groups) noexcept {
    return !a8 && !lane && wide_kernel == kVopdWideKernel && !wide_stage && rot_lut_bound == 0U && groups >= 1U &&
        groups <= kMaxGroups;
}

// Whole groups of a call of `tiles` 8-row tiles; 0 when the call has fewer than two (one launch either way) or
// Rows is not a whole number of tiles.
constexpr std::uint32_t whole_groups(std::size_t tiles, unsigned rows) noexcept {
    if (rows == 0U || rows % 8U != 0U) return 0U;
    const std::size_t groups = tiles * 8U / rows;
    return groups >= 2U && groups <= kMaxGroups ? static_cast<std::uint32_t>(groups) : 0U;
}

// The 8-row tile at which the per-group walk resumes after `groups` grouped groups.
constexpr std::size_t resume_tile(std::uint32_t groups, unsigned rows) noexcept {
    return std::size_t{groups} * (rows / 8U);
}

// Call row of row r of group `group`.
constexpr std::uint64_t call_row(std::uint64_t group, unsigned rows, unsigned r) noexcept {
    return group * rows + r;
}

} // namespace strix::core::q8_grouped_rows
