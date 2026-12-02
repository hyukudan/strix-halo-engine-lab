#pragma once
// Plan of the fused low-rank controller tail on tensor cores (host-only; launches in controller_block_cuda.hpp)
// The narrow tail runs the operand norms and down projection in one launch, and the
// [forget, gain] gate pair, the controller values and the final norm in a second one, in place of the five launches of the
// shared tail (normalize pair, down, gate pair, controller, final norm). The plan and the admission are the shared ones
// (core/controller_block_plan.hpp); the arithmetic of every value is the arithmetic of the launch it replaces
// (dense/controller_block_body.inc).
#include "core/controller_block_plan.hpp"
#include "strix/device/decode_geometry.hpp"

namespace strix::cuda_core {

// The width of the tensor-core specialisation.
inline constexpr unsigned kControllerWidth = 2304U;
static_assert(core::controller_block::row_regs(kControllerWidth) == 9U);
// The readout is a separate launch on this backend.
[[nodiscard]] inline bool controller_block_admits(const core::controller_block::Args& a) noexcept {
    return a.message != nullptr && a.bank0 == nullptr &&
           a.bank1 == nullptr && core::controller_block::admits(a);
}

// The wide tail uses the existing scratch allocation. The controlled plane first
// holds the two packed BF16 operand rows. The unused readout plane holds the FP32
// Split-K partials, then the RMS partials. The latent plane holds the packed BF16 result.
inline constexpr unsigned kControllerWideMaxRows = 128U;
inline constexpr unsigned kControllerRowsPerTile = 8U;
inline constexpr unsigned kControllerDownSplits = 16U;
inline constexpr unsigned kControllerDownSlice = 2U * kControllerWidth / kControllerDownSplits;
static_assert(kControllerDownSlice % 32U == 0U &&
              kControllerDownSlice * kControllerDownSplits == 2U * kControllerWidth);
static_assert(kControllerDownSplits * core::controller_block::kRank <= kControllerWidth);

[[nodiscard]] inline bool controller_block_wide_admits(const core::controller_block::Args& a) noexcept {
    return a.message != nullptr && a.rows > core::controller_block::kMaxRows &&
           core::controller_block::admits(a, kControllerWideMaxRows);
}

[[nodiscard]] inline bool controller_block_admits(const core::controller_block::Args& a, bool wide) noexcept {
    return wide ? controller_block_wide_admits(a) : controller_block_admits(a);
}

// One block per eight latents of the down projection; one block per eight 16-output tiles of the gate pair.
inline constexpr unsigned kControllerDownBlocks = core::controller_block::kRank / 8U;
inline constexpr unsigned kControllerGateTile = 16U;
[[nodiscard]] constexpr unsigned controller_gate_blocks(unsigned width) noexcept {
    return width / (8U * kControllerGateTile);
}

[[nodiscard]] constexpr device::LaunchGeometry controller_down_geometry(unsigned rows = 1U) noexcept {
    return device::decode_geometry::row_groups(kControllerDownBlocks, rows, core::controller_block::kThreads);
}
[[nodiscard]] constexpr device::LaunchGeometry controller_gate_geometry(unsigned width, unsigned rows = 1U) noexcept {
    return device::decode_geometry::row_groups(controller_gate_blocks(width), rows, core::controller_block::kThreads);
}

}  // namespace strix::cuda_core
