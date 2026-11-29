#pragma once
// Launches of the fused low-rank controller tail on tensor cores (plan and admission: controller_block_cuda_plan.hpp).
#include "controller_block_cuda_plan.hpp"
#include "strix/cuda_core/dense.hpp"

namespace strix::cuda_core {

// Launch 1: BF16-rounded operand norms of the raw row and the message, then the down projection; zeroes the row's ticket.
[[nodiscard]] cudaError_t controller_block_down(const core::controller_block::Args& args, cudaStream_t stream);
// Launch 2: gate pair, controller values and (last block of the row to take the ticket) the final norm into args.output.
[[nodiscard]] cudaError_t controller_block_gate(const core::controller_block::Args& args, cudaStream_t stream);

}  // namespace strix::cuda_core
