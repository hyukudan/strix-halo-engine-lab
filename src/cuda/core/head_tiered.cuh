#pragma once

#include <cuda_runtime.h>
#include "core/tiered_head_launch.hpp"

namespace strix::cuda::core::head_tiered {

namespace th = ::strix::core::tiered_head;

[[nodiscard]] bool admitted(th::Shape shape) noexcept;
cudaError_t check_cap(float cap, unsigned* zeroed_rejection_flag, cudaStream_t stream);

// Asynchronous. All scratch, including the per-row receipts, belongs to the
// stream until this enqueue completes. No host poll or allocation in a graph.
cudaError_t enqueue(const th::Launch& launch, cudaStream_t stream);

}  // namespace strix::cuda::core::head_tiered
