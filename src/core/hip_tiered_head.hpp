#pragma once

#include <hip/hip_runtime.h>
#include "core/tiered_head_launch.hpp"

namespace strix::core::hip_tiered_head {

[[nodiscard]] bool admitted(tiered_head::Shape shape) noexcept;
hipError_t check_cap(float cap, unsigned* zeroed_rejection_flag, hipStream_t stream);

// Asynchronous, graph-safe. Scratch belongs to the stream through completion.
// Read Launch::workspace().receipts[lane] before consuming the lane's logits.
hipError_t enqueue(const tiered_head::Launch& launch, hipStream_t stream);

}  // namespace strix::core::hip_tiered_head
