#pragma once

#include <cstdint>

namespace strix::moe {

// Routed slots only. A shared gate, if present, follows the routed weights.
// The packed A8 multi-row form has a separate, narrower workspace contract.
inline constexpr std::uint32_t kMaxExpandedTopK = 16U;
inline constexpr std::uint32_t kMaxA8WindowTopK = 10U;

}  // namespace strix::moe
