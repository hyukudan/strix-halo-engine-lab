#pragma once

#include "strix/token_sampling.hpp"

#include <cstdint>

namespace strix::spec {

inline constexpr std::uint32_t sampled_window_max_rows = 16U;
inline constexpr std::uint32_t sampled_window_max_stops = 32U;
inline constexpr std::uint32_t sampled_window_batch_max_rows = 512U;

// The accepted draft IDs already live in the caller's inputs. Return the committed
// input length (including the anchor) and the one decision that ends the prefix.
// A zero length leaves the window to the reference path.
struct SampledWindowResult {
    std::uint32_t keep = 0;
    TokenDecision last{};
};

}  // namespace strix::spec
