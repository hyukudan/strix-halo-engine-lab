#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>

namespace strix::serve {

// Keep the narrow W6 route until paired fixture timings qualify more rows.
// Zero restores the device's existing screen capacity for controlled comparisons.
inline constexpr unsigned kDefaultPackedHeadScreenLanes = 1U;

[[nodiscard]] inline unsigned packed_head_screen_lane_limit() {
    static const auto lanes = envcfg::number("STRIX_RESIDENT_PACKED_HEAD_MAX_LANES", kDefaultPackedHeadScreenLanes, 0U);
    return lanes;
}

[[nodiscard]] constexpr unsigned packed_head_screen_capacity(unsigned capacity, unsigned limit) noexcept {
    return limit == 0U ? capacity : std::min(capacity, limit);
}

}  // namespace strix::serve
