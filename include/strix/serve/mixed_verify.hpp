#pragma once

#include "strix/env_flags.hpp"
#include "strix/engine_profile.hpp"

#include <algorithm>
#include <cstdint>

namespace strix::serve {

// Width changes can select a different arithmetic route. Keep them out of
// EXACT and qualify the candidate on the admitted backend and weight image.
[[nodiscard]] inline bool cheap_mixed_verify(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
           envcfg::flag("STRIX_SERVE_CHEAP_MIXED_VERIFY", false);
}

// The tap extent is a position limit. Count only live rows with a destination.
[[nodiscard]] constexpr unsigned mixed_verify_tap_rows(unsigned position, unsigned rows,
                                                       unsigned tap_capacity) noexcept {
    return position < tap_capacity ? std::min(rows, tap_capacity - position) : 0U;
}

}  // namespace strix::serve
