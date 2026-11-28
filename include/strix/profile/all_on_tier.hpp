#pragma once

// The tier enum of the --all-on resolver (strix/profile/all_on.hpp), alone: device code and the low-precision
// contract (strix/lowprec/resolver.hpp) name the tier without the catalogue and model-description headers.
#include <cstdint>

namespace strix::profile::all_on {

enum class Tier : std::uint8_t { exact, fast, turbo };

}  // namespace strix::profile::all_on
