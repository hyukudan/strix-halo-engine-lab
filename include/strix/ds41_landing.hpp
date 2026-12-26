#pragma once
#include "strix/env_flags.hpp"
#include <algorithm>
#include <string_view>

namespace strix::ds41 {
// Configured locations before TierStream resolves the descriptor at open.
inline unsigned read_location_count(std::string_view dirs) {
    unsigned locations = 1;
    while (!dirs.empty()) {
        const auto end = dirs.find(';');
        if (end != 0) ++locations;
        if (end == dirs.npos) break;
        dirs.remove_prefix(end + 1);
    }
    return locations;
}

constexpr unsigned default_landing_readers(unsigned locations) {
    return std::clamp(4U * locations, 4U, 16U);
}

inline unsigned landing_readers(unsigned locations) {
    const auto fallback = default_landing_readers(locations);
    return envcfg::number<unsigned>("STRIX_DS41_LANDING_MAX_QUEUED",
        envcfg::number<unsigned>("DG_LANDING_MAX_QUEUED", fallback, 1U, 64U), 1U, 64U);
}
} // namespace strix::ds41
