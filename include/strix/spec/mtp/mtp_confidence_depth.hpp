#pragma once

#include "strix/core/profile_name.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace strix::spec {

// Confidence-cut draft depth (opt-in, FAST/TURBO). Proposal scheduling only. The target still decides every emitted token.
class MtpConfidenceDepth {
public:
    static MtpConfidenceDepth resolve(profile::Name tier, std::optional<double> threshold) {
        MtpConfidenceDepth policy;
        if (!threshold) return policy;
        if (!std::isfinite(*threshold) || *threshold < 0.0 || *threshold > 1.0)
            throw std::invalid_argument("MTP confidence threshold must be in [0, 1]");
        if (tier != profile::Name::fast && tier != profile::Name::turbo)
            throw std::invalid_argument("MTP confidence depth requires --profile fast or turbo");
        policy.threshold_ = static_cast<float>(*threshold);
        return policy;
    }

    [[nodiscard]] bool enabled() const noexcept { return threshold_.has_value(); }
    [[nodiscard]] std::uint32_t limit(std::uint32_t requested) const noexcept {
        return enabled() ? std::min(requested, max_candidates) : requested;
    }
    // The threshold accepts() compares against (0 when disabled; check enabled()).
    [[nodiscard]] float threshold() const noexcept { return threshold_.value_or(0.0F); }
    [[nodiscard]] bool accepts(float probability) const noexcept {
        return !enabled() || probability >= *threshold_;
    }

    static constexpr std::uint32_t max_candidates = 7;

private:
    std::optional<float> threshold_;
};

}  // namespace strix::spec
