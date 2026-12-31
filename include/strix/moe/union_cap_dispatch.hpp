#pragma once

#include "strix/env_flags.hpp"
#include "strix/moe/union_cap.hpp"

namespace strix::moe {

[[nodiscard]] constexpr UnionPolicy nano_union_policy(profile::all_on::Tier tier, unsigned k = 6) {
    // Eight-row top-ten union sizes: median 54, p95 69, maximum 77.
    // Give edge layers the next more conservative observed threshold.
    if (k == 10)
        return tier == profile::all_on::Tier::turbo ? UnionPolicy{69, 54, 2, 0.5f}
                                                    : UnionPolicy{77, 69, 2, 0.5f};
    return tier == profile::all_on::Tier::turbo ? UnionPolicy{44, 36, 2, 0.5f}
                                                : UnionPolicy{48, 44, 2, 0.5f};
}

// Only the Nano eight-row top-six or top-ten verify window opts into pruning. Return the
// complete dispatch plan on bypass, with no survival or slot mutation required.
[[nodiscard]] inline CapResult dispatch_union_cap(
    profile::all_on::Tier tier, unsigned ordinal, unsigned layers, unsigned rows, unsigned k,
    unsigned experts, std::span<const std::uint32_t> ids, std::span<float> weights,
    std::span<float> outputs, std::span<const float> survival = {}) {
    using profile::all_on::Tier;
    const bool enabled = (tier == Tier::fast || tier == Tier::turbo) && rows == 8 && (k == 6 || k == 10) &&
                         envcfg::nano_union_cap();
    return cap_union(enabled ? tier : Tier::exact, nano_union_policy(tier, k), ordinal, layers,
                     rows, k, experts, ids, weights, outputs, survival);
}

}  // namespace strix::moe
