#pragma once
#include "strix/tier/runtime_tier_plan.hpp"

namespace strix::ds41 {
const tier::Profile& tier_profile();
inline tier::Keys native_tier_order(tier::View seed, unsigned width, unsigned resident,
                                    unsigned pinned, tier::View fixed = {}) {
    const auto& p = tier_profile();
    return tier::order(seed, tier::Keys(p.units.size(), width), p.layer_weights, resident, pinned, fixed);
}
} // namespace strix::ds41
