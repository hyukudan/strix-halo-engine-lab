#pragma once
#include "strix/tier/runtime_tier_plan.hpp"

namespace strix::ds41 {
const model_description::ModelDescription& tier_model_description();
const tier::Profile& tier_profile();
tier::TierPolicy tier_policy(const tier::Overrides& overrides = {},
                             const tier::TierPolicy& defaults = {},
                             const tier::Overrides& platform_defaults = {});
inline tier::Keys native_tier_order(tier::View seed, unsigned width, unsigned resident,
                                    unsigned pinned, tier::View fixed = {}, bool skew_aware = true) {
    const auto& p = tier_profile();
    return tier::order(seed, tier::Keys(p.units.size(), width), p.layer_weights, resident, pinned, fixed, skew_aware);
}
} // namespace strix::ds41
