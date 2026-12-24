#pragma once
#include "strix/tier/runtime_tier_plan.hpp"

namespace strix::glm {
const model_description::ModelDescription& tier_model_description();
tier::TierPolicy tier_policy(const tier::Overrides& overrides = {},
                             const tier::TierPolicy& defaults = {});
} // namespace strix::glm
