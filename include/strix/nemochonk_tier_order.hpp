#pragma once
#include "strix/tier/runtime_tier_plan.hpp"

namespace strix::nemochonk {
const model_description::ModelDescription& tier_model_description();
const tier::Profile& tier_profile();
tier::TierPolicy tier_policy(const tier::Overrides& overrides = {},
                             const tier::TierPolicy& defaults = {},
                             const tier::Overrides& platform_defaults = {});
} // namespace strix::nemochonk
