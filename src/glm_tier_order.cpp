#include "strix/model_description.hpp"
#include "strix/glm_tier_order.hpp"

namespace strix::glm {
const model_description::ModelDescription& tier_model_description() {
    static const auto model = model_description::parse(
#include "glm_tier.inc"
    );
    return model;
}
tier::TierPolicy tier_policy(const tier::Overrides& overrides, const tier::TierPolicy& defaults,
                             const tier::Overrides& platform_defaults) {
    return tier::resolve(tier_model_description(), overrides, defaults, platform_defaults);
}
} // namespace strix::glm
