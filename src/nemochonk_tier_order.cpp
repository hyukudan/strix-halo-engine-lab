#include "strix/model_description.hpp"
#include "strix/nemochonk_tier_order.hpp"

namespace strix::nemochonk {
const model_description::ModelDescription& tier_model_description() {
    static const auto model = model_description::parse(
#include "nemochonk_tier.inc"
    );
    return model;
}
const tier::Profile& tier_profile() {
    static const auto data = tier::profile(tier_model_description());
    return data;
}
tier::TierPolicy tier_policy(const tier::Overrides& overrides, const tier::TierPolicy& defaults,
                             const tier::Overrides& platform_defaults) {
    return tier::resolve(tier_model_description(), overrides, defaults, platform_defaults);
}
} // namespace strix::nemochonk
