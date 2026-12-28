#include "strix/model_description.hpp"
#include "strix/ds41_tier_order.hpp"

namespace strix::ds41 {
const model_description::ModelDescription& tier_model_description() {
    static const auto model = model_description::parse(
#include "ds41_tier.inc"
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
} // namespace strix::ds41
