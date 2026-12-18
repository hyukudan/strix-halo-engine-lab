#include "strix/model_description.hpp"
#include "strix/ds41_tier_order.hpp"

namespace strix::ds41 {
const tier::Profile& tier_profile() {
    static const auto data = tier::profile(model_description::parse(
#include "ds41_tier.inc"
    ));
    return data;
}
} // namespace strix::ds41
