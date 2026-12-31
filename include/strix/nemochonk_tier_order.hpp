#pragma once
#include "strix/tier/runtime_tier_plan.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strix::nemochonk {
const model_description::ModelDescription& tier_model_description();
const tier::Profile& tier_profile();
tier::TierPolicy tier_policy(const tier::Overrides& overrides = {},
                             const tier::TierPolicy& defaults = {},
                             const tier::Overrides& platform_defaults = {});

// TierStream's moe_tiers.hpp ignores limits.weights whenever skew_aware is
// true, allowing a residency seed captured during an MTP run to keep the
// demoted MTP-off layer (weight == 1U) resident ahead of trunk layers.
// Preserve global skew-aware ordering across trunk layers while demoting
// explicit min-weight (1U) layers to the tail and dropping them from fixed_ids.
// Returns true when demotion was applied.
inline bool demote_min_weight_layers(const std::vector<std::uint32_t>& weights,
                                     const std::vector<std::uint32_t>& layer_units,
                                     bool skew_aware,
                                     std::vector<std::uint32_t>& hot,
                                     std::vector<std::uint32_t>& fixed_ids) {
    if (weights.size() != layer_units.size())
        return false;
    const bool has_demoted =
        std::find(weights.begin(), weights.end(), 1U) != weights.end() &&
        std::any_of(weights.begin(), weights.end(), [](std::uint32_t w) { return w > 1U; });
    if (!has_demoted)
        return false;
    std::vector<std::uint8_t> is_demoted(hot.size(), 0U);
    std::uint32_t base = 0;
    for (std::size_t l = 0; l < layer_units.size(); ++l) {
        const std::uint32_t n = layer_units[l];
        if (weights[l] == 1U) {
            if (base >= is_demoted.size()) break;
            const std::uint32_t end =
                std::min<std::uint32_t>(base + n, static_cast<std::uint32_t>(is_demoted.size()));
            std::fill(is_demoted.begin() + base, is_demoted.begin() + end, std::uint8_t{1});
        }
        base += n;
    }
    auto demoted_id = [&](std::uint32_t k) { return k < is_demoted.size() && is_demoted[k] != 0U; };
    if (skew_aware) {
        std::stable_partition(hot.begin(), hot.end(), [&](std::uint32_t k) { return !demoted_id(k); });
    }
    fixed_ids.erase(
        std::remove_if(fixed_ids.begin(), fixed_ids.end(), demoted_id),
        fixed_ids.end());
    return true;
}
} // namespace strix::nemochonk
