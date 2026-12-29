#pragma once

#include <random>
#include <utility>

#include "strix/exec/expert_tier_policy.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"

namespace strix::magi2 {
using TierPolicy = exec::ExpertTierPolicy;

// Expert slots only. Fixed tensors, workspace and transfer ring are reserved
// by device_slots and host planning before passing the remaining capacities.
inline TierPolicy tier_policy(TierPolicy::Mode mode, std::size_t device, std::size_t ram,
                              std::span<const std::size_t> history, std::size_t seed) {
    std::vector<std::size_t> order(expert_instances);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    return TierPolicy(mode, moe_layers, experts_per_layer, device, ram, history, std::move(order));
}
} // namespace strix::magi2
