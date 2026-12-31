#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "strix/moe/expert_union.hpp"
#include "strix/profile/all_on_tier.hpp"

namespace strix::moe {

struct UnionPolicy {
    unsigned edge = 64, inner = 44, nedge = 2;
    float gamma = 1.0f;

    // Zero-based ordinal among routed layers only.
    [[nodiscard]] constexpr unsigned budget(unsigned ordinal, unsigned layers) const {
        if (ordinal >= layers) throw std::invalid_argument("union cap: invalid routed layer");
        return ordinal < nedge || layers - ordinal <= nedge ? edge : inner;
    }
};

struct CapStats {
    unsigned u_before = 0, u_after = 0, protected_count = 0;
    float discarded_mass[expert_union::max_rows]{};  // Original gate mass per row, before survival weighting.
    bool bypassed = true;
};

struct CapResult {
    expert_union::Plan plan{};
    CapStats stats{};
};

// One target verify chain, row zero is the anchor. Outputs are dense [rows, k, width].
// The compact plan is authoritative for dispatch. Original slot indices never move.
// Survival is required only for a binding, feasible cap. No renormalization.
[[nodiscard]] inline CapResult cap_union(profile::all_on::Tier tier, UnionPolicy policy,
                                         unsigned ordinal, unsigned layers, unsigned rows, unsigned k,
                                         unsigned experts, std::span<const std::uint32_t> ids,
                                         std::span<float> weights, std::span<float> outputs,
                                         std::span<const float> survival) {
    using profile::all_on::Tier;
    const unsigned budget = policy.budget(ordinal, layers);
    const auto entries = expert_union::build(ids, rows, k, experts);
    if (weights.size() != ids.size() || outputs.empty() || outputs.size() % ids.size() != 0)
        throw std::invalid_argument("union cap: inconsistent slot buffers");
    const auto width = outputs.size() / ids.size();
    CapResult result{};
    auto& stats = result.stats;
    auto& plan = result.plan;
    stats.u_before = static_cast<unsigned>(entries.size());
    stats.u_after = stats.u_before;
    plan.header = {stats.u_before, rows, k, 0};

    // Keep the first router slot on equal row weights.
    unsigned winner[expert_union::max_rows]{};
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned j = 0; j < k; ++j) {
            const float w = weights[r * k + j];
            if (!std::isfinite(w) || w < 0) throw std::invalid_argument("union cap: invalid gate");
            if (w > weights[r * k + winner[r]]) winner[r] = j;
        }
    }
    bool keep[expert_union::max_assignments]{};
    for (unsigned i = 0; i < stats.u_before; ++i) {
        plan.entries[i] = entries[i];
        keep[i] = entries[i].slot[0] != expert_union::no_slot;
        for (unsigned r = 1; r < rows; ++r)
            if (entries[i].slot[r] == winner[r]) keep[i] = true;
        if (keep[i]) ++stats.protected_count;
    }
    if ((tier != Tier::fast && tier != Tier::turbo) || budget >= rows * k ||
        stats.u_before <= budget || stats.protected_count > budget)
        return result;

    if (survival.size() != rows || survival.front() != 1 || !std::isfinite(policy.gamma) || policy.gamma < 0)
        throw std::invalid_argument("union cap: invalid survival or gamma");
    double scale[expert_union::max_rows]{};
    for (unsigned r = 0; r < rows; ++r) {
        const float s = survival[r];
        if (!std::isfinite(s) || s < 0 || (r && s > survival[r - 1]))
            throw std::invalid_argument("union cap: expected nonincreasing survival probabilities");
        scale[r] = std::pow(static_cast<double>(s), policy.gamma);
    }

    struct Candidate { unsigned index; double score; };
    std::vector<Candidate> ranked;
    for (unsigned i = 0; i < stats.u_before; ++i) {
        if (keep[i]) continue;
        double score = 0;
        for (unsigned r = 1; r < rows; ++r) {
            const unsigned j = entries[i].slot[r];
            if (j != expert_union::no_slot) score += scale[r] * weights[r * k + j];
        }
        ranked.push_back({i, score});
    }
    std::sort(ranked.begin(), ranked.end(), [&](Candidate a, Candidate b) {
        if (a.score != b.score) return a.score > b.score;
        return entries[a.index].expert < entries[b.index].expert;
    });
    for (unsigned i = 0; i < budget - stats.protected_count; ++i) keep[ranked[i].index] = true;

    stats.bypassed = false;
    plan.header.count = 0;
    for (unsigned i = 0; i < stats.u_before; ++i) {
        if (keep[i]) {
            plan.entries[plan.header.count++] = entries[i];
            continue;
        }
        for (unsigned r = 1; r < rows; ++r) {
            const unsigned j = entries[i].slot[r];
            if (j == expert_union::no_slot) continue;
            const unsigned slot = r * k + j;
            stats.discarded_mass[r] += weights[slot];
            weights[slot] = 0;
            std::fill_n(outputs.data() + slot * width, width, 0.0f);
        }
    }
    stats.u_after = plan.header.count;
    return result;
}

}  // namespace strix::moe
