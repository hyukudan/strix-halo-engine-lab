#pragma once

#include <array>
#include <bitset>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "strix/models/magi2/magi2_tier_policy.hpp"

namespace strix::magi2::uma {
inline constexpr Bytes gib = 1ULL << 30;
inline constexpr Bytes heads = router_heads;
inline constexpr Bytes width = experts_per_layer / heads;

enum class Layout { single, split, replicated, pipeline };

struct Plan {
    Bytes ranks, usable_per_rank, fixed_per_rank, slots_per_rank;

    constexpr Bytes slots() const { return ranks * slots_per_rank; }
    constexpr double coverage() const { return double(slots()) / expert_instances; }
    constexpr Bytes overflow_bytes() const { return (expert_instances - slots()) * slot_bytes; }

    // Whole-head EP. Layer indices are routed ordinals, not transformer block IDs.
    constexpr Bytes owner(Bytes head) const {
        if (head >= heads) throw std::out_of_range("invalid MAGI head");
        return head / (heads / ranks);
    }

    constexpr Bytes quota(Bytes layer, Bytes head) const {
        if (layer >= moe_layers) throw std::out_of_range("invalid routed layer");
        const auto local_heads = heads / ranks;
        const auto index = layer * local_heads + head - owner(head) * local_heads;
        const auto count = moe_layers * local_heads;
        return slots_per_rank / count + (index < slots_per_rank % count);
    }
};

// Reserve includes staging. There is no additional host cache on UMA.
// Dry-run estimates. Supply measured available GTT and the manifest's
// replicated subset (mHC, norms, embeddings) for actual admission.
inline constexpr Bytes default_gtt = 1172 * gib / 10;
inline constexpr Bytes replicated_estimate = 800000000;
constexpr Plan plan_bytes(Layout layout, Bytes reserve, Bytes memory,
                          Bytes replicated = replicated_estimate) {
    const Bytes ranks = layout == Layout::single ? 1 : 2;
    if (replicated > fixed_bytes) throw std::invalid_argument("invalid replicated bytes");
    const Bytes fixed = layout == Layout::split ? fixed_bytes - (fixed_bytes - replicated) / 2 :
                        layout == Layout::pipeline ? fixed_bytes / 2 : fixed_bytes;
    if (reserve > memory || memory - reserve < fixed)
        throw std::invalid_argument("UMA cannot admit fixed weights and reserve");
    const Bytes usable = memory - reserve;
    return {ranks, usable, fixed, (std::min)(expert_instances / ranks, (usable - fixed) / slot_bytes)};
}

constexpr Plan plan(Layout layout, Bytes reserve_gib = 7, double memory_gib = 117.2) {
    if (!(memory_gib >= 0 && memory_gib < double(UINT64_MAX / gib)) || reserve_gib > UINT64_MAX / gib)
        throw std::invalid_argument("invalid UMA capacity");
    return plan_bytes(layout, reserve_gib * gib, static_cast<Bytes>(memory_gib * gib));
}

using Set = std::bitset<width>;
using Counts = std::array<Bytes, width>;
using Order = std::array<std::size_t, width>;

inline Order natural_order() {
    Order ids{};
    std::iota(ids.begin(), ids.end(), 0);
    return ids;
}

struct Step {
    Bytes assignments{}, hits{}, reads{};
    constexpr Bytes read_bytes() const { return reads * slot_bytes; }
};

// One instance per owned (layer, head). The caller supplies popularity order
// from a trace, most popular first. Identity order models rank-labelled IDs.
class HeadPolicy {
    using Mode = TierPolicy::Mode;
    Mode mode_;
    Bytes capacity_, probation_;
    Order order_;
    Set resident_, trial_;
    std::array<double, width> prior_{}, probability_{};
    std::array<Bytes, width> last_{};
    Bytes epoch_{};

public:
    HeadPolicy(Mode mode, Bytes capacity, Bytes probation = 0, Order order = natural_order())
        : mode_(mode), capacity_(capacity), probation_(probation), order_(order) {
        if (capacity > width || probation > capacity || (probation && mode != Mode::temporal) ||
            (mode != Mode::pinned && mode != Mode::lru && mode != Mode::temporal))
            throw std::invalid_argument("invalid UMA head policy");
        double sum = 0;
        for (std::size_t i = 0; i < width; ++i) {
            const auto id = order[i];
            if (id >= width || prior_[id]) throw std::invalid_argument("invalid popularity order");
            sum += prior_[id] = 1.0 / static_cast<double>(i + 5); // one-based Zipf rank + 4
            if (i < capacity) {
                resident_.set(id);
                if (i >= capacity - probation) trial_.set(id);
            }
        }
        for (auto& p : prior_) p /= sum;
        probability_ = prior_;
    }

    const Set& resident() const { return resident_; }
    const Set& probation() const { return trial_; }
    double mass(std::size_t id) const { return prior_.at(id); }
    double score(std::size_t id) const { return probability_.at(id) / slot_bytes; }

    // Snapshot hits before eviction. Consume all resident rows first, then
    // stream cold IDs once each. Only already loaded IDs may be retained.
    Step replay(const Counts& rows) {
        Step result{};
        Set seen;
        ++epoch_;
        for (auto id : order_) {
            if (rows[id]) {
                seen.set(id);
                last_[id] = epoch_;
                result.assignments += rows[id];
                if (resident_[id]) result.hits += rows[id];
                else ++result.reads;
            }
        }
        if (mode_ == Mode::pinned || !capacity_) return result;
        if (mode_ == Mode::lru) {
            auto ids = order_;
            std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) {
                return last_[a] > last_[b];
            });
            resident_.reset();
            for (Bytes i = 0; i < capacity_; ++i) resident_.set(ids[i]);
            return result;
        }
        // Saturated unions stream a sequential tail without cache churn.
        if (seen.all()) return result;
        for (auto id : order_) {
            // EWMA of distinct presence, with a one-step recency bonus.
            history_[id] = 0.75 * history_[id] + 0.25 * seen[id];
            probability_[id] = 0.1 * prior_[id] + 0.65 * history_[id] + 0.25 * seen[id];
        }
        auto ids = order_;
        const Set eligible = resident_ | seen;
        // Protected replacements must repay one reload over two steps.
        // Trial positions accept recent misses without displacing protected IDs.
        Set keep = resident_ & ~trial_;
        auto value = [&](auto id) {
            if (!eligible[id]) return -1.0;
            return 2 * score(id) + (keep[id] ? 1.0 / slot_bytes : 0.0);
        };
        std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) {
            return value(a) > value(b) || (value(a) == value(b) && keep[a] && !keep[b]);
        });
        keep.reset();
        for (Bytes i = 0; i < capacity_ - probation_; ++i) keep.set(ids[i]);
        trial_.reset();
        if (probation_) {
            std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) {
                return last_[a] > last_[b];
            });
            for (auto id : ids) {
                if (eligible[id] && !keep[id]) trial_.set(id);
                if (trial_.count() == probation_) break;
            }
        }
        resident_ = keep | trial_;
        return result;
    }

private:
    std::array<double, width> history_{};
};
} // namespace strix::magi2::uma
