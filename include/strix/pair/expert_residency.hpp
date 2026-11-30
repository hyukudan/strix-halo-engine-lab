#pragma once
// Routed experts resident by id over the ranks of a split-weight pass (host only, model- and vendor-agnostic).
// When the whole model does not fit one rank, every rank keeps a contiguous range of each MoE layer's expert ids (rank r:
// [first(r), end(r))) and computes exactly the selected slots whose expert it keeps. The slot rows travel unreduced and
// every rank combines all slots of a row in the one-rank order (strix/pair/split_plan.hpp Join::slots), so the joined
// rows are the one-rank rows bit for bit whatever the ranges are. The ranges follow each rank's read rate
// (tp::split_units over the bank). Origin: the expert-id residency of the deepseek41 expert server
// (strix/ds41_expert_rpc.hpp Residency: experts [first, end) per endpoint), here for the N ranks of one pass.
// How many of a row's slots a rank computes is decided by the route, not by the plan: for T distinct experts drawn
// uniformly from a bank of E, rank r's count is hypergeometric(E, count(r), T). expected_max2 prices the barrier that
// follows (the slower of two ranks) exactly over that count.
// Hot replicas (Replicas, hot_replicas, assign_slots_dual): the most routed experts also kept on every rank, each run by
// the lighter rank of the step (balances the route count; bits unchanged).
// Home: shared (host shared, pair facility). Bound by: strix/pair/split_plan.hpp (resident slot stages) and the ERNIE pair
// decode description (src/ernie/pair_plan.cpp). Host test: tests/pair_expert_residency_tests.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "strix/pair/column_split.hpp"

namespace strix::pair::experts {

class Residency {
public:
    Residency() = default;

    // `experts` ids of one bank over ranks in proportion to `rates` (tp::split_units: contiguous, rank order, each
    // finite rate > 0). A rank may keep no expert.
    [[nodiscard]] static Residency by_rates(std::uint32_t experts, std::span<const double> rates) {
        if (experts == 0U) throw std::invalid_argument("expert residency: empty bank");
        const auto shares = tp::split_units(experts, rates);
        std::vector<std::uint32_t> bounds;
        bounds.reserve(shares.size() + 1U);
        bounds.push_back(0U);
        for (const auto& s : shares) bounds.push_back(s.end);
        return from_bounds(std::move(bounds));
    }
    // Rank r keeps [bounds[r], bounds[r + 1]); bounds start at 0, never decrease and end at the bank size (> 0).
    [[nodiscard]] static Residency from_bounds(std::vector<std::uint32_t> bounds) {
        if (bounds.size() < 2U || bounds.front() != 0U || bounds.back() == 0U)
            throw std::invalid_argument("expert residency: bounds must run from 0 to the bank size over >= 1 rank");
        for (std::size_t i = 1; i < bounds.size(); ++i)
            if (bounds[i] < bounds[i - 1U]) throw std::invalid_argument("expert residency: bounds must not decrease");
        Residency r;
        r.bound_ = std::move(bounds);
        return r;
    }

    [[nodiscard]] std::uint32_t ranks() const noexcept {
        return bound_.empty() ? 0U : static_cast<std::uint32_t>(bound_.size() - 1U);
    }
    [[nodiscard]] std::uint32_t experts() const noexcept { return bound_.empty() ? 0U : bound_.back(); }
    [[nodiscard]] std::uint32_t first(std::uint32_t rank) const { return bound_.at(rank); }
    [[nodiscard]] std::uint32_t end(std::uint32_t rank) const { return bound_.at(std::size_t{rank} + 1U); }
    [[nodiscard]] std::uint32_t count(std::uint32_t rank) const { return end(rank) - first(rank); }
    [[nodiscard]] bool owns(std::uint32_t rank, std::uint32_t expert) const {
        return expert >= first(rank) && expert < end(rank);
    }
    // The rank that keeps `expert` (an id outside the bank throws).
    [[nodiscard]] std::uint32_t owner(std::uint32_t expert) const {
        if (expert >= experts()) throw std::out_of_range("expert residency: expert id outside the bank");
        const auto it = std::upper_bound(bound_.begin() + 1, bound_.end(), expert);
        return static_cast<std::uint32_t>(it - bound_.begin() - 1);
    }
    friend bool operator==(const Residency&, const Residency&) = default;

private:
    std::vector<std::uint32_t> bound_;
};

// The slots (r * top_k + k) of `ids` ([rows][top_k], row-major, any order within a row) whose expert `rank` keeps, in
// slot order: the rank's work list. Over all ranks the lists partition the slots.
[[nodiscard]] inline std::vector<std::uint32_t> owned_slots(const Residency& residency, std::uint32_t rank,
                                                            std::span<const std::uint32_t> ids, std::uint32_t top_k) {
    if (top_k == 0U || ids.size() % top_k != 0U) throw std::invalid_argument("expert residency: ids must be [rows][top_k]");
    if (rank >= residency.ranks()) throw std::out_of_range("expert residency: rank outside the residency");
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (residency.owner(ids[i]) == rank) out.push_back(static_cast<std::uint32_t>(i));
    return out;
}

// P(X = x) for X ~ hypergeometric: x of the `owned` experts among `draws` distinct experts of a bank of `experts`.
[[nodiscard]] inline double hypergeometric_pmf(std::uint32_t experts, std::uint32_t owned, std::uint32_t draws,
                                               std::uint32_t x) {
    if (owned > experts || draws > experts) throw std::invalid_argument("expert residency: draw exceeds the bank");
    if (x > owned || x > draws || draws - x > experts - owned) return 0.0;
    const auto lc = [](std::uint32_t n, std::uint32_t k) {
        return std::lgamma(static_cast<double>(n) + 1.0) - std::lgamma(static_cast<double>(k) + 1.0) -
               std::lgamma(static_cast<double>(n - k) + 1.0);
    };
    return std::exp(lc(owned, x) + lc(experts - owned, draws - x) - lc(experts, draws));
}

// E[max(time0(X), time1(draws - X))] for X ~ hypergeometric(experts, owned0, draws): the expected barrier after two ranks
// computed their resident slots (time_r(x) = that rank's segment time when it computes x slots; any callable).
template <class Time0, class Time1>
[[nodiscard]] double expected_max2(std::uint32_t experts, std::uint32_t owned0, std::uint32_t draws, Time0 time0,
                                   Time1 time1) {
    double e = 0.0, mass = 0.0;
    for (std::uint32_t x = 0; x <= draws; ++x) {
        const double p = hypergeometric_pmf(experts, owned0, draws, x);
        if (p == 0.0) continue;
        mass += p;
        e += p * std::max(static_cast<double>(time0(x)), static_cast<double>(time1(draws - x)));
    }
    return e / mass;  // mass == 1 up to rounding
}

// Hot replicas: ids of one bank that every rank keeps in addition to their owner (the most routed experts, per layer).
// A slot of a replicated expert may run on any rank. assign_slots_dual gives it to the lighter rank of the step, so the
// barrier after the slot phase tends to ceil(distinct / ranks) instead of the route's random owner count. Bits are
// unchanged: the replica bytes are the owner's bytes, and the slot rows are still combined in the one-rank order on every
// rank (Join::slots), whichever rank computed them.
class Replicas {
public:
    Replicas() = default;
    // `ids` (any order, no duplicates) of a bank of `experts`.
    [[nodiscard]] static Replicas of(std::uint32_t experts, std::span<const std::uint32_t> ids) {
        Replicas r;
        r.on_.assign(experts, 0U);
        for (const auto e : ids) {
            if (e >= experts) throw std::out_of_range("expert replicas: expert id outside the bank");
            if (r.on_[e] != 0U) throw std::invalid_argument("expert replicas: duplicate id");
            r.on_[e] = 1U;
            ++r.size_;
        }
        return r;
    }
    [[nodiscard]] std::uint32_t experts() const noexcept { return static_cast<std::uint32_t>(on_.size()); }
    [[nodiscard]] std::uint32_t size() const noexcept { return size_; }
    [[nodiscard]] bool has(std::uint32_t expert) const { return expert < on_.size() && on_[expert] != 0U; }
    // Replicated ids in ascending order.
    [[nodiscard]] std::vector<std::uint32_t> ids() const {
        std::vector<std::uint32_t> out;
        for (std::uint32_t e = 0; e < experts(); ++e)
            if (on_[e] != 0U) out.push_back(e);
        return out;
    }
    // Experts `rank` keeps beyond its own range (the replica memory it pays).
    [[nodiscard]] std::uint32_t extra(const Residency& residency, std::uint32_t rank) const {
        std::uint32_t n = 0;
        for (std::uint32_t e = 0; e < experts(); ++e)
            if (on_[e] != 0U && !residency.owns(rank, e)) ++n;
        return n;
    }

private:
    std::vector<std::uint8_t> on_;
    std::uint32_t size_ = 0;
};

// Replica slots per rank and MoE layer that fit `free_bytes` after `reserve_bytes` (KV, scratch, the caller's margin),
// for experts of `expert_bytes` (gate + up + down of one expert) over `moe_layers` layers. The caller reads free_bytes
// from the device's free GTT after the rank's own residency is loaded.
[[nodiscard]] inline std::uint32_t replica_budget(std::uint64_t free_bytes, std::uint64_t reserve_bytes,
                                                  std::uint64_t expert_bytes, std::uint32_t moe_layers) {
    if (expert_bytes == 0U || moe_layers == 0U) throw std::invalid_argument("expert replicas: empty expert or no MoE layer");
    if (free_bytes <= reserve_bytes) return 0U;
    // Sequential integer division is floor(a / (b*c)) without overflowing b*c.
    const std::uint64_t n = ((free_bytes - reserve_bytes) / expert_bytes) / moe_layers;
    return n > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(n);
}

// The hot set of one layer from measured route counts (`counts[e]` = times expert e was routed in calibration, for
// example ernie::ExpertCalibration::route_count): experts by count (descending, then id ascending), each replicated
// when every rank but its owner still has a replica slot (`budget[r]` slots for rank r). Never-routed experts are not
// replicated. Deterministic: the same counts and budgets give the same set on every rank.
[[nodiscard]] inline Replicas hot_replicas(const Residency& residency, std::span<const std::uint64_t> counts,
                                           std::span<const std::uint32_t> budget) {
    if (counts.size() != residency.experts()) throw std::invalid_argument("expert replicas: counts must cover the bank");
    if (budget.size() != residency.ranks()) throw std::invalid_argument("expert replicas: one budget per rank");
    std::vector<std::uint32_t> order(counts.size());
    for (std::uint32_t e = 0; e < residency.experts(); ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return counts[a] > counts[b]; });
    std::vector<std::uint32_t> left(budget.begin(), budget.end()), chosen;
    for (const auto e : order) {
        if (counts[e] == 0U) break;
        const auto home = residency.owner(e);
        bool fits = residency.ranks() > 1U;
        for (std::uint32_t r = 0; r < residency.ranks() && fits; ++r)
            if (r != home && left[r] == 0U) fits = false;
        if (!fits) continue;
        for (std::uint32_t r = 0; r < residency.ranks(); ++r)
            if (r != home) --left[r];
        chosen.push_back(e);
    }
    return Replicas::of(residency.experts(), chosen);
}

// The rank that computes each slot of `ids` ([rows][top_k], row-major), a pure function of the route (every rank
// computes the same answer with no message). Work unit = one distinct expert of the step (its weights are read once for
// all its rows: the byte-bound decode cost).
// - An expert that is not replicated runs on its owner.
// - Replicated experts, by rows (descending) then id (ascending), go one at a time to the least loaded rank. A tie goes
//   to the owner if it is among the least loaded, otherwise to the lowest rank.
// All slots of one expert go to one rank. With unit loads the slowest rank computes max(max home load,
// ceil(distinct / ranks)) experts, the least any placement can reach with these replicas.
[[nodiscard]] inline std::vector<std::uint32_t> assign_slots_dual(const Residency& residency, const Replicas& replicas,
                                                                  std::span<const std::uint32_t> ids, std::uint32_t top_k) {
    if (top_k == 0U || ids.size() % top_k != 0U) throw std::invalid_argument("expert residency: ids must be [rows][top_k]");
    if (replicas.experts() != 0U && replicas.experts() != residency.experts())
        throw std::invalid_argument("expert replicas: bank size differs from the residency");
    const auto ranks = residency.ranks();
    std::vector<std::uint32_t> rows(residency.experts(), 0U);  // slots per expert in this step
    for (const auto e : ids) {
        if (e >= residency.experts()) throw std::out_of_range("expert residency: expert id outside the bank");
        ++rows[e];
    }
    std::vector<std::uint32_t> load(ranks, 0U), dual, where(residency.experts(), 0U);
    for (std::uint32_t e = 0; e < residency.experts(); ++e) {
        if (rows[e] == 0U) continue;
        if (replicas.has(e)) {
            dual.push_back(e);
        } else {
            where[e] = residency.owner(e);
            ++load[where[e]];
        }
    }
    std::stable_sort(dual.begin(), dual.end(), [&](std::uint32_t a, std::uint32_t b) { return rows[a] > rows[b]; });
    for (const auto e : dual) {
        const auto least = *std::min_element(load.begin(), load.end());
        std::uint32_t pick = residency.owner(e);
        if (load[pick] != least) {
            pick = 0U;
            while (load[pick] != least) ++pick;
        }
        where[e] = pick;
        ++load[pick];
    }
    std::vector<std::uint32_t> out(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) out[i] = where[ids[i]];
    return out;
}

// Slots (in slot order) that `rank` computes under `assignment` (assign_slots_dual): the rank's work list, the
// owned_slots of a residency with replicas.
[[nodiscard]] inline std::vector<std::uint32_t> assigned_slots(std::span<const std::uint32_t> assignment, std::uint32_t rank) {
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < assignment.size(); ++i)
        if (assignment[i] == rank) out.push_back(static_cast<std::uint32_t>(i));
    return out;
}

}  // namespace strix::pair::experts
