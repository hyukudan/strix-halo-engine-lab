#pragma once

#include "strix/serve/row_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

// Per-slot dynamic draft gate for batched cohort rounds.
//
// In wide multi-lane decode (especially MoE targets where every extra verify row activates additional experts),
// drafting only improves cohort throughput on lanes whose acceptance exceeds the marginal cost of verifying and
// drafting an extra row. This gate tracks each lane's first-draft acceptance EWMA and selects, before the
// drafter is invoked, the subset of settled lanes that maximizes expected tokens per unit round cost.
//
// Scheduling only: gated lanes simply decode their anchor row (room = 0), and admitted lanes are verified by
// the target as usual, so emitted token IDs never change (EXACT holds).
namespace strix::serve {

struct SlotDraftGateConfig {
    // Structural ceiling, independent of acceptance sampling and trial arms.
    std::uint32_t busy_lanes = 0U;
    std::uint32_t busy_rows = 0U;
    [[nodiscard]] std::uint32_t limit_rows(std::uint32_t lanes, std::uint32_t anchors,
                                           std::uint32_t budget) const noexcept {
        if (!enabled || !busy_rows || lanes < busy_lanes) return budget;
        return std::min(budget, std::max(anchors, busy_rows));
    }

    bool enabled = false;
    // Minimum decoding lanes in the round before per-slot gating engages.
    std::uint32_t min_lanes = 4U;
    // Initial verified draft rounds each new lane receives to measure its acceptance before gating.
    std::uint32_t warmup_samples = 3U;
    // EWMA smoothing factor once the running-mean ramp (1 / ewma_alpha samples) completes.
    double ewma_alpha = 0.20;
    // Gated rounds before a lane is eligible for a 1-row re-probe (0 disables re-probing).
    std::uint32_t reprobe_interval = 32U;
    // Shortened re-probe interval after a re-probe hit, so prose->code transitions recover quickly.
    std::uint32_t reprobe_hit_interval = 4U;
    // Relative throughput margin above plain required to admit a drafting subset.
    double margin = 0.02;
    // Optional model-geometry prior (used when live measured row costs are unavailable or under exact_schedule).
    // Bandwidth cancels out: every cost is expressed in units of one routed expert across the target's layers.
    std::uint32_t routed_experts = 0U;
    std::uint32_t active_experts = 0U;
    double dense_expert_ratio = 0.0;
    double draft_fixed_expert_ratio = 0.0;
    double draft_slot_expert_ratio = 0.0;
};

struct SlotDraftGateState {
    double ewma = 0.0;
    std::uint32_t observations = 0U;
    std::uint32_t gated_rounds = 0U;
    std::uint32_t next_reprobe = 0U;
    bool last_was_reprobe = false;

    void reset() noexcept { *this = {}; }

    void observe(bool first_hit, const SlotDraftGateConfig& cfg) noexcept {
        const double sample = first_hit ? 1.0 : 0.0;
        const double alpha = std::clamp(cfg.ewma_alpha, 0.01, 1.0);
        const double ramp = std::max(1.0, std::round(1.0 / alpha));
        const double weight = observations == 0U
            ? 1.0
            : std::max(alpha, 1.0 / std::min(static_cast<double>(observations + 1U), ramp));
        ewma = observations == 0U ? sample : ewma + weight * (sample - ewma);
        if (observations < std::numeric_limits<std::uint32_t>::max()) ++observations;
        gated_rounds = 0U;
        next_reprobe = (last_was_reprobe && first_hit && cfg.reprobe_hit_interval != 0U) ? cfg.reprobe_hit_interval : 0U;
        last_was_reprobe = false;
    }

    [[nodiscard]] bool warming_up(const SlotDraftGateConfig& cfg) const noexcept {
        return observations < cfg.warmup_samples;
    }

    [[nodiscard]] bool reprobe_due(const SlotDraftGateConfig& cfg) const noexcept {
        const std::uint32_t interval = next_reprobe != 0U ? next_reprobe : cfg.reprobe_interval;
        return interval != 0U && gated_rounds >= interval;
    }
};

struct SlotDraftGateLiveCost {
    double plain_ms = 0.0;
    double extra_row_ms = -1.0;
    double proposal_ms = -1.0;
};

struct SlotDraftGatePrice {
    double plain_cost = 0.0;
    double extra_row_cost = 0.0;
    double draft_fixed_cost = 0.0;
    double draft_slot_cost = 0.0;

    [[nodiscard]] bool valid() const noexcept {
        return std::isfinite(plain_cost) && plain_cost > 0.0 &&
               std::isfinite(extra_row_cost) && extra_row_cost >= 0.0 &&
               std::isfinite(draft_fixed_cost) && draft_fixed_cost >= 0.0 &&
               std::isfinite(draft_slot_cost) && draft_slot_cost >= 0.0;
    }

    // Marginal acceptance rate required for one extra verify row to beat plain decode.
    [[nodiscard]] double marginal_threshold(std::uint32_t lanes, double margin = 0.0) const noexcept {
        if (!valid() || lanes == 0U) return 1.0;
        const double plain_per_token = plain_cost / static_cast<double>(lanes);
        const double marginal = extra_row_cost + draft_slot_cost;
        return std::clamp((marginal / plain_per_token) * (1.0 + std::max(0.0, margin)), 0.0, 1.0);
    }
};

struct SlotDraftGateResult {
    std::uint32_t admitted = 0U;
    std::uint32_t gated = 0U;
    std::uint32_t reprobes = 0U;
    std::uint32_t warmup = 0U;
};

[[nodiscard]] inline SlotDraftGatePrice resolve_slot_draft_gate_price(
    const SlotDraftGateConfig& cfg, std::uint32_t lanes, const CycleCost& prior,
    const SlotDraftGateLiveCost& live, bool use_measured) noexcept {
    SlotDraftGatePrice price;
    if (lanes == 0U) return price;
    if (use_measured && live.plain_ms > 0.0 && live.extra_row_ms >= 0.0 &&
        std::isfinite(live.plain_ms) && std::isfinite(live.extra_row_ms)) {
        price.plain_cost = live.plain_ms;
        price.extra_row_cost = live.extra_row_ms;
        price.draft_fixed_cost = (live.proposal_ms > 0.0 && std::isfinite(live.proposal_ms)) ? live.proposal_ms : 0.0;
        price.draft_slot_cost = 0.0;
        return price;
    }
    if (cfg.routed_experts != 0U && cfg.active_experts != 0U && cfg.active_experts < cfg.routed_experts) {
        const double p_miss = 1.0 - static_cast<double>(cfg.active_experts) / static_cast<double>(cfg.routed_experts);
        const double miss_pow = std::pow(p_miss, static_cast<double>(lanes));
        const double touched = static_cast<double>(cfg.routed_experts) * (1.0 - miss_pow);
        const double delta_touched = static_cast<double>(cfg.active_experts) * miss_pow;
        price.plain_cost = std::max(0.0, cfg.dense_expert_ratio) + touched;
        price.extra_row_cost = delta_touched;
        price.draft_fixed_cost = std::max(0.0, cfg.draft_fixed_expert_ratio);
        price.draft_slot_cost = std::max(0.0, cfg.draft_slot_expert_ratio);
        return price;
    }
    price.plain_cost = prior.fixed_ms + (prior.row_ms + prior.lane_ms) * static_cast<double>(lanes);
    price.extra_row_cost = std::max(0.0, prior.row_ms + prior.draft_row_ms);
    price.draft_fixed_cost = std::max(0.0, prior.draft_fixed_ms);
    price.draft_slot_cost = 0.0;
    return price;
}

class SlotDraftGate {
public:
    // Gates rooms[k] to 0 for settled lanes whose acceptance does not improve expected tokens per unit cost.
    // Marks at most one due gated lane per round in `reprobes` (set to 1) so burst cohorts never spike together.
    SlotDraftGateResult apply(const SlotDraftGateConfig& cfg, std::uint32_t lanes,
                              std::span<std::uint32_t> rooms, std::span<SlotDraftGateState* const> states,
                              const SlotDraftGatePrice& price, std::span<std::uint8_t> reprobes) {
        SlotDraftGateResult result;
        const std::size_t n = rooms.size();
        if (reprobes.size() == n) std::fill(reprobes.begin(), reprobes.end(), std::uint8_t{0U});
        if (!cfg.enabled || lanes < cfg.min_lanes || n == 0U || states.size() != n || !price.valid()) return result;

        settled_.clear();
        for (std::size_t k = 0U; k < n; ++k) {
            if (rooms[k] == 0U || states[k] == nullptr) continue;
            auto& st = *states[k];
            if (st.warming_up(cfg)) {
                st.last_was_reprobe = false;
                ++result.warmup;
                continue;
            }
            settled_.push_back({k, st.ewma});
        }
        if (settled_.empty()) return result;

        std::sort(settled_.begin(), settled_.end(), [](const Entry& a, const Entry& b) {
            return a.ewma != b.ewma ? a.ewma > b.ewma : a.index < b.index;
        });

        const double plain_rate = static_cast<double>(lanes) / price.plain_cost;
        const double required_rate = plain_rate * (1.0 + std::max(0.0, cfg.margin));
        const double marginal_row = price.extra_row_cost + price.draft_slot_cost;
        double best_rate = required_rate;
        std::size_t best_m = 0U;
        double acc_sum = 0.0;
        for (std::size_t m = 1U; m <= settled_.size(); ++m) {
            acc_sum += settled_[m - 1U].ewma;
            const double tokens = static_cast<double>(lanes) + acc_sum;
            const double cost = price.plain_cost + price.draft_fixed_cost + static_cast<double>(m) * marginal_row;
            if (!(cost > 0.0)) continue;
            const double rate = tokens / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_m = m;
            }
        }

        // Admitted top-best_m lanes keep their draft rooms.
        for (std::size_t i = 0U; i < best_m; ++i) {
            auto& st = *states[settled_[i].index];
            st.gated_rounds = 0U;
            st.last_was_reprobe = false;
            ++result.admitted;
        }

        // Among rejected settled lanes, pick at most one due re-probe (longest-gated first).
        std::size_t reprobe_pick = n;
        std::uint32_t longest_wait = 0U;
        for (std::size_t i = best_m; i < settled_.size(); ++i) {
            const std::size_t k = settled_[i].index;
            const auto& st = *states[k];
            if (!st.reprobe_due(cfg)) continue;
            if (reprobe_pick == n || st.gated_rounds > longest_wait ||
                (st.gated_rounds == longest_wait && k < reprobe_pick)) {
                reprobe_pick = k;
                longest_wait = st.gated_rounds;
            }
        }

        for (std::size_t i = best_m; i < settled_.size(); ++i) {
            const std::size_t k = settled_[i].index;
            auto& st = *states[k];
            if (k == reprobe_pick) {
                rooms[k] = 1U;
                st.gated_rounds = 0U;
                st.last_was_reprobe = true;
                if (reprobes.size() == n) reprobes[k] = 1U;
                ++result.reprobes;
            } else {
                rooms[k] = 0U;
                if (st.gated_rounds < std::numeric_limits<std::uint32_t>::max()) ++st.gated_rounds;
                st.last_was_reprobe = false;
                ++result.gated;
            }
        }
        return result;
    }

private:
    struct Entry {
        std::size_t index = 0U;
        double ewma = 0.0;
    };
    std::vector<Entry> settled_;
};

}  // namespace strix::serve
