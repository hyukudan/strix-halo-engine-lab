#pragma once

#include "strix/serve/row_budget.hpp"
#include "strix/spec/expert_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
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

enum class SlotDraftSource : std::uint8_t {
    device_draft = 0U,
    lookup = 1U,
};

struct SlotDraftSourceStats {
    double ewma = 0.0;
    std::uint32_t observations = 0U;
    // Optional EcoSpec/Cascade expected accepted draft prefix length (tokens/round).
    // Active once `prefix_observations >= max(1, cfg.warmup_samples)`; until then callers
    // fall back to legacy 1-token acceptance credit (`ewma`).
    double expected_prefix_tokens = 0.0;
    std::uint32_t prefix_observations = 0U;

    void observe(bool first_hit, double ewma_alpha) noexcept {
        const double sample = first_hit ? 1.0 : 0.0;
        const double alpha = std::clamp(ewma_alpha, 0.01, 1.0);
        const double ramp = std::max(1.0, std::round(1.0 / alpha));
        const double obs_next = static_cast<double>(observations) + 1.0;
        const double weight = observations == 0U ? 1.0 : std::max(alpha, 1.0 / std::min(obs_next, ramp));
        ewma = observations == 0U ? sample : ewma + weight * (sample - ewma);
        if (observations < std::numeric_limits<std::uint32_t>::max()) ++observations;
    }

    // Updates the expected accepted draft prefix length EWMA.
    // Non-finite samples (NaN/Inf) are ignored; negative finite samples clamp to 0.0.
    // Callers should skip row-truncated re-probe samples so estimates stay unbiased.
    void observe_prefix(double accepted_tokens, double ewma_alpha) noexcept {
        if (!std::isfinite(accepted_tokens)) return;
        const double sample = accepted_tokens > 0.0 ? accepted_tokens : 0.0;
        const double alpha = std::isfinite(ewma_alpha) ? std::clamp(ewma_alpha, 0.01, 1.0) : 0.20;
        const double ramp = std::max(1.0, std::round(1.0 / alpha));
        const double obs_next = static_cast<double>(prefix_observations) + 1.0;
        const double weight = prefix_observations == 0U ? 1.0 : std::max(alpha, 1.0 / std::min(obs_next, ramp));
        expected_prefix_tokens =
            prefix_observations == 0U ? sample : expected_prefix_tokens + weight * (sample - expected_prefix_tokens);
        if (prefix_observations < std::numeric_limits<std::uint32_t>::max()) ++prefix_observations;
    }

    [[nodiscard]] bool has_prefix_estimate(std::uint32_t warmup_samples) const noexcept {
        return prefix_observations >= std::max<std::uint32_t>(1U, warmup_samples);
    }

    // Updates expected_prefix_tokens with depth-aware censoring handling.
    // Skips non-finite samples and depth == 0 (returning false).
    // For right-censored samples (accepted_tokens >= depth), records
    // max(expected_prefix_tokens, depth) as a lower bound so high-acceptance
    // lanes do not suffer downward survivor bias. Callers should still skip
    // 1-row re-probe hits so they do not pull down prefix estimates.
    bool observe_prefix_with_depth(double accepted_tokens, std::uint32_t depth, double ewma_alpha) noexcept {
        if (depth == 0U || !std::isfinite(accepted_tokens)) return false;
        const double floor_est = std::isfinite(expected_prefix_tokens) ? expected_prefix_tokens : 0.0;
        const double sample = accepted_tokens >= static_cast<double>(depth)
            ? std::max(floor_est, static_cast<double>(depth))
            : accepted_tokens;
        observe_prefix(sample, ewma_alpha);
        return true;
    }

    void reset_prefix() noexcept {
        expected_prefix_tokens = 0.0;
        prefix_observations = 0U;
    }
};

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
    // Track separate acceptance EWMAs for zero-cost lookup/copy drafts vs paid device drafts (DSpark/MTP)
    // and charge zero draft cost when scoring lookup drafts. Default false preserves legacy single-EWMA behavior.
    bool source_aware = false;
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
    // Charge price.verify_fixed_cost once per round when any lane drafts (rectangular verify).
    // When a warm-up lane is already drafting, treat the fixed round cost as already paid.
    // Default false preserves per-row pricing for existing callers.
    bool rectangular_verify = false;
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
    double expected_prefix_tokens = 0.0;
    std::uint32_t prefix_observations = 0U;
    std::uint32_t gated_rounds = 0U;
    std::uint32_t next_reprobe = 0U;
    bool last_was_reprobe = false;
    SlotDraftSourceStats lookup{};
    SlotDraftSourceStats device_draft{};

    void reset() noexcept { *this = {}; }

    [[nodiscard]] SlotDraftSourceStats& source_stats(SlotDraftSource src) noexcept {
        return src == SlotDraftSource::lookup ? lookup : device_draft;
    }

    [[nodiscard]] const SlotDraftSourceStats& source_stats(SlotDraftSource src) const noexcept {
        return src == SlotDraftSource::lookup ? lookup : device_draft;
    }

    [[nodiscard]] double ewma_for(SlotDraftSource src, const SlotDraftGateConfig& cfg) const noexcept {
        return cfg.source_aware ? source_stats(src).ewma : ewma;
    }

    [[nodiscard]] bool has_prefix_estimate(const SlotDraftGateConfig& cfg) const noexcept {
        return prefix_observations >= std::max<std::uint32_t>(1U, cfg.warmup_samples);
    }

    [[nodiscard]] bool has_prefix_estimate(SlotDraftSource src, const SlotDraftGateConfig& cfg) const noexcept {
        return cfg.source_aware ? source_stats(src).has_prefix_estimate(cfg.warmup_samples)
                                : has_prefix_estimate(cfg);
    }

    [[nodiscard]] double expected_tokens(const SlotDraftGateConfig& cfg) const noexcept {
        if (has_prefix_estimate(cfg)) {
            return (std::isfinite(expected_prefix_tokens) && expected_prefix_tokens > 0.0)
                ? expected_prefix_tokens
                : 0.0;
        }
        return (std::isfinite(ewma) && ewma >= 0.0) ? ewma : 0.0;
    }

    [[nodiscard]] double expected_tokens_for(SlotDraftSource src, const SlotDraftGateConfig& cfg) const noexcept {
        if (!cfg.source_aware) return expected_tokens(cfg);
        const auto& s = source_stats(src);
        if (s.has_prefix_estimate(cfg.warmup_samples)) {
            return (std::isfinite(s.expected_prefix_tokens) && s.expected_prefix_tokens > 0.0)
                ? s.expected_prefix_tokens
                : 0.0;
        }
        return (std::isfinite(s.ewma) && s.ewma >= 0.0) ? s.ewma : 0.0;
    }

    // Updates the expected accepted draft prefix length EWMA.
    // Non-finite samples (NaN/Inf) are ignored; negative finite samples clamp to 0.0.
    // Callers should skip row-truncated re-probe samples so estimates stay unbiased.
    void observe_prefix(double accepted_tokens, const SlotDraftGateConfig& cfg) noexcept {
        if (!std::isfinite(accepted_tokens)) return;
        const double sample = accepted_tokens > 0.0 ? accepted_tokens : 0.0;
        const double alpha = std::isfinite(cfg.ewma_alpha) ? std::clamp(cfg.ewma_alpha, 0.01, 1.0) : 0.20;
        const double ramp = std::max(1.0, std::round(1.0 / alpha));
        const double obs_next = static_cast<double>(prefix_observations) + 1.0;
        const double weight = prefix_observations == 0U ? 1.0 : std::max(alpha, 1.0 / std::min(obs_next, ramp));
        expected_prefix_tokens =
            prefix_observations == 0U ? sample : expected_prefix_tokens + weight * (sample - expected_prefix_tokens);
        if (prefix_observations < std::numeric_limits<std::uint32_t>::max()) ++prefix_observations;
    }

    void observe_prefix(double accepted_tokens, const SlotDraftGateConfig& cfg, SlotDraftSource src) noexcept {
        if (!cfg.source_aware) {
            observe_prefix(accepted_tokens, cfg);
            return;
        }
        source_stats(src).observe_prefix(accepted_tokens, cfg.ewma_alpha);
    }

    // Updates expected_prefix_tokens with depth-aware censoring handling.
    // Skips non-finite samples and depth == 0 (returning false).
    // For right-censored samples (accepted_tokens >= depth), records
    // max(expected_prefix_tokens, depth) as a lower bound so high-acceptance
    // lanes do not suffer downward survivor bias. Callers should still skip
    // 1-row re-probe hits so they do not pull down prefix estimates.
    bool observe_prefix_with_depth(double accepted_tokens, std::uint32_t depth,
                                   const SlotDraftGateConfig& cfg) noexcept {
        if (depth == 0U || !std::isfinite(accepted_tokens)) return false;
        const double floor_est = std::isfinite(expected_prefix_tokens) ? expected_prefix_tokens : 0.0;
        const double sample = accepted_tokens >= static_cast<double>(depth)
            ? std::max(floor_est, static_cast<double>(depth))
            : accepted_tokens;
        observe_prefix(sample, cfg);
        return true;
    }

    bool observe_prefix_with_depth(double accepted_tokens, std::uint32_t depth, const SlotDraftGateConfig& cfg,
                                   SlotDraftSource src) noexcept {
        if (!cfg.source_aware) return observe_prefix_with_depth(accepted_tokens, depth, cfg);
        return source_stats(src).observe_prefix_with_depth(accepted_tokens, depth, cfg.ewma_alpha);
    }

    void reset_prefix() noexcept {
        expected_prefix_tokens = 0.0;
        prefix_observations = 0U;
    }

    void reset_prefix(SlotDraftSource src) noexcept {
        source_stats(src).reset_prefix();
    }

    void observe(bool first_hit, const SlotDraftGateConfig& cfg) noexcept {
        const double sample = first_hit ? 1.0 : 0.0;
        const double alpha = std::clamp(cfg.ewma_alpha, 0.01, 1.0);
        const double ramp = std::max(1.0, std::round(1.0 / alpha));
        const double obs_next = static_cast<double>(observations) + 1.0;
        const double weight = observations == 0U ? 1.0 : std::max(alpha, 1.0 / std::min(obs_next, ramp));
        ewma = observations == 0U ? sample : ewma + weight * (sample - ewma);
        if (observations < std::numeric_limits<std::uint32_t>::max()) ++observations;
        gated_rounds = 0U;
        if (last_was_reprobe && first_hit) {
            reset_prefix();
            next_reprobe = cfg.reprobe_hit_interval;
        } else {
            next_reprobe = 0U;
        }
        last_was_reprobe = false;
    }

    void observe(bool first_hit, const SlotDraftGateConfig& cfg, SlotDraftSource src) noexcept {
        if (!cfg.source_aware) {
            observe(first_hit, cfg);
            return;
        }
        source_stats(src).observe(first_hit, cfg.ewma_alpha);
        gated_rounds = 0U;
        if (last_was_reprobe && first_hit) {
            source_stats(src).reset_prefix();
            next_reprobe = cfg.reprobe_hit_interval;
        } else {
            next_reprobe = 0U;
        }
        last_was_reprobe = false;
    }

    [[nodiscard]] bool warming_up(const SlotDraftGateConfig& cfg) const noexcept {
        return observations < cfg.warmup_samples;
    }

    [[nodiscard]] bool warming_up(const SlotDraftGateConfig& cfg, SlotDraftSource src) const noexcept {
        return cfg.source_aware ? source_stats(src).observations < cfg.warmup_samples : warming_up(cfg);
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
    double verify_fixed_cost = 0.0;

    [[nodiscard]] bool valid() const noexcept {
        return std::isfinite(plain_cost) && plain_cost > 0.0 &&
               std::isfinite(extra_row_cost) && extra_row_cost >= 0.0 &&
               std::isfinite(draft_fixed_cost) && draft_fixed_cost >= 0.0 &&
               std::isfinite(draft_slot_cost) && draft_slot_cost >= 0.0 &&
               std::isfinite(verify_fixed_cost) && verify_fixed_cost >= 0.0;
    }

    // Marginal row cost for one extra verify row from `src`. Lookup/copy drafts charge zero draft cost.
    [[nodiscard]] double marginal_row_cost(SlotDraftSource src) const noexcept {
        return src == SlotDraftSource::lookup ? extra_row_cost : extra_row_cost + draft_slot_cost;
    }

    // Fixed draft invocation cost for `src`. Lookup/copy drafts charge zero fixed draft cost.
    [[nodiscard]] double fixed_draft_cost(SlotDraftSource src) const noexcept {
        return src == SlotDraftSource::lookup ? 0.0 : draft_fixed_cost;
    }

    // Marginal acceptance rate required for one extra verify row from `src` to beat plain decode.
    [[nodiscard]] double marginal_threshold(std::uint32_t lanes, double margin,
                                              SlotDraftSource src) const noexcept {
        if (!valid() || lanes == 0U) return 1.0;
        const double plain_per_token = plain_cost / static_cast<double>(lanes);
        const double marginal = marginal_row_cost(src);
        return std::clamp((marginal / plain_per_token) * (1.0 + std::max(0.0, margin)), 0.0, 1.0);
    }

    // Marginal acceptance rate required for one extra verify row to beat plain decode.
    [[nodiscard]] double marginal_threshold(std::uint32_t lanes, double margin = 0.0) const noexcept {
        return marginal_threshold(lanes, margin, SlotDraftSource::device_draft);
    }

    // EcoSpec/Cascade speculation utility: expected accepted tokens per unit marginal row cost.
    // Returns +inf when expected_accepted_tokens > 0 and marginal_row_cost == 0, or 0 for invalid inputs.
    [[nodiscard]] double speculation_utility(double expected_accepted_tokens,
                                             SlotDraftSource src) const noexcept {
        if (!valid() || !std::isfinite(expected_accepted_tokens) || expected_accepted_tokens <= 0.0) return 0.0;
        const double marginal = marginal_row_cost(src);
        if (!std::isfinite(marginal) || marginal < 0.0) return 0.0;
        if (marginal == 0.0) return std::numeric_limits<double>::infinity();
        return expected_accepted_tokens / marginal;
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
        const double miss_pow = spec::ExpertWindow{cfg.routed_experts, cfg.active_experts}.missed(lanes);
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
    // Note: admitted prefix lanes have rooms[k] clamped to planned_rows = ceil(expected_prefix_tokens) to keep
    // cost/credit consistent. Callers feeding verified draft lengths back should use observe_prefix_with_depth()
    // (which floors right-censored samples at max(expected_prefix_tokens, depth) instead of dropping them)
    // and skip 1-row re-probe hits, or explore planned_rows + 1 to avoid downward bias.
    SlotDraftGateResult apply(const SlotDraftGateConfig& cfg, std::uint32_t lanes,
                              std::span<std::uint32_t> rooms, std::span<SlotDraftGateState* const> states,
                              const SlotDraftGatePrice& price, std::span<std::uint8_t> reprobes) {
        return apply(cfg, lanes, rooms, states, price, reprobes, {});
    }

    SlotDraftGateResult apply(const SlotDraftGateConfig& cfg, std::uint32_t lanes,
                              std::span<std::uint32_t> rooms, std::span<SlotDraftGateState* const> states,
                              const SlotDraftGatePrice& price, std::span<std::uint8_t> reprobes,
                              std::span<const SlotDraftSource> sources) {
        SlotDraftGateResult result;
        const std::size_t n = rooms.size();
        if (reprobes.size() == n) std::fill(reprobes.begin(), reprobes.end(), std::uint8_t{0U});
        if (!cfg.enabled || lanes < cfg.min_lanes || n == 0U || states.size() != n || !price.valid()) return result;

        if (cfg.source_aware && sources.size() != n) {
            throw std::invalid_argument("SlotDraftGate::apply: source_aware requires sources.size() == rooms.size()");
        }
        const double plain_rate = static_cast<double>(lanes) / price.plain_cost;
        if (!std::isfinite(plain_rate)) return result;
        // +Inf margin gates all settled lanes; NaN fails closed (gates all);
        // huge finite margins that overflow required_rate also gate all (matching +Inf);
        // -Inf is consistent with negative finite margins (clamped to 0.0).
        const double raw_required_rate = (std::isnan(cfg.margin) ||
                                          (std::isinf(cfg.margin) && cfg.margin > 0.0))
            ? std::numeric_limits<double>::infinity()
            : plain_rate * (1.0 + std::max(0.0, cfg.margin));
        const bool gate_all = !std::isfinite(raw_required_rate);
        const double required_rate = gate_all ? std::numeric_limits<double>::infinity() : raw_required_rate;

        if (!cfg.source_aware) {
            settled_.clear();
            bool has_multi_row = false;
            for (std::size_t k = 0U; k < n; ++k) {
                if (rooms[k] == 0U || states[k] == nullptr) continue;
                auto& st = *states[k];
                if (st.warming_up(cfg)) {
                    st.last_was_reprobe = false;
                    ++result.warmup;
                    continue;
                }
                const bool use_prefix = st.has_prefix_estimate(cfg);
                const double raw_credit = st.expected_tokens(cfg);
                const std::uint32_t planned_rows = plan_rows(use_prefix, raw_credit, rooms[k]);
                const double credit = use_prefix
                    ? std::min(raw_credit, static_cast<double>(planned_rows))
                    : raw_credit;
                if (planned_rows > 1U) has_multi_row = true;
                settled_.push_back({k, credit, planned_rows, use_prefix});
            }
            if (settled_.empty()) return result;

            const double marginal_row = price.extra_row_cost + price.draft_slot_cost;
            const bool round_paid = cfg.rectangular_verify && result.warmup > 0U;
            const double round_verify_fixed =
                (cfg.rectangular_verify && !round_paid) ? price.verify_fixed_cost : 0.0;
            const double round_draft_fixed = round_paid ? 0.0 : price.draft_fixed_cost;
            if (!has_multi_row) {
                std::sort(settled_.begin(), settled_.end(), [](const Entry& a, const Entry& b) {
                    return a.credit != b.credit ? a.credit > b.credit : a.index < b.index;
                });

                double best_rate = required_rate;
                std::size_t best_m = 0U;
                double acc_sum = 0.0;
                for (std::size_t m = 1U; m <= settled_.size(); ++m) {
                    acc_sum += settled_[m - 1U].credit;
                    const double tokens = static_cast<double>(lanes) + acc_sum;
                    const double cost = price.plain_cost + round_verify_fixed + round_draft_fixed +
                                        static_cast<double>(m) * marginal_row;
                    if (!(cost > 0.0) || !std::isfinite(cost) || !std::isfinite(tokens)) continue;
                    const double rate = tokens / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_m = m;
                    }
                }
                selected_mask_.assign(n, std::uint8_t{0U});
                for (std::size_t i = 0U; i < best_m; ++i) selected_mask_[settled_[i].index] = 1U;
            } else {
                selected_mask_.assign(n, std::uint8_t{0U});
                double best_rate = required_rate;
                if (!gate_all) {
                    solve_dinkelbach(lanes, price.plain_cost, round_verify_fixed + round_draft_fixed, marginal_row,
                                     settled_, best_rate, selected_mask_);
                }
            }

            // Admitted lanes keep their draft rooms (prefix lanes clamped to planned_rows).
            for (const Entry& e : settled_) {
                if (selected_mask_[e.index] == 0U) continue;
                auto& st = *states[e.index];
                if (e.use_prefix) rooms[e.index] = std::min(rooms[e.index], e.planned_rows);
                st.gated_rounds = 0U;
                st.last_was_reprobe = false;
                ++result.admitted;
            }

            // Among rejected settled lanes, pick at most one due re-probe (longest-gated first).
            std::size_t reprobe_pick = n;
            std::uint32_t longest_wait = 0U;
            for (const Entry& e : settled_) {
                if (selected_mask_[e.index] != 0U) continue;
                const auto& st = *states[e.index];
                if (!st.reprobe_due(cfg)) continue;
                if (reprobe_pick == n || st.gated_rounds > longest_wait ||
                    (st.gated_rounds == longest_wait && e.index < reprobe_pick)) {
                    reprobe_pick = e.index;
                    longest_wait = st.gated_rounds;
                }
            }

            for (const Entry& e : settled_) {
                if (selected_mask_[e.index] != 0U) continue;
                auto& st = *states[e.index];
                if (e.index == reprobe_pick) {
                    rooms[e.index] = 1U;
                    st.gated_rounds = 0U;
                    st.last_was_reprobe = true;
                    if (reprobes.size() == n) reprobes[e.index] = 1U;
                    ++result.reprobes;
                } else {
                    rooms[e.index] = 0U;
                    if (st.gated_rounds < std::numeric_limits<std::uint32_t>::max()) ++st.gated_rounds;
                    st.last_was_reprobe = false;
                    ++result.gated;
                }
            }
            return result;
        }

        // Source-aware path: separate acceptance EWMAs and zero draft cost for lookup/copy drafts.
        lookup_settled_.clear();
        device_settled_.clear();
        bool has_multi_row = false;
        bool device_warmup = false;
        for (std::size_t k = 0U; k < n; ++k) {
            if (rooms[k] == 0U || states[k] == nullptr) continue;
            auto& st = *states[k];
            const SlotDraftSource src = sources[k];
            if (st.warming_up(cfg, src)) {
                st.last_was_reprobe = false;
                ++result.warmup;
                if (src == SlotDraftSource::device_draft) device_warmup = true;
                continue;
            }
            const bool use_prefix = st.has_prefix_estimate(src, cfg);
            const double raw_credit = st.expected_tokens_for(src, cfg);
            const std::uint32_t planned_rows = plan_rows(use_prefix, raw_credit, rooms[k]);
            const double credit = use_prefix
                ? std::min(raw_credit, static_cast<double>(planned_rows))
                : raw_credit;
            if (planned_rows > 1U) has_multi_row = true;
            const Entry e{k, credit, planned_rows, use_prefix};
            if (src == SlotDraftSource::lookup) lookup_settled_.push_back(e);
            else device_settled_.push_back(e);
        }
        if (lookup_settled_.empty() && device_settled_.empty()) return result;

        const double lookup_row = price.marginal_row_cost(SlotDraftSource::lookup);
        const double device_row = price.marginal_row_cost(SlotDraftSource::device_draft);
        const bool verify_paid = cfg.rectangular_verify && result.warmup > 0U;
        const double round_verify_fixed =
            (cfg.rectangular_verify && !verify_paid) ? price.verify_fixed_cost : 0.0;
        const bool device_fixed_paid = cfg.rectangular_verify && device_warmup;
        const double device_fixed =
            device_fixed_paid ? 0.0 : price.fixed_draft_cost(SlotDraftSource::device_draft);

        selected_mask_.assign(n, std::uint8_t{0U});
        if (!has_multi_row) {
            const auto by_credit_desc = [](const Entry& a, const Entry& b) {
                return a.credit != b.credit ? a.credit > b.credit : a.index < b.index;
            };
            std::sort(lookup_settled_.begin(), lookup_settled_.end(), by_credit_desc);
            std::sort(device_settled_.begin(), device_settled_.end(), by_credit_desc);

            double best_rate = required_rate;
            std::size_t best_ml = 0U;
            std::size_t best_md = 0U;
            double acc_l = 0.0;
            for (std::size_t ml = 0U; ml <= lookup_settled_.size(); ++ml) {
                if (ml > 0U) acc_l += lookup_settled_[ml - 1U].credit;
                const double base_tokens = static_cast<double>(lanes) + acc_l;
                const double base_cost = price.plain_cost + static_cast<double>(ml) * lookup_row;
                if (ml > 0U) {
                    const double lookup_cost = base_cost + round_verify_fixed;
                    if (lookup_cost > 0.0 && std::isfinite(lookup_cost) && std::isfinite(base_tokens)) {
                        const double rate = base_tokens / lookup_cost;
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_ml = ml;
                            best_md = 0U;
                        }
                    }
                }
                double acc_d = 0.0;
                for (std::size_t md = 1U; md <= device_settled_.size(); ++md) {
                    acc_d += device_settled_[md - 1U].credit;
                    const double tokens = base_tokens + acc_d;
                    const double cost = base_cost + round_verify_fixed + device_fixed +
                                        static_cast<double>(md) * device_row;
                    if (!(cost > 0.0) || !std::isfinite(cost) || !std::isfinite(tokens)) continue;
                    const double rate = tokens / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_ml = ml;
                        best_md = md;
                    }
                }
            }
            for (std::size_t i = 0U; i < best_ml; ++i) selected_mask_[lookup_settled_[i].index] = 1U;
            for (std::size_t i = 0U; i < best_md; ++i) selected_mask_[device_settled_[i].index] = 1U;
        } else if (!gate_all) {
            double best_rate = required_rate;
            // 1. Lookup-only regime (zero fixed draft cost; pays round_verify_fixed when rectangular_verify is set).
            solve_dinkelbach_source(lanes, price.plain_cost, round_verify_fixed, lookup_row, device_row,
                                    lookup_settled_, {}, false, best_rate, selected_mask_);
            // 2. Lookup + device_draft regime (pays round_verify_fixed + device_fixed if any device lane is admitted).
            if (!device_settled_.empty()) {
                solve_dinkelbach_source(lanes, price.plain_cost, round_verify_fixed + device_fixed,
                                        lookup_row, device_row,
                                        lookup_settled_, device_settled_, true, best_rate, selected_mask_);
            }
        }

        const auto admit = [&](const Entry& e) {
            auto& st = *states[e.index];
            if (e.use_prefix) rooms[e.index] = std::min(rooms[e.index], e.planned_rows);
            st.gated_rounds = 0U;
            st.last_was_reprobe = false;
            ++result.admitted;
        };
        for (const Entry& e : lookup_settled_) {
            if (selected_mask_[e.index] != 0U) admit(e);
        }
        for (const Entry& e : device_settled_) {
            if (selected_mask_[e.index] != 0U) admit(e);
        }

        std::size_t reprobe_pick = n;
        std::uint32_t longest_wait = 0U;
        const auto consider_reprobe = [&](std::size_t k) {
            const auto& st = *states[k];
            if (!st.reprobe_due(cfg)) return;
            if (reprobe_pick == n || st.gated_rounds > longest_wait ||
                (st.gated_rounds == longest_wait && k < reprobe_pick)) {
                reprobe_pick = k;
                longest_wait = st.gated_rounds;
            }
        };
        for (const Entry& e : lookup_settled_) {
            if (selected_mask_[e.index] == 0U) consider_reprobe(e.index);
        }
        for (const Entry& e : device_settled_) {
            if (selected_mask_[e.index] == 0U) consider_reprobe(e.index);
        }

        const auto finalize_rejected = [&](std::size_t k) {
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
        };
        for (const Entry& e : lookup_settled_) {
            if (selected_mask_[e.index] == 0U) finalize_rejected(e.index);
        }
        for (const Entry& e : device_settled_) {
            if (selected_mask_[e.index] == 0U) finalize_rejected(e.index);
        }
        return result;
    }

private:
    struct Entry {
        std::size_t index = 0U;
        double credit = 0.0;
        std::uint32_t planned_rows = 1U;
        bool use_prefix = false;
    };

    [[nodiscard]] static std::uint32_t plan_rows(bool use_prefix, double raw_credit, std::uint32_t room) noexcept {
        if (!use_prefix || room <= 1U) return 1U;
        if (!std::isfinite(raw_credit) || raw_credit <= 1.0) return 1U;
        const double capped = std::min(std::ceil(raw_credit), static_cast<double>(room));
        return static_cast<std::uint32_t>(std::max(1.0, capped));
    }

    static void solve_dinkelbach(std::uint32_t lanes, double plain_cost, double fixed_cost, double marginal_row,
                                 const std::vector<Entry>& entries,
                                 double& best_rate, std::vector<std::uint8_t>& best_mask) noexcept {
        double lambda = best_rate;
        for (int iter = 0; iter < 64; ++iter) {
            double tokens = static_cast<double>(lanes);
            double cost = plain_cost + fixed_cost;
            std::size_t picked = 0U;
            for (const Entry& e : entries) {
                const double row_cost = static_cast<double>(e.planned_rows) * marginal_row;
                if (e.credit - lambda * row_cost > 0.0) {
                    tokens += e.credit;
                    cost += row_cost;
                    ++picked;
                }
            }
            if (picked == 0U || !(cost > 0.0) || !std::isfinite(cost) || !std::isfinite(tokens)) break;
            const double rate = tokens / cost;
            if (!(rate > best_rate)) break;
            best_rate = rate;
            std::fill(best_mask.begin(), best_mask.end(), std::uint8_t{0U});
            for (const Entry& e : entries) {
                const double row_cost = static_cast<double>(e.planned_rows) * marginal_row;
                if (e.credit - lambda * row_cost > 0.0) best_mask[e.index] = 1U;
            }
            lambda = rate;
        }
    }

    static void solve_dinkelbach_source(std::uint32_t lanes, double plain_cost, double fixed_cost,
                                        double lookup_row, double device_row,
                                        const std::vector<Entry>& lookups, const std::vector<Entry>& devices,
                                        bool require_device, double& best_rate,
                                        std::vector<std::uint8_t>& best_mask) noexcept {
        double lambda = best_rate;
        for (int iter = 0; iter < 64; ++iter) {
            double tokens = static_cast<double>(lanes);
            double cost = plain_cost + fixed_cost;
            std::size_t picked_l = 0U;
            std::size_t picked_d = 0U;
            for (const Entry& e : lookups) {
                const double row_cost = static_cast<double>(e.planned_rows) * lookup_row;
                if (e.credit - lambda * row_cost > 0.0) {
                    tokens += e.credit;
                    cost += row_cost;
                    ++picked_l;
                }
            }
            if (require_device) {
                for (const Entry& e : devices) {
                    const double row_cost = static_cast<double>(e.planned_rows) * device_row;
                    if (e.credit - lambda * row_cost > 0.0) {
                        tokens += e.credit;
                        cost += row_cost;
                        ++picked_d;
                    }
                }
                if (picked_d == 0U) break;
            } else if (picked_l == 0U) {
                break;
            }
            if (!(cost > 0.0) || !std::isfinite(cost) || !std::isfinite(tokens)) break;
            const double rate = tokens / cost;
            if (!(rate > best_rate)) break;
            best_rate = rate;
            std::fill(best_mask.begin(), best_mask.end(), std::uint8_t{0U});
            for (const Entry& e : lookups) {
                const double row_cost = static_cast<double>(e.planned_rows) * lookup_row;
                if (e.credit - lambda * row_cost > 0.0) best_mask[e.index] = 1U;
            }
            if (require_device) {
                for (const Entry& e : devices) {
                    const double row_cost = static_cast<double>(e.planned_rows) * device_row;
                    if (e.credit - lambda * row_cost > 0.0) best_mask[e.index] = 1U;
                }
            }
            lambda = rate;
        }
    }

    std::vector<Entry> settled_;
    std::vector<Entry> lookup_settled_;
    std::vector<Entry> device_settled_;
    std::vector<std::uint8_t> selected_mask_;
};

}  // namespace strix::serve
