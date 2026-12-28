#pragma once

#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/spec/arm_selector.hpp"
#include "strix/spec/cost/miss_budget_controller.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace strix::minimax::serve {

// Opt-in shared speculation controls for MiniMax-M3.1 Flash.
// Every switch defaults OFF so incumbent serving and CLI behavior is unchanged.
struct SpecControlsConfig {
    bool suffix_tail = false;
    bool miss_budget = false;
    bool arm_selector = false;
    unsigned max_total_rows = static_cast<unsigned>(model_data::minimax_m3_1_flash::drafter::block) + 1U;
    unsigned top_k = 1U;
    unsigned route_budget = 0U;
    unsigned min_match = 4U;
    unsigned wide_match = 8U;
    unsigned max_tail = spec::kSamMaxDraft;
    double survival = 1.0;
    double expected = 1.0;
    double prior = 1.0;
};

// Host-side owner tying together the shared WP-5 suffix-tail extension,
// cache-miss row budgeting, and ArmSelector configuration for MiniMax-M3.1.
class SpecControls {
public:
    explicit SpecControls(SpecControlsConfig config = {}) : cfg_(config) {}

    [[nodiscard]] const SpecControlsConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] bool suffix_tail_enabled() const noexcept { return cfg_.suffix_tail; }
    [[nodiscard]] bool miss_budget_enabled() const noexcept { return cfg_.miss_budget; }
    [[nodiscard]] bool arm_selector_enabled() const noexcept { return cfg_.arm_selector; }

    void seed_history(std::span<const std::uint32_t> tokens) {
        if (!cfg_.suffix_tail) return;
        sam_.emplace(tokens);
    }

    void commit_history(std::span<const std::uint32_t> tokens) {
        if (!cfg_.suffix_tail) return;
        if (!sam_) sam_.emplace(tokens);
        else sam_->commit(tokens);
    }

    [[nodiscard]] unsigned row_limit(unsigned room) const noexcept {
        return cfg_.miss_budget ? miss_budget_.limit(room) : room;
    }

    [[nodiscard]] unsigned draft_limit(unsigned max_drafts) const noexcept {
        return cfg_.miss_budget ? miss_budget_.draft_limit(max_drafts) : max_drafts;
    }

    void observe_miss(spec::MissSample sample, unsigned rows, unsigned accepted, double plain_ms) noexcept {
        if (!cfg_.miss_budget) return;
        miss_budget_.observe(sample, rows, accepted, plain_ms);
    }

    [[nodiscard]] const spec::MissBudgetController* miss_budget() const noexcept {
        return cfg_.miss_budget ? &miss_budget_ : nullptr;
    }

    // Extends `chain` in place with WP-5 suffix drafts over committed history.
    // Returns 0 immediately when disabled, unseeded, on non-matching text, or at bounds.
    // Never modifies or censors the neural prefix in `chain`.
    [[nodiscard]] unsigned extend_suffix_tail(std::vector<std::uint32_t>& chain,
                                                std::span<const double> cost,
                                                unsigned remaining) const {
        if (!cfg_.suffix_tail || !sam_ || chain.empty() || cost.size() < 2U || remaining < 2U) {
            return 0U;
        }
        unsigned cap = std::min({cfg_.max_total_rows, remaining, static_cast<unsigned>(cost.size() - 1U)});
        if (cfg_.miss_budget) cap = miss_budget_.limit(cap);
        // Anchor occupies 1 row in addition to the chain.
        if (cap <= chain.size() + 1U || !cfg_.max_tail) return 0U;
        const spec::SuffixTailPolicy policy{
            .cost = cost,
            .survival = cfg_.survival,
            .expected = cfg_.expected,
            .prior = cfg_.prior,
            .max_total_rows = cap,
            .top_k = cfg_.top_k,
            .route_budget = cfg_.route_budget,
            .min_match = cfg_.min_match,
            .wide_match = cfg_.wide_match,
            .max_tail = cfg_.max_tail,
        };
        return spec::append_suffix_tail(*sam_, chain, policy);
    }

    [[nodiscard]] static spec::ArmSelectorConfig make_arm_selector_config(const SpecControlsConfig& cfg) {
        spec::ArmSelectorConfig policy;
        if (!cfg.arm_selector) return policy;
        policy.probe_drafts = false;
        return policy;
    }

private:
    SpecControlsConfig cfg_{};
    std::optional<spec::DualSam> sam_;
    spec::MissBudgetController miss_budget_{};
};

}  // namespace strix::minimax::serve
