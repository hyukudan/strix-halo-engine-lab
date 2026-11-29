#pragma once

#include "strix/spec/arm_selector.hpp"

#include <algorithm>
#include <map>
#include <optional>

namespace strix::spec {

// A lane whose proposals and verification are executed in a batched forward.
// A choice belongs to one concurrent-decode regime and follows the plan until
// its verified prefix commits, including when another plan runs in between.
class CohortDraftArms {
public:
    struct Choice {
        std::uint32_t lanes = 0;
        std::size_t arm = ArmSelector::kNone;
        Source source = Source::serial;
    };

    explicit CohortDraftArms(bool model, std::uint32_t copy_capacity, ArmSelectorConfig config = {})
        : model_(model), config_(std::move(config)) {
        if (copy_capacity != 0U) {
            ProposerConfig copy;
            copy.index.capacity = copy_capacity;
            copy_.emplace(copy);
        }
    }
    CohortDraftArms(const CohortDraftArms&) = delete;
    CohortDraftArms& operator=(const CohortDraftArms&) = delete;

    void commit(std::span<const std::uint32_t> ids) {
        if (copy_) copy_->commit(ids);
    }

    [[nodiscard]] Choice choose(std::uint32_t lanes, std::uint64_t position, std::uint32_t rows,
                                bool model_ready, std::uint32_t max_copy_drafts) {
        model_ready_ = model_ready && rows > 1U;
        proposal_.tokens.clear();
        if (copy_ && rows > 1U)
            copy_->propose(proposal_, {}, std::min(rows - 1U, max_copy_drafts));
        auto [it, inserted] = regimes_.try_emplace(lanes, config_);
        auto& regime = it->second;
        if (inserted) {
            if (model_) {
                regime.model = regime.selector.add("block", 0.0, [this](std::uint64_t, std::uint32_t) {
                    return model_ready_;
                });
            }
            regime.selector.add("serial");
            if (copy_) {
                regime.copy = regime.selector.add("copy", 0.0, [this](std::uint64_t, std::uint32_t) {
                    return !proposal_.tokens.empty();
                });
            }
        }
        // A row-only pass says nothing about a drafter's rate. In particular,
        // do not replace a winning arm when this batch has no spare rows.
        if (rows < 2U) return {};
        const auto arm = regime.selector.begin_pass(position, rows);
        const auto source = arm == regime.model ? Source::model : arm == regime.copy ? Source::lookup : Source::serial;
        return {lanes, arm, source};
    }

    [[nodiscard]] std::span<const std::uint32_t> copy() const { return proposal_.tokens; }

    void observe(Choice choice, std::span<const std::uint32_t> emitted, double wall_ms) {
        if (choice.arm != ArmSelector::kNone) regimes_.at(choice.lanes).selector.end_pass(choice.arm, emitted, wall_ms);
    }

private:
    struct Regime {
        explicit Regime(ArmSelectorConfig config) : selector(std::move(config)) {}
        ArmSelector selector;
        std::size_t model = ArmSelector::kNone, copy = ArmSelector::kNone;
    };
    bool model_, model_ready_ = false;
    ArmSelectorConfig config_;
    std::optional<ContextProposer> copy_;
    Proposal proposal_;
    std::map<std::uint32_t, Regime> regimes_;
};

// Preserve the ordinary forward width until every row is an anchor. Then
// make one verification row available if the backend reserved a wider step.
[[nodiscard]] constexpr std::uint32_t cohort_draft_rows(std::uint32_t ordinary, std::uint32_t capacity,
                                                        std::uint32_t decoding) noexcept {
    return std::min(capacity, std::max(ordinary, decoding + (decoding < capacity ? 1U : 0U)));
}

}  // namespace strix::spec
