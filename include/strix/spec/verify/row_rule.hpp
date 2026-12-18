#pragma once
// Home: shared

#include <algorithm>
#include <cstdint>
#include <span>

#include "strix/token_sampling.hpp"

namespace strix::spec {

// Both decisions use the serial-target draw at the zero-based position of the predicted token.
class RowRule {
public:
    RowRule() = default;
    RowRule(TokenSamplingPolicy policy, std::uint64_t request_identity);

    // Inline (no call into the sampler library): header-only verify targets test it on the greedy path.
    [[nodiscard]] bool sampled() const { return sampled_; }
    [[nodiscard]] std::uint32_t row_token(std::span<const float> logits, std::uint64_t position) const;
    [[nodiscard]] std::uint32_t draft_token(std::span<const float> logits, std::span<const std::uint32_t> ids,
                                            std::uint64_t position) const;
    // Zero for greedy; otherwise identifies the seed, request and sampling transform.
    [[nodiscard]] std::uint64_t identity() const;
    [[nodiscard]] TokenSampler make_sampler() const;

private:
    TokenSamplingPolicy policy_{};
    SpeculationRngIdentity rng_{};
    std::uint64_t request_identity_ = 0;
    bool sampled_ = false;
};

// Draw a target row only while its preceding proposal matched the serial draw.
// The verifier consumes only the matching prefix and the correction or bonus row.
// For a deterministic copy x, q is a point mass. Matching a draw Y from p
// accepts with probability p(x). On rejection Y already has the residual
// law p conditioned on Y != x, so no resampling or confidence weight is used.
template<class Select>
void select_linear_rows(std::span<const std::uint32_t> proposals, std::span<std::uint32_t> selected,
                        Select&& select, std::span<const std::uint32_t> stops = {}) {
    for (std::size_t row = 0; row < selected.size(); ++row) {
        const auto token = selected[row] = select(static_cast<std::uint32_t>(row));
        if ((row < proposals.size() && token != proposals[row]) ||
            std::ranges::find(stops, token) != stops.end()) {
            std::ranges::fill(selected.subspan(row + 1U), token);
            break;
        }
    }
}

}  // namespace strix::spec
