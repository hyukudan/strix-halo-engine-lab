#pragma once
// Home: shared host speculation.
#include "strix/spec/verify/block_proposer.hpp"
#include "strix/spec/verify/speculation_rng.hpp"

namespace strix::spec {

class PredictableFeatures final {
    friend class PredictableDepthPolicy;
    PredictableFeatures() = default;
    std::uint32_t previous_peak_ = ExactDistribution::denominator;

public:
    [[nodiscard]] std::uint32_t previous_peak() const noexcept { return previous_peak_; }
};

namespace exact_detail {
using Draw = SpeculationRandomDrawClass;
using Entry = ExactDistribution::Entry;

// Uniform ticket in [0,total). Discard the incomplete residue cycle even for
// non-power-of-two acceptance denominators and residual totals.
struct Counter {
    std::uint64_t key;
    explicit Counter(SpeculationRngIdentity rng) : key(speculation_rng_detail::identity_key(rng)) {}

    std::uint32_t operator()(std::uint64_t pos, Draw lane, std::span<const Entry> weights,
                             std::uint32_t total) const {
        if (!total) throw std::invalid_argument("empty draw");
        const auto skip = (std::uint64_t{0} - total) % total;
        for (std::uint32_t index = 0;; ++index) {
            const auto bits = speculation_rng_detail::draw_bits(key, pos, lane, index);
            if (bits < skip) continue;
            auto ticket = bits % total;
            for (const auto [id, mass] : weights) {
                if (ticket < mass) return id;
                ticket -= mass;
            }
            throw std::logic_error("incomplete draw");
        }
    }
};
}  // namespace exact_detail

using ExactCounter = exact_detail::Counter;

class PredictableDepthPolicy final {
public:
    explicit PredictableDepthPolicy(std::size_t limit, std::uint32_t minimum_peak = 0)
        : limit_(limit), minimum_peak_(minimum_peak) {}

    [[nodiscard]] bool extend(std::size_t pos, const PredictableFeatures& features_prev) const noexcept {
        return pos < limit_ && features_prev.previous_peak() >= minimum_peak_;
    }

    // Composition invariant: decide inclusion of i from H_{i-1}. After drawing
    // i, keep it intact. A suffix miss or weak row may only stop i+1.
    // The source returns a law for the supplied prefix, never a sampled id.
    template<class SourceLaw, class Choose>
    [[nodiscard]] BlockProposal propose(std::uint64_t first, SourceLaw law, Choose choose) const {
        BlockProposal result;
        PredictableFeatures history;
        for (std::size_t i = 0; extend(i, history); ++i) {
            auto& row = result.q.emplace_back(law(std::span<const std::uint32_t>(result.tokens)));
            result.tokens.push_back(choose(first + i, exact_detail::Draw::draft_proposal,
                                           row.support(), ExactDistribution::denominator));
            history.previous_peak_ = 0;
            for (const auto entry : row.support())
                history.previous_peak_ = std::max(history.previous_peak_, entry.mass);
            // Scheduling estimate only. Verification always uses the full law.
            result.acceptance.push_back(double(history.previous_peak_) / ExactDistribution::denominator);
        }
        return result;
    }

private:
    std::size_t limit_;
    std::uint32_t minimum_peak_;
};

struct ExactDecision {
    std::uint32_t token;
    bool accepted;
};

namespace exact_detail {
template<class Choose>
ExactDecision decide(const ExactDistribution& p, const ExactDistribution& q, std::uint32_t y,
                     std::uint64_t pos, Choose& choose) {
    const auto den = q.mass(y);
    if (!den) throw std::invalid_argument("sample outside proposal support");
    const auto num = std::min(p.mass(y), den);
    const Entry coin[] = {{1, num}, {0, den - num}};
    if (choose(pos, Draw::draft_acceptance, coin, den)) return {y, true};

    // Rejection has marginal mass sum(q-p)+ = sum(p-q)+.
    std::vector<Entry> residual;
    std::uint32_t total = 0;
    for (const auto [id, mass] : p.support()) {
        const auto other = q.mass(id);
        if (mass > other) {
            residual.push_back({id, mass - other});
            total += mass - other;
        }
    }
    return {choose(pos, Draw::residual_fallback, residual, total), false};
}
}  // namespace exact_detail

[[nodiscard]] inline ExactDecision decide_token(const ExactDistribution& p, const ExactDistribution& q,
                                                std::uint32_t y, std::uint64_t pos, SpeculationRngIdentity rng) {
    exact_detail::Counter choose(rng);
    return exact_detail::decide(p, q, y, pos, choose);
}

// Target rows follow the proposed prefix, including one bonus row. Couple
// that bonus to a virtual draft from the same prefix law a wider plan uses.
// Thus changing window boundaries cannot switch the random experiment at
// an absolute position. Both laws must be functions of the logical prefix.
template<class Choose>
[[nodiscard]] std::vector<std::uint32_t> verify_round_exact(
    ProposalView draft, std::span<const ExactDistribution> target, const ExactDistribution& bonus_q,
    std::uint64_t first, Choose choose) {
    if (target.size() != draft.tokens.size() + 1 ||
        (!draft.q.empty() && draft.q.size() != draft.tokens.size()))
        throw std::invalid_argument("unaligned verify rows");
    std::vector<std::uint32_t> emitted;
    for (std::size_t i = 0; i < target.size(); ++i) {
        const bool bonus = i == draft.tokens.size();
        const auto decide_row = [&](const ExactDistribution& q, std::uint32_t y) {
            return exact_detail::decide(target[i], q, y, first + i, choose);
        };
        const auto y = bonus ? choose(first + i, exact_detail::Draw::draft_proposal,
                                      bonus_q.support(), ExactDistribution::denominator) : draft.tokens[i];
        const auto result = bonus ? decide_row(bonus_q, y)
                            : draft.q.empty() ? decide_row(ExactDistribution(y), y)
                                              : decide_row(draft.q[i], y);
        emitted.push_back(result.token);
        if (!result.accepted) break;
    }
    return emitted;
}

}  // namespace strix::spec
