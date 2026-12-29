#pragma once

#include "strix/token_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Build both p and q with the shared filter order and token-id tie break.
// Randomness belongs to the stream below, independently of filter settings.
inline TokenDistribution filtered_distribution(std::span<const float> logits,
                                               TokenSamplingPolicy policy) {
    validate_token_sampling_policy(policy);
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(),
                                      [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("filtered sampling requires finite, nonempty logits");
    if (policy.temperature == 0.0F) {
        policy.temperature = 1.0F;
        policy.top_k = 1;
    }
    return make_token_distribution(logits, {}, policy);
}

struct FilteredStream {
    std::uint64_t seed;
    std::uint64_t session_id;
    std::uint32_t lane = 0;

    // Separate SplitMix64 domains keep a rejected window from shifting later draws.
    double uniform(std::uint64_t step, SpeculationRandomDrawClass kind) const {
        // Use the raw counter primitive so session zero is also a valid key.
        const auto key = speculation_rng_detail::identity_key({seed, session_id, 1});
        return speculation_rng_detail::uniform(key, step, kind, lane);
    }

    std::uint32_t sample(const TokenDistribution& p, std::uint64_t step) const {
        if (p.empty()) throw std::invalid_argument("empty target");
        return p.sample(uniform(step, SpeculationRandomDrawClass::serial_target));
    }

    std::uint32_t propose(const TokenDistribution& q, std::uint64_t step) const {
        if (q.empty()) throw std::invalid_argument("empty proposal");
        return q.sample(uniform(step, SpeculationRandomDrawClass::draft_proposal));
    }

    // Rows are normalized filtered distributions conditional on the draft prefix.
    // Each draft must carry the actual q used to draw it. decide_token refuses
    // impossible q(x)=0 proposals, accepts with min(1,p(x)/q(x)), and otherwise
    // samples (p-q)+, falling back to p if rounding leaves no residual mass.
    // The final decision is either a replacement or an undrafted bonus.
    std::vector<TokenDecision> verify(std::uint64_t step,
                                      std::span<const TokenDistribution> targets,
                                      std::span<const TokenDraft> drafts) const {
        if (targets.empty() || targets.size() - 1 != drafts.size() ||
            drafts.size() > std::numeric_limits<std::uint64_t>::max() - step)
            throw std::invalid_argument("invalid filtered sampling window");
        std::vector<TokenDecision> result;
        result.reserve(targets.size());
        for (const auto& draft : drafts) {
            if (draft.position != step)
                throw std::invalid_argument("draft position mismatch");
            result.push_back(decide_token(targets[result.size()], &draft, 0.0,
                uniform(step, SpeculationRandomDrawClass::draft_acceptance),
                uniform(step, SpeculationRandomDrawClass::residual_fallback)));
            if (!result.back().accepted) return result;
            ++step;
        }
        result.push_back(TokenDecision{sample(targets.back(), step)});
        return result;
    }
};

}  // namespace strix::spec
