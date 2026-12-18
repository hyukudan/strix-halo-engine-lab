#pragma once
// Per-request state of the Hy4 serve Lane (hip_session.cpp), host only so the TP pair's request lifecycle is tested
// without a device (tests/hy4_serve_tests.cpp).
//
// The --tp2 Lane lives for the whole service behind ReplicatedCohort, so nothing a request binds may outlive it.
// The deciding rank can have a sampler or a host selector reading the prompt's final scores. A plain greedy request
// binds neither. The prompt takes its binding once and release() drops one that was never taken.
// Rank 1 (the ReplicatedCohort follower) is never bound, so its anchor is always the first maximum and no collective
// may depend on the anchor: the TP pricing steps run once at start-up (Lane::price_collective).

#include "strix/token_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace strix::hy4::serve {

class LaneRequest {
public:
    struct Selection {
        std::shared_ptr<TokenSampler> sampler;
        bool reads_scores = false;
        // A host transform chooses the first id after prefill. Never seed a draft
        // chain with the untransformed first maximum for this request.
        [[nodiscard]] bool target_only() const noexcept { return reads_scores; }
    };
    void bind_sampler(std::shared_ptr<TokenSampler> sampler) noexcept { pending_.sampler = std::move(sampler); }
    void bind_score_selection() noexcept { pending_.reads_scores = true; }
    [[nodiscard]] Selection take_prompt() noexcept { return std::exchange(pending_, {}); }
    void remember(const Selection& selection, std::span<const float> scores) {
        if (selection.sampler || selection.reads_scores) logits_.assign(scores.begin(), scores.end());
        else logits_.clear();
    }
    [[nodiscard]] std::span<const float> prompt_logits() const noexcept { return logits_; }
    void release() noexcept { pending_ = {}; logits_.clear(); }
    [[nodiscard]] bool bound() const noexcept { return pending_.sampler || pending_.reads_scores; }

private:
    Selection pending_;
    std::vector<float> logits_;
};

// The first id after a prompt of `prompt_tokens` ids: the sampler's draw at that position, else the first maximum.
[[nodiscard]] inline std::uint32_t prompt_anchor(std::span<const float> logits, const TokenSampler* sampler,
                                                 std::uint64_t prompt_tokens) {
    if (sampler)
        return sample_token_row(logits, {}, sampler->policy(), sampler->uniforms(prompt_tokens, false).plain);
    return static_cast<std::uint32_t>(std::ranges::max_element(logits) - logits.begin());
}

// End-of-context guard of a lane whose speculative route is fixed for its life (the TP pair: the hello agrees it once).
// The one-node Engine speculates only while `available - length >= rows` (one verify pass of `rows` rows and the
// drafter's look-ahead fit behind the request's last id); this lane cannot see the request's budget, so it holds each
// verify window to one row (plain decode, the same ids) once a pass of `rows` rows plus a look-ahead of `rows` would
// reach the context end. Returns the most rows the lane's next verify may carry (CohortBackend::max_window).
[[nodiscard]] constexpr std::uint32_t speculative_window(std::uint64_t position, std::uint32_t rows,
                                                         std::uint64_t context) noexcept {
    return position + 2U * std::uint64_t{rows} <= context ? rows : 1U;
}

}  // namespace strix::hy4::serve
