#pragma once
// Per-request state of the Hy4 serve Lane (hip_session.cpp), host only so the TP pair's request lifecycle is tested
// without a device (tests/hy4_serve_tests.cpp).
//
// The --tp2 Lane lives for the whole service behind ReplicatedCohort, so nothing a request binds may outlive it.
// CohortDecoder binds a sampler at admission, before the prompt, and only for a sampled request
// (CohortBackend::bind_sampler); a greedy request binds nothing. The prompt therefore takes the binding, and release()
// drops one that was never taken: a greedy request that follows a sampled one picks its first id by the first-max rule.
// Rank 1 (the ReplicatedCohort follower) is never bound, so its anchor is always the first maximum and no collective
// may depend on the anchor: the TP pricing steps run once at start-up (Lane::price_collective).

#include "strix/token_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>

namespace strix::hy4::serve {

class LaneRequest {
public:
    void bind_sampler(std::shared_ptr<TokenSampler> sampler) noexcept { sampler_ = std::move(sampler); }
    // The sampler bound for this prompt (empty for a greedy request); the binding ends here.
    [[nodiscard]] std::shared_ptr<TokenSampler> take_prompt_sampler() noexcept { return std::exchange(sampler_, nullptr); }
    void release() noexcept { sampler_.reset(); }
    [[nodiscard]] bool bound() const noexcept { return sampler_ != nullptr; }

private:
    std::shared_ptr<TokenSampler> sampler_;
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
