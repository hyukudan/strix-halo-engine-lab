#pragma once

#include "strix/env_flags.hpp"
#include "strix/spec/filtered_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

namespace strix::nemochonk {

// Host binding only. A greedy runner can keep its existing device argmax
// whenever greedy() is true, without materializing a logits row.
class NanoFilteredSampling {
public:
    static constexpr std::size_t vocab = 262144;
    static constexpr TokenSamplingPolicy think_c8{1.0F, 20, 0.95F};

    NanoFilteredSampling(float temperature, spec::FilteredStream stream)
        : greedy_(temperature == 0.0F), stream_(stream) {
        if (greedy_) return;
        if (!envcfg::flag("STRIX_NANO_FILTERED_SAMPLING", false, EnvFlagMatch::exact))
            throw std::invalid_argument("GGUF Nano is greedy-only unless STRIX_NANO_FILTERED_SAMPLING=1");
        if (temperature != think_c8.temperature)
            throw std::invalid_argument("Nano supports only greedy or Think/C=8 sampling");
    }

    bool greedy() const noexcept { return greedy_; }

    std::uint32_t sample(std::span<const float> logits, std::uint64_t step) const {
        if (!greedy_) return stream_.sample(distribution(logits), step);
        check_vocab(logits);
        return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    // Use this for each target row, including the bonus. The draft carries
    // the same filtered q that generated its token through verification.
    TokenDistribution distribution(std::span<const float> logits) const {
        if (greedy_) throw std::logic_error("use Nano greedy verification at temperature zero");
        check_vocab(logits);
        return spec::filtered_distribution(logits, think_c8);
    }

    TokenDraft propose(std::span<const float> logits, std::uint64_t step) const {
        auto q = distribution(logits);
        return {step, stream_.propose(q, step), std::move(q), {}};
    }

    std::vector<TokenDecision> verify(std::uint64_t step, std::span<const TokenDistribution> targets,
                                      std::span<const TokenDraft> drafts) const {
        if (greedy_) throw std::logic_error("use Nano greedy verification at temperature zero");
        return stream_.verify(step, targets, drafts);
    }

private:
    static void check_vocab(std::span<const float> logits) {
        if (logits.size() != vocab) throw std::invalid_argument("Nano requires 262144 logits per row");
    }

    bool greedy_;
    spec::FilteredStream stream_;
};

} // namespace strix::nemochonk
