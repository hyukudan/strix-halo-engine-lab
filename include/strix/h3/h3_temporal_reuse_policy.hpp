#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace strix::h3 {

struct TemporalReusePolicy {
    bool enabled = false;
    double threshold = 0.0;
    std::size_t max_consecutive_skips = 0;
};

enum class TemporalAction { compute, reuse };

// One gate per denoising trajectory and block range. The caller owns the
// residual, refreshes it on compute and adds it to the current block input
// on reuse. Pass false after eviction or a change of conditioning/identity.
class TemporalReuseGate {
public:
    TemporalReuseGate(TemporalReusePolicy policy, std::size_t steps)
        : policy_(policy), steps_(steps) {}

    [[nodiscard]] TemporalAction decide(std::size_t step, std::span<const float> input,
                                        bool residual_available) {
        if (!policy_.enabled || !std::isfinite(policy_.threshold) ||
            policy_.threshold <= 0 || !policy_.max_consecutive_skips ||
            step >= steps_ || step + 1 == steps_ || input.empty()) {
            previous_.clear();
            return compute();
        }

        const bool eligible = step != 0 && step == next_ && residual_available &&
                              skips_ < policy_.max_consecutive_skips &&
                              previous_.size() == input.size();
        double delta = 0;
        double norm = 0;
        if (eligible) {
            // Fixed reduction order. Accumulate ||x_t - x_{t-1}||_1 / ||x_{t-1}||_1
            // since the last full evaluation, including transitions after skips.
            for (std::size_t i = 0; i < input.size(); ++i) {
                const double prior = previous_[i];
                delta += std::abs(static_cast<double>(input[i]) - prior);
                norm += std::abs(prior);
            }
        }
        previous_.assign(input.begin(), input.end());
        next_ = step + 1;
        if (!(norm > 0) || !std::isfinite(delta) || !std::isfinite(norm))
            return compute();

        distance_ += delta / norm;
        if (distance_ >= policy_.threshold) return compute();
        ++skips_;
        return TemporalAction::reuse;
    }

private:
    TemporalAction compute() noexcept {
        skips_ = 0;
        distance_ = 0;
        return TemporalAction::compute;
    }

    TemporalReusePolicy policy_;
    std::size_t steps_;
    std::size_t next_ = 0;
    std::size_t skips_ = 0;
    double distance_ = 0;
    std::vector<float> previous_;
};

} // namespace strix::h3
