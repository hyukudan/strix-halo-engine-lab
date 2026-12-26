#pragma once

#include "strix/spec/cost/acceptance_calibration.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <span>

namespace strix::spec {

template <class Score>
struct WindowExpectation {
    Score tokens = Score{1};
    Score survival = Score{1};

    void extend(Score conditional) {
        survival = survival * conditional;
        tokens = tokens + survival;
    }
};

// A k-proposal window emits one guaranteed token plus the expected length
// of the accepted prefix. Each caller keeps its own probability calibration,
// arithmetic precision, and exploration policy.
template <class Score, class Probability>
[[nodiscard]] std::uint32_t best_window_rate(
    std::span<const Score> cost, std::uint32_t first_depth, std::uint32_t last_depth,
    std::uint32_t best_depth, Score best_rate, Probability&& probability) {
    WindowExpectation<Score> expected;
    for (std::uint32_t depth = 0; depth <= last_depth; ++depth) {
        if (depth != 0U) expected.extend(probability(depth - 1U));
        if (depth < first_depth) continue;
        const Score rate = expected.tokens / cost[depth];
        if (rate > best_rate) {
            best_rate = rate;
            best_depth = depth;
        }
    }
    return best_depth;
}

// For a block of forecasts available BEFORE drawing any token in the block.
// Never optimize retrospectively over a sampled autoregressive trajectory:
// later distributions could reveal earlier draws. Use LinearWindow below for that case.
// Supply complete round prices indexed by draft count, including the plain round.
[[nodiscard]] inline std::uint32_t calibrated_window_rate(
    const AcceptanceCalibration& calibration, double temperature,
    std::span<const DraftFeatures> forecasts, std::span<const double> cost_ms) {
    if (forecasts.size() >= std::numeric_limits<std::uint32_t>::max() || cost_ms.size() <= forecasts.size())
        throw std::invalid_argument("invalid calibrated window geometry");
    for (double ms : cost_ms.first(forecasts.size() + 1))
        if (!(ms > 0 && std::isfinite(ms))) throw std::invalid_argument("invalid round price");
    return best_window_rate(cost_ms, 0, static_cast<std::uint32_t>(forecasts.size()), 0, 0.0,
                            [&](std::uint32_t j) { return calibration.predict(temperature, j, forecasts[j]); });
}

// One instance per autoregressive round. Call admit before sampling each proposal,
// stop on false and verify every admitted proposal. Keep calibration unchanged
// throughout the round. With linear prices, marginal tokens/ms = survival/slope
// is nonincreasing, so the first non-improvement gives the global (earliest) maximum.
class LinearWindow {
    double base_ms_;
    double slope_ms_;
    double temperature_;
    std::size_t depth_ = 0;
    WindowExpectation<double> expected_;

public:
    LinearWindow(double base_ms, double slope_ms, double temperature)
        : base_ms_(base_ms), slope_ms_(slope_ms), temperature_(temperature) {
        if (!(base_ms > 0 && slope_ms >= 0 && std::isfinite(base_ms) && std::isfinite(slope_ms)))
            throw std::invalid_argument("invalid linear round price");
    }

    [[nodiscard]] bool admit(const AcceptanceCalibration& calibration, DraftFeatures q) {
        auto next = expected_;
        next.extend(calibration.predict(temperature_, depth_, q));
        const double current = base_ms_ + slope_ms_ * static_cast<double>(depth_);
        const double extended = base_ms_ + slope_ms_ * static_cast<double>(depth_ + 1);
        if (next.tokens / extended <= expected_.tokens / current) return false;
        expected_ = next;
        ++depth_;
        return true;
    }

    [[nodiscard]] std::size_t depth() const { return depth_; }
    [[nodiscard]] WindowExpectation<double> expectation() const { return expected_; }
};

}  // namespace strix::spec
