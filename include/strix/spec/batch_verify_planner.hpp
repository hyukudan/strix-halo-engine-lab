#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

struct BatchVerifyLane {
    double acceptance_ewma = 0.0;
    double token_value = 1.0;
    bool fresh = false;  // Caller has observations within its freshness window.
    std::size_t room = std::numeric_limits<std::size_t>::max();
};

struct BatchVerifyCosts {
    double draft_ms = 0.0;  // Incremental cost per proposed token.
    std::span<const double> verify_ms{};  // Indexed by total rows, including anchors.
    bool fresh = false;
};

struct BatchVerifyPlan {
    std::vector<std::size_t> depths;
    std::size_t verify_rows = 0;
    double round_ms = 0.0;  // Zero when unpriced.
    double weighted_committed = 0.0;
};

struct BatchVerifyPlanner {
    // Every lane commits an anchor. With constant conditional acceptance p,
    // draft j adds value * p^j. These gains never increase, so taking the
    // largest available next gain maximizes value at each fixed row count.
    // Scan all priced widths because measured verify costs need not be convex.
    [[nodiscard]] static BatchVerifyPlan plan(std::span<const BatchVerifyLane> lanes,
                                              std::size_t k_max, std::size_t max_verify_rows,
                                              BatchVerifyCosts costs) {
        const auto count = lanes.size();
        if (count > max_verify_rows)
            throw std::invalid_argument("batch verify cap cannot fit lane anchors");

        BatchVerifyPlan best{std::vector<std::size_t>(count), count};
        for (const auto& lane : lanes) {
            if (!std::isfinite(lane.token_value) || lane.token_value < 0.0)
                throw std::invalid_argument("invalid batch verify token value");
            best.weighted_committed += lane.token_value;
        }
        if (!count || !costs.fresh || costs.verify_ms.size() <= count) return best;
        const auto priced = [](double ms) { return std::isfinite(ms) && ms > 0.0; };
        if (!priced(costs.verify_ms[count])) return best;
        best.round_ms = costs.verify_ms[count];
        if (!k_max || count == max_verify_rows || !std::isfinite(costs.draft_ms) ||
            costs.draft_ms < 0.0) return best;

        auto depths = best.depths;
        std::vector<double> gains(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& lane = lanes[i];
            const double p = lane.acceptance_ewma;
            if (lane.fresh && p > 0.0 && p <= 1.0)
                gains[i] = lane.token_value * p;
        }

        double value = best.weighted_committed;
        for (auto rows = count; rows < max_verify_rows && rows + 1 < costs.verify_ms.size();) {
            std::size_t next = count;
            double gain = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                if (depths[i] < k_max && depths[i] < lanes[i].room && gains[i] > gain) {
                    next = i;  // Equal gains favor the lower lane index.
                    gain = gains[i];
                }
            }
            if (next == count) break;
            ++depths[next];
            gains[next] *= lanes[next].acceptance_ewma;
            value += gain;
            ++rows;
            if (!priced(costs.verify_ms[rows])) continue;
            const double ms = costs.verify_ms[rows] + static_cast<double>(rows - count) * costs.draft_ms;
            // Keep the smaller width on equal throughput, including AR.
            if (priced(ms) && value / ms > best.weighted_committed / best.round_ms)
                best = {depths, rows, ms, value};
        }
        return best;
    }
};

}  // namespace strix::spec
