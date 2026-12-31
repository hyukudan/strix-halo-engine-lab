#include "strix/spec/batch_verify_planner.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

namespace {
using namespace strix::spec;

void check(bool ok) {
    if (!ok) throw std::runtime_error("batch verify planner check failed");
}

void cohort(std::size_t n) {
    std::vector<BatchVerifyLane> lanes(n, {0.01, 1, true});
    lanes[0] = {0.9, 1, true};
    lanes[1] = {0.5, 1.5, true};
    std::vector<double> curve(n + 10, 10.0);
    BatchVerifyCosts costs{0.1, curve, true};
    const auto p = BatchVerifyPlanner::plan(lanes, 3, n + 4, costs);
    check(p.verify_rows == n + 4 && p.depths[0] == 3 && p.depths[1] == 1);
    check(std::accumulate(p.depths.begin(), p.depths.end(), n) == p.verify_rows);
    check(BatchVerifyPlanner::plan(lanes, 3, n, costs).verify_rows == n);
    costs.draft_ms = 10;
    check(BatchVerifyPlanner::plan(lanes, 3, n + 9, costs).verify_rows == n);
    lanes.assign(n, {1, 1, true});
    costs.draft_ms = 0;
    check(BatchVerifyPlanner::plan(lanes, 1, n + 1, costs).depths.front() == 1);
}

// Independent exhaustive oracle over all 4^3 depth tuples and each cap.
void exhaustive() {
    const std::array<BatchVerifyLane, 3> lanes{{{0.25, 4, true}, {0.75, 1, true}, {1, 0.5, true}}};
    const double curve[]{0, 0, 0, 4, 9, 4, 5, 5, 8, 6, 6, 7, 9};
    for (double draft : {0.0, 0.125, 0.5, 2.0}) {
        for (std::size_t cap = 3; cap <= 12; ++cap) {
            const auto p = BatchVerifyPlanner::plan(lanes, 3, cap, {draft, curve, true});
            double optimum = 0;
            for (unsigned code = 0; code < 64; ++code) {
                unsigned bits = code;
                std::size_t rows = 3;
                double value = 0;
                for (auto lane : lanes) {
                    const unsigned k = bits % 4;
                    bits /= 4;
                    rows += k;
                    for (unsigned j = 0; j <= k; ++j)
                        value += lane.token_value * std::pow(lane.acceptance_ewma, j);
                }
                if (rows <= cap)
                    optimum = std::max(optimum, value / (curve[rows] + draft * static_cast<double>(rows - 3)));
            }
            check(p.verify_rows <= cap && p.weighted_committed / p.round_ms == optimum);
        }
    }
}
}  // namespace

int main() {
    cohort(8);
    cohort(16);
    exhaustive();
    using namespace strix::spec;
    const auto plan = BatchVerifyPlanner::plan;
    const double curve[]{0, 1, 2, 2, 2};
    BatchVerifyCosts costs{0, curve, true};
    std::array<BatchVerifyLane, 2> lanes{{{1, 1, true}, {1, 1, false}}};
    check(plan({}, 2, 0, {}).verify_rows == 0);
    check(plan(lanes, 2, 4, {}).verify_rows == 2);
    check(plan(lanes, 2, 4, costs).depths == std::vector<std::size_t>{2, 0});
    check(plan(lanes, 0, 4, costs).verify_rows == 2);
    costs.fresh = false;
    check(plan(lanes, 2, 4, costs).verify_rows == 2);
    costs.fresh = true;
    costs.draft_ms = 1;  // Equal throughput favors AR.
    check(plan(lanes, 2, 4, costs).verify_rows == 2);
    costs.draft_ms = 0;
    lanes[0].fresh = false;
    check(plan(lanes, 2, 4, costs).verify_rows == 2);
    lanes[0] = {std::numeric_limits<double>::quiet_NaN(), 1, true};
    check(plan(lanes, 2, 4, costs).verify_rows == 2);
    try {
        (void)plan(lanes, 2, 1, costs);
        return 1;
    } catch (const std::invalid_argument&) {}
}
