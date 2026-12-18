#include "moe_core/launch_bounds.hpp"
#include "strix/pair/prefill_group.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
namespace mc = strix::moe_core;
using Planner = mc::GroupedQueueGrids<128, 5, 24, 48>;
using Grids = Planner::Grids;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Replay the actual per-group item counts independently of the bound.
void check_routes(const Grids& grids, const std::vector<unsigned>& counts) {
    Grids required{};
    for (const unsigned n : counts) {
        const auto add = [&](unsigned c, unsigned tiles) {
            required[c] += tiles * 24U;
            required[8U + c] += tiles * 48U;
        };
        add(7U, n / 128U);
        if (n % 128U) add((n % 128U - 1U) / 16U, 1U);
    }
    for (unsigned i = 0; i < grids.size(); ++i)
        check(grids[i] != 0U && required[i] <= grids[i], "productive queue block omitted");
}

void prefill() {
    Planner planner;
    unsigned builds = 0;
    const auto incumbent = [&](unsigned rows, unsigned classes, unsigned) {
        ++builds;
        Grids g{};
        // A conservative envelope. Deliberately keep unreachable tails at one.
        for (unsigned c = 0; c < 8; ++c) {
            const unsigned units = c == 7U ? 5U * rows / 113U + 129U :
                                   rows > 16U * c ? (128U * classes + 1U) * 16U : 0U;
            g[c] = std::max(1U, units * 24U);
            g[8U + c] = std::max(1U, units * 48U);
        }
        return g;
    };
    constexpr auto single = mc::kGroupedSingleChainContract;
    for (unsigned rows : {1U, 8U, 9U, 16U, 17U, 48U, 49U, 96U, 97U, 112U, 113U, 127U, 128U, 129U,
                          240U, 241U, 1024U, 2048U, 4096U, 32768U}) {
        for (unsigned classes : {1U, 5U}) {
            const unsigned segments = classes == 1U ? 1U : 4U;
            const auto plan = [&](auto order, bool trim = true) {
                return planner.plan(rows, classes, segments, order, trim, incumbent);
            };
            const Grids old = plan(single, false);
            const Grids grids = plan(single);
            const auto count = builds;
            check(plan(single) == grids && builds == count, "unchanged grid not cached");
            check(plan(mc::kGroupedAdaptiveContract) == old && plan(single) == grids, "order change reused a grid");
            for (const auto order : {mc::GroupedSplitContract{{2}, {1}, {1}, 1},
                                     mc::GroupedSplitContract{{1}, {2}, {1}, 1},
                                     mc::GroupedSplitContract{{1}, {1}, {2}, 1}})
                check(plan(order) == old, "a fixed split other than one was trimmed");
            for (unsigned i = 0; i < grids.size(); ++i)
                check(grids[i] <= old[i], "incumbent grid grew");
            // Concentrated, evenly distributed and skewed assignments, including
            // empty groups. Each routed expert receives at most one row per token.
            for (unsigned fanout : {4U, 5U, 17U, 32U, 128U, classes * 128U}) {
                std::vector<unsigned> counts(classes * 128U + 1U);
                counts.back() = rows;
                for (unsigned i = 0; i < 4U * rows; ++i) ++counts[i % fanout];
                check_routes(grids, counts);
            }
            // Saturate one tail class with the minimum possible membership.
            for (unsigned n = 1U; n <= std::min(rows, 128U); n += 16U) {
                std::vector<unsigned> counts(classes * 128U + 1U);
                unsigned left = 5U * rows;
                for (auto& v : counts) {
                    v = std::min(left, n);
                    left -= v;
                }
                check_routes(grids, counts);
            }
            const auto gu = std::accumulate(grids.begin(), grids.begin() + 8, 0U);
            const auto dn = std::accumulate(grids.begin() + 8, grids.end(), 0U);
            if (classes == 1U && rows == 4096U) check(gu == 26016U && dn == 52032U, "single grid count");
            if (classes == 5U && rows == 2048U) check(gu == 53736U && dn == 107472U, "segmented grid count");
        }
    }
}

void workspaces() {
    namespace group = strix::pair::prefill_group;
    for (unsigned width = 2; width <= 8; ++width)
        for (unsigned requested = 0; requested <= 8; ++requested)
            for (unsigned slots : {1U, 2U, 4U, 8U})
                for (unsigned cap : {0U, 512U, 4096U, 8192U}) {
                    const auto plan = group::moe_workspaces(true, slots, width, requested, cap, 4096U);
                    const auto chunk_width = group::moe_width(requested, width);
                    const auto rows = slots == 1U ? 0U : width * std::min(cap, 4096U);
                    check(plan.prompt_width == chunk_width, "preserve long-prompt width");
                    check(plan.slot_rows == rows, "reserve only reachable multi-slot rows");
                    check(plan.separate_routes() == (chunk_width > 1U || rows > 0U), "route table liveness");
                }
    static_assert(!group::moe_workspaces(true, 1, 4, 0, 512, 4096).separate_routes());
    static_assert(group::moe_workspaces(true, 1, 8, 0, 512, 4096).prompt_width == 4U);
    static_assert(!group::moe_workspaces(false, 8, 8, 4, 512, 4096).separate_routes());
    static_assert(group::moe_workspaces(true, 2, 4, 0, 512, 4096).slot_rows == 2048U);
    bool refused = false;
    try { (void)group::moe_workspaces(true, 2, 8, 0, UINT32_MAX, UINT32_MAX); }
    catch (const std::overflow_error&) { refused = true; }
    check(refused, "workspace row count cannot wrap");
}

void decode() {
    for (unsigned rows = 1; rows <= 8U; ++rows) {
        for (bool shared_done : {false, true}) {
            const auto full = mc::decode_grid_rows(rows, 4U, 32U, false, false);
            const auto old = mc::decode_grid_rows(rows, 4U, 32U, true, false);
            const auto grid = mc::decode_grid_rows(rows, 4U, 32U, true, shared_done);
            check(full.slots == 33U && full.standalone_gate_up == full.slots, "off switch");
            check(grid.slots == 4U * rows + 1U && grid.slots == old.slots, "pipeline or down changed");
            check(grid.standalone_gate_up == old.slots - unsigned(shared_done), "standalone gate/up coverage");
            for (unsigned unique = 4U; unique <= 4U * rows; ++unique) {
                for (unsigned y = 0; y < full.slots; ++y) {
                    const bool active = y < unique || (y == unique && !shared_done);
                    check(!active || y < grid.standalone_gate_up, "active gate/up slot omitted");
                    check(y > unique || y < grid.slots, "active down slot omitted");
                }
            }
        }
    }
}
}  // namespace

int main() try {
    decode();
    prefill();
    workspaces();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
