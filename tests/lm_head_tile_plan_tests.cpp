#include "strix/core/lm_head_tile_plan.hpp"

#include <cstdlib>
#include <iostream>

namespace {
using strix::core::LmHeadTileCaps;
using strix::core::plan_lm_head_tiles;

static_assert(plan_lm_head_tiles(9)[0].row_mask == 0x1ff);
static_assert(plan_lm_head_tiles(15).total_scans == 1);
static_assert(plan_lm_head_tiles(21)[1].physical_bm == 8);
static_assert(plan_lm_head_tiles(128, {1, 1})[127].row_offset == 127);
static_assert(plan_lm_head_tiles(128, {1, 64})[0].row_mask == UINT64_MAX);

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << "line " << __LINE__ << " failed: " #expr << '\n'; \
    std::exit(EXIT_FAILURE); \
} } while (false)

// Independent minimum for exact-width scans. Some batches are impossible
// without masks when the smallest supported width exceeds one.
void check_caps(int lo, int hi) {
    constexpr int impossible = 129;
    int baseline[129]{};
    for (int m = 1; m <= 128; ++m) {
        baseline[m] = impossible;
        for (int width = lo; width <= hi && width <= m; width *= 2) {
            const int cost = baseline[m - width] + 1;
            if (cost < baseline[m]) baseline[m] = cost;
        }

        const auto plan = plan_lm_head_tiles(m, {lo, hi});
        CHECK(plan.total_scans == (m + hi - 1) / hi);
        CHECK(plan.total_scans <= baseline[m]);
        CHECK(plan[-1].valid_rows == 0);
        CHECK(plan[plan.total_scans].row_mask == 0);
        CHECK(plan[INT64_MAX].physical_bm == 0);
        bool seen[128]{};
        int next = 0;
        int waste = 0;
        for (int i = 0; i < plan.total_scans; ++i) {
            const auto t = plan[i];
            CHECK(t.row_offset == next);
            CHECK(t.physical_bm >= lo && t.physical_bm <= hi);
            CHECK((t.physical_bm & (t.physical_bm - 1)) == 0);
            CHECK(t.valid_rows > 0 && t.valid_rows <= t.physical_bm);
            CHECK(t.physical_bm == lo || t.valid_rows > t.physical_bm / 2);
            if (i + 1 < plan.total_scans) CHECK(t.valid_rows == hi);
            for (int lane = 0; lane < 64; ++lane) {
                const bool enabled = ((t.row_mask >> lane) & 1u) != 0;
                CHECK(enabled == (lane < t.valid_rows));
                if (!enabled) {
                    if (lane < t.physical_bm) ++waste;
                    continue;
                }
                const int row = t.row_offset + lane;
                CHECK(row >= 0 && row < m && !seen[row]);
                seen[row] = true;
                ++next;
            }
        }
        CHECK(next == m && waste == plan.wasted_lanes);
        for (int row = 0; row < m; ++row) CHECK(seen[row]);
        if (lo == 1 && hi == 16 && ((m >= 5 && m <= 7) || (m >= 9 && m <= 15))) {
            CHECK(plan.total_scans == 1 && baseline[m] > 1);
            CHECK(plan[0].physical_bm == (m < 8 ? 8 : 16));
        }
    }
}

void reject(std::int64_t rows, LmHeadTileCaps caps = {}) {
    const auto plan = plan_lm_head_tiles(rows, caps);
    CHECK(plan.total_scans == 0 && plan.wasted_lanes == 0);
    CHECK(plan[0].valid_rows == 0 && plan[0].row_mask == 0);
}
} // namespace

int main() {
    for (int hi = 1; hi <= 64; hi *= 2)
        for (int lo = 1; lo <= hi; lo *= 2) check_caps(lo, hi);
    reject(INT64_MIN);
    reject(-1);
    reject(0);
    reject(129);
    reject(INT64_MAX);
    reject(8, {0, 16});
    reject(8, {1, 0});
    reject(8, {16, 8});
    reject(8, {3, 16});
    reject(8, {1, 12});
    reject(8, {1, 128});
    reject(8, {INT64_MIN, 16});
    reject(8, {1, INT64_MAX});
    std::cout << "PASS: 3584 valid plans and 13 invalid inputs\n";
}
