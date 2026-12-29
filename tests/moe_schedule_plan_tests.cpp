#include "strix/moe/moe_schedule_plan.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (false)

namespace {
using namespace strix::moe;
using namespace strix::moe::independent_tiling;
using Schedule = MoeSchedulePlan<6>;
using S = ScheduleStatus;
constexpr auto down = TileProjection::w2_down;
constexpr auto gate_up = TileProjection::w1_gate_up;
constexpr Tile tiles[] = {{8, 64, 32, 1}, {32, 32, 64, 1}, {128, 64, 32, 1}};

void exercise(const Count (&rows)[6], unsigned budget, TileProjection projection, unsigned m) {
    const Problem p{512, 480, rows, 6, {16, 65536}};
    const Tile tile{m, 64, 32, 1};
    const auto plan = Schedule::build(p, &tile, 1, projection, budget, UINT64_MAX);
    CHECK(plan.status() == S::ok);
    unsigned expected[6]{};
    unsigned used = 0;
    for (unsigned i = 0; i < 6; ++i) {
        expected[i] = rows[i] ? 1U : 0U;
        used += expected[i];
    }
    for (; used < budget; ++used) {
        unsigned best = 0;
        for (unsigned j = 1; j < 6; ++j)
            if (rows[j] * (expected[best] + 1) > rows[best] * (expected[j] + 1)) best = j;
        ++expected[best];
    }
    const auto grid = plan.grid();
    unsigned cursor = 0;
    Count slots = 0;
    const Count outputs = projection == gate_up ? 960U : 512U;
    for (unsigned e = 0; e < 6; ++e) {
        CHECK(plan.splits(e) == expected[e]);
        Count k = 0;
        for (unsigned j = 0; j < expected[e]; ++j) {
            const auto part = plan.range(e, j);
            CHECK(part.begin == k && part.end > k && k % 32 == 0);
            k = part.end;
        }
        CHECK(!rows[e] || k == (projection == gate_up ? 512U : 480U));
        CHECK(plan.range(e, expected[e]).end == 0);
    }
    for (unsigned i = 0; i < grid.size(); ++i) {
        const auto t = grid.lookup(i);
        if (!t.valid) { CHECK(t.reason == TileReason::padding); continue; }
        CHECK(t.expert < 6 && t.start == cursor && t.end > cursor && t.end - cursor <= m);
        Count limit = 0;
        for (unsigned j = 0; j <= t.expert; ++j) limit += rows[j];
        CHECK(cursor >= limit - rows[t.expert] && t.end <= limit);
        CHECK(t.end == limit || t.end - cursor == m);
        const auto n = expected[t.expert];
        for (; cursor < t.end; ++cursor) {
            if (n == 1) CHECK(plan.slot(t.expert, cursor, 0, 0) == UINT64_MAX);
            else {
                CHECK(plan.slot(t.expert, cursor, 0, 0) == slots);
                slots += outputs * n;
                CHECK(plan.slot(t.expert, cursor, outputs - 1, n - 1) == slots - 1);
            }
        }
    }
    Count total = 0;
    for (auto r : rows) total += r;
    CHECK(cursor == total && grid.lookup(grid.size()).reason == TileReason::out_of_range);
    CHECK(plan.scratch_bytes() == slots * sizeof(float));
    CHECK(Schedule::build(p, &tile, 1, projection, budget, plan.scratch_bytes()).status() == S::ok);
    if (slots) CHECK(Schedule::build(p, &tile, 1, projection, budget,
                                    plan.scratch_bytes() - 1).status() == S::insufficient_scratch);
}
} // namespace

int main() {
    for (unsigned m = 8; m <= 128; m *= 2) {
        for (auto projection : {gate_up, down}) {
            for (unsigned budget = 4; budget <= 15; ++budget) {
                exercise({0, 1, 0, m - 1, m, m + 1}, budget, projection, m);
                exercise({m, m, m, m, 0, 0}, budget, projection, m);
                exercise({0, 0, 2 * m + 1, 0, 0, 0}, budget, projection, m);
            }
            exercise({0, 1, 0, 0, 0, 0}, 1, projection, m);
        }
    }
    Count rows[]{1, 0};
    Problem p{512, 480, rows, 2, {16, 65536}};
    const auto plan = Schedule::build(p, tiles, 3, down, 3, UINT64_MAX);
    CHECK(plan.status() == S::ok);
    CHECK(plan.geometry().bm == w2_independent_tiling(p, tiles, 3).w2.tile.bm);
    std::vector<float> scratch(plan.scratch_bytes() / sizeof(float));
    scratch[2] = 1;
    scratch[1] = -1.e20f;
    scratch[0] = 1.e20f;
    float result = 0;
    CHECK(plan.reduce(scratch.data(), plan.scratch_bytes(), 0, 0, 0, result) && result == 1);
    CHECK(!plan.reduce(scratch.data(), plan.scratch_bytes() - 1, 0, 0, 0, result));
    CHECK(!plan.reduce(nullptr, UINT64_MAX, 0, 0, 0, result));
    CHECK(plan.slot(2, 0, 0, 0) == UINT64_MAX && plan.slot(0, 1, 0, 0) == UINT64_MAX);
    CHECK(plan.slot(0, 0, 512, 0) == UINT64_MAX && plan.slot(0, 0, 0, 3) == UINT64_MAX);
    for (unsigned m : {0U, 7U, 9U, 127U, 129U}) {
        const Tile bad{m, 64, 32, 1};
        CHECK(Schedule::build(p, &bad, 1, down, 1, 0).status() == S::invalid_tile);
    }
    CHECK(Schedule::build(p, tiles, 1, down, 0, 0).status() == S::invalid_budget);
    CHECK(Schedule::build(p, tiles, 1, down, 16, UINT64_MAX).status() == S::too_many_splits);
    rows[0] = 0;
    CHECK(Schedule::build(p, tiles, 1, down, 0, 0).status() == S::invalid_problem);
    rows[0] = UINT32_MAX;
    CHECK(Schedule::build(p, tiles, 1, down, 1, 0).status() == S::ok);
    rows[1] = 1;
    CHECK(Schedule::build(p, tiles, 1, down, 2, 0).status() == S::overflow);
    // The unsplit score fits, but allocating a partial for every block overflows.
    rows[0] = 1;
    rows[1] = 0;
    p.hidden = Count{1} << 33;
    p.intermediate = Count{1} << 35;
    p.block_bytes = 1;
    p.input_bytes = 1;
    p.w1_reads = 1;
    CHECK(w2_independent_tiling(p, tiles, 1).status == Status::ok);
    CHECK(Schedule::build(p, tiles, 1, down, 1U << 30, UINT64_MAX).status() == S::overflow);
    std::puts("MoE schedule tests passed");
}
