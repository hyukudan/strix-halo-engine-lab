// ERNIE rank step-graph plan (src/ernie/hip/step_graph_plan.hpp), host only: the launch-topology key of a rank's decode /
// verify step, the steps that are not recorded and why, the invalidation rules (epoch, FFN form, drafter taps; slots
// and positions are arguments, not topology), and the replay rate the shared executable cache (exec::WidthGraphLru)
// reaches on decode streams of one lane and of an eight-lane cohort.
#include "ernie/hip/step_graph_plan.hpp"
#include "strix/exec/width_graph_lru.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace g = strix::ernie::device::graph;
namespace pr = strix::ernie::pair;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Programs {
    std::uint32_t instantiated = 0U;  // updates of a cached executable are replays; the first one is the capture
};

g::StepPlan one_row(std::uint32_t first, std::uint32_t last, std::uint32_t slot, std::uint32_t pos,
                    std::uint32_t rows = 1U) {
    const g::GroupRows group{slot, pos, rows};
    g::StepInput in;
    in.first_layer = first;
    in.last_layer = last;
    in.groups = std::span(&group, 1U);
    return g::plan_step(in);
}

// Rank 0 holds layers [0, kCut): HCA layers with compressors and MLA layers. A 1-row decode changes topology only in the
// step that closes a compressor group and at the dense-list bound: four keys over any stream.
void decode_topology() {
    check(g::pools_in(0U, pr::kCut) && g::mla_in(0U, pr::kCut) && g::pools_in(pr::kCut, pr::kLayers) &&
              g::mla_in(pr::kCut, pr::kLayers), "both ranks hold compressor and MLA layers");
    const auto a = one_row(0U, pr::kCut, 0U, 5U), b = one_row(0U, pr::kCut, 0U, 6U);
    check(a.records() && b.records() && a.key == b.key, "positions inside one group share a key");
    const auto close = one_row(0U, pr::kCut, 0U, pr::kPoolRows - 1U);
    check(close.key.shapes[0].closes_pool && !(close.key == a.key), "the step that closes a compressor group has its own key");
    const auto after = one_row(0U, pr::kCut, 0U, pr::kPoolRows);
    check(after.key == a.key, "the next group's steps return to the open-group key");
    const auto dense = one_row(0U, pr::kCut, 0U, strix::ernie::device::idx::kDenseRows - 2U);
    const auto sparse = one_row(0U, pr::kCut, 0U, strix::ernie::device::idx::kDenseRows + 1U);
    check(dense.key.shapes[0].mla == g::MlaPhase::dense && sparse.key.shapes[0].mla == g::MlaPhase::sparse &&
              !(dense.key == sparse.key), "the MLA dense list and the indexed list are different topologies");
    std::vector<g::StepKey> keys;
    for (std::uint32_t pos = 0U; pos < 3U * strix::ernie::device::idx::kDenseRows; ++pos) {
        const auto plan = one_row(0U, pr::kCut, 0U, pos);
        check(plan.records(), "every decode step records");
        if (std::ranges::find(keys, plan.key) == keys.end()) keys.push_back(plan.key);
    }
    check(keys.size() == 4U, "a 1-row decode stream has four topologies (got " + std::to_string(keys.size()) + ")");
}

// Verify windows stay inside one compressor group (pair::verify_room): a window may close it. The dense bound is a group
// boundary, so a verify window never crosses it (the split launch is a prompt topology, and prompts are not recorded).
void verify_topology() {
    constexpr auto bound = strix::ernie::device::idx::kDenseRows;
    for (std::uint32_t pos = bound - pr::kPoolRows; pos < bound + pr::kPoolRows; ++pos) {
        const auto rows = pr::verify_room(pos);
        const auto plan = one_row(pr::kCut, pr::kLayers, 0U, pos, rows);
        check(plan.records() && plan.key.shapes[0].mla != g::MlaPhase::split && plan.key.rows == rows,
              "a verify window is dense or sparse, never split");
    }
    check(one_row(pr::kCut, pr::kLayers, 0U, bound - 3U, 3U).key.shapes[0].mla == g::MlaPhase::dense &&
              one_row(pr::kCut, pr::kLayers, 0U, bound, 3U).key.shapes[0].mla == g::MlaPhase::sparse,
          "the window that ends on the bound is dense, the next one sparse");
    const auto end = pr::kPoolRows * 3U - 4U;
    const auto closing = one_row(pr::kCut, pr::kLayers, 0U, end, pr::verify_room(end));
    check(closing.key.shapes[0].closes_pool, "a window that ends on a group boundary pools it");
    const auto inside = one_row(pr::kCut, pr::kLayers, 0U, end, pr::verify_room(end) - 1U);
    check(!inside.key.shapes[0].closes_pool && !(inside.key == closing.key), "rows and pooling both separate keys");
    const auto wide = one_row(pr::kCut, pr::kLayers, 0U, 0U, pr::kVerifyRows + 1U);
    check(wide.decline == g::Decline::prompt, "a group wider than one verify window (a prompt) is not recorded");
}

// Invalidation: what changes the recorded launches is in the key; slots and positions are arguments.
void invalidation() {
    const std::array groups{g::GroupRows{0U, 40U, 1U}, g::GroupRows{3U, 900U, 1U}};
    g::StepInput in;
    in.first_layer = 0U;
    in.last_layer = pr::kCut;
    in.groups = groups;
    const auto base = g::plan_step(in);
    const std::array moved{g::GroupRows{5U, 41U, 1U}, g::GroupRows{1U, 901U, 1U}};
    auto other = in;
    other.groups = moved;
    check(base.records() && g::plan_step(other).key == base.key, "other slots and positions replay the same executable");
    other = in;
    other.epoch = 1U;
    check(!(g::plan_step(other).key == base.key), "a launch-epoch bump invalidates every executable");
    other = in;
    other.separate_ffn = true;
    check(!(g::plan_step(other).key == base.key), "the separate-FFN form is another topology");
    other = in;
    other.taps = true;
    check(g::plan_step(other).records() && !(g::plan_step(other).key == base.key),
          "the drafter's device taps are recorded kernels: another topology");
    const std::array swapped{groups[1], groups[0]};
    other = in;
    other.groups = swapped;
    check(g::plan_step(other).key == base.key, "group order with equal shapes keeps the key");
    const std::array three{g::GroupRows{0U, 40U, 1U}, g::GroupRows{3U, 900U, 1U}, g::GroupRows{4U, 7U, 1U}};
    other.groups = three;
    check(!(g::plan_step(other).key == base.key) && g::plan_step(other).key.rows == 3U, "the cohort width is topology");
}

void declines() {
    const g::GroupRows group{0U, 10U, 1U};
    g::StepInput in;
    in.first_layer = pr::kCut;
    in.last_layer = pr::kLayers;
    in.groups = std::span(&group, 1U);
    const auto with = [&](auto&& edit) {
        auto copy = in;
        edit(copy);
        return g::plan_step(copy).decline;
    };
    check(with([](g::StepInput& x) { x.enabled = false; }) == g::Decline::disabled, "the shared switch off: no graphs");
    check(with([](g::StepInput& x) { x.clock = true; }) == g::Decline::clock, "a step clock keeps its events");
    check(with([](g::StepInput& x) { x.probe = true; }) == g::Decline::probe, "native-rank probes run on the host");
    check(with([](g::StepInput& x) { x.debug = true; }) == g::Decline::debug, "debug snapshots read rows back");
    check(with([](g::StepInput& x) { x.host_taps = true; }) == g::Decline::none, "host taps matter only with live taps");
    check(with([](g::StepInput& x) { x.host_taps = x.taps = true; }) == g::Decline::host_taps,
          "host taps synchronise inside the step");
    check(with([](g::StepInput& x) { x.groups = {}; }) == g::Decline::prompt, "an empty step is not recorded");
    std::vector<g::GroupRows> many(g::kMaxGroups + 1U, group);
    check(with([&](g::StepInput& x) { x.groups = many; }) == g::Decline::groups, "more groups than the key holds");
    check(g::decline_names[static_cast<std::size_t>(g::Decline::host_taps)] == "host_taps", "decline names");
}

// The shared executable cache on decode streams: captures (cold misses), replays (hits) and evictions.
template <std::size_t Capacity>
strix::exec::WidthGraphLruStats replay(std::uint32_t lanes, std::uint32_t steps, std::uint32_t first, std::uint32_t last) {
    strix::exec::WidthGraphLru<g::StepKey, Programs, Capacity> cache;
    std::vector<std::uint32_t> position(lanes);
    for (std::uint32_t lane = 0; lane < lanes; ++lane) position[lane] = 300U + lane * 37U;  // staggered contexts
    std::vector<g::GroupRows> groups(lanes);
    for (std::uint32_t step = 0; step < steps; ++step) {
        for (std::uint32_t lane = 0; lane < lanes; ++lane) groups[lane] = {lane, position[lane]++, 1U};
        g::StepInput in;
        in.first_layer = first;
        in.last_layer = last;
        in.groups = groups;
        const auto plan = g::plan_step(in);
        check(plan.records(), "decode rounds record");
        ++cache.touch(plan.key).instantiated;
    }
    return cache.stats();
}

void replay_rate() {
    const auto one = replay<8U>(1U, 4096U, 0U, pr::kCut);
    check(one.misses == 4U && one.evictions == 0U && one.hits == 4096U - 4U,
          "one lane: four captures, every other step replays (misses " + std::to_string(one.misses) + ")");
    // Eight staggered lanes: a round closes at most one lane's group (37-row stagger), and the lanes cross the dense
    // bound at different rounds. The group order is topology (the pool kernels follow the closing lane's attention), so
    // the rounds have (one key per closing lane + none) x (dense / sparse patterns) keys: far more than one lane's four,
    // and more than the shared default cache (exec::kWidthGraphCacheEntries) holds.
    const auto cohort = replay<g::kCohortExecutables>(8U, 4096U, pr::kCut, pr::kLayers);
    const double rate = double(cohort.hits) / double(cohort.hits + cohort.misses);
    check(cohort.evictions == 0U && cohort.misses > strix::exec::kWidthGraphCacheEntries &&
              cohort.misses <= g::kCohortExecutables && rate > 0.98,
          "eight lanes: a bounded key set, > 98% replays (misses " + std::to_string(cohort.misses) + ")");
    const auto pressure = replay<strix::exec::kWidthGraphCacheEntries>(8U, 4096U, pr::kCut, pr::kLayers);
    check(pressure.evictions > 0U && pressure.misses > cohort.misses,
          "the default cache evicts closing-round keys: they are captured again, never replayed stale");
}
}  // namespace

int main() {
    decode_topology();
    verify_topology();
    invalidation();
    declines();
    replay_rate();
    if (failures) return 1;
    std::cout << "ernie_step_graph_plan_tests PASS\n";
    return 0;
}
