#include "strix/cohort_step_plan.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/serve/cohort_regimes.hpp"
#include "strix/serve/cohort_budget_tail.hpp"
#include "strix/cohort_small_plan.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <random>
#include <source_location>
#include <string>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include "strix/levers.hpp"

namespace {
void require(bool pass, std::source_location at = std::source_location::current()) {
    if (!pass) throw std::runtime_error("cohort step plan mismatch at line " + std::to_string(at.line()));
}
static_assert(strix::cohort_row_split(24U)[1].offset == 16U);
static_assert(strix::cohort_row_split(15U)[0].rows == 16U);
static_assert(strix::cohort_row_split(31U)[0].rows == 32U);
// The exact QSA cohort form takes every round above 8 rows up to kQsaMergedVerifyRows (128): multiples of 16
// without padding, and irregular totals (9..128) with the irregular tile; never <= 8, > 128, dense F16 / trellis
// or without the exact batch.
static_assert(!strix::known_window_qsa_exact_wide(true, false, false, 8U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 9U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 10U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 12U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 16U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 24U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 32U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 33U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 34U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 64U, true));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 128U, true));
static_assert(!strix::known_window_qsa_exact_wide(true, false, false, 129U, true));
static_assert(!strix::known_window_qsa_exact_wide(false, false, false, 12U, true));
static_assert(!strix::known_window_qsa_exact_wide(true, true, false, 12U, true));
static_assert(!strix::known_window_qsa_exact_wide(true, false, true, 16U, true));
static_assert(!strix::known_window_qsa_exact_wide(true, false, false, 12U, false));
static_assert(!strix::known_window_qsa_exact_wide(true, false, false, 34U, false));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 16U, false));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 48U, false));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 64U, false));
static_assert(strix::known_window_qsa_exact_wide(true, false, false, 128U, false));
// A served C4 / C8 TURBO window (no dense A8) now plans the 16-row step: with the QSA term complete the planner keeps
// cohort_step_rows() instead of the owner width.
static_assert(strix::cohort_plan_step_rows(16U, false, strix::known_window_qsa_exact_wide(true, false, false, 16U, true), 8U) == 16U);
// Merged verify form of the exact QSA tile: C8..C64 (up to 128 rows, 64 sessions via Qsa2DescriptorRing) take it;
// it needs the merged prelude, its switch and no split-K, and fits the descriptor ring tables (<= 128 rows, <= 64 sessions).
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 16U, 8U}));
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 32U, 16U}));
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 32U, 4U}));   // 4 x 8 rows
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 12U, 3U}));   // irregular 8 + 2 + 2
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 34U, 17U}));  // C17 R2 via descriptor ring
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 64U, 32U}));  // C32 R2 via descriptor ring
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 128U, 64U})); // C64 R2: full ring capacity
static_assert(strix::known_window_qsa_merged_verify({true, true, false, 128U, 16U})); // 16 x 8 rows
static_assert(!strix::known_window_qsa_merged_verify({false, true, false, 16U, 8U})); // prelude off: per-session
static_assert(!strix::known_window_qsa_merged_verify({true, false, false, 16U, 8U})); // STRIX_COHORT_QSA2_VERIFY=0
static_assert(!strix::known_window_qsa_merged_verify({true, true, true, 16U, 8U}));   // FAST split-K verify form
static_assert(!strix::known_window_qsa_merged_verify({true, true, false, 8U, 4U}));   // <= 8 rows: not the exact tile
static_assert(!strix::known_window_qsa_merged_verify({true, true, false, 129U, 64U})); // beyond ring row capacity
static_assert(!strix::known_window_qsa_merged_verify({true, true, false, 128U, 65U})); // beyond ring session capacity
static_assert(!strix::known_window_qsa_merged_verify({true, true, false, 16U, 1U}));
static_assert(strix::kQsaMergedVerifyRows == 128U && strix::kQsaMergedVerifySessions == 64U);
// Route of one QSA cohort tile under the default switches (merged prelude automatic from 3 sessions, merged verify on,
// no split-K, irregular tile on): which part 2 branch a served round of these window sizes takes, or chunked when the
// wide QSA step is not admitted (each owner-width chunk then runs its own tile).
enum class StepRoute { merged_verify, prelude_per_session, per_session, chunked };
constexpr StepRoute qsa_step_route(std::initializer_list<std::size_t> windows, bool irregular_tile) {
    std::size_t total = 0;
    for (const auto rows : windows) {
        if (rows != 2U && rows != 4U && rows != 8U) return StepRoute::chunked;  // cohort_wide_step member rule
        total += rows;
    }
    if (!strix::known_window_qsa_exact_wide(true, false, false, total, irregular_tile)) return StepRoute::chunked;
    const bool prelude = strix::known_window_qsa_merge_part2(-1, windows.size());
    const bool verify = strix::known_window_qsa_merged_verify({prelude, true, false, total, windows.size()});
    switch (strix::known_window_qsa_tile_route({true, prelude, verify, false, false})) {
    case strix::QsaTileRoute::merged_verify: return StepRoute::merged_verify;
    case strix::QsaTileRoute::prelude_per_session: return StepRoute::prelude_per_session;
    default: return StepRoute::per_session;
    }
}
// C8 R16 (8 x R2) and R32 (8 x R4), and mixed windows that sum to 16 / 32: every lane in the merged verify form.
static_assert(qsa_step_route({2, 2, 2, 2, 2, 2, 2, 2}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route({4, 4, 4, 4, 4, 4, 4, 4}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route({4, 4, 2, 2, 2, 2}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route({8, 4, 4, 4, 4, 2, 2, 2, 2}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route(std::initializer_list<std::size_t>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, true) ==
    StepRoute::merged_verify);  // C16 R2: one 32-row tile
// Irregular totals (a lane clipped or gone: 6 x R2 = 12, 7 x R2 = 14, 8 + 8 + 4 + 2 + 2 = 24): merged verify with the
// irregular tile (default), owner-width chunks without it (STRIX_COHORT_QSA_IRREGULAR_TILE=0, the former default).
static_assert(qsa_step_route({2, 2, 2, 2, 2, 2}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route({2, 2, 2, 2, 2, 2, 2}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route({8, 8, 4, 2, 2}, true) == StepRoute::merged_verify);
static_assert(qsa_step_route({2, 2, 2, 2, 2, 2}, false) == StepRoute::chunked);
static_assert(qsa_step_route({8, 8, 4, 2, 2}, false) == StepRoute::chunked);
// Two sessions keep the per-session part 2 (the automatic merged prelude starts at three); a 1- or 3-row window and
// a step of <= 8 rows never take the wide QSA step.
static_assert(qsa_step_route({8, 8}, true) == StepRoute::per_session);
static_assert(qsa_step_route({8, 4}, true) == StepRoute::per_session);
static_assert(qsa_step_route({2, 2, 2, 2, 1}, true) == StepRoute::chunked);
static_assert(qsa_step_route({2, 2, 2, 2}, true) == StepRoute::chunked);
static_assert(qsa_step_route({4, 4, 4, 4, 4, 4, 4, 4, 2}, true) == StepRoute::merged_verify);  // 34 rows: admitted via descriptor ring
static_assert(qsa_step_route({4, 4, 4, 4, 4, 4, 4, 4, 2}, false) == StepRoute::chunked);       // 34 rows without irregular tile
static_assert(qsa_step_route({8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}, false) == StepRoute::merged_verify);  // 128 rows: full ring
static_assert(qsa_step_route({8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2}, true) == StepRoute::chunked);     // 130 rows: past 128
// The non-exact (dense A8 / <= 8-row) tile: merged part 2, the segment schedule, else per session.
static_assert(strix::known_window_qsa_tile_route({false, false, false, true, true}) == strix::QsaTileRoute::merged_part2);
static_assert(strix::known_window_qsa_tile_route({false, false, false, false, true}) == strix::QsaTileRoute::segments);
static_assert(strix::known_window_qsa_tile_route({false, false, false, false, false}) == strix::QsaTileRoute::per_session);
static_assert(strix::known_window_qsa_tile_route({true, false, true, true, true}) == strix::QsaTileRoute::per_session);
static_assert(strix::known_window_qsa_merge_part2(1, 2U) && !strix::known_window_qsa_merge_part2(0, 8U) &&
              strix::known_window_qsa_merge_part2(-1, 3U) && !strix::known_window_qsa_merge_part2(-1, 2U));
// The census reads and resets: routes then pools, in enum order.
void check_qsa_tile_census() {
    static_cast<void>(strix::known_window_qsa_tile_census_take());
    strix::known_window_qsa_tile_census_add(strix::QsaTileRoute::merged_verify);
    strix::known_window_qsa_tile_census_add(strix::QsaTileRoute::merged_verify);
    strix::known_window_qsa_tile_census_add(strix::QsaTileRoute::segments);
    strix::known_window_qsa_tile_census_add(strix::QsaTilePool::window);
    strix::known_window_qsa_tile_census_add(strix::QsaTilePool::none);
    const auto first = strix::known_window_qsa_tile_census_take();
    require(first == std::array<std::uint32_t, 8>{2U, 0U, 0U, 0U, 1U, 0U, 1U, 1U});
    const auto second = strix::known_window_qsa_tile_census_take();
    require(second == std::array<std::uint32_t, 8>{});
}
// Wide row launchers pack whole sessions, in order, into launches of at most `capacity` rows (C8 x 2 rows on the
// exact 8-row HC launch: 8 + 8 rows; a session never straddles two launches; every row is covered once).
void check_session_tiles() {
    using V = std::vector<std::size_t>;
    const std::vector<std::uint32_t> c8(8U, 2U);
    require(strix::cohort_session_tiles(c8, 8U) == V{4U, 8U});
    require(strix::cohort_session_tiles(c8, 32U) == V{8U});
    require(strix::cohort_session_tiles(std::vector<std::uint32_t>{4U, 2U, 4U, 8U, 2U}, 8U) == V{2U, 3U, 4U, 5U});
    require(strix::cohort_session_tiles(std::vector<std::uint32_t>{}, 8U).empty());
    bool refused = false;
    try { (void)strix::cohort_session_tiles(std::vector<std::uint32_t>{2U, 9U}, 8U); } catch (const std::invalid_argument&) { refused = true; }
    require(refused);
    refused = false;
    try { (void)strix::cohort_session_tiles(std::vector<std::uint32_t>{0U}, 8U); } catch (const std::invalid_argument&) { refused = true; }
    require(refused);
    std::mt19937 random(7U);
    for (int trial = 0; trial < 500; ++trial) {
        const std::uint32_t capacity = trial % 2 ? 8U : 32U;
        std::vector<std::uint32_t> rows(1U + random() % 64U);
        for (auto& r : rows) r = std::array<std::uint32_t, 3>{2U, 4U, 8U}[random() % 3U];
        const auto ends = strix::cohort_session_tiles(rows, capacity);
        require(!ends.empty() && ends.back() == rows.size());
        std::size_t first = 0;
        for (std::size_t t = 0; t < ends.size(); ++t) {
            require(ends[t] > first);
            std::uint32_t sum = 0;
            for (std::size_t s = first; s < ends[t]; ++s) sum += rows[s];
            require(sum <= capacity);
            // greedy: the next session would not have fit
            if (t + 1U < ends.size()) require(sum + rows[ends[t]] > capacity);
            first = ends[t];
        }
    }
}
void check_row_splits() {
    constexpr std::array<std::array<std::size_t, 3>, 23> expected{{
        {8,1,0}, {8,2,0}, {8,3,0}, {8,4,0}, {8,5,0}, {8,6,0}, {16,0,0}, // 9..15
        {16,0,0}, {16,1,0}, {16,2,0}, {16,3,0}, {16,4,0}, {16,5,0}, {16,6,0}, {16,7,0}, {16,8,0}, // 16..24
        {16,8,1}, {16,8,2}, {16,8,3}, {16,8,4}, {16,8,5}, {16,8,6}, {32,0,0} // 25..31
    }};
    for (std::size_t count = 0; count <= 32U; ++count) {
        const auto plan = strix::cohort_row_split(count);
        std::size_t total = 0;
        bool unused = false;
        for (std::size_t i = 0; i < plan.size(); ++i) {
            const auto& launch = plan[i];
            if (i >= 3U) require(launch.rows == 0U);  // the narrow band never needs the wide entries
            else if (count >= 9U && count <= 31U) require(launch.rows == expected[count - 9U][i]);
            else require(launch.rows == (i == 0U ? count : 0U));
            if (launch.rows == 0U) {
                unused = true;
                require(launch.offset == 0U);
                continue;
            }
            require(!unused && launch.offset == total);
            require(launch.rows <= 8U || launch.rows == 16U || launch.rows == 32U);
            total += launch.rows;
        }
        require(total == count + (count == 15U || count == 31U ? 1U : 0U));
    }
    // 33..128 rows: full 32-row launches, then the narrow rule on the tail (incl. its 15/31 pad).
    for (std::size_t count = 33U; count <= 128U; ++count) {
        const auto plan = strix::cohort_row_split(count);
        const auto full = (count - 1U) / 32U;
        const auto tail = strix::cohort_row_split(count - full * 32U);
        std::size_t total = 0;
        for (std::size_t i = 0; i < plan.size(); ++i) {
            if (i < full) require(plan[i].offset == i * 32U && plan[i].rows == 32U);
            else if (i - full < 3U) require(plan[i].rows == tail[i - full].rows &&
                (plan[i].rows == 0U || plan[i].offset == full * 32U + tail[i - full].offset));
            else require(plan[i].rows == 0U);
            total += plan[i].rows;
        }
        const auto rest = count - full * 32U;
        require(total == count + (rest == 15U || rest == 31U ? 1U : 0U) && total <= 128U);
    }
    static_assert(strix::cohort_row_split(127U)[3].offset == 96U && strix::cohort_row_split(127U)[3].rows == 32U);
    static_assert(strix::cohort_row_split(126U)[5].offset == 120U && strix::cohort_row_split(126U)[5].rows == 6U);
    require(strix::cohort_row_split(33U)[1].offset == 32U && strix::cohort_row_split(33U)[1].rows == 1U);
    bool rejected = false;
    try { static_cast<void>(strix::cohort_row_split(129U)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
}
// Wide tile: the 32-row tile reproduces the GDN cohort's former unsplit rule; the 64-row tile covers the same rows in
// order with ceil(rows / 64) weight sweeps, pads only inside 128 rows, and leaves 1..32-row steps unchanged.
void check_tile_plan() {
    static_assert(strix::cohort_tile_plan(64U, 64U)[0].rows == 64U && strix::cohort_tile_plan(64U, 64U)[1].rows == 0U);
    static_assert(strix::cohort_tile_plan(128U, 64U)[1].offset == 64U && strix::cohort_tile_plan(128U, 64U)[2].rows == 0U);
    static_assert(strix::cohort_tile_plan(70U, 64U)[1].rows == 6U && strix::cohort_tile_plan(81U, 64U)[1].rows == 32U);
    for (std::size_t count = 0; count <= 128U; ++count) {
        std::array<strix::CohortRowLaunch, strix::kCohortRowSplitMax> legacy{};
        if (count) {
            std::size_t offset = 0, launch = 0;
            for (; count - offset > 32U; offset += 32U) legacy[launch++] = {offset, 32U};
            const auto tail = count - offset;
            legacy[launch] = {offset, tail <= 8U ? tail : tail <= 16U ? 16U : 32U};
        }
        const auto narrow = strix::cohort_tile_plan(count, 32U);
        for (std::size_t i = 0; i < legacy.size(); ++i)
            require(narrow[i].offset == legacy[i].offset && narrow[i].rows == legacy[i].rows);
        const auto wide = strix::cohort_tile_plan(count, 64U);
        std::size_t sweeps = 0, next = 0, end = 0;
        for (const auto& launch : wide) {
            if (launch.rows == 0U) continue;
            require(launch.offset == next && launch.rows <= 64U &&
                (launch.rows <= 8U || launch.rows == 16U || launch.rows == 32U || launch.rows == 64U));
            next += launch.rows;
            end = launch.offset + launch.rows;
            ++sweeps;
        }
        require(end >= count && end <= 128U && sweeps == (count + 63U) / 64U);
        if (count <= 32U)
            for (std::size_t i = 0; i < wide.size(); ++i)
                require(wide[i].offset == narrow[i].offset && wide[i].rows == narrow[i].rows);
    }
    bool rejected = false;
    try { static_cast<void>(strix::cohort_tile_plan(16U, 48U)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
}
void check_combine_joins() {
    struct Owner {
        int id;
        std::array<bool, 2> pending{};
    };
    Owner first{1}, last{2}, joiner{3}, replacement{4};
    Owner chunk_a{5}, chunk_b{6};
    std::vector<int> waits;
    const auto owner = [](Owner* member) -> Owner& { return *member; };
    const auto wait = [&](Owner& source, std::uint32_t layer) {
        if (!source.pending.at(layer)) return;
        waits.push_back(source.id);
        source.pending[layer] = false;
    };
    const auto combine = [&](std::span<Owner* const> primaries, std::span<Owner*> members,
                             std::uint32_t layer, const std::vector<int>& expected) {
        waits.clear();
        strix::join_cohort_combine(primaries, members, layer, owner, wait);
        require(waits == expected);
    };

    // A two-client window can bind an individual producer and a chunk primary.
    // Membership is leased until the combine, then it can change at a boundary.
    Owner* first_primary[]{&chunk_a};
    Owner* pair[]{&first, &last};
    first.pending[0] = true;
    chunk_a.pending[0] = true;
    last.pending[1] = true;
    combine(first_primary, pair, 0, {5, 1});
    combine(first_primary, pair, 1, {2});

    // Two more clients join the next window. A wide combine waits for both
    // chunk primaries and any member-local producers on the same layer.
    Owner* both_primaries[]{&chunk_a, &chunk_b};
    Owner* four[]{&first, &last, &joiner, &replacement};
    chunk_a.pending[0] = chunk_b.pending[0] = true;
    last.pending[0] = replacement.pending[0] = true;
    combine(both_primaries, four, 0, {5, 6, 2, 4});

    // Two clients leave. Two singleton chunks need no primaries and neither
    // a departed client nor the old primary can contribute a stale wait.
    Owner* no_primaries[]{nullptr, nullptr};
    Owner* survivors[]{&first, &replacement};
    replacement.pending[0] = true;
    combine(no_primaries, survivors, 0, {4});
    combine(no_primaries, survivors, 0, {});

    first.pending[0] = true;
    replacement.pending[0] = true;
    bool threw = false;
    try {
        strix::join_cohort_combine(std::span<Owner* const>(no_primaries), std::span<Owner*>(survivors), 0,
            owner, [](Owner&, std::uint32_t) { throw std::runtime_error("wait failed"); });
    } catch (const std::runtime_error&) { threw = true; }
    require(threw && first.pending[0] && replacement.pending[0]);
}
void check(std::span<const std::uint32_t> rows, std::size_t old_steps, std::size_t new_steps) {
    const auto old_plan = strix::cohort_step_plan(rows, 8U);
    const auto new_plan = strix::cohort_step_plan(rows, 16U);
    require(old_plan.size() == old_steps && new_plan.size() == new_steps);
    // Row identity is (session, window offset); preserve every complete session
    // window in order, including its padding rows, across both execution plans.
    std::vector<std::pair<std::size_t, std::uint32_t>> reference;
    for (std::size_t session = 0; session < rows.size(); ++session)
        for (std::uint32_t offset = 0; offset < rows[session]; ++offset) reference.emplace_back(session, offset);
    for (const auto* plan : {&old_plan, &new_plan}) {
        std::vector<std::pair<std::size_t, std::uint32_t>> actual;
        const std::uint32_t cap = plan == &old_plan ? 8U : 16U;
        for (const auto& chunk : *plan) {
            std::uint32_t total = 0;
            for (const auto session : chunk) {
                total += rows[session];
                for (std::uint32_t offset = 0; offset < rows[session]; ++offset) actual.emplace_back(session, offset);
            }
            require(total <= cap);
            require(chunk.size() < 2U || total == 4U || total == 8U || total == 16U);
        }
        require(actual == reference);
    }
}

// The joint cycle's pass plan (cohort_budget_groups + cohort_step_chunks) equals the batch runner's former inline plan
// (budget_cohorts before the move to the shared header): same groups, chunks, primaries and owner queries in the same
// order, so the private route's passes are unchanged and the serve cohort route plans the same passes.
struct FakeOwner { std::size_t member; std::uint32_t rows; };
struct OwnerBook {
    std::map<std::pair<std::size_t, std::uint32_t>, std::shared_ptr<FakeOwner>> owners;
    std::vector<std::pair<std::size_t, std::uint32_t>> calls;
    std::uint32_t largest = 8;  // owners of more rows do not exist
    std::shared_ptr<FakeOwner> get(std::size_t member, std::uint32_t rows) {
        calls.emplace_back(member, rows);
        if (rows > largest) return nullptr;
        auto& o = owners[{member, rows}];
        if (!o) o = std::make_shared<FakeOwner>(FakeOwner{member, rows});
        return o;
    }
};
struct PlannedChunk { std::vector<std::size_t> members; const FakeOwner* primary; };
using JointPlan = std::vector<std::vector<PlannedChunk>>;  // per budget group, members = input indices
JointPlan reference_plan(const std::vector<std::uint32_t>& rows, std::uint32_t budget, OwnerBook& book) {
    std::vector<std::vector<std::size_t>> groups;
    const auto sum_of = [&](const std::vector<std::size_t>& g) { std::uint32_t s = 0; for (auto i : g) s += rows[i]; return s; };
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i]) continue;
        bool placed = false;
        for (auto& g : groups) if (sum_of(g) + rows[i] <= budget) { g.push_back(i); placed = true; break; }
        if (!placed) groups.push_back({i});
    }
    JointPlan plan;
    for (const auto& g : groups) {
        auto& out = plan.emplace_back();
        std::vector<std::uint32_t> counts;
        for (auto i : g) counts.push_back(rows[i]);
        std::vector<const FakeOwner*> used;
        for (auto i : g) used.push_back(book.get(i, rows[i]).get());
        for (const auto& indices : strix::cohort_step_plan(counts, 16U)) {
            PlannedChunk c{{}, nullptr};
            for (auto j : indices) c.members.push_back(g[j]);
            if (c.members.size() >= 2U) {
                const auto total = sum_of(c.members);
                for (auto i : g) {
                    auto o = book.get(i, std::min(total, 8U));
                    if (o && std::find(used.begin(), used.end(), o.get()) == used.end()) { c.primary = o.get(); used.push_back(o.get()); break; }
                }
            }
            out.push_back(std::move(c));
        }
    }
    return plan;
}
JointPlan shared_plan(const std::vector<std::uint32_t>& rows, std::uint32_t budget, OwnerBook& book) {
    JointPlan plan;
    for (const auto& g : strix::cohort_budget_groups(rows, budget)) {
        auto& out = plan.emplace_back();
        std::vector<std::uint32_t> counts;
        for (auto i : g) counts.push_back(rows[i]);
        const auto steps = strix::cohort_step_chunks<FakeOwner>(counts, 16U, 8U,
            [&](std::size_t k, std::uint32_t n) { return book.get(g[k], n); });
        for (const auto& step : steps) {
            PlannedChunk c{{}, step.primary.get()};
            for (auto j : step.members) c.members.push_back(g[j]);
            out.push_back(std::move(c));
        }
    }
    return plan;
}
void check_joint_plan() {
    std::mt19937 rng(1129U);
    const std::array<std::uint32_t, 4> choices{0U, 2U, 4U, 8U};
    std::size_t cases = 0, shared_steps = 0;
    for (std::uint32_t largest : {8U, 4U}) for (std::uint32_t budget : {16U, 32U}) for (int trial = 0; trial < 4000; ++trial) {
        std::vector<std::uint32_t> rows(1U + rng() % 16U);
        for (auto& r : rows) r = choices[rng() % choices.size()];
        std::stable_sort(rows.begin(), rows.end(), std::greater<>());
        OwnerBook a, b;
        a.largest = b.largest = largest;
        const auto expected = reference_plan(rows, budget, a);
        const auto actual = shared_plan(rows, budget, b);
        require(expected.size() == actual.size() && a.calls == b.calls);
        for (std::size_t g = 0; g < expected.size(); ++g) {
            require(expected[g].size() == actual[g].size());
            for (std::size_t c = 0; c < expected[g].size(); ++c) {
                require(expected[g][c].members == actual[g][c].members);
                const auto* e = expected[g][c].primary;
                const auto* x = actual[g][c].primary;
                require(!e == !x && (!e || (e->member == x->member && e->rows == x->rows)));
                // A shared step's owner is idle: nobody verifies with it in this cycle.
                if (const auto* p = actual[g][c].primary) {
                    ++shared_steps;
                    for (auto i : actual[g][c].members) require(!(p->member == i && p->rows == rows[i]));
                }
            }
        }
        ++cases;
    }
    // C8 at 2 rows per lane: ONE 16-row step on an idle 8-row owner (the small plan needs two 8-row passes).
    OwnerBook book;
    const std::vector<std::uint32_t> c8(8U, 2U);
    const auto plan = shared_plan(c8, 32U, book);
    require(plan.size() == 1U && plan[0].size() == 1U && plan[0][0].members.size() == 8U && plan[0][0].primary &&
            plan[0][0].primary->rows == 8U);
    // C8 at 4 rows: two 16-row steps, each on its own idle 8-row owner.
    const auto c8w = shared_plan(std::vector<std::uint32_t>(8U, 4U), 32U, book);
    require(c8w.size() == 1U && c8w[0].size() == 2U && c8w[0][0].primary && c8w[0][1].primary &&
            c8w[0][0].primary != c8w[0][1].primary);
    // C4 at 8 rows: every 8-row owner is busy, so no lane shares (why a sharing lane holds at most 4 rows).
    const auto c4 = shared_plan(std::vector<std::uint32_t>(4U, 8U), 32U, book);
    for (const auto& c : c4[0]) require(!c.primary);
    // Draft caps by live lanes = the joint cycle's capacity; budget 8 is the former one-owner table {7, 3, 1}.
    require((strix::cohort_draft_rows_by_live(32U, 8U, 8U) == std::vector<std::uint32_t>{7, 3, 3, 3, 3, 3, 3, 3}));
    require((strix::cohort_draft_rows_by_live(16U, 8U, 8U) == std::vector<std::uint32_t>{7, 3, 3, 3, 1, 1, 1, 1}));
    require((strix::cohort_draft_rows_by_live(8U, 8U, 4U) == std::vector<std::uint32_t>{7, 3, 1, 1}));
    require(strix::cohort_draft_rows_by_live(32U, 8U, 16U).back() == 1U);
    // At C16 one proposal per lane yields one 32-row union, with two distinct
    // primaries for operators limited to 16 physical rows.
    const auto drafts = strix::cohort_draft_rows_for_width(32U, 8U, 16U);
    const auto c16 = shared_plan(std::vector<std::uint32_t>(16U, 1U + drafts), 32U, book);
    require(drafts == 1U && c16.size() == 1U && c16[0].size() == 2U);
    require(c16[0][0].members.size() == 8U && c16[0][1].members.size() == 8U);
    require(c16[0][0].primary && c16[0][1].primary && c16[0][0].primary != c16[0][1].primary);
    const auto c17 = shared_plan(std::vector<std::uint32_t>(17U, 1U + drafts), 32U, book);
    require(c17.size() == 2U && c17[0].size() == 2U && c17[1].size() == 1U);
    require(c17[1][0].members == std::vector<std::size_t>{16U});
    // The priced decoder's draft budget (serve cohort route): one widest cohort step unless STRIX_COHORT_ROWS is set.
    // Its table equals the joint table up to 4 live lanes; from 5 lanes a full round holds at most one step of rows.
    {
        const auto priced = strix::cohort_priced_rows();
        if (::strix::levers::raw("STRIX_COHORT_ROWS") == nullptr) require(priced == strix::cohort_step_rows());
        else require(priced == strix::cohort_joint_rows());
        const auto table = strix::cohort_draft_rows_by_live(std::max(priced, 16U), 8U, 8U);
        const auto joint = strix::cohort_draft_rows_by_live(32U, 8U, 8U);
        if (priced == 16U) {
            require(std::equal(table.begin(), table.begin() + 4, joint.begin()));
            for (std::uint32_t live = 5; live <= 8; ++live) {
                const std::vector<std::uint32_t> full(live, table[live - 1U] + 1U);
                require(table[live - 1U] + 1U == 2U);
                const auto p = shared_plan(full, std::max(priced, 2U * live), book);
                // one budget group of at most one step of rows (16); at 8 lanes exactly one shared step
                require(p.size() == 1U && 2U * live <= 16U);
                if (live == 8U) require(p[0].size() == 1U && p[0][0].members.size() == live);
            }
        }
    }
    require(strix::cohort_budget_groups(std::vector<std::uint32_t>{8, 8, 8, 8, 4, 2, 0}, 32U) ==
            (std::vector<std::vector<std::size_t>>{{0, 1, 2, 3}, {4, 5}}));
    std::cout << "joint plan: " << cases << " cases equal the former inline plan, " << shared_steps << " shared steps\n";
}

void check_wide_width_plan() {
    using strix::cohort_step_plan;
    using strix::cohort_width_limits;
    const auto selected = strix::serve::CohortRegimes::resolve("auto", "17:9:8,32:9:9,33:9:10,64:9:8");
    require(selected.select(17U) == strix::serve::CohortRegime::batched);
    require(selected.select(32U) == strix::serve::CohortRegime::incumbent);
    require(selected.select(33U) == strix::serve::CohortRegime::incumbent);
    require(selected.select(63U) == strix::serve::CohortRegime::incumbent);
    require(selected.select(64U) == strix::serve::CohortRegime::wide);
    require(selected.select(65U) == strix::serve::CohortRegime::incumbent);

    for (std::uint32_t width = 1U; width <= 64U; ++width) {
        const auto& limits = cohort_width_limits(width);
        const auto expected_step = width <= 16U ? 16U : width <= 32U ? 32U : 64U;
        require(limits.step_rows == expected_step && limits.joint_rows == 2U * expected_step);
        const auto budget = std::max(16U, 2U * width);
        const auto draft = strix::cohort_draft_rows_for_width(budget, 8U, width, limits.draft_rows_per_lane);
        require(draft == (width <= 16U ? strix::cohort_draft_rows_for_width(budget, 8U, width) : 3U));

        if (width <= 16U) continue;
        const std::vector<std::uint32_t> anchors(width, 2U);
        require(strix::cohort_budget_groups(anchors, limits.joint_rows).size() == 1U);
        const auto plan = cohort_step_plan(anchors, limits.step_rows);
        require(plan.size() == 2U && plan[0].size() == expected_step / 2U &&
                plan[1].size() == width - plan[0].size());
        std::size_t next = 0;
        for (const auto& bin : plan) for (const auto index : bin) require(index == next++);
        OwnerBook book;
        const auto chunks = strix::cohort_step_chunks<FakeOwner>(anchors, 16U, 8U,
            [&](std::size_t lane, std::uint32_t rows) { return book.get(lane, rows); }, limits.step_rows);
        next = 0;
        for (const auto& chunk : chunks) {
            require(chunk.members.size() <= 8U);
            for (const auto index : chunk.members) require(index == next++);
        }
        require(next == width);
    }
    const std::array<std::uint32_t, 4> ragged{8U, 8U, 4U, 2U};
    require(cohort_step_plan(ragged, 64U) ==
            (std::vector<std::vector<std::size_t>>{{0, 1, 2, 3}}));
    require(cohort_step_plan(ragged, 16U) == (std::vector<std::vector<std::size_t>>{{0, 1}, {2}, {3}}));
}
}
// The planned step (cohort_plan_step_rows): a window that does not run every chunk-shared family wide plans steps of
// at most one owner, so every chunk of two or more sessions has an idle owner holding exactly its rows (the chunk
// family runs once per chunk); a complete window keeps the wide 16-row step (one chunk, the R8 owner leased for it).
static void check_planned_step() {
    using strix::cohort_plan_step_rows;
    static_assert(cohort_plan_step_rows(16U, false, false, 8U) == 8U);
    static_assert(cohort_plan_step_rows(16U, false, true, 8U) == 16U);
    static_assert(cohort_plan_step_rows(16U, true, false, 8U) == 16U);  // STRIX_COHORT_STEP_ROWS=16 as set
    static_assert(cohort_plan_step_rows(8U, false, false, 8U) == 8U);
    static_assert(cohort_plan_step_rows(8U, false, true, 8U) == 8U);
    struct Owner { std::uint32_t rows; };
    for (const bool complete : {false, true}) {
        // owners per session by width (2 / 4 / 8 rows), as each lane's window verifier holds them
        std::vector<std::array<std::shared_ptr<Owner>, 3>> pool(8);
        for (auto& lane : pool) lane = {std::make_shared<Owner>(Owner{2}), std::make_shared<Owner>(Owner{4}),
                                        std::make_shared<Owner>(Owner{8})};
        const auto owner = [&](std::size_t k, std::uint32_t n) -> std::shared_ptr<Owner> {
            return n == 2U ? pool[k][0] : n == 4U ? pool[k][1] : n == 8U ? pool[k][2] : nullptr;
        };
        const std::array<std::uint32_t, 8> rows{2, 2, 2, 2, 2, 2, 2, 2};  // C8, pending + one draft per lane
        const auto steps = strix::cohort_step_chunks<Owner>(rows, cohort_plan_step_rows(16U, false, complete, 8U), 8U, owner);
        require(steps.size() == (complete ? 1U : 2U));
        std::size_t sessions = 0;
        for (const auto& step : steps) {
            std::uint32_t total = 0;
            for (const auto j : step.members) total += rows[j];
            sessions += step.members.size();
            require(step.primary != nullptr);
            // incomplete: the owner holds the chunk's rows (shared once per chunk); complete: one 16-row wide step
            require(complete ? total == 16U && step.primary->rows == 8U : total == 8U && step.primary->rows == total);
        }
        require(sessions == rows.size());
    }
}
// The priced budget (cohort_priced_budget) holds two rows per lane: an 8-row step at C8 still prices one draft per
// lane (the regime cap of k-c8gap TICKET arm B priced 8 / 8 = the certain row only, 0 drafts); the default 16-row
// budget is unchanged at 1..8 lanes. Every selected regime pads an all-plain round of two or more lanes.
static void check_priced_budget() {
    using strix::cohort_draft_rows_for_width;
    using strix::cohort_priced_budget;
    static_assert(cohort_priced_budget(8U, 8U) == 16U);
    static_assert(cohort_priced_budget(16U, 4U) == 16U);
    static_assert(cohort_priced_budget(16U, 12U) == 24U);
    require(cohort_draft_rows_for_width(8U, 8U, 8U) == 0U);  // the incumbent arm-B cap
    require(cohort_draft_rows_for_width(cohort_priced_budget(8U, 8U), 8U, 8U) == 1U);
    // Under the decoder's round class price (FAST / TURBO) the budget is the joint rows: 3 drafts per lane up to C8 (the
    // class price then picks 1 or 3 per round), one at C16 (unchanged); without it the step budget stays.
    require(strix::cohort_priced_rows(false) == strix::cohort_priced_rows());
    if (::strix::levers::raw("STRIX_COHORT_ROWS") == nullptr) {
        require(strix::cohort_priced_rows(true) == strix::cohort_joint_rows());
        if (strix::cohort_joint_rows() == 32U) {
            for (std::uint32_t lanes = 2U; lanes <= 8U; ++lanes)
                require(cohort_draft_rows_for_width(strix::cohort_round_budget(lanes, true), 8U, lanes) == 3U);
            require(cohort_draft_rows_for_width(strix::cohort_round_budget(16U, true), 8U, 16U) == 1U);
        }
    } else {
        require(strix::cohort_priced_rows(true) == strix::cohort_priced_rows());
    }
    for (std::uint32_t lanes = 1U; lanes <= 8U; ++lanes) {
        require(cohort_priced_budget(16U, lanes) == 16U);  // default: the previous cap, unchanged
        require(cohort_draft_rows_for_width(cohort_priced_budget(8U, lanes), 8U, lanes) >= 1U);
    }
    using strix::serve::CohortRegime;
    using strix::serve::CohortRegimes;
    static_assert(CohortRegimes::draft_cap(CohortRegime::speculative, 1U, 1.0) == 7U);
    static_assert(CohortRegimes::draft_cap(CohortRegime::speculative, 8U, 1.0) == 3U);
    static_assert(CohortRegimes::draft_cap(CohortRegime::batched, 12U, 1.0) == 2U);
    static_assert(CohortRegimes::draft_cap(CohortRegime::batched, 24U, 1.0) == 1U);
    const auto trial = CohortRegimes::resolve("on", "", strix::profile::Name::fast);
    require(CohortRegimes::resolve("on", "").admitted_cap(CohortRegime::wide, 32U) == 1U);
    require(CohortRegimes::resolve("on", "", strix::profile::Name::turbo)
                .admitted_cap(CohortRegime::wide, 32U) == 3U);
    const auto measured = CohortRegimes::resolve("auto", "32:2:1");
    require(measured.admitted_cap(measured.select(32U), 32U) == 1U);
    for (unsigned w = 25U; w <= 64U; ++w)
        require(trial.admitted_cap(trial.select(w), w) == (w <= 32U ? 3U : 1U));
    strix::serve::CohortRegimePlanner planner;
    const auto next = [&] { return planner.depth(CohortRegime::wide, 32U, 3U, 0.45); };
    for (unsigned d = 1U; d <= 3U; ++d) {
        require(next() == d);
        for (unsigned i = 0; i < 10U; ++i)
            planner.observe(CohortRegime::wide, 32U, d, d == 2U ? 1.0 : 2.0);
    }
    require(next() == 2U);
    require(planner.depth(CohortRegime::wide, 32U, 1U, 0.9) == 1U);
    require(planner.depth(CohortRegime::wide, 32U, 3U, 0.2) == 0U);
    static_assert(CohortRegimes::draft_cap(CohortRegime::wide, 64U, 0.45) == 1U);
    static_assert(CohortRegimes::draft_cap(CohortRegime::wide, 64U, 0.449) == 0U);
}
// The served step policy per tier (strix::cohort_keep_configured_step): every tier plans at the owner width unless
// STRIX_COHORT_EXACT_CONFIGURED_STEP=1 pins EXACT / quality routes to the configured 16-row / per-member step. Exact wide
// GDN / shared rows (known_window_exact_wide_rows) follow the exact batch lever and decline under any lossy copy.
static void check_exact_step_policy() {
    using strix::cohort_keep_configured_step;
    using strix::cohort_plan_step_rows;
    static_assert(!cohort_keep_configured_step(false, false));  // EXACT default: owner-width plan
    static_assert(cohort_keep_configured_step(false, true));    // EXACT rollback pin
    static_assert(!cohort_keep_configured_step(true, true) && !cohort_keep_configured_step(true, false));  // FAST / TURBO
    // EXACT C8 (16 configured rows, 8-row owners, window not wide-complete): 8-row chunks by default, 16 when pinned.
    static_assert(cohort_plan_step_rows(16U, false, cohort_keep_configured_step(false, false), 8U) == 8U);
    static_assert(cohort_plan_step_rows(16U, false, cohort_keep_configured_step(false, true), 8U) == 16U);
    const char* pin = std::getenv("STRIX_COHORT_EXACT_CONFIGURED_STEP");
    if (!pin) require(!strix::cohort_exact_configured_step_requested());
    require(!strix::known_window_exact_wide_rows(true));
    require(strix::known_window_exact_wide_rows(false) == strix::known_window_exact_batch_enabled());
    if (!std::getenv("STRIX_COHORT_EXACT_BATCH")) require(strix::known_window_exact_wide_rows(false));
}
static void check_budget_tail() {
    using strix::serve::CohortGroup;
    using strix::serve::CohortOutput;
    using strix::serve::cohort_budget_tail_fits;

    std::array<CohortGroup, 8> groups{};
    for (std::size_t k = 0; k < groups.size(); ++k) {
        groups[k].lane = static_cast<std::uint32_t>(k);
        groups[k].reads_scores = false;
        groups[k].output = CohortOutput::greedy;
    }
    const auto any_owner = [](const CohortGroup&, std::uint32_t) { return true; };
    const auto c4 = std::span(groups).first(4U);
    require(cohort_budget_tail_fits(c4, 8U, 8U, any_owner));
    require(cohort_budget_tail_fits(groups, 8U, 16U, any_owner));
    require(!cohort_budget_tail_fits(groups, 8U, 15U, any_owner));
    require(!cohort_budget_tail_fits(c4.first(1U), 8U, 32U, any_owner));

    groups[1].rows = 3U;
    groups[3].rows = 2U;
    groups[6].rows = 5U;
    const std::array<std::uint32_t, 8> expected_owners{2U, 4U, 2U, 2U, 2U, 2U, 8U, 2U};
    const auto exact_owner = [&](const CohortGroup& group, std::uint32_t rows) {
        return rows == expected_owners[group.lane];
    };
    require(cohort_budget_tail_fits(c4, 8U, 10U, exact_owner));
    require(cohort_budget_tail_fits(groups, 8U, 24U, exact_owner));
    require(!cohort_budget_tail_fits(groups, 8U, 23U, exact_owner));
    require(!cohort_budget_tail_fits(groups, 4U, 32U, any_owner));
    require(!cohort_budget_tail_fits(groups, 8U, 32U,
        [](const CohortGroup& group, std::uint32_t) { return group.lane != 0U; }));
    groups[3].reads_scores = true;
    require(!cohort_budget_tail_fits(groups, 8U, 32U, any_owner));
    groups[3].reads_scores = false;
    groups[3].prompt_window = true;
    require(!cohort_budget_tail_fits(groups, 8U, 32U, any_owner));
    groups[3].prompt_window = false;
    groups[3].output = CohortOutput::sampled;
    require(!cohort_budget_tail_fits(groups, 8U, 32U, any_owner));
    groups[3].output = CohortOutput::greedy;
    groups[3].rows = 0U;
    require(!cohort_budget_tail_fits(groups, 8U, 32U, any_owner));

    for (auto& group : groups) group.rows = 2U;
    require(!cohort_budget_tail_fits(groups, 8U, 32U, any_owner));
}

// A C4 thinking-budget / temperature > 0 budget tail (HipMtpCohortBackend::forward_round): uneven windows of plain,
// constrained (selection) and sampled lanes on serial-equivalent owners run as one wide pass. A sampled group arrives
// as a score-reading sampled output; the HIP MTP backend decides its rows in its own window and serves no final
// scores, so its view of the group is a greedy row reader (cohort_window_sampled_as_greedy).
static void check_budget_tail_policy_lanes() {
    using strix::serve::CohortGroup;
    using strix::serve::CohortOutput;
    using strix::serve::cohort_budget_tail_fits;
    enum class Kind { plain, selection, sampler };
    struct Lane { std::uint32_t rows; Kind kind; bool serial_equivalent; bool image_bound; };
    const auto tail_round = [](const std::vector<Lane>& lanes, std::uint32_t physical) {
        std::vector<CohortGroup> groups(lanes.size());
        for (std::size_t k = 0; k < lanes.size(); ++k) {
            groups[k].lane = static_cast<std::uint32_t>(k);
            groups[k].rows = lanes[k].rows;
            groups[k].reads_scores = lanes[k].kind == Kind::sampler;
            groups[k].output = lanes[k].kind == Kind::sampler ? CohortOutput::sampled : CohortOutput::greedy;
        }
        const auto policy = [&](std::uint32_t lane) { return lanes[lane].kind != Kind::plain; };
        const auto admit = [&](const CohortGroup& group, std::uint32_t) {
            const auto& lane = lanes[group.lane];
            return strix::cohort_budget_tail_lane_admitted(group.rows, policy(group.lane), lane.image_bound,
                                                           [&] { return lane.serial_equivalent; });
        };
        const bool raw = cohort_budget_tail_fits(std::span<const CohortGroup>(groups), 8U, physical, admit);
        strix::cohort_window_sampled_as_greedy(std::span(groups),
                                               [&](std::uint32_t lane) { return lanes[lane].kind == Kind::sampler; });
        for (const auto& group : groups) require(group.output == CohortOutput::greedy && !group.reads_scores);
        return std::pair{raw, cohort_budget_tail_fits(std::span<const CohortGroup>(groups), 8U, physical, admit)};
    };
    // 4 lanes of 5/3/8/2 rows: owners 8 + 4 + 8 + 2 = 22 rows <= 48, one pass.
    const std::vector<Lane> mixed{{5U, Kind::selection, true, false}, {3U, Kind::sampler, true, false},
                                  {8U, Kind::plain, true, false}, {2U, Kind::sampler, true, false}};
    auto [raw, view] = tail_round(mixed, 48U);
    require(!raw && view);  // the sampled groups alone decline the generic tail
    require(!tail_round(mixed, 21U).second);  // physical budget still binds
    // Constrained-only round: no sampled group, admitted as is.
    std::tie(raw, view) = tail_round({{3U, Kind::selection, true, false}, {5U, Kind::selection, true, false},
                                 {2U, Kind::plain, true, false}}, 48U);
    require(raw && view);
    // A lone sampled / constrained pending row is never lent a padded owner: the round stays incumbent.
    for (const auto kind : {Kind::selection, Kind::sampler})
        require(!tail_round({{1U, kind, true, false}, {4U, Kind::plain, true, false}}, 48U).second);
    require(tail_round({{1U, Kind::plain, true, false}, {4U, Kind::sampler, true, false}}, 48U).second);
    // A non-serial-equivalent owner or an image lane below its boundary declines the tail.
    require(!tail_round({{3U, Kind::sampler, false, false}, {5U, Kind::plain, true, false}}, 48U).second);
    require(!tail_round({{3U, Kind::selection, true, true}, {5U, Kind::plain, true, false}}, 48U).second);
    // A group outside the window's sampling (a sampled output of a lane the backend does not sample) stays declined.
    std::vector<CohortGroup> foreign(2U);
    foreign[0].rows = 3U;
    foreign[0].output = CohortOutput::sampled;
    foreign[1].lane = 1U;
    foreign[1].rows = 5U;
    foreign[1].reads_scores = false;
    foreign[1].output = CohortOutput::greedy;
    strix::cohort_window_sampled_as_greedy(std::span(foreign), [](std::uint32_t) { return false; });
    require(foreign[0].output == CohortOutput::sampled && foreign[0].reads_scores);
    require(!cohort_budget_tail_fits(std::span<const CohortGroup>(foreign), 8U, 48U,
                                     [](const CohortGroup&, std::uint32_t) { return true; }));
}

// k-agyserve3 finding 1: the padding rows of a padded cohort launch (34 rows -> one 64-row launch: 30 padding rows)
// each own a workspace and an output slice; no two padding rows share an address (the norm dispatch writes one row
// per CTA), for every padded plan of 1..128 rows at both tiles and the narrow split.
void check_pad_layout() {
    constexpr std::uint64_t workspace = (2048U + 2U * 4096U + 2U * 32U) * 4U, output = 2048U * 2U;
    const auto disjoint = [](std::size_t pad, const strix::CohortPadLayout& layout) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
        for (std::size_t r = 0; r < pad; ++r) {
            spans.push_back({layout.workspace(r), layout.workspace(r) + layout.workspace_bytes});
            spans.push_back({layout.output(r), layout.output(r) + layout.output_bytes});
        }
        std::sort(spans.begin(), spans.end());
        for (std::size_t i = 0; i < spans.size(); ++i) {
            require(spans[i].second <= layout.bytes && spans[i].first % 256U == 0U);
            if (i) require(spans[i - 1U].second <= spans[i].first);
        }
    };
    {
        const auto plan = strix::cohort_tile_plan(34U, strix::kCohortWideTileRows);
        require(plan[0].rows == 64U && plan[1].rows == 0U && strix::cohort_plan_padded_rows(plan, 34U) == 64U);
        const auto layout = strix::cohort_pad_layout(30U, workspace, output);
        require(layout.bytes == 30U * layout.stride && layout.workspace(1U) != layout.workspace(0U) &&
                layout.output(29U) + layout.output_bytes == layout.bytes);
        disjoint(30U, layout);
    }
    std::size_t padded_plans = 0;
    for (std::size_t count = 1; count <= strix::kCohortOperatorMaxRows; ++count)
        for (const std::size_t tile : {std::size_t{strix::kCohortNarrowRows}, std::size_t{strix::kCohortWideTileRows}}) {
            const auto plan = strix::cohort_tile_plan(count, tile);
            const auto padded = strix::cohort_plan_padded_rows(plan, count);
            require(padded >= count && padded <= strix::kCohortOperatorMaxRows);
            if (padded == count) continue;
            ++padded_plans;
            disjoint(padded - count, strix::cohort_pad_layout(padded - count, workspace, output));
        }
    for (const std::size_t count : {std::size_t{15U}, std::size_t{31U}})
        require(strix::cohort_plan_padded_rows(strix::cohort_row_split(count), count) == count + 1U);
    require(padded_plans > 0U);
}

// k-agyserve3 finding 8: the split draft / verify / commit route advances the A/B cycle once per round, so a listed
// feature (gdn64) is off on every odd round, as on the legacy whole-cycle route.
void check_ab_rounds() {
    auto& cycle = strix::known_window_cohort_cycle();
    cycle = 0;
    strix::KnownWindowCohortAbRound round;
    std::vector<bool> off;
    for (unsigned r = 0; r < 6U; ++r) {
        round.begin();  // the round's first draft
        round.begin();  // its verify (idempotent)
        off.push_back(strix::known_window_cohort_feature_off_at(true, strix::known_window_cohort_cycle(), "gdnseg,gdn64", "gdn64"));
        require(round.parity() == (r & 1U));
        round.end(1U);  // its commit
    }
    require(off == std::vector<bool>({false, true, false, true, false, true}) && cycle == 6U);
    round.begin();
    round.abandon();  // a discarded round still advances the cycle
    require(cycle == 7U && !round.open());
    require(!strix::known_window_cohort_feature_off_at(false, 1U, "gdn64", "gdn64") &&
            !strix::known_window_cohort_feature_off_at(true, 1U, "gdn640,gdn6", "gdn64") &&
            strix::known_window_cohort_feature_off_at(true, 3U, "gdn64", "gdn64"));
    cycle = 0;
}
// Served UD (a K-quant head with no multi-row form) keeps per-row selectors: its owners carry no greedy replies.
// The cohort gate refused every such member at every width (the first request aborted the server); token selection
// is not an admission fact, and the LM-head step attaches greedy segments only to members that carry replies.
static void check_member_selection_forms() {
    strix::KnownWindowCohortMember ud{true, true, 4U, 4U, 0U, true, false};
    strix::KnownWindowCohortMember q4k = ud;
    q4k.greedy_replies = true;
    require(strix::known_window_cohort_member_admitted(ud));
    require(strix::known_window_cohort_member_admitted(q4k));
    ud.active_rows = 3U;
    require(strix::known_window_cohort_member_admitted(ud));
    // Every other clause still refuses.
    for (int clause = 0; clause < 5; ++clause) {
        auto m = q4k;
        if (clause == 0) m.complete = false;
        if (clause == 1) m.idle = false;
        if (clause == 2) m.tokens = 2U;
        if (clause == 3) m.active_rows = 5U;
        if (clause == 4) m.same_model = false;
        require(!strix::known_window_cohort_member_admitted(m));
    }
    const auto has = [](const strix::KnownWindowCohortMember& m) { return m.greedy_replies; };
    const std::array<strix::KnownWindowCohortMember, 3> all{q4k, q4k, q4k};
    require(strix::known_window_cohort_greedy_members(all, has) == std::vector<std::size_t>{0U, 1U, 2U});
    const std::array<strix::KnownWindowCohortMember, 3> none{ud, ud, ud};
    require(strix::known_window_cohort_greedy_members(none, has).empty());
    const std::array<strix::KnownWindowCohortMember, 3> mixed{ud, q4k, ud};
    require(strix::known_window_cohort_greedy_members(mixed, has) == std::vector<std::size_t>{1U});
}

// One chunk of at most eight rows hands its routed experts to the round union only when it holds padding rows.
static void check_small_union_trim() {
    using strix::cohort_small_union_refused;
    // C2 / C4 target-only rounds: 2 / 4 plain lanes on padded R2 owners in one R4 / R8 chunk.
    static_assert(!cohort_small_union_refused(false, 4U, 1U, 2U, true));
    static_assert(!cohort_small_union_refused(false, 8U, 1U, 4U, true));
    // A 3-row window on an R4 owner beside a plain lane (6 rows repaired to 8, 4 active).
    static_assert(!cohort_small_union_refused(false, 8U, 1U, 4U, true));
    // No padding: the primary keeps its window form, as before.
    static_assert(cohort_small_union_refused(false, 4U, 1U, 4U, true));
    static_assert(cohort_small_union_refused(false, 8U, 1U, 8U, true));
    // Off switch: the incumbent rule for every active count.
    for (const std::uint32_t total : {4U, 6U, 8U})
        for (std::size_t active = 1; active <= total; ++active)
            require(cohort_small_union_refused(false, total, 1U, active, false));
    // Unchanged by the trim: the exact rows profile, two or more chunks, rounds above eight rows.
    for (const bool trim : {false, true}) {
        for (std::size_t active = 1; active <= 8U; ++active) {
            require(!cohort_small_union_refused(true, 8U, 1U, active, trim));
            require(!cohort_small_union_refused(false, 8U, 2U, active, trim));
            require(!cohort_small_union_refused(false, 6U, 2U, std::min<std::size_t>(active, 6U), trim));
        }
        require(!cohort_small_union_refused(false, 9U, 1U, 9U, trim));
        require(!cohort_small_union_refused(false, 16U, 1U, 8U, trim));
    }
}
// A budget-tail group of six owner rows grows one lane's owner so the group shares one 8-row primary.
static void check_tail_repair() {
    const auto all = [](std::size_t, std::uint32_t) { return true; };
    const auto none = [](std::size_t, std::uint32_t) { return false; };
    const auto bins = [](const std::vector<std::uint32_t>& rows) { return strix::cohort_step_plan(rows, 8U).size(); };
    {
        // A drafting lane on R4 beside a plain lane on a padded R2: two lone chunks before, one chunk after.
        std::vector<std::uint32_t> rows{4U, 2U};
        require(bins(rows) == 2U);
        require(strix::cohort_tail_repair(std::span(rows), all) == 8U);
        require(rows == std::vector<std::uint32_t>{4U, 4U} && bins(rows) == 1U);
    }
    {
        // Three plain lanes: a chunk of two and a lone lane before, one chunk after; the last lane grows.
        std::vector<std::uint32_t> rows{2U, 2U, 2U};
        require(bins(rows) == 2U);
        require(strix::cohort_tail_repair(std::span(rows), all) == 8U);
        require(rows == std::vector<std::uint32_t>{2U, 2U, 4U} && bins(rows) == 1U);
    }
    {
        // The smallest lane is asked first; a lane that cannot grow leaves the next one. [4, 2]: lane 1 to 4 only.
        std::vector<std::pair<std::size_t, std::uint32_t>> asked;
        std::vector<std::uint32_t> rows{2U, 2U, 2U};
        const auto total = strix::cohort_tail_repair(std::span(rows), [&](std::size_t k, std::uint32_t grown) {
            asked.push_back({k, grown});
            return k == 0U;
        });
        require(total == 8U && rows == std::vector<std::uint32_t>{4U, 2U, 2U});
        require(asked == std::vector<std::pair<std::size_t, std::uint32_t>>{{2U, 4U}, {1U, 4U}, {0U, 4U}});
    }
    {
        // No owner fits: the group is unchanged (the planner's lone chunks).
        std::vector<std::uint32_t> rows{4U, 2U};
        require(strix::cohort_tail_repair(std::span(rows), none) == 6U);
        require(rows == std::vector<std::uint32_t>{4U, 2U});
    }
    // Groups that already share a primary, a lone lane and groups above eight rows are never touched or asked.
    for (const auto& fixed : std::initializer_list<std::vector<std::uint32_t>>{
             {2U, 2U}, {4U, 4U}, {4U, 2U, 2U}, {2U, 2U, 2U, 2U}, {2U}, {4U}, {8U}, {8U, 2U}, {4U, 4U, 2U}, {8U, 4U, 2U}}) {
        auto rows = fixed;
        std::uint32_t sum = 0;
        for (const auto r : fixed) sum += r;
        const auto total = strix::cohort_tail_repair(std::span(rows), [](std::size_t, std::uint32_t) -> bool {
            throw std::logic_error("a settled group asked for an owner");
        });
        require(total == sum && rows == fixed);
    }
    // Every repaired group sums to 4 or 8 with owner rows only, and exactly one lane changed.
    for (const auto& open : std::initializer_list<std::vector<std::uint32_t>>{{4U, 2U}, {2U, 2U, 2U}}) {
        auto rows = open;
        const auto total = strix::cohort_tail_repair(std::span(rows), all);
        std::uint32_t sum = 0;
        std::size_t changed = 0;
        for (std::size_t k = 0; k < rows.size(); ++k) {
            sum += rows[k];
            changed += rows[k] != open[k];
            require(rows[k] == 2U || rows[k] == 4U || rows[k] == 8U);
            require(rows[k] >= open[k]);
        }
        require(total == sum && sum == 8U && changed == 1U);
    }
}

int main(int argc, char* argv[]) {
    check_small_union_trim();
    check_tail_repair();
    check_member_selection_forms();
    check_budget_tail();
    check_budget_tail_policy_lanes();
    check_pad_layout();
    check_ab_rounds();
    check_priced_budget();
    check_planned_step();
    check_joint_plan();
    check_wide_width_plan();
    check_row_splits();
    check_session_tiles();
    check_tile_plan();
    check_combine_joins();
    check_qsa_tile_census();
    if (argc > 1) require(strix::cohort_step_rows() == (std::string_view(argv[1]) == "16" ? 16U : 8U));
    check(std::array<std::uint32_t, 8>{2,2,2,2,2,2,2,2}, 2, 1);
    check(std::array<std::uint32_t, 6>{4,4,2,2,2,2}, 2, 1);
    check(std::array<std::uint32_t, 2>{8,8}, 2, 1);
    check(std::array<std::uint32_t, 3>{4,4,4}, 2, 2);
    check(std::array<std::uint32_t, 3>{2,2,2}, 2, 2);
    check(std::array<std::uint32_t, 0>{}, 0, 0);
    check(std::array<std::uint32_t, 1>{8}, 1, 1);
    require(strix::cohort_step_rows() == 8U || strix::cohort_step_rows() == 16U);
    check_exact_step_policy();
    std::cout << "PASS: row order, session windows, padding, step counts and combine admission\n";
}
