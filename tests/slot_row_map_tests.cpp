// Host test of the shared row map of a multi-slot batch (strix/session/slot_row_map.hpp): every row gets its group, its
// position in its slot and its slot's first cache row; groups keep their rows; bad layouts are refused before any work.
#include "strix/session/slot_row_map.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace ss = strix::session;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    // Positions of a long MTP catch-up followed by independent depth rows.
    struct Row { unsigned slot, pos; };
    std::array<Row, 39> draft{};
    for (unsigned i = 0; i < draft.size(); ++i) draft[i] = {i < 17U ? 0U : i - 16U, i};
    for (const auto cap : {8U, 9U, 15U, 16U}) {
        unsigned seen = 0U;
        ss::for_each_slot_row_pass<Row>(draft, cap, 8U, [&](std::span<const Row> pass) {
            CHECK(!pass.empty() && pass.size() <= cap);
            if (seen < 16U) CHECK(pass.size() == 8U);
            if (seen == 16U) CHECK(pass.size() == cap);
            for (const auto& row : pass) CHECK(row.pos == seen++);
        });
        CHECK(seen == draft.size());
    }
    CHECK(throws([&] { ss::for_each_slot_row_pass<Row>(draft, 0U, 8U, [](auto) {}); }));
    CHECK(throws([&] { ss::for_each_slot_row_pass<Row>(draft, 8U, 0U, [](auto) {}); }));
    ss::SlotBook b;
    b.configure(4, 100, 16);
    b.set_committed(2, 7);
    b.set_committed(3, 40);
    const ss::SlotRows g[] = {{2, 3}, {0, 1}, {3, 2}};
    const auto& plan = b.plan(g, 3);
    const ss::SlotRows invalid[] = {{2, 1}, {0, 9}};
    CHECK(throws([&] { (void)b.plan(std::span(invalid), 0U, 8U); }));
    CHECK(b.planned_rows() == 6U && b.committed(2) == 7U && b.pending().empty());
    const auto m = ss::make_row_slot_map(plan, 4, 100);
    CHECK(m.rows == 6 && m.groups == 3);
    // rows 0..2: slot 2 at 7, 8, 9; row 3: slot 0 at 0; rows 4, 5: slot 3 at 40, 41
    const unsigned pos[] = {7, 8, 9, 0, 40, 41}, base[] = {200, 200, 200, 0, 300, 300}, grp[] = {0, 0, 0, 1, 2, 2};
    for (unsigned r = 0; r < 6; ++r) CHECK(m.pos[r] == pos[r] && m.cache_row0[r] == base[r] && m.group_of[r] == grp[r]);
    CHECK(m.row0[0] == 0 && m.count[0] == 3 && m.slot[0] == 2);
    CHECK(m.row0[1] == 3 && m.count[1] == 1 && m.slot[1] == 0);
    CHECK(m.row0[2] == 4 && m.count[2] == 2 && m.slot[2] == 3);
    // Row r of the batch reads cache row cache_row0[r] + k for key k <= pos[r]: the lone slot's rows, offset by the slot.
    for (unsigned r = 0; r < 6; ++r) CHECK(m.cache_row0[r] == m.slot[m.group_of[r]] * 100U);
    b.finish(false);

    using G = ss::SlotBook::Group;
    CHECK(throws([] { (void)ss::make_row_slot_map({}, 4, 100); }));                                   // empty batch
    CHECK(throws([] { (void)ss::make_row_slot_map({G{4, 1, 0, 0}}, 4, 100); }));                     // slot range
    CHECK(throws([] { (void)ss::make_row_slot_map({G{1, 1, 0, 0}, G{1, 1, 1, 0}}, 4, 100); }));      // repeated slot
    CHECK(throws([] { (void)ss::make_row_slot_map({G{0, 2, 0, 0}, G{1, 1, 3, 0}}, 4, 100); }));      // row gap
    CHECK(throws([] { (void)ss::make_row_slot_map({G{0, 0, 0, 0}}, 4, 100); }));                     // empty group
    CHECK(throws([] { (void)ss::make_row_slot_map({G{0, 2, 0, 99}}, 4, 100); }));                    // past capacity
    CHECK(throws([] { (void)ss::make_row_slot_map({G{0, 33, 0, 0}, G{1, 32, 33, 0}}, 4, 100); }));    // 65 rows (> kRowMapRows)
    CHECK(throws([] { (void)ss::make_row_slot_map({G{0, 1, 0, 0}}, 65536, 65536); }));               // 32-bit cache rows
    CHECK(ss::make_row_slot_map({G{0, 1, 0, 0}}, 65535, 65536).cache_row0[0] == 0U);
    CHECK(throws([] { (void)ss::make_row_slot_map(nullptr, 1, 4, 100); }));
    constexpr auto max_u32 = std::numeric_limits<std::uint32_t>::max();
    CHECK(throws([=] { (void)ss::make_row_slot_map({G{0, 1, 0, 0}, G{1, max_u32, 1, 0}}, 2, 100); }));
    // A sparse, very large cache does not require a per-slot allocation.
    const auto sparse = ss::make_row_slot_map({G{max_u32 - 1U, 1, 0, 0}}, max_u32, 1);
    CHECK(sparse.rows == 1 && sparse.groups == 1 && sparse.cache_row0[0] == max_u32 - 1U);
    const auto full = ss::make_row_slot_map({G{0, 32, 0, 0}, G{1, 32, 32, 0}}, 2, 32);
    CHECK(full.rows == 64 && full.groups == 2 && full.pos[63] == 31 && full.cache_row0[63] == 32);
    std::vector<G> wide_groups;
    wide_groups.reserve(ss::kRowMapRows);
    for (std::uint32_t s = 0; s < ss::kRowMapRows; ++s) wide_groups.push_back(G{s, 1U, s, s});
    const auto full_groups = ss::make_row_slot_map(wide_groups, ss::kRowMapRows, 100);
    CHECK(full_groups.rows == ss::kRowMapRows && full_groups.groups == ss::kRowMapRows &&
          full_groups.pos[ss::kRowMapRows - 1U] == ss::kRowMapRows - 1U &&
          full_groups.group_of[ss::kRowMapRows - 1U] == ss::kRowMapRows - 1U);
    wide_groups.push_back(G{ss::kRowMapRows, 1U, ss::kRowMapRows, 0U});
    CHECK(throws([&] { (void)ss::make_row_slot_map(wide_groups, ss::kRowMapRows + 1U, 100); }));       // 65 groups
    std::puts("slot_row_map_tests: OK");
    return 0;
}
