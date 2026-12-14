// Grouped q8_rows windows (strix/core/q8_grouped_rows.hpp), host only:
// 1. Coverage and row identity: for every call of 1..4,200 8-row tiles, the grouped launch (whole 64-row groups) plus
//    the resumed per-group walk store every call row exactly once, and grouped row (y, r) is the row the incumbent walk
//    (hip_gdn_launcher.hip enqueue_gdn_prefill_q8_gates: 64 / 32 / 16 / 8 rows per launch) stores at that launch's r,
//    inside a 64-row launch that starts on the same tile. The tail launches after the groups are the incumbent's.
// 2. Launch count: a 16,384-row window runs 1 launch instead of 256 (the 15,360 launches of a 32K Qwen4 prefill
//    over 30 GDN layers x 2 windows become 60).
// 3. Admission: each form the per-group launch would take instead (dense A8, lane, another wide kernel, the staged
//    form, a bound RotLUT pack) declines, as do 0 and more than 65,535 groups.
// 4. Negative controls: a mapping with the group stride off by one tile, and a resume one tile early, both fail the
//    checker of 1.
#include "strix/core/q8_grouped_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
namespace g = strix::core::q8_grouped_rows;
int failures = 0;
void expect(bool good, const std::string& message) {
    if (!good) { ++failures; std::cerr << "FAIL: " << message << "\n"; }
}

struct Launch { std::size_t tile; unsigned rows; };
// The incumbent walk from tile t.
std::vector<Launch> walk(std::size_t tiles, std::size_t t) {
    std::vector<Launch> out;
    while (t < tiles) {
        const std::size_t left = (tiles - t) * 8U;
        const unsigned rows = left >= 64U ? 64U : left >= 32U ? 32U : left >= 16U ? 16U : 8U;
        out.push_back({t, rows});
        t += rows / 8U;
    }
    return out;
}

using RowOf = std::uint64_t (*)(std::uint64_t group, unsigned rows, unsigned r);
std::uint64_t good_row(std::uint64_t group, unsigned rows, unsigned r) { return g::call_row(group, rows, r); }
std::uint64_t bad_row(std::uint64_t group, unsigned rows, unsigned r) { return group * (rows - 8U) + r; }

// True when grouped + resumed walk is the incumbent walk row for row (same launch start tile, width and r).
bool same_plan(std::size_t tiles, RowOf row_of, long resume_skew) {
    const auto incumbent = walk(tiles, 0U);
    const std::uint32_t groups = g::whole_groups(tiles, 64U);
    const auto resume = static_cast<std::size_t>(static_cast<long>(g::resume_tile(groups, 64U)) + (groups ? resume_skew : 0L));
    std::vector<Launch> grouped;
    for (std::uint32_t y = 0; y < groups; ++y) grouped.push_back({static_cast<std::size_t>(y) * 8U, 64U});
    for (const auto& l : walk(tiles, resume)) grouped.push_back(l);
    if (grouped.size() != incumbent.size()) return false;
    std::vector<unsigned> stores(tiles * 8U, 0U);
    for (std::size_t i = 0; i < grouped.size(); ++i) {
        if (grouped[i].tile != incumbent[i].tile || grouped[i].rows != incumbent[i].rows) return false;
        for (unsigned r = 0; r < grouped[i].rows; ++r) {
            const std::uint64_t incumbent_row = incumbent[i].tile * 8U + r;
            const std::uint64_t row = i < groups ? row_of(i, 64U, r) : grouped[i].tile * 8U + r;
            if (row != incumbent_row || row >= stores.size()) return false;
            ++stores[row];
        }
    }
    for (const unsigned n : stores) if (n != 1U) return false;
    return true;
}

} // namespace

int main() {
    for (std::size_t tiles = 1; tiles <= 4200U; ++tiles)
        expect(same_plan(tiles, good_row, 0L), "grouped plan differs from the incumbent walk at " + std::to_string(tiles) + " tiles");

    // 16,384-row window: 256 whole groups, nothing left for the walk.
    expect(g::whole_groups(2048U, 64U) == 256U, "16K window groups");
    expect(walk(2048U, g::resume_tile(256U, 64U)).empty(), "16K window tail");
    expect(walk(2048U, 0U).size() == 256U, "16K window incumbent launches");
    expect(30U * 2U * (1U + walk(2048U, g::resume_tile(256U, 64U)).size()) == 60U, "32K Qwen4 prefill: 60 launches");
    // Fewer than two groups: the walk alone (one launch either way).
    expect(g::whole_groups(7U, 64U) == 0U && g::whole_groups(8U, 64U) == 0U && g::whole_groups(15U, 64U) == 0U, "single group");
    expect(g::whole_groups(16U, 64U) == 2U && g::whole_groups(23U, 64U) == 2U, "two groups");
    expect(g::whole_groups(100U, 0U) == 0U && g::whole_groups(100U, 12U) == 0U, "rows not whole tiles");
    expect(g::whole_groups(std::size_t{65536U} * 8U, 64U) == 0U && g::whole_groups(std::size_t{65535U} * 8U, 64U) == 65535U,
        "grid y extent");

    // Admission.
    expect(g::admits(false, false, 2U, false, 0U, 256U), "VOPD wide window admitted");
    expect(!g::admits(true, false, 2U, false, 0U, 256U), "dense A8 declines");
    expect(!g::admits(false, true, 2U, false, 0U, 256U), "lane form declines");
    expect(!g::admits(false, false, 1U, false, 0U, 256U), "coef wide kernel declines");
    expect(!g::admits(false, false, 0U, false, 0U, 256U), "per-wave wide kernel declines");
    expect(!g::admits(false, false, 2U, true, 0U, 256U), "staged wide form declines");
    expect(!g::admits(false, false, 2U, false, 1U, 256U), "bound RotLUT pack declines");
    expect(!g::admits(false, false, 2U, false, 0U, 0U) && !g::admits(false, false, 2U, false, 0U, 65536U), "group extent");

    // Negative controls: the checker must reject a wrong mapping and a wrong resume tile.
    int controls = 0;
    controls += same_plan(2048U, bad_row, 0L) ? 0 : 1;
    controls += same_plan(2051U, good_row, -1L) ? 0 : 1;
    controls += same_plan(2051U, good_row, 1L) ? 0 : 1;
    expect(controls == 3, "negative controls rejected " + std::to_string(controls) + " of 3");

    if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
    std::cout << "q8 grouped rows: ok\n";
    return 0;
}
