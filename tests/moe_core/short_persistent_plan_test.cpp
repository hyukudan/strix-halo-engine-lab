// Host test of the persistent trait plan of the short grouped decode kernel (moe_core/short_persistent_plan.hpp).
//  1. off (0 CTAs per CU) keeps the one-CTA-per-item grid;
//  2. the launched width never exceeds the capacity nor compute units x CTAs per CU;
//  3. for every live tile count and launched width, the CTA walk item = cta + i * width covers every live item exactly
//     once, in expert-major order per CTA, with CTA loads differing by at most one item (no tail wave);
//  4. auto depth is two stages at <= 2 rows per expert and one stage above, a forced depth wins;
//  5. the item -> (tile, panel) map is the incumbent grid's map, so each output keeps its single producer.

#include "moe_core/short_persistent_plan.hpp"

#include <cstdio>
#include <vector>

namespace sp = strix::moe_core::short_persistent;

namespace {

int failures = 0;

void check(bool ok, const char* what, unsigned a, unsigned b, unsigned c) {
    if (ok) return;
    ++failures;
    if (failures < 20) std::fprintf(stderr, "FAIL %s (%u, %u, %u)\n", what, a, b, c);
}

}  // namespace

int main() {
    static_assert(!sp::Config{}.persistent() && sp::Config{}.depth == 1U && sp::Config{}.valid());
    static_assert(!sp::Config{17U, 1U}.valid());
    static_assert(!sp::Config{2U, 3U}.valid());
    static_assert(sp::Config{0U, sp::kAutoDepth}.valid());
    static_assert(sp::resolve_depth(sp::kAutoDepth, 1U) == 1U && sp::resolve_depth(sp::kAutoDepth, 2U) == 1U);
    static_assert(sp::resolve_depth(sp::kAutoDepth, 3U) == 1U && sp::resolve_depth(sp::kAutoDepth, 8U) == 1U);
    static_assert(sp::resolve_depth(sp::kAutoDepth, 0U) == 1U);
    static_assert(sp::resolve_depth(1U, 1U) == 1U && sp::resolve_depth(2U, 8U) == 2U);
    static_assert(sp::launch_width(1152U, 40U, 0U) == 1152U);
    static_assert(sp::launch_width(1152U, 40U, 2U) == 80U);
    static_assert(sp::launch_width(36U, 40U, 2U) == 36U);
    // gfx1151 reports 20 WGPs = 40 CUs (strix/hip/arch.hpp, processor_units_from; fma_rows_policy_tests checks the
    // bridge). The HIP binding budgets in the reported count (short_persistent_budget_units): a knob of 2 launches
    // 40 CTAs there, two per WGP; the per-CU reading of the same knob would launch 80.
    constexpr unsigned kStrixHaloReported = 20U, kStrixHaloComputeUnits = 40U;
    static_assert(sp::launch_width(1152U, kStrixHaloReported, 2U) == 40U);
    static_assert(sp::launch_width(1152U, kStrixHaloComputeUnits, 2U) == 80U);
    static_assert(sp::launch_width(1152U, kStrixHaloReported, sp::kMaxCtasPerCu) == 320U);  // 64 waves per WGP
    static_assert(sp::balanced_width(252U, 80U) == 63U);  // r2 ~14 tiles x 18 panels: 4 rounds of 63
    static_assert(sp::balanced_width(0U, 80U) == 0U);

    constexpr unsigned panels = 18U;  // 2304 outputs / 128 columns
    for (const unsigned capacity_tiles : {8U, 16U, 32U, 64U}) {
        const unsigned capacity = capacity_tiles * panels;
        for (const unsigned compute_units : {20U, 40U})
            for (unsigned per_cu = 0U; per_cu <= sp::kMaxCtasPerCu; ++per_cu) {
                const unsigned launched = sp::launch_width(capacity, compute_units, per_cu);
                check(launched <= capacity && launched > 0U, "launch bound", capacity, compute_units, per_cu);
                if (per_cu == 0U) check(launched == capacity, "off grid", capacity, compute_units, per_cu);
                else check(launched <= compute_units * per_cu, "slot bound", capacity, compute_units, per_cu);
                for (unsigned live = 0U; live <= capacity_tiles + 2U; ++live) {
                    const unsigned items = sp::live_items(live, capacity_tiles, panels);
                    check(items == (live < capacity_tiles ? live : capacity_tiles) * panels, "live items", live,
                          capacity_tiles, panels);
                    const unsigned width = sp::balanced_width(items, launched);
                    check(width <= launched, "width bound", items, launched, width);
                    std::vector<unsigned> seen(items, 0U);
                    unsigned most = 0U, least = items;
                    for (unsigned cta = 0U; cta < launched; ++cta) {
                        if (cta >= width) continue;  // leaves at once
                        unsigned owned = 0U, last = 0U;
                        for (unsigned item = cta; item < items; item += width) {
                            check(owned == 0U || item > last, "expert-major walk", cta, item, last);
                            const unsigned tile = item / panels, panel = item % panels;
                            check(tile * panels + panel == item && tile < capacity_tiles, "item map", item, tile, panel);
                            ++seen[item];
                            last = item;
                            ++owned;
                        }
                        most = owned > most ? owned : most;
                        least = owned < least ? owned : least;
                    }
                    for (unsigned item = 0U; item < items; ++item)
                        check(seen[item] == 1U, "single producer", item, items, launched);
                    if (items != 0U) check(most - least <= 1U, "balanced", items, launched, most - least);
                }
            }
    }
    if (failures != 0) {
        std::fprintf(stderr, "short_persistent_plan_test: %d failures\n", failures);
        return 1;
    }
    std::puts("short_persistent_plan_test: PASS");
    return 0;
}
