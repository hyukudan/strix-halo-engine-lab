#include "glm/serve/glm_cohort_decoder.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using Ids = std::vector<std::uint32_t>;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_glm_suffix_tail_adapter() {
    using strix::glm::serve::extend_glm_suffix_tail;
    // Default flag must be off when STRIX_SPEC_SUFFIX_TAIL is unset.
    check(!strix::glm::serve::suffix_tail_enabled(), "GLM suffix_tail default must be off");
    check(!strix::glm::serve::miss_budget_enabled(), "GLM miss_budget default must be off");

    // 1. Empty chain -> 0 drafts added.
    {
        strix::spec::DualSam sam(Ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        Ids empty;
        check(extend_glm_suffix_tail(sam, empty, 16U) == 0U, "GLM empty chain must return 0");
    }

    // 2. Non-matching text -> 0 wasted suffix drafts.
    {
        strix::spec::DualSam sam(Ids{100, 101, 102, 103, 104, 105, 106, 107, 108, 109});
        Ids chain{1, 2, 3, 4, 5, 6, 7, 8};
        check(extend_glm_suffix_tail(sam, chain, 16U) == 0U, "GLM non-matching text must emit 0 drafts");
        check(chain.size() == 8U, "GLM non-matching chain must be unchanged");
    }

    // 3. Matching repeated context extends chain and respects max_total_rows.
    {
        const Ids anchor{1, 2, 3, 4, 5, 6, 7, 8};
        const Ids history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
        strix::spec::DualSam sam(history);
        std::array<double, 18> flat_costs{};
        flat_costs.fill(8.0);

        Ids chain = anchor;
        const unsigned added = extend_glm_suffix_tail(sam, chain, 11U, flat_costs, 0.5, 2.0, 0.5);
        check(added == 2U, "GLM max_total_rows=11 with 8-token chain (+1 anchor) allows at most 2 drafts");
        check(chain.size() == 10U && chain[8] == 9U && chain[9] == 10U, "GLM appended tokens mismatch");

        // Tight bound: max_total_rows == chain.size() + 1 -> 0 room.
        Ids full = anchor;
        check(extend_glm_suffix_tail(sam, full, 9U, flat_costs) == 0U, "GLM tight bound must emit 0");

        // Bound clamped to kSpecMaxVerifyRows (16).
        Ids wide = anchor;
        const unsigned added_wide = extend_glm_suffix_tail(sam, wide, 64U, flat_costs, 0.5, 2.0, 0.5);
        check(wide.size() + 1U <= strix::spec::kSpecMaxVerifyRows, "GLM must respect kSpecMaxVerifyRows");
        check(added_wide == 4U, "GLM wide bound should append all 4 matching tokens");
    }
}

void test_hy4_suffix_tail_adapter() {
    using strix::hy4::hipbind::rows::extend_hy4_suffix_tail;
    // Default flags must be off when env vars are unset.
    check(!strix::hy4::hipbind::rows::suffix_tail_enabled(), "Hy4 suffix_tail default must be off");
    check(!strix::hy4::hipbind::rows::miss_budget_enabled(), "Hy4 miss_budget default must be off");

    strix::hy4::hipbind::rows::SpecOptions opts;
    check(!opts.suffix_tail, "Hy4 SpecOptions::suffix_tail default must be off");
    check(!opts.miss_budget, "Hy4 SpecOptions::miss_budget default must be off");

    // 1. Non-matching text -> 0 wasted suffix drafts.
    {
        strix::spec::DualSam sam(Ids{200, 201, 202, 203, 204, 205, 206, 207, 208});
        Ids chain{1, 2, 3, 4, 5, 6, 7, 8};
        check(extend_hy4_suffix_tail(sam, chain, 16U) == 0U, "Hy4 non-matching text must emit 0 drafts");
        check(chain.size() == 8U, "Hy4 non-matching chain must be unchanged");
    }

    // 2. Matching repeated context extends chain and respects max_total_rows.
    {
        const Ids anchor{1, 2, 3, 4, 5, 6, 7, 8};
        const Ids history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
        strix::spec::DualSam sam(history);
        std::array<double, 16> flat_ms{};
        flat_ms.fill(8.0);

        Ids chain = anchor;
        const unsigned added = extend_hy4_suffix_tail(sam, chain, 11U, flat_ms, 0.5, 2.0, 0.5);
        check(added == 2U, "Hy4 max_total_rows=11 with 8-token chain (+1 anchor) allows at most 2 drafts");
        check(chain.size() == 10U && chain[8] == 9U && chain[9] == 10U, "Hy4 appended tokens mismatch");

        // Tight bound: no room left.
        Ids full = anchor;
        check(extend_hy4_suffix_tail(sam, full, 9U, flat_ms) == 0U, "Hy4 tight bound must emit 0");

        // Upper clamp to kSpecMaxVerifyRows.
        Ids wide = anchor;
        const unsigned added_wide = extend_hy4_suffix_tail(sam, wide, 64U, flat_ms, 0.5, 2.0, 0.5);
        check(wide.size() + 1U <= strix::spec::kSpecMaxVerifyRows, "Hy4 must respect kSpecMaxVerifyRows");
        check(added_wide == 4U, "Hy4 wide bound should append all 4 matching tokens");
    }
}

void test_hy4_miss_budget_hook() {
    using strix::hy4::hipbind::rows::Hy4MissBudgetHook;

    // Disabled hook is a complete pass-through / no-op.
    Hy4MissBudgetHook off(false);
    check(!off.enabled(), "disabled hook reports false");
    check(off.limit(6U) == 6U, "disabled hook must not clamp room");
    for (unsigned i = 0; i < 16U; ++i) off.observe({50, 240, 5.0}, 1, 0, 70.0);
    check(off.limit(6U) == 6U, "disabled hook must stay pass-through after observations");

    // Enabled hook enforces MissBudgetController gating.
    Hy4MissBudgetHook on(true);
    check(on.enabled(), "enabled hook reports true");
    check(on.limit(6U) == 1U, "enabled hook starts conservative at 1 row");
    for (unsigned i = 0; i < 4U; ++i) on.observe({0, 240, 0.0}, 1, 0, 70.0);
    check(on.limit(6U) == 2U, "enabled hook widens after 4 hot single-row passes");
    on.observe({40, 500, 2.0}, 2, 1, 70.0);
    check(on.limit(6U) == 1U, "enabled hook backs off on miss storm");
}

}  // namespace

int main() {
    test_glm_suffix_tail_adapter();
    test_hy4_suffix_tail_adapter();
    test_hy4_miss_budget_hook();
    std::cout << "glm_hy4_spec_wire_tests: PASS\n";
    return 0;
}
