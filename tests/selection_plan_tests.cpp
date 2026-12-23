// Unit tests for strix::core::SelectionPlan and fill_identity_topk (GLM-5.4 looped sparse/indexed attention).
#include "strix/core/selection_plan.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace core = strix::core;

int failures = 0;

void check(bool condition, std::string_view what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

void expects_invalid_arg(std::string_view what, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::cerr << "FAIL: " << what << " (expected std::invalid_argument)\n";
    ++failures;
}

void expects_out_of_range(std::string_view what, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::out_of_range&) {
        return;
    }
    std::cerr << "FAIL: " << what << " (expected std::out_of_range)\n";
    ++failures;
}

// GLM-5.4 anchor pattern: 78 physical layers, 21 full anchors at 0, 1, 2, 6, 10, ..., 74.
std::array<bool, 78> make_glm54_anchors() {
    std::array<bool, 78> anchors{};
    anchors[0] = true;
    anchors[1] = true;
    for (unsigned l = 2U; l < 78U; l += 4U) {
        anchors[l] = true;
    }
    return anchors;
}

void test_glm54_selection_plan() {
    const core::LoopPlan glm54{78U, 26U, 54U, 2U, core::LoopKv::prefix_window};
    const auto anchors = make_glm54_anchors();

    unsigned physical_full_count = 0U;
    for (bool b : anchors) {
        if (b) ++physical_full_count;
    }
    check(physical_full_count == 21U, "GLM-5.4 has 21 physical full anchor layers");

    const core::SelectionPlan sp = core::SelectionPlan::build(glm54, anchors);

    // 1. Total visits and anchor count (7 fewer indexer runs in cycle 1).
    check(sp.visits() == 106U, "GLM-5.4 visits() == 106");
    check(sp.anchor_count() == 21U, "GLM-5.4 anchor_count() == 21 (no indexer re-run in cycle 1)");

    // 2. Prelude [0, 26): full layers own themselves, shared layers inherit preceding full.
    check(sp.computes_indexer(0U) && sp.owner(0U) == 0U && sp.reuse_group_size(0U) == 1U, "layer 0 owns itself");
    check(sp.computes_indexer(1U) && sp.owner(1U) == 1U && sp.reuse_group_size(1U) == 1U, "layer 1 owns itself");
    for (unsigned anchor_l = 2U; anchor_l < 26U; anchor_l += 4U) {
        check(sp.computes_indexer(anchor_l) && sp.owner(anchor_l) == anchor_l, "prelude anchor owns itself");
        check(sp.reuse_group_size(anchor_l) == 4U, "prelude anchor reuse group size == 4");
        for (unsigned offset = 1U; offset < 4U; ++offset) {
            const unsigned o = anchor_l + offset;
            check(!sp.computes_indexer(o) && sp.owner(o) == anchor_l, "prelude shared inherits preceding anchor");
            check(sp.reuse_group_size(o) == 0U, "non-anchor prelude visit has reuse_group_size == 0");
        }
    }

    // 3. Core pass 0 [26, 54) and core pass 1 [54, 82):
    //    - Core pass 0 anchors (26, 30, 34, 38, 42, 46, 50) each serve 4 layers * 2 cycles = 8 visits.
    //    - Every core pass-1 visit has computes_indexer == false and owner(l, 1) == owner(l, 0).
    for (unsigned l = 26U; l < 54U; ++l) {
        const unsigned ord_p0 = glm54.state_slot(l, 0U);
        const unsigned ord_p1 = glm54.state_slot(l, 1U);
        check(ord_p0 == l, "core pass-0 ordinal matches physical layer");
        check(ord_p1 == l + 28U, "core pass-1 ordinal is l + core_width");

        check(sp.computes_indexer(ord_p0) == anchors[l], "core pass-0 computes_indexer matches physical anchor");
        check(!sp.computes_indexer(ord_p1), "core pass-1 never computes indexer");
        check(sp.owner(ord_p1) == sp.owner(ord_p0), "core pass-1 owner(l, 1) == owner(l, 0)");
        check(sp.reuse_group_size(ord_p1) == 0U, "core pass-1 visit has reuse_group_size == 0");
    }

    for (unsigned core_anchor = 26U; core_anchor < 54U; core_anchor += 4U) {
        check(sp.computes_indexer(core_anchor), "core anchor computes indexer in pass 0");
        check(sp.reuse_group_size(core_anchor) == 8U,
              "core anchor reuse_group_size == 8 (4 layers x 2 cycles)");
    }

    // 4. Coda [54, 78) at ordinals [82, 106): layer 54 owns itself and never inherits from cycle 1.
    const unsigned coda_start_ord = glm54.core_end_visit();
    check(coda_start_ord == 82U, "GLM-5.4 coda starts at ordinal 82");
    check(sp.computes_indexer(coda_start_ord) && sp.owner(coda_start_ord) == coda_start_ord,
          "coda entry layer 54 owns itself");
    for (unsigned l = 54U; l < 78U; ++l) {
        const unsigned ord = glm54.state_slot(l, 0U);
        check(sp.owner(ord) >= coda_start_ord, "coda visit never inherits from core or cycle 1");
        if (anchors[l]) {
            check(sp.computes_indexer(ord) && sp.owner(ord) == ord, "coda anchor owns itself");
            check(sp.reuse_group_size(ord) == 4U, "coda anchor reuse_group_size == 4");
        } else {
            check(!sp.computes_indexer(ord), "coda shared layer does not compute indexer");
        }
    }

    // 5. Sum of reuse group sizes across all visits equals total visits.
    unsigned sum_reuse = 0U;
    unsigned counted_anchors = 0U;
    for (unsigned o = 0U; o < sp.visits(); ++o) {
        sum_reuse += sp.reuse_group_size(o);
        if (sp.computes_indexer(o)) ++counted_anchors;
    }
    check(sum_reuse == sp.visits(), "sum of reuse_group_size equals visits()");
    check(counted_anchors == sp.anchor_count(), "counted anchors equals anchor_count()");

    // 6. Out-of-range ordinal checks.
    expects_out_of_range("owner(visits())", [&] { (void)sp.owner(sp.visits()); });
    expects_out_of_range("computes_indexer(visits())", [&] { (void)sp.computes_indexer(sp.visits()); });
    expects_out_of_range("reuse_group_size(visits())", [&] { (void)sp.reuse_group_size(sp.visits()); });
}

void test_invalid_configs() {
    const core::LoopPlan glm54{78U, 26U, 54U, 2U};

    // Non-full layer 0
    {
        auto anchors = make_glm54_anchors();
        anchors[0] = false;
        expects_invalid_arg("non-full layer 0", [&] { (void)core::SelectionPlan::build(glm54, anchors); });
    }

    // Non-full loop entry 26
    {
        auto anchors = make_glm54_anchors();
        anchors[26] = false;
        expects_invalid_arg("non-full loop entry 26", [&] { (void)core::SelectionPlan::build(glm54, anchors); });
    }

    // Non-full coda entry 54
    {
        auto anchors = make_glm54_anchors();
        anchors[54] = false;
        expects_invalid_arg("non-full coda entry 54", [&] { (void)core::SelectionPlan::build(glm54, anchors); });
    }

    // Wrong anchor span size
    {
        std::array<bool, 77> short_anchors{};
        short_anchors[0] = true;
        expects_invalid_arg("wrong size (77 vs 78)", [&] { (void)core::SelectionPlan::build(glm54, short_anchors); });
    }

    // Invalid LoopPlan
    {
        const core::LoopPlan bad_plan{0U, 0U, 0U, 1U};
        std::array<bool, 1> anchors{true};
        expects_invalid_arg("invalid LoopPlan", [&] { (void)core::SelectionPlan::build(bad_plan, anchors); });
    }
}

void test_flat_and_multi_pass_plans() {
    // Flat (unlooped) plan: 4 layers, anchors at 0 and 2.
    {
        const core::LoopPlan flat = core::LoopPlan::flat(4U);
        const std::array<bool, 4> anchors{true, false, true, false};
        const core::SelectionPlan sp = core::SelectionPlan::build(flat, anchors);
        check(sp.visits() == 4U && sp.anchor_count() == 2U, "flat plan visits and anchor_count");
        check(sp.owner(0U) == 0U && sp.owner(1U) == 0U && sp.owner(2U) == 2U && sp.owner(3U) == 2U,
              "flat plan owners");
        check(sp.reuse_group_size(0U) == 2U && sp.reuse_group_size(2U) == 2U, "flat plan reuse group sizes");
    }

    // Whole-trunk 3-pass loop (no prelude, no coda): 4 layers x 3 passes = 12 visits.
    {
        const core::LoopPlan whole{4U, 0U, 4U, 3U};
        const std::array<bool, 4> anchors{true, false, true, false};
        const core::SelectionPlan sp = core::SelectionPlan::build(whole, anchors);
        check(sp.visits() == 12U && sp.anchor_count() == 2U, "3-pass whole-trunk loop visits and anchor_count");
        check(sp.reuse_group_size(0U) == 6U && sp.reuse_group_size(2U) == 6U,
              "3-pass whole-trunk loop reuse group sizes == 6 (2 layers x 3 passes)");
        for (unsigned o = 4U; o < 12U; ++o) {
            check(!sp.computes_indexer(o), "passes 1 and 2 never compute indexer");
            check(sp.owner(o) == sp.owner(o % 4U), "passes 1 and 2 reuse pass-0 owner");
        }
    }
}

void test_fill_identity_topk() {
    constexpr std::uint32_t kTopK = 2048U;

    // 1. seq_len < 2048
    {
        std::vector<std::uint32_t> buf(kTopK, 0xDEADBEEFU);
        const std::uint32_t written = core::fill_identity_topk(512U, kTopK, buf);
        check(written == 512U, "fill_identity_topk(512, 2048) returns 512");
        bool exact = true;
        for (std::uint32_t i = 0U; i < 512U; ++i) {
            if (buf[i] != i) {
                exact = false;
                break;
            }
        }
        check(exact, "fill_identity_topk(512, 2048) emits 0..511");
        check(buf[512U] == 0xDEADBEEFU, "fill_identity_topk does not write past seq_len");
    }

    // 2. seq_len == 2048
    {
        std::vector<std::uint32_t> buf(kTopK, 0U);
        const std::uint32_t written = core::fill_identity_topk(kTopK, kTopK, buf);
        check(written == kTopK, "fill_identity_topk(2048, 2048) returns 2048");
        bool exact = true;
        for (std::uint32_t i = 0U; i < kTopK; ++i) {
            if (buf[i] != i) {
                exact = false;
                break;
            }
        }
        check(exact, "fill_identity_topk(2048, 2048) emits 0..2047");
    }

    // 3. seq_len > 2048 (signals normal indexer scoring is needed)
    {
        std::vector<std::uint32_t> buf(kTopK, 0xCAFEBABEU);
        const std::uint32_t written = core::fill_identity_topk(2049U, kTopK, buf);
        check(written == 0U, "fill_identity_topk(2049, 2048) returns 0");
        check(buf[0] == 0xCAFEBABEU, "fill_identity_topk leaves buffer untouched when seq_len > topk");
    }

    // 4. seq_len == 0
    {
        std::vector<std::uint32_t> buf;
        const std::uint32_t written = core::fill_identity_topk(0U, kTopK, buf);
        check(written == 0U, "fill_identity_topk(0, 2048) returns 0");
    }

    // 5. Undersized output buffer throws std::invalid_argument
    {
        std::vector<std::uint32_t> small_buf(10U, 0U);
        expects_invalid_arg("fill_identity_topk undersized buffer", [&] {
            (void)core::fill_identity_topk(16U, kTopK, small_buf);
        });
    }
}

}  // namespace

int main() {
    test_glm54_selection_plan();
    test_invalid_configs();
    test_flat_and_multi_pass_plans();
    test_fill_identity_topk();

    if (failures != 0) {
        std::cerr << "selection_plan_tests FAILED (" << failures << " failure(s))\n";
        return 1;
    }
    std::cout << "selection_plan_tests PASSED\n";
    return 0;
}
