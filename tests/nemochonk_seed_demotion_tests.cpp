#include "strix/nemochonk_tier_order.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

// (a) MTP-off demoted layer (weight == 1U) moves to the tail of hot while
//     preserving exact trunk order and relative order within the demoted layer.
// (b) Demoted-layer IDs are removed from fixed_ids while trunk IDs stay intact.
void test_mtp_off_demotes_tail_and_drops_fixed() {
    // 3 layers: L0 (4 units, w=165), L1 (3 units, w=100), L2 (4 units, w=1, MTP-off)
    // Unit IDs: L0=[0..3], L1=[4..6], L2=[7..10]
    const std::vector<std::uint32_t> weights{165U, 100U, 1U};
    const std::vector<std::uint32_t> layer_units{4U, 3U, 4U};
    std::vector<std::uint32_t> hot{9U, 2U, 7U, 5U, 0U, 10U, 4U, 1U, 8U, 6U, 3U};
    std::vector<std::uint32_t> fixed_ids{7U, 2U, 10U, 5U, 8U, 0U};

    const bool applied =
        strix::nemochonk::demote_min_weight_layers(weights, layer_units, true, hot, fixed_ids);
    require(applied, "expected demotion to apply when weight == 1U and trunk weight > 1U");

    const std::vector<std::uint32_t> expected_hot{2U, 5U, 0U, 4U, 1U, 6U, 3U, 9U, 7U, 10U, 8U};
    require(hot == expected_hot, "demoted IDs did not move to tail preserving exact trunk order");

    const std::vector<std::uint32_t> expected_fixed{2U, 5U, 0U};
    require(fixed_ids == expected_fixed, "demoted IDs were not removed from fixed_ids");
}

// (c) MTP-on (no 1U weight): hot order and fixed_ids are untouched.
void test_mtp_on_leaves_order_and_fixed_untouched() {
    const std::vector<std::uint32_t> weights{165U, 100U, 170U};
    const std::vector<std::uint32_t> layer_units{4U, 3U, 4U};
    const std::vector<std::uint32_t> orig_hot{9U, 2U, 7U, 5U, 0U, 10U, 4U, 1U, 8U, 6U, 3U};
    const std::vector<std::uint32_t> orig_fixed{7U, 2U, 10U, 5U, 8U, 0U};
    std::vector<std::uint32_t> hot = orig_hot;
    std::vector<std::uint32_t> fixed_ids = orig_fixed;

    const bool applied =
        strix::nemochonk::demote_min_weight_layers(weights, layer_units, true, hot, fixed_ids);
    require(!applied, "expected no demotion when MTP is ON (no 1U weight)");
    require(hot == orig_hot, "hot order changed when MTP is ON");
    require(fixed_ids == orig_fixed, "fixed_ids changed when MTP is ON");
}

// Edge cases: all weights == 1U, skew_aware == false, mismatched vector sizes.
void test_edge_cases() {
    // All weights == 1U: nothing qualifies as trunk (> 1U), so no demotion.
    {
        const std::vector<std::uint32_t> weights{1U, 1U};
        const std::vector<std::uint32_t> layer_units{2U, 2U};
        const std::vector<std::uint32_t> orig_hot{3U, 1U, 2U, 0U};
        const std::vector<std::uint32_t> orig_fixed{0U, 3U};
        std::vector<std::uint32_t> hot = orig_hot;
        std::vector<std::uint32_t> fixed_ids = orig_fixed;
        require(!strix::nemochonk::demote_min_weight_layers(weights, layer_units, true, hot, fixed_ids),
                "all-1U weights must not trigger demotion");
        require(hot == orig_hot && fixed_ids == orig_fixed, "all-1U weights mutated state");
    }

    // skew_aware == false: hot is not partitioned, but demoted IDs are still removed from fixed_ids.
    {
        const std::vector<std::uint32_t> weights{100U, 1U};
        const std::vector<std::uint32_t> layer_units{2U, 2U};
        const std::vector<std::uint32_t> orig_hot{3U, 1U, 2U, 0U};
        std::vector<std::uint32_t> hot = orig_hot;
        std::vector<std::uint32_t> fixed_ids{2U, 1U, 3U, 0U};
        require(strix::nemochonk::demote_min_weight_layers(weights, layer_units, false, hot, fixed_ids),
                "expected demotion with skew_aware == false");
        require(hot == orig_hot, "hot changed when skew_aware == false");
        require(fixed_ids == (std::vector<std::uint32_t>{1U, 0U}),
                "fixed_ids did not drop demoted IDs when skew_aware == false");
    }

    // Mismatched weights/layer_units lengths: safe no-op.
    {
        const std::vector<std::uint32_t> weights{100U, 1U};
        const std::vector<std::uint32_t> layer_units{2U};
        std::vector<std::uint32_t> hot{1U, 0U};
        std::vector<std::uint32_t> fixed_ids{1U};
        require(!strix::nemochonk::demote_min_weight_layers(weights, layer_units, true, hot, fixed_ids),
                "mismatched weights/layer_units must return false");
    }
}

} // namespace

int main() {
    test_mtp_off_demotes_tail_and_drops_fixed();
    test_mtp_on_leaves_order_and_fixed_untouched();
    test_edge_cases();
    std::cout << "nemochonk_seed_demotion_tests: PASS\n";
    return 0;
}
