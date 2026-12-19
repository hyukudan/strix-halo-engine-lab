#include "minimax/serve/minimax_spec_controls.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using Ids = std::vector<std::uint32_t>;
using strix::minimax::serve::SpecControls;
using strix::minimax::serve::SpecControlsConfig;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_defaults_off() {
    SpecControls controls;
    check(!controls.suffix_tail_enabled(), "suffix_tail must default off");
    check(!controls.miss_budget_enabled(), "miss_budget must default off");
    check(!controls.arm_selector_enabled(), "arm_selector must default off");
    check(controls.miss_budget() == nullptr, "miss_budget pointer must be null when disabled");

    const Ids history{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    controls.seed_history(history);
    controls.commit_history(history);
    controls.observe_miss({100, 100, 50.0}, 4, 0, 10.0);

    check(controls.row_limit(8U) == 8U, "disabled miss_budget must not clamp row_limit");
    check(controls.draft_limit(7U) == 7U, "disabled miss_budget must not clamp draft_limit");

    std::array<double, 12> costs{};
    costs.fill(1.0);
    Ids chain{1, 2, 3, 4, 5, 6};
    check(controls.extend_suffix_tail(chain, costs, 12U) == 0U,
          "disabled suffix_tail must add zero drafts");
    check(chain.size() == 6U, "chain must remain untouched when disabled");
}

void test_zero_wasted_drafts_on_non_matching_text() {
    constexpr std::string_view history_text =
        "The quick brown fox jumps over the lazy dog beside a warm stove.";
    constexpr std::string_view novel_text =
        "Beyond misty hills, sparrows circled above freshly ploughed fields.";
    const Ids history(history_text.begin(), history_text.end());
    const Ids novel(novel_text.begin(), novel_text.end());

    SpecControlsConfig cfg;
    cfg.suffix_tail = true;
    cfg.max_total_rows = 12U;
    SpecControls controls(cfg);
    controls.seed_history(history);

    std::array<double, 13> costs{};
    for (std::size_t i = 1; i < costs.size(); ++i) costs[i] = 1.0 + 0.02 * static_cast<double>(i);

    for (std::size_t i = 0; i + 2U < novel.size(); i += 2U) {
        Ids chain{novel[i], novel[i + 1U]};
        const auto added = controls.extend_suffix_tail(chain, costs, 12U);
        check(added == 0U, "non-matching text must produce zero wasted suffix drafts");
        check(chain.size() == 2U, "chain must stay exact length on miss");
    }
}

void test_exact_bounds_and_match_extension() {
    const Ids repeated{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                       1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
    const Ids anchor_chain{1, 2, 3, 4, 5, 6, 7, 8};

    std::array<double, 18> costs{};
    costs.fill(8.0);
    costs[0] = 0.0;

    SpecControlsConfig cfg;
    cfg.suffix_tail = true;
    cfg.max_total_rows = 17U;
    cfg.survival = 0.5;
    cfg.expected = 2.0;
    cfg.prior = 0.5;
    SpecControls controls(cfg);
    controls.seed_history(repeated);

    // Exact empty / too-small bounds.
    Ids empty_chain;
    check(controls.extend_suffix_tail(empty_chain, costs, 17U) == 0U, "empty chain must return 0");
    Ids chain = anchor_chain;
    check(controls.extend_suffix_tail(chain, {}, 17U) == 0U, "empty cost must return 0");
    check(controls.extend_suffix_tail(chain, std::span(costs).first(1), 17U) == 0U,
          "cost size 1 must return 0");
    check(controls.extend_suffix_tail(chain, costs, 0U) == 0U, "remaining 0 must return 0");
    check(controls.extend_suffix_tail(chain, costs, 1U) == 0U, "remaining 1 must return 0");
    check(controls.extend_suffix_tail(chain, costs, 9U) == 0U,
          "remaining == chain.size()+1 must return 0");

    // Clamped by remaining = 11 => cap 11 => anchor(1) + chain(8) + 2 suffix = 11.
    const auto added_rem = controls.extend_suffix_tail(chain, costs, 11U);
    check(added_rem == 2U, "remaining=11 must cap suffix tail at 2 tokens");
    check(chain.size() == 10U && chain[8] == 9U && chain[9] == 10U, "expected tokens 9, 10");
    check(std::ranges::equal(anchor_chain, std::span(chain).first(8)), "neural prefix must never change");

    // Clamped by cost table length (11 entries => max_total_rows 10 => 1 suffix token).
    Ids chain_cost = anchor_chain;
    const auto added_cost = controls.extend_suffix_tail(chain_cost, std::span(costs).first(11), 17U);
    check(added_cost == 1U, "cost table size 11 must cap suffix tail at 1 token");
    check(chain_cost.back() == 9U, "expected token 9");
}

void test_miss_budget_and_arm_selector_opt_in() {
    const Ids repeated{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40,
                       1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 41};
    const Ids anchor_chain{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<double, 18> costs{};
    costs.fill(8.0);
    costs[0] = 0.0;

    SpecControlsConfig cfg;
    cfg.suffix_tail = true;
    cfg.miss_budget = true;
    cfg.arm_selector = true;
    cfg.max_total_rows = 17U;
    SpecControls controls(cfg);
    controls.seed_history(repeated);

    check(controls.miss_budget() != nullptr, "miss_budget pointer must be active when enabled");
    // Starts cold at 1 row (0 drafts).
    check(controls.row_limit(17U) == 1U, "cold miss_budget starts at 1 row");
    check(controls.draft_limit(16U) == 0U, "cold miss_budget allows 0 drafts");
    check(controls.draft_limit(std::numeric_limits<unsigned>::max()) == 0U,
          "draft_limit must guard against unsigned overflow");

    Ids chain = anchor_chain;
    check(controls.extend_suffix_tail(chain, costs, 17U) == 0U,
          "cold miss_budget must suppress suffix drafts");

    // Warm up past 9 rows so suffix tail gets room.
    for (unsigned rows = 1U; rows <= 10U; ++rows) {
        const unsigned iters = rows == 1U ? 4U : 8U;
        for (unsigned i = 0; i < iters; ++i) {
            controls.observe_miss({0, 240, 0.0}, rows, rows - 1U, 70.0);
        }
    }
    check(controls.row_limit(17U) == 11U, "warm miss_budget should advance to 11 rows");
    check(controls.draft_limit(16U) == 10U, "warm miss_budget should allow 10 drafts");

    const auto added = controls.extend_suffix_tail(chain, costs, 17U);
    check(added == 2U, "warm miss_budget at 11 rows should admit 2 suffix drafts");

    const auto sel_cfg = SpecControls::make_arm_selector_config(cfg);
    check(!sel_cfg.probe_drafts, "MiniMax opt-in ArmSelector policy keeps probe_drafts off");
}

}  // namespace

int main() {
    test_defaults_off();
    test_zero_wasted_drafts_on_non_matching_text();
    test_exact_bounds_and_match_extension();
    test_miss_budget_and_arm_selector_opt_in();
    std::cout << "minimax_spec_controls_tests: OK\n";
    return 0;
}
