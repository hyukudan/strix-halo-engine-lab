#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/verify/batched_sampled_window.hpp"
#include "strix/spec/verify/chained_verify.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace strix;
using namespace strix::spec;
using Ids = std::vector<std::uint32_t>;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Stateful greedy oracle: models target KV/history state and prefix-commit
// window verification with rollback of unaccepted suffix rows.
struct MockTarget {
    Ids truth;
    std::size_t cursor = 0;  // index of pending token in truth
    Ids committed_history;

    explicit MockTarget(Ids seq) : truth(std::move(seq)) {}

    ChainedVerifyStepResult verify_window(std::uint32_t pending, std::span<const std::uint32_t> chunk,
                                          std::uint32_t budget, std::span<const std::uint32_t> eos) {
        check(chunk.size() < 8U, "physical window received >= 8 drafts");
        check(cursor < truth.size() && truth[cursor] == pending, "pending token drifted from target cursor");

        // Evaluate [pending, chunk...] up to min(chunk.size() + 1, budget, remaining truth - 1).
        const std::size_t max_rows = std::min<std::size_t>(
            {chunk.size() + 1U, static_cast<std::size_t>(budget), truth.size() - cursor - 1U});
        Ids inputs;
        inputs.reserve(max_rows);
        inputs.push_back(pending);
        for (std::size_t i = 0; i + 1U < max_rows; ++i) inputs.push_back(chunk[i]);

        // Target predictions for each row: truth[cursor + r + 1] if prefix matches so far,
        // else a deterministic mismatch token (999999) to detect any out-of-order read.
        Ids target_preds(max_rows);
        bool prefix_ok = true;
        for (std::size_t r = 0; r < max_rows; ++r) {
            if (r > 0 && inputs[r] != truth[cursor + r]) prefix_ok = false;
            target_preds[r] = prefix_ok ? truth[cursor + r + 1U] : 999999U;
        }

        const auto keep = greedy_verified_rows(chunk, target_preds, max_rows, eos);
        ChainedVerifyStepResult res;
        res.emitted.assign(target_preds.begin(), target_preds.begin() + static_cast<std::ptrdiff_t>(keep));
        res.verified = static_cast<std::uint32_t>(std::min<std::size_t>(chunk.size(), keep));
        res.accepted = static_cast<std::uint32_t>(keep - 1U);
        // Commit only the kept rows into target KV/history.
        for (std::size_t r = 0; r < keep; ++r) committed_history.push_back(inputs[r]);
        cursor += keep;
        return res;
    }
};

Ids make_repeated_history() {
    // Pattern of 20 tokens repeated twice so DualSam sees match_len >= 8 and hit_count >= 2.
    const Ids pattern{101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
                      111, 112, 113, 114, 115, 116, 117, 118, 119, 120};
    Ids hist;
    hist.insert(hist.end(), pattern.begin(), pattern.end());
    hist.push_back(900);
    hist.insert(hist.end(), pattern.begin(), pattern.end());
    hist.push_back(901);
    return hist;
}

std::vector<double> linear_costs(std::uint32_t limit, double rel_row_cost = 0.04) {
    std::vector<double> costs(limit + 2U, 0.0);
    for (std::size_t r = 1; r < costs.size(); ++r)
        costs[r] = 1.0 + static_cast<double>(r - 1U) * rel_row_cost;
    return costs;
}

void test_r16_full_accept_greedy_parity() {
    const Ids hist = make_repeated_history();
    DualSam sam(hist);
    // Anchor = 101, 7 DFlash drafts = 102..108.
    const std::uint32_t pending = 101;
    sam.append(pending);
    Ids chain{102, 103, 104, 105, 106, 107, 108};

    const auto limit = compute_suffix_tail_draft_limit(7U, kSpecMaxVerifyRows, 64U, 1024U);
    check(limit == 15U, "expected suffix draft limit 15 for R=16");
    const auto costs = linear_costs(limit);
    SuffixTailPolicy policy{costs, 0.95, 7.5, 1.0, limit + 1U};
    const auto added = append_suffix_tail(sam, chain, policy);
    check(added == 8U, "expected 8 WP-5 suffix drafts after 7 DFlash drafts");
    check(chain.size() == 15U, "expected 15 total drafts (16 rows with anchor)");
    for (std::uint32_t i = 0; i < 15U; ++i)
        check(chain[i] == 102U + i, "expected exact 102..116 draft sequence");

    // Target truth: 101..117 (anchor 101 + 15 drafts 102..116 + bonus 117).
    Ids truth;
    for (std::uint32_t t = 101U; t <= 117U; ++t) truth.push_back(t);
    MockTarget target(truth);

    const auto summary = run_chained_verify(
        pending, chain, 64U, {}, 8U,
        [&](std::uint32_t cur_pending, std::span<const std::uint32_t> chunk, std::size_t, std::uint32_t bud) {
            return target.verify_window(cur_pending, chunk, bud, {});
        });

    check(summary.windows == 2U, "expected 2 physical 8-row windows for 16 rows");
    check(summary.emitted.size() == 16U, "expected 16 emitted tokens");
    check(summary.accepted == 15U, "expected all 15 drafts accepted");
    check(summary.verified == 15U, "expected all 15 drafts verified");
    check(target.cursor == 16U, "expected target cursor at 16");
    check(target.committed_history.size() == 16U, "expected 16 committed KV rows");
    for (std::size_t i = 0; i < 16U; ++i) {
        check(summary.emitted[i] == truth[i + 1U], "emitted token must match serial oracle");
        check(target.committed_history[i] == truth[i], "committed KV input must match serial oracle");
    }

    // DualSam history stays consistent after committing emitted[0..14] and appending emitted[15].
    sam.commit(std::span<const std::uint32_t>(summary.emitted).first(summary.emitted.size() - 1U));
    sam.append(summary.emitted.back());
    check(sam.generated() == 17U, "DualSam generated length must reflect anchor + 16 emitted tokens");
}

void test_r16_partial_rejection_in_dflash_prefix() {
    const Ids hist = make_repeated_history();
    DualSam sam(hist);
    const std::uint32_t pending = 101;
    sam.append(pending);
    Ids chain{102, 103, 104, 105, 106, 107, 108};
    const auto costs = linear_costs(15U);
    SuffixTailPolicy policy{costs, 0.95, 7.5, 1.0, 16U};
    check(append_suffix_tail(sam, chain, policy) == 8U, "expected 8 suffix drafts");

    // Target diverges at DFlash draft index 3 (expects 777 instead of 105).
    Ids truth{101, 102, 103, 104, 777, 778, 779, 780, 781, 782, 783, 784, 785, 786, 787, 788, 789};
    MockTarget target(truth);

    const auto summary = run_chained_verify(
        pending, chain, 64U, {}, 8U,
        [&](std::uint32_t cur_pending, std::span<const std::uint32_t> chunk, std::size_t, std::uint32_t bud) {
            return target.verify_window(cur_pending, chunk, bud, {});
        });

    check(summary.windows == 1U, "window 2 must never run on DFlash prefix rejection");
    check(summary.emitted == (Ids{102, 103, 104, 777}), "must emit exact accepted prefix + correction");
    check(summary.accepted == 3U, "expected 3 accepted DFlash drafts");
    check(target.cursor == 4U && target.committed_history == (Ids{101, 102, 103, 104}),
          "KV/history must commit exact 4 rows");
}

void test_r16_rejection_at_window_boundary() {
    const Ids hist = make_repeated_history();
    DualSam sam(hist);
    const std::uint32_t pending = 101;
    sam.append(pending);
    Ids chain{102, 103, 104, 105, 106, 107, 108};
    const auto costs = linear_costs(15U);
    SuffixTailPolicy policy{costs, 0.95, 7.5, 1.0, 16U};
    check(append_suffix_tail(sam, chain, policy) == 8U, "expected 8 suffix drafts");

    // All 7 DFlash drafts (102..108) match, but bonus token after 108 is 888 != chain[7] (109).
    Ids truth{101, 102, 103, 104, 105, 106, 107, 108, 888, 889};
    MockTarget target(truth);

    const auto summary = run_chained_verify(
        pending, chain, 64U, {}, 8U,
        [&](std::uint32_t cur_pending, std::span<const std::uint32_t> chunk, std::size_t, std::uint32_t bud) {
            return target.verify_window(cur_pending, chunk, bud, {});
        });

    check(summary.windows == 1U, "window 2 must never run on boundary draft mismatch");
    check(summary.emitted == (Ids{102, 103, 104, 105, 106, 107, 108, 888}), "must emit 7 accepted + boundary correction");
    check(summary.accepted == 7U, "expected 7 accepted drafts");
    check(summary.verified == 8U, "boundary draft #7 was tested and rejected");
    check(target.cursor == 8U && target.committed_history.size() == 8U, "KV/history must commit exact 8 rows");
}

void test_r16_partial_rejection_in_suffix_tail() {
    const Ids hist = make_repeated_history();
    DualSam sam(hist);
    const std::uint32_t pending = 101;
    sam.append(pending);
    Ids chain{102, 103, 104, 105, 106, 107, 108};
    const auto costs = linear_costs(15U);
    SuffixTailPolicy policy{costs, 0.95, 7.5, 1.0, 16U};
    check(append_suffix_tail(sam, chain, policy) == 8U, "expected 8 suffix drafts");

    // All 7 DFlash drafts + boundary draft 109 + suffix drafts 110, 111, 112 match;
    // target diverges at draft index 11 (expects 555 instead of 113).
    Ids truth{101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 555, 556, 557, 558, 559};
    MockTarget target(truth);

    const auto summary = run_chained_verify(
        pending, chain, 64U, {}, 8U,
        [&](std::uint32_t cur_pending, std::span<const std::uint32_t> chunk, std::size_t, std::uint32_t bud) {
            return target.verify_window(cur_pending, chunk, bud, {});
        });

    check(summary.windows == 2U, "expected 2 windows for suffix-tail partial rejection");
    check(summary.emitted.size() == 12U, "expected 12 emitted tokens (11 accepted + correction)");
    check(summary.emitted.back() == 555U, "expected exact suffix-tail correction token");
    check(summary.accepted == 11U, "expected 11 accepted drafts (7 DFlash + 4 suffix)");
    check(target.cursor == 12U && target.committed_history.size() == 12U, "KV/history must commit exact 12 rows");
    for (std::size_t i = 0; i < 12U; ++i)
        check(target.committed_history[i] == truth[i], "committed KV history must match serial oracle");
}

void test_r16_exact_9_row_and_eos_budget() {
    // 8 drafts (9 rows): all 8 match -> Window 1 (8 rows) + Window 2 (1 bonus row, 0 drafts).
    {
        const Ids chain{102, 103, 104, 105, 106, 107, 108, 109};
        const Ids truth{101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
        MockTarget target(truth);
        const auto s = run_chained_verify(
            101U, chain, 64U, {}, 8U,
            [&](std::uint32_t p, std::span<const std::uint32_t> c, std::size_t, std::uint32_t b) {
                return target.verify_window(p, c, b, {});
            });
        check(s.windows == 2U && s.emitted.size() == 9U && s.accepted == 8U && s.verified == 8U,
              "9-row exact match must emit 9 tokens with 8 accepted");
    }
    // EOS on boundary token (109) must NOT launch Window 2 even when chain[7] == 109.
    {
        const Ids chain{102, 103, 104, 105, 106, 107, 108, 109, 110, 111};
        const Ids truth{101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112};
        const std::array<std::uint32_t, 1> eos{109U};
        MockTarget target(truth);
        const auto s = run_chained_verify(
            101U, chain, 64U, eos, 8U,
            [&](std::uint32_t p, std::span<const std::uint32_t> c, std::size_t, std::uint32_t b) {
                return target.verify_window(p, c, b, eos);
            });
        check(s.windows == 1U && s.stopped && s.emitted.size() == 8U && s.emitted.back() == 109U,
              "EOS at window boundary must stop after Window 1");
    }
    // Output budget = 10 caps total emitted tokens across both windows.
    {
        const Ids chain{102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116};
        Ids truth;
        for (std::uint32_t t = 101U; t <= 117U; ++t) truth.push_back(t);
        MockTarget target(truth);
        const auto s = run_chained_verify(
            101U, chain, 10U, {}, 8U,
            [&](std::uint32_t p, std::span<const std::uint32_t> c, std::size_t, std::uint32_t b) {
                return target.verify_window(p, c, b, {});
            });
        check(s.windows == 2U && s.emitted.size() == 10U && target.cursor == 10U,
              "budget=10 must emit exactly 10 tokens across 2 windows");
    }
}

void test_r16_sampled_point_mass_contract() {
    static_assert(sampled_window_max_rows == 16U);
    const Ids hist = make_repeated_history();
    DualSam sam(hist);
    const std::uint64_t anchor_pos = 50U;
    sam.append(101U);

    // 7 DFlash drafts with non-degenerate distributions.
    std::vector<TokenDraft> drafts;
    for (std::uint32_t r = 0; r < 7U; ++r) {
        const std::uint32_t tok = 102U + r;
        drafts.push_back(TokenDraft{
            anchor_pos + 1U + r, tok,
            make_token_distribution_from_probabilities(std::array{tok, tok + 1000U}, std::array{0.95, 0.05}), {}});
    }

    const auto costs = linear_costs(15U);
    SuffixTailPolicy policy{costs, 0.95, 7.5, 1.0, 16U};
    const auto added = append_suffix_tail(sam, drafts, policy);
    check(added == 8U && drafts.size() == 15U, "expected 7 DFlash + 8 sampled suffix point-mass drafts");
    for (std::size_t r = 7; r < 15U; ++r) {
        check(drafts[r].position == anchor_pos + 1U + r, "suffix TokenDraft position misaligned");
        check(drafts[r].token == 102U + r, "suffix TokenDraft token mismatch");
        check(drafts[r].distribution.tokens().size() == 1U &&
              drafts[r].distribution.probability(drafts[r].token) == 1.0,
              "suffix TokenDraft must be exact point mass");
    }
}

void test_r16_non_matching_prose_zero_wasted_suffix() {
    const std::string_view prompt = "A clock ticked beside a copper kettle while autumn rain tapped the glass.";
    const std::string_view prose = "Beyond misty hills, sparrows circled above freshly ploughed fields at dawn.";
    DualSam sam(Ids(prompt.begin(), prompt.end()));
    const Ids truth(prose.begin(), prose.end());
    const auto costs = linear_costs(15U);

    unsigned total_suffix_added = 0;
    unsigned total_windows = 0;
    unsigned total_cycles = 0;
    MockTarget target(truth);

    for (std::size_t pos = 0; pos + 8 < truth.size();) {
        const std::uint32_t pending = truth[pos];
        sam.append(pending);
        Ids chain(truth.begin() + static_cast<std::ptrdiff_t>(pos + 1),
                  truth.begin() + static_cast<std::ptrdiff_t>(pos + 8));
        SuffixTailPolicy policy{costs, 0.9, 6.0, 1.0, 16U};
        const auto added = append_suffix_tail(sam, chain, policy);
        total_suffix_added += added;
        check(added == 0U && chain.size() == 7U, "non-matching prose must emit 0 wasted suffix drafts");

        const auto s = run_chained_verify(
            pending, chain, 64U, {}, 8U,
            [&](std::uint32_t p, std::span<const std::uint32_t> c, std::size_t, std::uint32_t b) {
                return target.verify_window(p, c, b, {});
            });
        check(s.windows == 1U, "non-matching prose must stay on 1 window");
        total_windows += s.windows;
        ++total_cycles;
        sam.commit(std::span<const std::uint32_t>(s.emitted).first(s.emitted.size() - 1U));
        pos += s.emitted.size();
    }
    check(total_cycles > 0U && total_suffix_added == 0U && total_windows == total_cycles,
          "prose replay invariant failed");
}

void test_bounds_and_limits() {
    check(compute_suffix_tail_draft_limit(7U, 16U, 0U, 1024U) == 0U, "budget 0");
    check(compute_suffix_tail_draft_limit(7U, 16U, 1U, 1024U) == 0U, "budget 1");
    check(compute_suffix_tail_draft_limit(7U, 16U, 10U, 1024U) == 9U, "budget 10 -> 9 drafts");
    check(compute_suffix_tail_draft_limit(7U, 8U, 64U, 1024U) == 7U, "max_rows 8 -> 7 drafts");
    check(compute_suffix_tail_draft_limit(7U, 32U, 64U, 1024U) == 15U, "max_rows 32 clamped to 15 drafts");
    check(compute_suffix_tail_draft_limit(7U, 16U, 64U, 6U) == 5U, "remaining context 6 -> 5 drafts");

    bool threw_overflow = false;
    try {
        const Ids too_many(16U, 1U);
        (void)run_chained_verify(0U, too_many, 64U, {}, 8U,
            [](std::uint32_t, std::span<const std::uint32_t>, std::size_t, std::uint32_t) {
                return ChainedVerifyStepResult{};
            });
    } catch (const std::invalid_argument&) {
        threw_overflow = true;
    }
    check(threw_overflow, "candidates > kSpecMaxDrafts must throw");
}

}  // namespace

int main() {
    test_r16_full_accept_greedy_parity();
    test_r16_partial_rejection_in_dflash_prefix();
    test_r16_rejection_at_window_boundary();
    test_r16_partial_rejection_in_suffix_tail();
    test_r16_exact_9_row_and_eos_budget();
    test_r16_sampled_point_mass_contract();
    test_r16_non_matching_prose_zero_wasted_suffix();
    test_bounds_and_limits();
    std::cout << "spec_r16_chained_verify_tests: PASS (8/8)\n";
    return 0;
}
