// Width planning of the resident block drafter (include/strix/spec/dflash/width_planner.hpp) and the ragged head
// rows it drives (row_ops::RaggedHeadLayout / PackRaggedHeadRows / ScatterRaggedRows, src/spec/dflash/dflash_rows.hpp):
//   - the burst gear B in {4, 8, 16} bounded by the drafter's block, and its moves from the accepted counts;
//   - solo verify width == VerifyWidthOptimizer::optimize_solo on the same candidates, the p2 bound, the micro-tree;
//   - head rows under the row budget and the joint cohort cut == VerifyWidthOptimizer::optimize_cohort;
//   - the online cost model moves the plan;
//   - a ragged pass (pack the live rows, head, top-k, scatter, selector, paths) returns the uniform pass's picks and
//     confidences bit for bit on every live row and raises no failure.
#include "spec/dflash/dflash_rows.hpp"
#include "strix/spec/dflash/width_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace strix::spec;
using dflash::CohortLaneView;
using dflash::ResidentWidthPlanner;
using dflash::WidthPlannerConfig;
namespace row_ops = strix::spec::dflash::row_ops;

int failures = 0;
void expect(bool ok, const char* what, std::uint64_t a = 0U, std::uint64_t b = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%llu %llu)\n", what, static_cast<unsigned long long>(a),
                     static_cast<unsigned long long>(b));
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::out_of_range&) {
        return true;
    }
    return false;
}

// Every field is set here: the planner has no compiled-in threshold, cost or row cap. The burst hold threshold is
// below its promote threshold (the non-oscillating form the controller requires).
WidthPlannerConfig config(std::uint32_t block, std::uint32_t lanes) {
    WidthPlannerConfig c;
    c.block = block;
    c.lanes = lanes;
    c.max_total_rows = kVerifyOptMaxTotalRows;
    c.solo_verify_rows = kVerifyOptMaxBlock;
    c.context_block_tokens = 1024U;
    c.burst.b8_to_b16_promote = 6U;
    c.burst.b16_hold_min = 5U;
    c.burst.b4_enter_ema = 1.8;
    c.burst.b4_recover_min = 3U;
    c.burst.ema_alpha = 0.30;
    c.burst.initial_ema = 3.0;
    c.micro_tree.max_total_rows = kVerifyOptMaxBlock;
    c.micro_tree.min_free_rows = 2U;
    c.micro_tree.max_branch_rows = 3U;
    c.micro_tree.max_log_margin = 1.4;
    c.micro_tree.min_top2_mass = 0.65;
    // A verify curve with a real per-row price, so the cut is interior: 1 ms + 0.08 ms per extra row, 0.3 ms draft.
    c.cost.ema_alpha = 0.05;
    c.cost.width_bucket_count = 11U;
    c.cost.width_buckets = {1U, 2U, 4U, 8U, 12U, 16U, 20U, 24U, 32U, 48U, 64U, 0U};
    c.cost.ctx_anchor_count = 5U;
    c.cost.ctx_anchors = {0U, 4U, 16U, 64U, 256U, 0U};
    c.cost.shape_base_ms = 1.0;
    c.cost.shape_per_row_ms = 0.08;
    c.cost.shape_per_ctx_block_ms = 0.0;
    c.cost.draft_ms = 0.3;
    c.cost.overhead_ms = 0.0;
    return c;
}

// Rounds of `accepted` until the lane reaches `block` (bounded).
void drive(ResidentWidthPlanner& planner, std::uint32_t slot, std::uint32_t accepted, std::uint32_t block) {
    for (unsigned i = 0U; i < 12U && planner.gear(slot).block_size() != block; ++i)
        (void)planner.observe_round(slot, accepted);
}

void feedback_cases() {
    expect(throws([] { DraftSurvivalCalibration bad(0.0); }) &&
           throws([] { DraftSurvivalCalibration bad(std::nan("")); }), "invalid feedback retention refused");
    const auto c = config(8U, 2U);
    ResidentWidthPlanner planner(c);
    std::array<float, 7U> p1{0.7F, 0.6F, 0.4F, 0.3F, 0.2F, 0.8F, 0.9F};
    const auto plain = planner.plan_solo(0U, p1, {}, 11U);
    DraftSurvivalCalibration feedback(0.75);
    const auto cold = planner.plan_solo(0U, p1, {}, 11U, &feedback);
    expect(cold.width.step_survival == plain.width.step_survival &&
           cold.width.tokens_per_ms == plain.width.tokens_per_ms, "cold start uses the unmodified model");
    feedback.observe(11U, 7U, 1U, 2U);
    const auto next = planner.plan_solo(0U, p1, {}, 13U, &feedback);
    expect(feedback.stats().reached == 2U && feedback.stats().accepted == 1U &&
           next.width.step_survival[0] > plain.width.step_survival[0] &&
           next.width.step_survival[1] < plain.width.step_survival[1] &&
           next.width.step_survival[2] == plain.width.step_survival[2], "only reached rows change");
    const auto predicted = plain.width.step_survival[0];
    const auto odds = predicted / (1.0 - predicted) * 2.0 * (2.0 - predicted) / (1.0 + predicted);
    expect(std::abs(next.width.step_survival[0] - odds / (1.0 + odds)) < 1e-14, "smoothed odds correction");
    std::array<double, 7U> owner{};
    feedback.apply(13U, 0U, owner);
    double run = 1.0;
    for (unsigned j = 0U; j < owner.size(); ++j) {
        run *= owner[j];
        expect(run == next.width.cumulative_survival[j], "the owner receives conditional rather than joint rates", j);
    }
    feedback.observe(13U, 7U, 1U, 1U);
    expect(feedback.stats().reached == 3U, "a stop token does not imply a subsequent rejection");
    const auto& evidence = feedback.stats();
    const auto& first = evidence.by_depth[0];
    const auto& second = evidence.by_depth[1];
    expect(first.reached == 2U && first.accepted == 2U && first.adjusted == 1U &&
           first.prior_sum == predicted * 2.0 && first.forecast_sum == predicted + owner[0] &&
           second.reached == 1U && second.accepted == 0U && second.adjusted == 0U &&
           second.prior_sum == second.forecast_sum && !evidence.by_depth[2].reached,
           "conditional counts cover only the observed prefix and its actual forecasts");
    expect(std::abs(evidence.squared_error - (first.squared_error + second.squared_error)) < 1e-14 &&
           std::abs(evidence.prior_squared_error - (first.prior_squared_error + second.prior_squared_error)) < 1e-14 &&
           first.squared_error < first.prior_squared_error && second.squared_error == second.prior_squared_error,
           "calibration and prior errors use the same reached rows");
    feedback.observe(13U, 7U, 1U, 2U);
    expect(feedback.stats().reached == 3U, "a second commit cannot reuse the same forecast");
    (void)planner.plan_solo(0U, p1, {}, 15U, &feedback);
    feedback.observe(16U, 7U, 0U, 1U);
    (void)planner.plan_solo(0U, p1, {}, 17U, &feedback);
    feedback.observe(17U, 7U, 0U, 0U);
    expect(feedback.stats().reached == 3U, "a mismatched position or a discarded slot teaches nothing");
    feedback.reset();
    expect(planner.plan_solo(0U, p1, {}, 13U, &feedback).width.step_survival == plain.width.step_survival,
           "lane reuse forgets its previous text");
    bool bounded = false;
    const auto candidates = planner.make_candidates(p1, {}, 7U, bounded);
    const auto& opt = planner.optimizer();
    expect(throws([&] { (void)opt.optimize_solo(candidates, 0U, -1.0, std::span(owner).first(3U)); }),
           "partial forecast refused");
    owner[0] = std::nan("");
    expect(throws([&] { (void)opt.optimize_solo(candidates, 0U, -1.0, owner); }), "non-finite forecast refused");
    // Two lanes see the same scores and launch costs. One repeatedly rejects a tail, the other accepts it.
    // The test asks whether the priced width changes, without any wall-clock threshold or speed claim.
    bool narrowed = false, widened = false;
    for (unsigned bin = 1U; bin < 100U; ++bin) {
        p1.fill(static_cast<float>(bin) / 100.0F);
        const auto initial = planner.plan_solo(0U, p1, {}, 0U).width.draft_count;
        DraftSurvivalCalibration misses(0.75), hits(0.75);
        for (unsigned i = 0U; i < 32U; ++i) {
            (void)planner.plan_solo(0U, p1, {}, i, &misses);
            (void)planner.plan_solo(1U, p1, {}, i, &hits);
            misses.observe(i, 7U, 1U, 2U);
            hits.observe(i, 7U, 7U, 8U);
        }
        const auto a = planner.plan_solo(0U, p1, {}, 32U, &misses).width;
        const auto b = planner.plan_solo(1U, p1, {}, 32U, &hits).width;
        narrowed |= a.draft_count < initial;
        widened |= b.draft_count > initial;
        expect(b.draft_count >= initial && b.draft_count <= 7U, "successful lane respects launch ceiling", bin);
    }
    expect(narrowed && widened, "observed misses and hits can move a decision both ways");
}

void gear_cases() {
    ResidentWidthPlanner wide(config(16U, 2U));
    expect(wide.gear_block(0U) == 8U && wide.draft_depth(0U) == 7U, "a lane starts in the B = 8 gear");
    // The gears move at the planner's own thresholds (the model's drafter policy), never at literals of this test.
    const BurstHysteresisConfig burst = wide.config().burst;
    const std::uint32_t promote = burst.b8_to_b16_promote, hold = burst.b16_hold_min, recover = burst.b4_recover_min;
    expect(hold <= promote && recover <= hold && recover > 1U && hold > 1U,
           "the hold threshold is not above the promote threshold", hold, promote);
    expect(wide.observe_round(0U, promote - 1U) == 8U, "one below the promote threshold stays in B = 8");
    expect(wide.observe_round(0U, promote) == 16U && wide.draft_depth(0U) == 15U,
           "the promote threshold enters B = 16");
    // No oscillation: the count that promoted into B = 16 also holds it, round after round.
    unsigned changes = 0U;
    for (unsigned round = 0U; round < 32U; ++round) {
        const auto before = wide.gear_block(0U);
        changes += wide.observe_round(0U, promote) != before ? 1U : 0U;
    }
    expect(changes == 0U && wide.gear_block(0U) == 16U, "a steady count at the promote threshold holds B = 16", changes);
    expect(wide.observe_round(0U, hold) == 16U, "the hold threshold holds B = 16");
    expect(wide.observe_round(0U, hold - 1U) == 8U, "one below the hold threshold leaves B = 16");
    // Every steady accepted count settles on one gear, from the B = 8 start.
    for (std::uint32_t steady = 1U; steady <= 16U; ++steady) {
        ResidentWidthPlanner lane(config(16U, 1U));
        for (unsigned round = 0U; round < 64U; ++round) (void)lane.observe_round(0U, steady);
        const auto settled = lane.gear_block(0U);
        unsigned moves = 0U;
        for (unsigned round = 0U; round < 32U; ++round) moves += lane.observe_round(0U, steady) != settled ? 1U : 0U;
        expect(moves == 0U, "a steady accepted count settles on one gear", steady, moves);
    }
    expect(wide.gear_block(1U) == 8U, "gears are per lane");
    drive(wide, 0U, 1U, 4U);
    expect(wide.gear_block(0U) == 4U && wide.draft_depth(0U) == 3U, "an entropy spike enters B = 4");
    expect(wide.observe_round(0U, 0U) == 4U, "a round emits at least the target's token (0 is read as 1)");
    expect(wide.observe_round(0U, recover) == 8U, "the recovery threshold returns to B = 8");
    (void)wide.observe_round(1U, 8U);
    wide.reset_lane(1U);
    expect(wide.gear_block(1U) == 8U, "a lane reset returns to B = 8");

    // The drafter's block bounds the gear: an 8-row block never drafts 15.
    ResidentWidthPlanner narrow(config(8U, 1U));
    expect(narrow.observe_round(0U, 8U) == 8U && narrow.gear(0U).gear() == BurstGear::b16 &&
           narrow.draft_depth(0U) == 7U, "B = 16 is bounded by an 8-row block");
    ResidentWidthPlanner tiny(config(4U, 1U));
    expect(tiny.gear_block(0U) == 4U && tiny.draft_depth(0U) == 3U, "B = 8 is bounded by a 4-row block");

    expect(throws([] { ResidentWidthPlanner bad(config(1U, 1U)); }) &&
           throws([] { ResidentWidthPlanner bad(config(8U, 0U)); }), "an invalid configuration is refused");
    expect(throws([] { ResidentWidthPlanner bad(WidthPlannerConfig{}); }), "an unset configuration is refused");
    expect(throws([] {
               auto unset = config(8U, 1U);
               unset.burst = {};
               ResidentWidthPlanner bad(unset);
           }) && throws([] {
               auto unset = config(8U, 1U);
               unset.solo_verify_rows = 0U;
               ResidentWidthPlanner bad(unset);
           }), "unset burst thresholds or solo rows are refused");
    expect(throws([] {
               auto inverted = config(8U, 1U);
               inverted.burst.b16_hold_min = inverted.burst.b8_to_b16_promote + 1U;
               ResidentWidthPlanner bad(inverted);
           }), "a hold threshold above the promote threshold is refused");
    expect(throws([&] { (void)wide.gear_block(2U); }), "an unknown lane is refused");
}

void solo_cases() {
    ResidentWidthPlanner planner(config(16U, 1U));
    drive(planner, 0U, planner.config().burst.b8_to_b16_promote, 16U);  // the B = 16 gear admits 15 drafts
    const std::array<float, 15U> sure{0.99F, 0.99F, 0.98F, 0.98F, 0.97F, 0.97F, 0.96F, 0.96F,
                                      0.95F, 0.95F, 0.94F, 0.94F, 0.93F, 0.93F, 0.92F};
    const std::array<float, 15U> runner{0.005F, 0.005F, 0.01F, 0.01F, 0.02F, 0.02F, 0.03F, 0.03F,
                                        0.04F, 0.04F, 0.05F, 0.05F, 0.06F, 0.06F, 0.07F};
    const auto plan = planner.plan_solo(0U, sure, runner, 4096U);
    bool bounded = true;
    const auto candidates = ResidentWidthPlanner::make_candidates(sure, runner, 15U, bounded);
    const auto direct = planner.optimizer().optimize_solo(candidates, 4U);
    expect(!bounded && !plan.p2_bounded && plan.drafted == 15U, "measured p2 is used as given");
    expect(plan.width.draft_count == direct.draft_count && plan.width.verify_rows == direct.verify_rows &&
           plan.width.tokens_per_ms == direct.tokens_per_ms && plan.width.expected_tokens == direct.expected_tokens,
           "plan_solo == VerifyWidthOptimizer::optimize_solo at the position's context block");
    expect(plan.width.verify_rows >= 6U && plan.width.verify_rows <= 16U, "confident drafts verify wide",
           plan.width.verify_rows);

    const std::array<float, 7U> unsure{0.30F, 0.25F, 0.20F, 0.20F, 0.15F, 0.15F, 0.10F};
    const std::array<float, 7U> unsure2{0.25F, 0.20F, 0.15F, 0.15F, 0.10F, 0.10F, 0.05F};
    const auto low = planner.plan_solo(0U, unsure, unsure2, 0U);
    expect(low.width.verify_rows < plan.width.verify_rows && low.width.verify_rows <= 3U,
           "uncertain drafts verify narrow", low.width.verify_rows);

    // Only p1 came back: the runner-up is bounded, flagged, and no branch is planned.
    const auto only_p1 = planner.plan_solo(0U, sure, {}, 4096U);
    expect(only_p1.p2_bounded && !only_p1.tree.active, "an unknown p2 is bounded and plans no micro-tree");
    expect(only_p1.tree.main_rows == only_p1.width.verify_rows && only_p1.tree.total_rows == only_p1.tree.main_rows,
           "the bounded plan is the plain chain");
    for (std::uint32_t r = 1U; r < only_p1.tree.main_rows; ++r)
        expect(only_p1.tree.parent_row[r] == r - 1U, "chain rows follow their predecessor", r);
    bool b2 = false;
    const auto bound = ResidentWidthPlanner::make_candidates(sure, {}, 15U, b2);
    expect(b2 && bound.p2[0] == std::min(sure[0], 1.0F - sure[0]), "the bound is min(p1, 1 - p1)");

    // A near-tie at the end of a short chain. The branch may only use rows the priced width bucket already pays
    // for: 5 drafts = 6 rows are priced by the 8-row bucket, so 2 rows are free and the branch takes both.
    const std::array<float, 5U> pivot_p1{0.99F, 0.99F, 0.99F, 0.99F, 0.50F};
    const std::array<float, 5U> pivot_p2{0.004F, 0.004F, 0.004F, 0.004F, 0.40F};
    const auto branch = planner.plan_solo(0U, pivot_p1, pivot_p2, 0U);
    expect(branch.width.draft_count == 5U && branch.tree.active && branch.tree.pivot_step == 4U,
           "the micro-tree forks at the highest-entropy pivot", branch.width.draft_count, branch.tree.pivot_step);
    expect(branch.tree.main_rows == 6U && branch.tree.priced_rows == 8U && branch.tree.free_rows == 2U &&
           branch.tree.branch_rows == 2U && branch.tree.total_rows == 8U && branch.tree.parent_row[6] == 4U &&
           branch.tree.parent_row[7] == 6U,
           "the branch takes the priced bucket's free rows and hangs off the pivot's row", branch.tree.total_rows);
    // A chain that fills its bucket (3 drafts = 4 rows, the 4-row bucket) has no free row: no branch is planned.
    const std::array<float, 5U> full_p1{0.97F, 0.96F, 0.50F, 0.95F, 0.94F};
    const std::array<float, 5U> full_p2{0.01F, 0.01F, 0.40F, 0.02F, 0.02F};
    const auto full = planner.plan_solo(0U, full_p1, full_p2, 0U);
    expect(full.width.draft_count == 3U && !full.tree.active && full.tree.free_rows == 0U &&
           full.tree.total_rows == 4U, "a chain that fills its priced bucket plans no branch", full.tree.total_rows);

    // The lane's gear and the route's solo verify rows bound the cut, whatever the caller hands in.
    ResidentWidthPlanner geared(config(16U, 1U));
    expect(geared.solo_draft_cap(0U) == 7U && geared.plan_solo(0U, sure, runner, 0U).width.draft_count <= 7U,
           "a lane in the B = 8 gear verifies at most 8 rows");
    drive(geared, 0U, geared.config().burst.b8_to_b16_promote, 16U);
    expect(geared.solo_draft_cap(0U) == 15U, "the B = 16 gear admits 15 drafts");
    auto capped_config = config(16U, 1U);
    capped_config.solo_verify_rows = 8U;
    ResidentWidthPlanner capped(capped_config);
    drive(capped, 0U, capped.config().burst.b8_to_b16_promote, 16U);
    expect(capped.gear_block(0U) == 16U && capped.solo_draft_cap(0U) == 7U &&
           capped.plan_solo(0U, sure, runner, 0U).width.draft_count <= 7U,
           "the route's solo verify rows cap the cut below the gear");

    // Clamping: a runner-up above the pick, probabilities outside [0, 1] and NaN.
    const std::array<float, 4U> odd_p1{0.4F, 1.5F, -0.2F, std::numeric_limits<float>::quiet_NaN()};
    const std::array<float, 4U> odd_p2{0.9F, 0.5F, 0.5F, 0.5F};
    bool b3 = true;
    const auto odd = ResidentWidthPlanner::make_candidates(odd_p1, odd_p2, 15U, b3);
    expect(odd.p2[0] == 0.4F && odd.p1[1] == 1.0F && odd.p2[1] == 0.0F && odd.p1[2] == 0.0F && odd.p1[3] == 0.0F,
           "candidate probabilities are clamped to a consistent pair");
    expect(throws([&] { (void)planner.plan_solo(0U, sure, unsure2, 0U); }), "p1 and p2 of different length are refused");

    // The drafter's block caps the cut even if the caller hands more probabilities.
    const ResidentWidthPlanner eight(config(8U, 1U));
    expect(eight.plan_solo(0U, sure, runner, 0U).width.draft_count <= 7U, "an 8-row block verifies at most 8 rows");
}

void cohort_cases() {
    auto c = config(8U, 8U);
    c.max_total_rows = 16U;
    ResidentWidthPlanner planner(c);

    // Head rows: gears {4, 8, 8, 4} draft {3, 7, 7, 3}; 16 verify rows leave 12 drafts, taken from the deepest lanes.
    for (unsigned i = 0U; i < 12U && planner.gear_block(0U) != 4U; ++i) (void)planner.observe_round(0U, 1U);
    for (unsigned i = 0U; i < 12U && planner.gear_block(3U) != 4U; ++i) (void)planner.observe_round(3U, 1U);
    const std::array<std::uint32_t, 4U> slots{0U, 1U, 2U, 3U};
    std::array<std::uint32_t, 4U> depths{};
    expect(planner.head_depths(slots, depths) == 12U && depths == std::array<std::uint32_t, 4U>{3U, 3U, 3U, 3U},
           "head rows fit the verify row budget");
    auto roomy = config(8U, 8U);
    roomy.max_total_rows = 32U;
    ResidentWidthPlanner wide(roomy);
    for (unsigned i = 0U; i < 12U && wide.gear_block(0U) != 4U; ++i) (void)wide.observe_round(0U, 1U);
    expect(wide.head_depths(slots, depths) == 24U && depths == std::array<std::uint32_t, 4U>{3U, 7U, 7U, 7U},
           "head rows follow each lane's gear: 24 packed rows instead of 28");
    std::array<std::uint32_t, 3U> short_depths{};
    expect(throws([&] { (void)wide.head_depths(slots, short_depths); }), "slots and depths must match");

    // Joint cut == the optimizer's on the same candidates.
    const std::array<float, 7U> hot{0.99F, 0.98F, 0.97F, 0.96F, 0.95F, 0.94F, 0.93F};
    const std::array<float, 7U> hot2{0.005F, 0.01F, 0.01F, 0.02F, 0.02F, 0.03F, 0.03F};
    const std::array<float, 7U> cold{0.35F, 0.30F, 0.20F, 0.20F, 0.10F, 0.10F, 0.10F};
    const std::array<float, 7U> cold2{0.30F, 0.25F, 0.15F, 0.15F, 0.08F, 0.08F, 0.08F};
    const std::array<CohortLaneView, 4U> lanes{CohortLaneView{4U, 9000U, hot, hot2}, CohortLaneView{5U, 100U, cold, cold2},
                                               CohortLaneView{6U, 2000U, hot, hot2}, CohortLaneView{7U, 50U, cold, cold2}};
    const auto plan = wide.plan_cohort(lanes);
    std::array<LaneDraftCandidates, 4U> candidates{};
    for (std::size_t i = 0U; i < 4U; ++i) {
        bool bounded = false;
        candidates[i] = ResidentWidthPlanner::make_candidates(lanes[i].p1, lanes[i].p2, 7U, bounded);
    }
    const auto direct = wide.optimizer().optimize_cohort(candidates, 9000U / 1024U, 32U);
    expect(plan.joint && !plan.p2_bounded && plan.lanes == 4U && plan.total_verify_rows == direct.total_verify_rows &&
           plan.width.tokens_per_ms == direct.tokens_per_ms, "plan_cohort == optimize_cohort at the longest context");
    std::uint32_t sum = 0U;
    for (std::size_t i = 0U; i < 4U; ++i) {
        expect(plan.lane_drafts[i] == direct.lane_drafts[i] && plan.lane_drafts[i] <= 7U, "lane drafts match", i);
        sum += plan.lane_drafts[i];
    }
    expect(plan.total_verify_rows == 4U + sum && plan.total_verify_rows <= 32U, "M* = C + sum of d_i");
    expect(plan.lane_drafts[0] > plan.lane_drafts[1] && plan.lane_drafts[2] > plan.lane_drafts[3],
           "confident lanes take the rows");

    // Eight lanes of noise collapse to about one draft per lane (the C = 8 floor of the plan).
    const std::array<float, 7U> noise{0.08F, 0.06F, 0.05F, 0.05F, 0.04F, 0.04F, 0.03F};
    const std::array<float, 7U> noise2{0.07F, 0.05F, 0.04F, 0.04F, 0.03F, 0.03F, 0.02F};
    std::vector<CohortLaneView> eight;
    for (std::uint32_t i = 0U; i < 8U; ++i) eight.push_back({i, 500U, noise, noise2});
    const auto flat = wide.plan_cohort(eight);
    expect(flat.joint && flat.total_verify_rows <= 16U, "a noisy C = 8 cohort collapses to M* <= 16",
           flat.total_verify_rows);

    // More lanes than the joint solver admits: the drafted depths under the row budget.
    auto many_config = config(8U, 12U);
    many_config.max_total_rows = 48U;
    const ResidentWidthPlanner many(many_config);
    std::vector<CohortLaneView> twelve;
    for (std::uint32_t i = 0U; i < 12U; ++i) twelve.push_back({i, 500U, hot, {}});
    const auto big = many.plan_cohort(twelve);
    expect(!big.joint && big.total_verify_rows == 48U &&
           std::accumulate(big.lane_drafts.begin(), big.lane_drafts.end(), 0U) == 36U &&
           std::ranges::all_of(big.lane_drafts, [](std::uint32_t d) { return d == 3U; }),
           "C > 8 keeps the drafted depths under the row budget");
    const std::array<CohortLaneView, 1U> unknown{CohortLaneView{99U, 0U, hot, hot2}};
    expect(throws([&] { (void)wide.plan_cohort(unknown); }), "an unknown lane is refused");

    // The online cost model moves the cut: rows measured far dearer than the prior narrow the round.
    const auto before = wide.plan_cohort(lanes).total_verify_rows;
    // Every width bucket is measured: a bucket with no sample keeps its prior and would look cheap beside them.
    for (unsigned i = 0U; i < 400U; ++i)
        for (std::uint32_t rows : {1U, 2U, 4U, 8U, 12U, 16U, 20U, 24U, 32U, 48U, 64U})
            wide.observe_verify_ms(rows, 9000U, 1.0 + 6.0 * (rows - 1U));
    wide.observe_draft_ms(0.3);
    const auto after = wide.plan_cohort(lanes).total_verify_rows;
    expect(after < before, "measured row cost narrows the cohort", before, after);
}

// ---- ragged head rows ---------------------------------------------------------------------------------------------

struct Pass {
    std::vector<std::uint32_t> picks;
    std::vector<float> confidence;
    unsigned failure = 0U;
    unsigned head_rows = 0U;
};

// One cohort pass after the layers: pack the head rows, head, top-k, selector projection, edge scores, greedy paths.
Pass run_pass(bool ragged, std::span<const unsigned> counts) {
    constexpr unsigned block = 8U, depth = 7U, hidden = 12U, vocab = 96U, K = 4U, rank = 3U;
    const auto lanes = static_cast<unsigned>(counts.size());
    std::mt19937 rng(77U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> blocks(std::size_t{lanes} * block * hidden), head(std::size_t{vocab} * hidden),
        selector(std::size_t{rank} * hidden);
    std::vector<std::uint16_t> pred(std::size_t{vocab} * rank), succ(pred.size());
    for (auto& x : blocks) x = row_ops::bf16_round(normal(rng));
    for (auto& x : head) x = row_ops::bf16_round(normal(rng));
    for (auto& x : selector) x = row_ops::bf16_round(normal(rng));
    for (auto& x : pred) x = strix::attn::cache_rows::encode(normal(rng));
    for (auto& x : succ) x = strix::attn::cache_rows::encode(normal(rng));

    std::vector<row_ops::LaneInput> inputs(lanes);
    for (unsigned lane = 0U; lane < lanes; ++lane)
        inputs[lane] = {7U + lane, 100U * (lane + 1U), counts[lane], 0.0, 0U, false, lane, ~0U};

    row_ops::RaggedHeadLayout layout{};
    expect(row_ops::make_ragged_head_layout(counts, depth, layout), "the lanes' counts make a layout");
    const unsigned rows = ragged ? layout.total() : lanes * depth;
    std::vector<float> packed(std::size_t{rows} * hidden);
    if (ragged) {
        const row_ops::PackRaggedHeadRows pack{blocks.data(), packed.data(), layout, block, hidden};
        for (std::size_t i = 0U; i < packed.size(); ++i) pack(i);
    } else {
        const row_ops::PackHeadRows pack{blocks.data(), packed.data(), block, depth, hidden};
        for (std::size_t i = 0U; i < packed.size(); ++i) pack(i);
    }

    // Head + canonical top-k and the selector's hidden projection, per packed row.
    std::vector<float> unary(std::size_t{rows} * K), hsel(std::size_t{rows} * rank);
    std::vector<std::uint32_t> cand(unary.size());
    for (unsigned row = 0U; row < rows; ++row) {
        const float* h = packed.data() + std::size_t{row} * hidden;
        row_ops::RegTopList<K> list;
        list.clear();
        for (std::uint32_t id = 0U; id < vocab; ++id) {
            float logit = 0.0F;
            for (unsigned c = 0U; c < hidden; ++c) logit += h[c] * head[std::size_t{id} * hidden + c];
            list.offer(logit, id);
        }
        row_ops::TopOnePass::store(list, unary.data() + std::size_t{row} * K, cand.data() + std::size_t{row} * K);
        for (unsigned q = 0U; q < rank; ++q) {
            float value = 0.0F;
            for (unsigned c = 0U; c < hidden; ++c) value += h[c] * selector[std::size_t{q} * hidden + c];
            hsel[std::size_t{row} * rank + q] = row_ops::bf16_round(value);
        }
    }

    std::vector<float> unary_u, hsel_u;
    std::vector<std::uint32_t> cand_u;
    if (ragged) {
        // Back to the uniform [lane][depth] layout the selector and the paths read.
        unary_u.assign(std::size_t{lanes} * depth * K, -1.0F);
        cand_u.assign(unary_u.size(), 0xdeadU);
        hsel_u.assign(std::size_t{lanes} * depth * rank, -1.0F);
        const row_ops::ScatterRaggedRows<float> su{unary.data(), unary_u.data(), layout, depth, K, 0.0F};
        const row_ops::ScatterRaggedRows<std::uint32_t> sc{cand.data(), cand_u.data(), layout, depth, K, 0U};
        const row_ops::ScatterRaggedRows<float> sh{hsel.data(), hsel_u.data(), layout, depth, rank, 0.0F};
        for (std::size_t i = 0U; i < unary_u.size(); ++i) su(i);
        for (std::size_t i = 0U; i < cand_u.size(); ++i) sc(i);
        for (std::size_t i = 0U; i < hsel_u.size(); ++i) sh(i);
    } else {
        unary_u = unary;
        cand_u = cand;
        hsel_u = hsel;
    }

    Pass out;
    out.head_rows = rows;
    out.picks.assign(std::size_t{lanes} * depth, 0xffffffffU);
    out.confidence.assign(out.picks.size(), -1.0F);
    std::vector<float> edges(std::size_t{lanes} * depth * K * K);
    const row_ops::EdgeScores edge{unary_u.data(), cand_u.data(), hsel_u.data(), pred.data(), succ.data(), 0U, vocab,
                                   K, rank, 0.0F, false, edges.data(), &out.failure};
    const row_ops::BatchEdgeScores scores{edge, inputs.data(), depth};
    for (std::size_t i = 0U; i < edges.size(); ++i) scores(i);
    const row_ops::BatchPaths<false> paths{edges.data(), cand_u.data(), inputs.data(), depth, K, vocab,
                                           out.picks.data(), out.confidence.data(), &out.failure};
    for (std::size_t lane = 0U; lane < lanes; ++lane) paths(lane);
    if (ragged) {
        const row_ops::ClearDeadRows clear{out.picks.data(), out.confidence.data(), layout, depth};
        for (std::size_t i = 0U; i < out.picks.size(); ++i) clear(i);
    }
    return out;
}

void ragged_cases() {
    // Layout: empty lanes, a full table and the refusals.
    row_ops::RaggedHeadLayout layout{};
    const std::array<unsigned, 6U> counts{7U, 3U, 0U, 5U, 0U, 1U};
    expect(row_ops::make_ragged_head_layout(counts, 7U, layout) && layout.lanes == 6U && layout.total() == 16U,
           "the layout packs the live rows");
    unsigned row = 0U;
    for (unsigned lane = 0U; lane < 6U; ++lane) {
        expect(layout.depth(lane) == counts[lane], "a lane's depth", lane);
        for (unsigned step = 0U; step < counts[lane]; ++step, ++row)
            expect(layout.lane_of(row) == lane && row - layout.first[lane] == step, "a packed row's lane", row);
    }
    expect(!row_ops::make_ragged_head_layout(std::array<unsigned, 2U>{7U, 8U}, 7U, layout),
           "a lane deeper than the pass is refused");
    expect(!row_ops::make_ragged_head_layout(std::vector<unsigned>(65U, 1U), 7U, layout) &&
           row_ops::make_ragged_head_layout(std::vector<unsigned>(64U, 15U), 15U, layout) && layout.total() == 960U,
           "64 lanes fit, 65 do not");
    expect(!row_ops::make_ragged_head_layout(std::vector<unsigned>{}, 7U, layout), "an empty cohort is refused");

    // The pass: ragged == uniform on every live row.
    for (const auto& lanes : {std::vector<unsigned>{7U, 3U, 0U, 5U, 1U}, std::vector<unsigned>{3U, 7U, 7U, 3U},
                              std::vector<unsigned>{7U, 7U}, std::vector<unsigned>{1U, 0U, 0U, 2U, 0U, 7U, 4U, 3U}}) {
        const auto uniform = run_pass(false, lanes), ragged = run_pass(true, lanes);
        const unsigned live = std::accumulate(lanes.begin(), lanes.end(), 0U);
        expect(uniform.head_rows == lanes.size() * 7U && ragged.head_rows == live, "the ragged pass scores live rows only",
               uniform.head_rows, ragged.head_rows);
        expect(uniform.failure == 0U && ragged.failure == 0U, "padding rows raise no failure");
        for (std::size_t lane = 0U; lane < lanes.size(); ++lane)
            for (unsigned step = 0U; step < lanes[lane]; ++step) {
                const auto at = lane * 7U + step;
                expect(uniform.picks[at] == ragged.picks[at] &&
                       std::memcmp(&uniform.confidence[at], &ragged.confidence[at], sizeof(float)) == 0,
                       "ragged pick and confidence == uniform, bitwise", lane, step);
                expect(ragged.picks[at] < 96U, "a live pick is a vocabulary id", lane, step);
            }
        // Rows past a lane's count are dead: pick 0, confidence 0 (never the fill candidate's 1 / K).
        for (std::size_t lane = 0U; lane < lanes.size(); ++lane)
            for (unsigned step = lanes[lane]; step < 7U; ++step) {
                const auto at = lane * 7U + step;
                expect(ragged.picks[at] == 0U && ragged.confidence[at] == 0.0F &&
                       !std::signbit(ragged.confidence[at]), "a dead ragged row has zero confidence", lane, step);
            }
    }
}

}  // namespace

int main() {
    feedback_cases();
    gear_cases();
    solo_cases();
    cohort_cases();
    ragged_cases();
    if (failures == 0) {
        std::puts("dflash width planner: PASS");
        return 0;
    }
    std::fprintf(stderr, "dflash width planner: %d failure(s)\n", failures);
    return 1;
}
