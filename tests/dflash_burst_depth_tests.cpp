// Burst depth selector (strix/spec/dflash/burst_depth.hpp): the model policy from the specification and from the
// generated constants (equal field by field), the route bound of the gear, the gear's draft limit over promote /
// demote / recover rounds, the uncalibrated and calibrated verify cut, and the admission rule. Host only.
#include "strix/profiles/qwen_drafter.hpp"
#include "strix/spec/dflash/burst_depth.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace bd = strix::spec::dflash;

namespace {
#define BURST_CHECK(c, ...)                                                                                            \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

bd::BurstDepthPolicy fixture_policy() {
    bd::BurstDepthPolicy p;
    p.max_block = 16U;
    p.burst.b8_to_b16_promote = 6U;
    p.burst.b16_hold_min = 5U;
    p.burst.b4_enter_ema = 1.8;
    p.burst.b4_recover_min = 3U;
    p.burst.ema_alpha = 0.5;
    p.burst.initial_ema = 3.0;
    p.tail_step_slope = 0.05;
    p.context_block_tokens = 1024U;
    p.cost_ema_alpha = 0.25;
    p.cost_ctx_anchors = {0U, 4U, 16U};
    p.shape_base = 1.0;
    p.shape_per_row = 0.12;
    p.shape_per_ctx_block = 0.004;
    p.shape_draft = 0.25;
    p.shape_overhead = 0.05;
    return p;
}

bool same(const bd::BurstDepthPolicy& a, const bd::BurstDepthPolicy& b) {
    return a.max_block == b.max_block && a.burst.b8_to_b16_promote == b.burst.b8_to_b16_promote &&
           a.burst.b16_hold_min == b.burst.b16_hold_min && a.burst.b4_enter_ema == b.burst.b4_enter_ema &&
           a.burst.b4_recover_min == b.burst.b4_recover_min && a.burst.ema_alpha == b.burst.ema_alpha &&
           a.burst.initial_ema == b.burst.initial_ema && a.tail_step_slope == b.tail_step_slope &&
           a.context_block_tokens == b.context_block_tokens && a.cost_ema_alpha == b.cost_ema_alpha &&
           a.cost_ctx_anchors == b.cost_ctx_anchors && a.shape_base == b.shape_base &&
           a.shape_per_row == b.shape_per_row && a.shape_per_ctx_block == b.shape_per_ctx_block &&
           a.shape_draft == b.shape_draft && a.shape_overhead == b.shape_overhead;
}

void test_model_policy() {
    const std::string root = STRIX_SOURCE_DIR;
    // The specification and the generated constants state one policy.
    const auto described = bd::burst_depth_policy(strix::model_description::load(root + "/models/qwen4-35b-a3b.toml"));
    const auto compiled = strix::qwen::drafter::burst_depth_policy("qwen4-35b-a3b");
    BURST_CHECK(described && compiled && same(*described, *compiled), "qwen4 burst policy: TOML and constants differ");
    // It is a valid planner configuration on the route's windows.
    bd::BurstDepthRoute route;
    route.verify_widths = {1U, 2U, 4U, 8U};
    const bd::BurstDepthSelector selector(*compiled, route);
    BURST_CHECK(selector.model_block() == 16U && selector.route_block() == 8U, "qwen4 route block");
    // A model without the table declares none.
    BURST_CHECK(!bd::burst_depth_policy(strix::model_description::load(root + "/models/qwen3.8-flash-next.toml")),
        "flash next declares no burst policy");
    BURST_CHECK(!strix::qwen::drafter::burst_depth_policy("qwen3.8-flash-next"), "flash next binds no burst policy");
    BURST_CHECK(!bd::burst_depth_policy(std::string_view{}), "an empty declaration has no policy");
    // A malformed table is refused by field name.
    bool refused = false;
    try {
        (void)bd::burst_depth_policy(std::string_view("schema = \"strix-model/v1\"\nname = \"x\"\n"
            "[drafter.policy.burst]\nmax_block = 16\n"));
    } catch (const std::exception& error) {
        refused = std::string(error.what()).find("drafter.policy.burst") != std::string::npos;
    }
    BURST_CHECK(refused, "a partial burst table must be refused by name");
}

void test_route_bound() {
    const auto policy = fixture_policy();
    bd::BurstDepthRoute narrow, wide;
    narrow.verify_widths = {1U, 2U, 4U, 8U};
    wide.verify_widths = {1U, 2U, 4U, 8U, 16U};
    BURST_CHECK(bd::burst_route_block(policy, narrow) == 8U && bd::burst_route_block(policy, wide) == 16U, "route block");
    for (const auto bad : {0U, 3U, 32U}) {
        auto unset = policy;
        unset.max_block = bad;
        bool threw = false;
        try { (void)bd::burst_planner_config(unset, wide); } catch (const std::invalid_argument&) { threw = true; }
        BURST_CHECK(threw, "max_block %u must be refused", bad);
    }
    bool threw = false;
    try { (void)bd::burst_planner_config(policy, bd::BurstDepthRoute{}); } catch (const std::invalid_argument&) { threw = true; }
    BURST_CHECK(threw, "a route without a verify launch must be refused");
    bd::BurstDepthRoute serial;
    serial.verify_widths = {1U};
    threw = false;
    try { (void)bd::burst_planner_config(policy, serial); } catch (const std::invalid_argument&) { threw = true; }
    BURST_CHECK(threw, "a route that verifies no draft row must be refused");
}

void test_gears() {
    const auto policy = fixture_policy();
    bd::BurstDepthRoute wide;
    wide.verify_widths = {1U, 2U, 4U, 8U, 16U};
    bd::BurstDepthSelector selector(policy, wide);
    // B8 first: 7 drafts, bounded by the caller's limit.
    BURST_CHECK(selector.gear_block(0U) == 8U && selector.draft_limit(0U, 15U) == 7U, "initial gear");
    BURST_CHECK(selector.draft_limit(0U, 3U) == 3U, "the caller's limit holds below the gear");
    // A round that emits the promote count moves to B16: 15 drafts.
    selector.observe_round(0U, policy.burst.b8_to_b16_promote, 0U, 0U, -1.0, -1.0);
    BURST_CHECK(selector.gear_block(0U) == 16U && selector.draft_limit(0U, 15U) == 15U, "promotion to B16");
    BURST_CHECK(selector.stats().promotions == 1U, "promotion count");
    // The hold threshold keeps B16, one round below it returns to B8.
    selector.observe_round(0U, policy.burst.b16_hold_min, 0U, 0U, -1.0, -1.0);
    BURST_CHECK(selector.gear_block(0U) == 16U, "B16 holds at its hold threshold");
    selector.observe_round(0U, policy.burst.b16_hold_min - 1U, 0U, 0U, -1.0, -1.0);
    BURST_CHECK(selector.gear_block(0U) == 8U && selector.stats().demotions == 1U, "B16 returns to B8");
    // Short rounds enter B4 (3 drafts); a recovering round returns to B8.
    for (int round = 0; round < 8 && selector.gear_block(0U) != 4U; ++round) selector.observe_round(0U, 1U, 0U, 0U, -1.0, -1.0);
    BURST_CHECK(selector.gear_block(0U) == 4U && selector.draft_limit(0U, 15U) == 3U, "short rounds enter B4");
    BURST_CHECK(selector.stats().limited != 0U, "the gear lowered a draft limit");
    selector.observe_round(0U, policy.burst.b4_recover_min, 0U, 0U, -1.0, -1.0);
    BURST_CHECK(selector.gear_block(0U) == 8U, "B4 recovers to B8");
    // On a route whose widest window is 8 rows the B16 gear drafts as B8 and still counts as a promotion.
    bd::BurstDepthRoute narrow;
    narrow.verify_widths = {1U, 2U, 4U, 8U};
    bd::BurstDepthSelector bounded(policy, narrow);
    bounded.observe_round(0U, policy.burst.b8_to_b16_promote, 0U, 0U, -1.0, -1.0);
    BURST_CHECK(bounded.gear_block(0U) == 8U && bounded.draft_limit(0U, 15U) == 7U && bounded.stats().promotions == 1U,
        "route-bounded B16");
    bounded.reset_lane(0U);
    BURST_CHECK(bounded.gear_block(0U) == 8U, "reset lane");
}

void test_cut() {
    const auto policy = fixture_policy();
    bd::BurstDepthRoute route;
    route.verify_widths = {1U, 2U, 4U, 8U};
    bd::BurstDepthSelector selector(policy, route);
    const std::vector<float> sure(7U, 0.995F), runner(7U, 0.001F), weak(7U, 0.02F), weak_runner(7U, 0.02F);
    // No measured launch: the cost table is only a shape, so nothing is cut.
    BURST_CHECK(!selector.calibrated() && selector.verify_drafts(0U, weak, weak_runner, 0U) == 7U &&
        selector.stats().uncalibrated == 1U, "uncalibrated rounds keep their drafts");
    BURST_CHECK(selector.verify_drafts(0U, {}, {}, 0U) == 0U, "no drafts, nothing to verify");
    // One measured launch calibrates the table.
    selector.observe_round(0U, 4U, 8U, 0U, 20.0, 2.0);
    BURST_CHECK(selector.calibrated(), "a measured verify launch calibrates the cost table");
    const std::uint32_t kept_sure = selector.verify_drafts(0U, sure, runner, 0U);
    const std::uint32_t kept_weak = selector.verify_drafts(0U, weak, weak_runner, 0U);
    BURST_CHECK(kept_sure <= 7U && kept_weak <= kept_sure, "confident drafts keep at least the rows of weak drafts (%u, %u)",
        kept_sure, kept_weak);
    BURST_CHECK(kept_sure >= 1U, "confident drafts are worth a verify row (%u)", kept_sure);
    BURST_CHECK(kept_weak < 7U && selector.stats().cuts != 0U && selector.stats().drafts_cut != 0U,
        "weak drafts are cut (%u kept)", kept_weak);
    // A reply without runner-up probabilities plans with the bound; more drafts than the gear admits are clipped.
    const std::vector<float> many(12U, 0.995F);
    BURST_CHECK(selector.verify_drafts(0U, many, {}, 2048U) <= 7U, "the cut never exceeds the gear's drafts");
    BURST_CHECK(selector.stats().kept <= selector.stats().drafted, "kept drafts are drafted drafts");
    const auto receipt = selector.receipt();
    BURST_CHECK(receipt.find(bd::burst_depth_identity) != std::string::npos && receipt.find("\"calibrated\":true") != std::string::npos,
        "receipt: %s", receipt.c_str());
    BURST_CHECK(selector.describe().find("route_block=8") != std::string::npos, "describe: %s", selector.describe().c_str());
}

void test_chain_feedback() {
    const auto policy = fixture_policy();
    bd::BurstDepthRoute route;
    route.verify_widths = {1U, 2U, 4U, 8U};
    route.lanes = 2U;
    bd::BurstDepthSelector off(policy, route);
    BURST_CHECK(!off.feedback(0U) && off.receipt().find("survival_feedback") == std::string::npos,
                "disabled feedback retains the incumbent receipt");
    route.survival_feedback = true;
    bd::BurstDepthSelector on(policy, route);
    const std::vector<float> p(7U, 0.92F), second(7U, 0.04F);
    // Both lanes have outstanding forecasts. The first lane's final five proposals came from a copy.
    for (unsigned slot : {0U, 1U}) {
        BURST_CHECK(on.verify_drafts(slot, p, second, 100U) == 7U, "cold cut before a measured launch");
        BURST_CHECK(on.feedback(slot) && on.feedback(slot)->stats().reached == 0U, "no evidence before commit");
    }
    on.observe_round(0U, 5U, 8U, 100U, 1.5, 0.2, {7U, 4U, 2U});
    on.observe_round(1U, 1U, 8U, 100U, 1.5, 0.2, {7U, 0U, 7U});
    const auto& a = on.feedback(0U)->stats();
    const auto& b = on.feedback(1U)->stats();
    BURST_CHECK(a.reached == 2U && a.accepted == 2U && !a.by_depth[2].reached &&
                b.reached == 1U && !b.accepted && !b.by_depth[1].reached, "wrong labels or lane crossover");
    const auto prior = on.planner().plan_solo(0U, p, second, 105U).width.step_survival;
    (void)on.verify_drafts(0U, p, second, 105U);
    const auto adjusted = on.last_plan().width.step_survival;
    (void)on.verify_drafts(1U, p, second, 101U);
    BURST_CHECK(adjusted[0] > prior[0] && adjusted[1] > prior[1] && adjusted[2] == prior[2] &&
                on.last_plan().width.step_survival[0] < prior[0], "the solo planner must use each lane's evidence");
    on.observe_round(0U, 3U, 8U, 105U, 1.5, 0.2, {7U, 2U, 0U});
    on.observe_round(1U, 2U, 8U, 102U, 1.5, 0.2, {7U, 1U, 7U});
    BURST_CHECK(a.reached == 2U && b.reached == 1U, "external or stale forecasts counted");
    (void)on.verify_drafts(0U, p, {}, 108U);
    (void)on.draft_limit(0U, 7U);  // abandon and start another cycle at the same frontier
    on.observe_round(0U, 2U, 8U, 108U, 1.5, 0.2, {7U, 1U, 7U});
    BURST_CHECK(a.reached == 2U, "abandoned cycle trained the next forecast");
    on.reset_lane(0U);
    (void)on.verify_drafts(0U, p, second, 100U);
    BURST_CHECK(on.last_plan().width.step_survival == prior && a.reached == 2U, "reset must retain only counters");
    on.observe_round(0U, 1U, 8U, 100U, 1.5, 0.2, {7U, 1U, 7U});
    BURST_CHECK(a.reached == 3U && a.accepted == 3U, "no rejection after a stop token");
    const auto receipt = on.receipt();
    BURST_CHECK(receipt.find(bd::burst_feedback_identity) != std::string::npos &&
                receipt.find("\"lanes\":[{\"passes\":") != std::string::npos &&
                receipt.find("\"by_depth\":[{\"depth\":1") != std::string::npos, "missing feedback witness");

    // Sweep a fixed synthetic cost surface. A reached rejection must be able to change a real verify choice,
    // with an independent control using identical timestamps, gear and candidate probabilities.
    bool shortened = false;
    for (unsigned i = 1U; i < 100U && !shortened; ++i) {
        const std::vector<float> signal(7U, static_cast<float>(i) / 100.0F);
        const std::vector<float> runner(7U, 0.005F);
        bd::BurstDepthSelector sample(policy, route);
        (void)sample.verify_drafts(0U, signal, runner, 12U);
        sample.observe_round(0U, 1U, 8U, 12U, 1.5, 0.2, {7U, 0U, 7U});
        const auto control = sample.planner().plan_solo(0U, signal, runner, 13U);
        const auto kept = sample.verify_drafts(0U, signal, runner, 13U);
        shortened = kept < control.width.draft_count;
        // Even a report that counts a foreign extension must not teach past this cut.
        sample.observe_round(0U, 8U, 8U, 13U, 1.5, 0.2, {7U, 7U, 7U});
        BURST_CHECK(sample.feedback(0U)->stats().reached == 1U + kept, "tail beyond the cut was counted");
    }
    BURST_CHECK(shortened, "no cost-model cut responded to predictor feedback");
}

void test_admission() {
    using A = bd::BurstDepthAdmission;
    BURST_CHECK(bd::resolve_burst_depth(false, true, true, true, true, true) == A::off, "off by default");
    BURST_CHECK(bd::resolve_burst_depth(true, false, true, true, true, true) == A::tier, "EXACT declines");
    BURST_CHECK(bd::resolve_burst_depth(true, true, false, true, true, true) == A::route, "no verify window");
    BURST_CHECK(bd::resolve_burst_depth(true, true, true, false, true, true) == A::selection, "sampled selection");
    BURST_CHECK(bd::resolve_burst_depth(true, true, true, true, false, true) == A::controller, "survival controller");
    BURST_CHECK(bd::resolve_burst_depth(true, true, true, true, true, false) == A::policy, "no model policy");
    BURST_CHECK(bd::resolve_burst_depth(true, true, true, true, true, true) == A::on, "admitted");
    BURST_CHECK(std::string(bd::burst_depth_admission_name(A::policy)) == "policy", "admission name");
}
}  // namespace

int main() {
    test_model_policy();
    test_route_bound();
    test_gears();
    test_cut();
    test_chain_feedback();
    test_admission();
    std::puts("dflash burst depth tests: ok");
    return 0;
}
