// SCL lever (strix/quality/scl.hpp): off is the identity, the trigger, the contrast, the lookahead plan and choice,
// and the LoopCD extrapolation.
#include "strix/quality/scl.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace scl = strix::quality::scl;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
}  // namespace

int main() {
    const scl::Params model{};
    check(!scl::parse("off", model).on, "off");
    check(!scl::parse("", model).on, "empty is off");
    check(scl::parse("on", model).on, "on");
    const auto p = scl::parse("on:tau=2,tau_branch=0.5,alpha=0.3,tap=32,b=3,d=5,beta=0", model);
    check(p.on && p.tau == 2.0f && p.tau_branch == 0.5f && p.alpha == 0.3f && p.tap_layer == 32 && p.branches == 3 &&
              p.depth == 5 && p.loopcd_beta == 0.0f && p.lookahead_rows() == 15,
          "parse keys");
    for (const auto text : {"on:beta=0.25", "on:beta=-1", "on:beta=nan", "on:beta=1e-50", "on:beta=1e-500"})
        check(throws([&] { (void)scl::resolve(text, model); }), "unbound LoopCD refused");
    auto unsupported = p;
    unsupported.loopcd_beta = 0.25f;
    check(throws([&] { scl::validate(unsupported); }), "nonzero model beta refused");
    check(throws([&] { (void)scl::resolve("on", unsupported); }), "inherited beta refused");
    check(throws([&] { (void)scl::parse("on:b=1", model); }), "b < 2 refused");
    check(throws([&] { (void)scl::parse("on:d=9", model); }), "d > 8 refused");
    check(throws([&] { (void)scl::parse("on:tau=0.1,tau_branch=0.5", model); }), "tau_branch > tau refused");
    check(throws([&] { (void)scl::parse("on:zz=1", model); }), "unknown key refused");
    check(throws([&] { (void)scl::parse("maybe", model); }), "bad switch refused");
#if defined(_WIN32)
    _putenv_s("STRIX_SCL", "on:tau=3");
#else
    setenv("STRIX_SCL", "on:tau=3", 1);
#endif
    check(scl::resolve("", model).on && scl::resolve("", model).tau == 3.0f, "env resolves");
    check(!scl::resolve("off", model).on, "cli wins over env");

    // Trigger.
    const std::vector<float> wide{0.0f, 5.0f, 1.0f, 4.5f};
    const auto t = scl::top2(wide);
    check(t.first == 1 && t.second == 3 && std::fabs(t.margin() - 0.5f) < 1e-6f, "top2");
    const std::vector<float> tie{2.0f, 2.0f};
    check(scl::top2(tie).first == 0, "tie keeps lowest index");
    scl::Params on = scl::parse("on:tau=1,tau_branch=0.25,tap=8", model);
    check(scl::decide(t, model) == scl::Level::keep, "off keeps");
    check(scl::decide(t, on) == scl::Level::contrast, "narrow margin contrasts");
    check(scl::decide(2.0f, true, 1.0f, 0.25f, true) == scl::Level::keep, "wide margin keeps");
    check(scl::decide(0.1f, true, 1.0f, 0.25f, true) == scl::Level::lookahead, "severe margin looks ahead");
    check(scl::decide(0.5f, true, 1.0f, 0.25f, false) == scl::Level::keep, "no tap: contrast skipped");

    // Contrast: the tap favours token 1 (a shallow guess), the final row prefers 1 slightly; contrast moves to 3.
    const std::vector<float> fin{0.0f, 5.0f, -9.0f, 4.8f};
    const std::vector<float> tap{0.0f, 6.0f, 0.0f, 0.0f};
    on.alpha = 0.0f;
    check(scl::contrast_pick(fin, tap, on) == 1, "alpha 0 = greedy");
    on.alpha = 0.5f;
    check(scl::contrast_pick(fin, tap, on) == 3, "contrast picks the deeper token");
    const std::vector<float> tap2{0.0f, 0.0f, 20.0f, 0.0f};
    check(scl::contrast_pick(fin, tap2, on) != 2, "implausible token never picked");

    // Lookahead plan and choice.
    scl::Params la = scl::parse("on:b=2,d=3", model);
    const std::vector<std::uint32_t> scratch{6, 7};
    const std::vector<std::int32_t> cand{11, 22};
    const std::vector<std::int32_t> drafts{12, 13, 23, 24};
    const auto plan = scl::plan_lookahead(scratch, cand, drafts, la);
    check(plan.lanes.size() == 2 && plan.lanes[0].slot == 6 && plan.lanes[1].rows == 3, "plan lanes");
    check((plan.tokens == std::vector<std::int32_t>{11, 12, 13, 22, 23, 24}), "plan tokens branch-major");
    check(scl::discard_all(plan) == std::vector<std::uint32_t>(2, 0u), "scratch discarded");
    const double ninf = -std::numeric_limits<double>::infinity();
    const std::vector<double> root{-0.6, -0.8};
    check(scl::choose_branch(root, std::vector<double>{-3.0, -3.0, -0.1, -0.1}, la).branch == 1, "continuation wins");
    check(scl::choose_branch(root, std::vector<double>{ninf, ninf, ninf, ninf}, la).branch == 0, "roots only");
    check(scl::choose_branch(root, std::vector<double>{ninf, ninf, -3.0, -3.0}, la).branch == 1,
          "unverified EOS cannot beat a verified continuation");
    check(scl::choose_branch(root, std::vector<double>{-3.0, -3.0, ninf, ninf}, la).branch == 0,
          "empty draft cannot win by truncation");
    const auto common = scl::choose_branch(root, std::vector<double>{-0.4, -9.0, -0.3, ninf}, la);
    check(common.branch == 0 && common.score == -0.5, "unequal prefixes compare the same verified rows");
    check(throws([&] { (void)scl::plan_lookahead(scratch, cand, std::vector<std::int32_t>{1}, la); }), "plan shape");

    // LoopCD.
    std::vector<float> last{1.0f, 2.0f}, keep = last;
    const std::vector<float> prev{0.5f, 2.5f};
    scl::loopcd(last, prev, 0.0f);
    check(last == keep, "beta 0 identity");
    scl::loopcd(last, prev, 0.5f);
    check(last[0] == 1.25f && last[1] == 1.75f, "loopcd extrapolates");

    if (g_fail == 0) std::printf("scl host tests PASS\n");
    return g_fail == 0 ? 0 : 1;
}
