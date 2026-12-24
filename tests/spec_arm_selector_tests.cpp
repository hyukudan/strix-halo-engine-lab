// ArmSelector (strix/spec/arm_selector.hpp): per-regime choice between two drafters of one decode.
// Policy tests drive end_pass with synthetic per-regime rates (the measured Hy4 one-node shapes: bundled head vs block
// drafter on prose and code); the integration test runs BlockSpeculator over two chain drafters and checks the ids
// equal the target's greedy stream and that the idle arm's chain followed every pass.
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/spec/selector/declared_arms.hpp"
#include "strix/spec/selector/cohort_arms.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sp = strix::spec;

namespace {
#define AS_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

double g_clock = 0.0;

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33U;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33U;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33U;
    return x;
}

// One arm's pass in a regime: tokens alternate around the mean (lo / hi), wall = fixed + per token.
struct Shape {
    double tokens = 1.0;  // mean emitted tokens per pass
    double ms = 50.0;     // mean pass wall
};

struct PolicyRun {
    double tokens = 0.0, ms = 0.0;
    std::uint64_t switches = 0, exits = 0, probes1 = 0, passes1 = 0;
    std::size_t final_active = 0;
};

// regime(pass) -> {arm0 shape, arm1 shape}
template <class Regime>
PolicyRun run_policy(std::uint32_t passes, double min_tokens1, Regime regime, std::uint64_t seed = 1, bool tie1 = true,
                     double max_tokens1 = std::numeric_limits<double>::infinity()) {
    sp::BlockConfig bc;
    bc.clock_ms = [] { return g_clock; };
    sp::BlockDrafter a0(bc), a1(bc);
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    sp::ArmSelector sel(cfg);
    sel.add(a0, "bundled");
    sel.add(a1, "block", min_tokens1, {}, tie1, max_tokens1);
    PolicyRun r;
    std::vector<std::uint32_t> emitted;
    for (std::uint32_t i = 0; i < passes; ++i) {
        const auto arm = sel.begin_pass();
        const auto shapes = regime(i);
        const Shape s = arm == 0 ? shapes.first : shapes.second;
        // integer tokens with the shape's mean: floor or ceil by a deterministic draw; wall +-10 % noise
        const double u = double(mix(seed * 1000003ULL + i) % 10000U) / 10000.0;
        const double fl = double(std::uint32_t(s.tokens));
        const auto n = std::uint32_t(fl + (u < s.tokens - fl ? 1.0 : 0.0));
        const double ms = s.ms * (0.9 + 0.2 * double(mix(seed * 7919ULL + i) % 1000U) / 1000.0);
        emitted.assign(n, 5U);
        sel.end_pass(arm, emitted, ms);
        r.tokens += n;
        r.ms += ms;
    }
    r.switches = sel.switches();
    r.exits = sel.exits();
    r.probes1 = sel.stats(1).probes;
    r.passes1 = sel.stats(1).passes;
    r.final_active = sel.active();
    return r;
}

// Hy4 one node, measured shapes: prose bundled 21.70 tok/s at ~2.1 tokens/pass; block 16.98 with its
// arbiter mostly serial (~1.1 tokens/pass at 65 ms); code bundled 32.32 (3.05 tokens/pass), block 33.26 (3.88).
const Shape kProse0{2.1, 2.1 / 21.70 * 1000.0}, kProse1{1.1, 1.1 / 16.98 * 1000.0};
const Shape kCode0{3.05, 3.05 / 32.32 * 1000.0}, kCode1{3.88, 3.88 / 33.26 * 1000.0};

void test_prose_gate() {
    // the block arm is gated by 2.5 tokens per pass: never probed while the bundled arm emits ~2.1
    const auto r = run_policy(120, 2.5, [](std::uint32_t) { return std::pair{kProse0, kProse1}; });
    AS_CHECK(r.probes1 == 0 && r.passes1 == 0, "gated block arm probed %llu times", (unsigned long long)r.probes1);
    std::printf("prose gated: %.2f tok/s (bundled alone 21.70), probes %llu\n", r.tokens / r.ms * 1000.0,
                (unsigned long long)r.probes1);
}

void test_prose_ungated() {
    // without the gate the block arm is probed (first probe free), loses, and the loss stays within ~2 %
    const auto r = run_policy(120, 0.0, [](std::uint32_t) { return std::pair{kProse0, kProse1}; });
    const double rate = r.tokens / r.ms * 1000.0;
    AS_CHECK(r.probes1 >= 1, "the unmeasured block arm was never probed");
    AS_CHECK(r.final_active == 0 && r.switches == 0, "switched to the losing arm (switches %llu)", (unsigned long long)r.switches);
    AS_CHECK(rate >= 21.70 * 0.975, "prose rate %.2f more than 2.5 %% under the bundled arm", rate);
    std::printf("prose ungated: %.2f tok/s, probes %llu, probe passes %llu\n", rate, (unsigned long long)r.probes1,
                (unsigned long long)r.passes1);
}

void test_code_switch() {
    // the block arm is better by 2.9 %: the first probe moves the decode to it; the run ends within 1 % of it
    const auto r = run_policy(240, 2.5, [](std::uint32_t) { return std::pair{kCode0, kCode1}; });
    const double rate = r.tokens / r.ms * 1000.0;
    AS_CHECK(r.final_active == 1, "stayed on the bundled arm in code");
    AS_CHECK(rate >= 33.26 * 0.99, "code rate %.2f under 0.99 x the block arm 33.26", rate);
    std::printf("code: %.2f tok/s (block alone 33.26, bundled 32.32), switches %llu\n", rate, (unsigned long long)r.switches);
}

void test_regime_change() {
    // code then prose: the block arm wins code; in prose its rate falls below drop x the bundled arm's last rate and the
    // bundled arm is probed at once and takes over
    const auto regime = [](std::uint32_t i) { return i < 200 ? std::pair{kCode0, kCode1} : std::pair{kProse0, kProse1}; };
    const auto r = run_policy(400, 2.5, regime);
    AS_CHECK(r.final_active == 0, "did not return to the bundled arm in prose");
    // prose -> bundled is a switch or a fast exit (the block arm's one-token passes hand back to arm 0)
    AS_CHECK(r.switches >= 1 && r.switches + r.exits >= 2, "switches %llu exits %llu (expected code -> block, prose -> bundled)",
             (unsigned long long)r.switches, (unsigned long long)r.exits);
    const auto whole = r.tokens / r.ms * 1000.0;
    const double ideal_ms = 200.0 * kCode1.ms + 200.0 * kProse0.ms;
    const double ideal = (200.0 * kCode1.tokens + 200.0 * kProse0.tokens) / ideal_ms * 1000.0;
    AS_CHECK(whole >= ideal * 0.95, "code -> prose run %.2f under 0.95 x the per-regime best %.2f", whole, ideal);
    std::printf("code->prose: %.2f tok/s (per-regime best %.2f), switches %llu\n", whole, ideal, (unsigned long long)r.switches);
}

void test_equal_arms_bounded() {
    // equal arms: hysteresis bounds the switches (at most one per probe interval)
    const auto r = run_policy(960, 0.0, [](std::uint32_t) { return std::pair{kCode0, kCode0}; }, 3, false);
    AS_CHECK(r.switches <= 960 / 48, "equal arms switched %llu times", (unsigned long long)r.switches);
    const double rate = r.tokens / r.ms * 1000.0;
    AS_CHECK(rate >= 32.32 * 0.97, "equal arms rate %.2f", rate);
    std::printf("equal arms: %.2f tok/s, switches %llu\n", rate, (unsigned long long)r.switches);
}

void test_context_limit() {
    // the block arm (better on code) has room only below 400 committed positions (a drafter with a context limit): it
    // takes over, then the bundled arm falls back in at the limit and the block arm never runs past it
    sp::BlockConfig bc;
    bc.clock_ms = [] { return g_clock; };
    sp::BlockDrafter a0(bc), a1(bc);
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    sp::ArmSelector sel(cfg);
    sel.add(a0, "bundled");
    constexpr std::uint64_t kLimit = 400;
    sel.add(a1, "block", 2.5, [](std::uint64_t context, std::uint32_t rows) { return context + rows <= kLimit; });
    std::uint64_t context = 0, late1 = 0;
    std::vector<std::uint32_t> emitted;
    bool block_active = false;
    for (std::uint32_t i = 0; i < 300; ++i) {
        const auto arm = sel.begin_pass(context, 8);
        if (sel.active() == 1) block_active = true;
        if (arm == 1 && context + 8 > kLimit) ++late1;
        const Shape s = arm == 0 ? kCode0 : kCode1;
        const std::uint32_t n = arm == 0 ? 3U : 4U;  // 31.8 vs 34.3 tok/s at the code walls
        emitted.assign(n, 5U);
        sel.end_pass(arm, emitted, s.ms);
        context += n;
    }
    AS_CHECK(block_active, "the block arm never took over below the limit");
    AS_CHECK(late1 == 0, "the block arm ran %llu passes past its limit", (unsigned long long)late1);
    AS_CHECK(sel.active() == 0 && sel.fallbacks() >= 1, "no fallback at the limit (active %zu, fallbacks %llu)", sel.active(),
             (unsigned long long)sel.fallbacks());
    std::printf("context limit: fallbacks %llu, block passes %llu\n", (unsigned long long)sel.fallbacks(),
                (unsigned long long)sel.stats(1).passes);
}

// ---- integration: BlockSpeculator over two chain drafters on one target ----
struct World {
    std::vector<std::uint32_t> prompt, response;
};

struct Target final : sp::VerifyTarget {
    const World& w;
    std::uint32_t committed = 0;
    std::size_t last_rows = 0;
    std::vector<std::uint32_t> last_input;
    explicit Target(const World& world) : w(world) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        greedy.clear();
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::size_t pos = committed + i;
            greedy.push_back(pos + 1 < w.response.size() ? w.response[pos + 1] : 7U);
        }
        last_rows = tokens.size();
        last_input.assign(tokens.begin(), tokens.end());
        g_clock += 50.0 + 10.0 * double(tokens.size());
    }
    void commit(std::uint32_t k) override {
        AS_CHECK(k >= 1 && k <= last_rows, "commit %u of %zu", k, last_rows);
        for (std::uint32_t i = 0; i < k; ++i)
            AS_CHECK(last_input[i] == w.response[committed + i], "target committed a divergent row");
        committed += k;
    }
};

// accuracy by response region: [0, split) and [split, end); cost: flat block or per step
struct Chain final : sp::ChainDrafter {
    const World& w;
    double acc_a, acc_b, flat_ms, step_ms;
    double accept_ms = 0.0;
    std::size_t split;
    std::uint64_t stream = 1, drafts = 0, accepts = 0;  // response tokens emitted (the anchor is response[0])
    Chain(const World& world, double a, double b, std::size_t s, double flat, double step)
        : w(world), acc_a(a), acc_b(b), flat_ms(flat), step_ms(step), split(s) {}
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        ++drafts;
        out.clear();
        for (std::uint32_t j = 0; j < k; ++j) {
            const std::uint64_t pos = stream + prefix.size() + j;
            const double acc = pos < split ? acc_a : acc_b;
            const bool right = double(mix(pos * 977ULL + 11ULL * std::uint64_t(flat_ms)) % 1000U) / 1000.0 < acc;
            out.push_back(pos < w.response.size() && right ? w.response[pos] : 3U);
        }
        g_clock += flat_ms + step_ms * double(prefix.size() + k);
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        ++accepts;
        stream += emitted.size();
        g_clock += accept_ms;
    }
};

void test_timed_pass_prices_idle_follow() {
    const World world{};
    for (const bool whole_cycle : {false, true}) {
        Chain sidecar(world, 1.0, 1.0, 0U, 0.0, 0.0);
        Chain block(world, 1.0, 1.0, 0U, 0.0, 0.0);
        sidecar.accept_ms = 20.0;
        sp::BlockConfig bc;
        sp::BlockDrafter bundled(bc, &sidecar), challenger(bc, &block);
        sp::ArmSelectorConfig cfg;
        cfg.clock_ms = [] { return g_clock; };
        cfg.first_probe = 1U;
        cfg.probe_passes = 2U;
        cfg.price_follower_wall = whole_cycle;
        sp::ArmSelector selector(cfg);
        selector.add(bundled, "sidecar");
        selector.add(challenger, "block");
        constexpr std::array<std::uint32_t, 3> tokens{11U, 12U, 13U};
        for (const auto expected : {0U, 1U, 1U}) {
            const auto arm = selector.begin_pass();
            AS_CHECK(arm == expected, "measure each contender before choosing");
            const auto start = selector.now_ms();
            g_clock += 20.0;
            selector.end_timed_pass(arm, std::span(tokens).first(arm == 0U ? 2U : 3U), start, {}, true);
        }
        AS_CHECK(selector.stats(1U).ms == (whole_cycle ? 80.0 : 40.0), "attribute idle-arm work to the selected pass");
        AS_CHECK(selector.active() == (whole_cycle ? 0U : 1U), "select by emitted tokens per measured cycle");
        AS_CHECK(sidecar.accepts == 2U && block.accepts == 1U, "both policies update the idle arm once per pass");
    }
}

void test_speculator_two_arms(std::uint32_t cold_reprobe_every = 0U, bool adaptive = false) {
    World w;
    for (std::uint32_t i = 0; i < 32; ++i) w.prompt.push_back(1000U + i);
    for (std::uint32_t i = 0; i < 900; ++i) w.response.push_back(100U + std::uint32_t(mix(i + 7U) % 50000U));
    const std::size_t split = 450;
    // arm 0: per-step chain, steady 0.6 acceptance; arm 1: flat block, 0.95 in the first half (deep drafts pay), 0.2 after
    Chain c0(w, 0.6, 0.6, split, 0.0, 3.0), c1(w, 0.95, 0.2, split, 9.0, 0.3);
    sp::BlockConfig bc;
    bc.clock_ms = [] { return g_clock; };
    bc.max_block = 8;
    bc.chain_max_k = 7;
    bc.arbiter.windows.clear();
    for (std::uint32_t r = 1; r <= 8; ++r) bc.arbiter.windows.push_back(r);
    const auto boundary = w.prompt.size() + split;
    if (adaptive) bc.adaptive_draft = sp::resolve_adaptive_draft("auto", true, 8, static_cast<std::int64_t>(boundary), {7U, 2U});
    sp::BlockDrafter d0(bc, &c0), d1(bc, &c1);
    for (std::uint32_t r = 1; r <= 8; ++r) {
        d0.seed_verify_ms(r, 50.0 + 10.0 * r);
        d1.seed_verify_ms(r, 50.0 + 10.0 * r);
    }
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    cfg.cold_reprobe_every = cold_reprobe_every;
    sp::ArmSelector sel(cfg);
    sel.add(d0, "bundled");
    sel.add(d1, "block");
    const std::array offers{sp::ChainArm{.name = "sidecar", .kind = sp::DraftArmKind::sidecar},
                            sp::ChainArm{.name = "block", .kind = sp::DraftArmKind::block}};
    sel.bind_context_drafters(bc.adaptive_draft, offers);
    sel.commit(w.prompt);
    std::vector<std::uint32_t> out{w.response[0]};
    sel.commit(std::span<const std::uint32_t>(out.data(), 1));
    Target t(w);
    sp::BlockSpeculator spec(sel, t);
    spec.start(out[0]);
    std::uint64_t steps = 0;
    const std::uint32_t n = 800;
    while (out.size() < n) {
        sp::StepParams p;
        p.remaining = n - std::uint32_t(out.size());
        p.max_rows = 8;
        p.context = w.prompt.size() + t.committed;
        if (adaptive && p.context >= boundary) p.live_lanes = 8U;
        const auto r = spec.step(out, p);
        AS_CHECK(r.emitted > 0, "step emitted nothing");
        if (adaptive) {
            AS_CHECK(sel.active() == (p.context < boundary ? 1U : 0U), "select at every committed frontier");
            AS_CHECK(r.proposed <= (p.live_lanes == 1U ? 7U : 2U), "honor C1/C8 cap in the block plan");
        }
        ++steps;
    }
    out.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) AS_CHECK(out[i] == w.response[i], "id %u differs from the greedy stream", i);
    // every pass reached both chains (drafted by one, followed by the other): equal streams, one accept per pass
    AS_CHECK(c0.accepts == steps && c1.accepts == steps, "accepts %llu / %llu of %llu passes",
             (unsigned long long)c0.accepts, (unsigned long long)c1.accepts, (unsigned long long)steps);
    AS_CHECK(c0.stream == c1.stream && c0.stream >= n, "chain streams %llu / %llu", (unsigned long long)c0.stream,
             (unsigned long long)c1.stream);
    AS_CHECK(sel.stats(0).passes + sel.stats(1).passes == steps, "pass count");
    AS_CHECK(sel.stats(1).passes > 0 && sel.switches() >= 1, "the block arm never ran (switches %llu)",
             (unsigned long long)sel.switches());
    std::printf("speculator: %llu passes, arm passes %llu / %llu, switches %llu, ids equal\n", (unsigned long long)steps,
                (unsigned long long)sel.stats(0).passes, (unsigned long long)sel.stats(1).passes,
                (unsigned long long)sel.switches());
}

// Autodraft binds the model drafters only: below the boundary the block arm stands in for the sidecar arm and from it
// the sidecar arm for the block arm, while a third arm (prompt copy) keeps the measured probes and wins where it pays.
void test_adaptive_measured_arms() {
    constexpr std::uint64_t kBoundary = 900U, kCopyFrom = 300U;
    sp::BlockConfig bc;
    bc.clock_ms = [] { return g_clock; };
    bc.adaptive_draft = sp::resolve_adaptive_draft("auto", true, 8, static_cast<std::int64_t>(kBoundary), {7U});
    sp::BlockDrafter sidecar(bc), block(bc), copy(bc);
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    sp::ArmSelector sel(cfg);
    sel.add(sidecar, "sidecar");
    sel.add(block, "block");
    sel.add(copy, "lookup");
    const std::array offers{sp::ChainArm{.name = "sidecar", .kind = sp::DraftArmKind::sidecar},
                            sp::ChainArm{.name = "block", .kind = sp::DraftArmKind::block},
                            sp::ChainArm{.name = "lookup"}};
    sel.bind_context_drafters(bc.adaptive_draft, offers);
    std::uint64_t context = 0U, early_sidecar = 0U, late_block = 0U, copy_passes = 0U, copy_late = 0U;
    std::vector<std::uint32_t> emitted;
    while (context < 1500U) {
        const auto arm = sel.begin_pass(context, 8U);
        if (arm == 0U && context < kBoundary) ++early_sidecar;
        if (arm == 1U && context >= kBoundary) ++late_block;
        // model drafters 4 tokens at 50 ms (the sidecar would even be better: 5); the copy arm 1 token before
        // kCopyFrom and 7 tokens at 30 ms from it (a document the answer copies from)
        std::uint32_t n = arm == 0U ? 5U : arm == 1U ? 4U : (context < kCopyFrom ? 1U : 7U);
        const double ms = arm == 2U ? 30.0 : 50.0;
        if (arm == 2U) {
            ++copy_passes;
            if (context >= kCopyFrom) ++copy_late;
        }
        emitted.assign(n, 5U);
        sel.end_pass(arm, emitted, ms);
        context += n;
    }
    AS_CHECK(early_sidecar == 0U, "the sidecar arm ran %llu passes below the boundary", (unsigned long long)early_sidecar);
    AS_CHECK(late_block == 0U, "the block arm ran %llu passes from the boundary", (unsigned long long)late_block);
    AS_CHECK(sel.stats(2).probes >= 1U && copy_late > copy_passes / 2U && sel.active() == 2U,
             "the copy arm did not take over where it pays (probes %llu, passes %llu / late %llu, active %zu)",
             (unsigned long long)sel.stats(2).probes, (unsigned long long)copy_passes, (unsigned long long)copy_late,
             sel.active());
    std::printf("adaptive measured arms: sidecar %llu / block %llu / copy %llu passes, switches %llu\n",
                (unsigned long long)sel.stats(0).passes, (unsigned long long)sel.stats(1).passes,
                (unsigned long long)copy_passes, (unsigned long long)sel.switches());
}

void test_retired_follow() {
    const World world;
    const std::uint32_t token = 11;
    const std::span<const std::uint32_t> ids(&token, 1U);
    for (const bool quiesce : {false, true}) {
        Chain chain(world, 0.5, 0.5, 1U, 0.0, 1.0);
        const sp::BlockConfig block;
        sp::BlockDrafter base(block), idle(block, &chain);
        sp::ArmSelectorConfig config;
        config.quiesce_retired = quiesce;
        sp::ArmSelector selector(config);
        selector.add(base, "base");
        selector.add(idle, "idle");
        selector.end_pass(selector.begin_pass(), ids, 1.0);
        AS_CHECK(chain.accepts == 1U, "a live idle arm must remain synchronized");
        selector.retire(1);
        selector.commit(ids);
        const auto active = selector.begin_pass();
        AS_CHECK(active == 0U, "the retired arm must stay unavailable");
        selector.end_pass(active, ids, 1.0);
        const auto calls = quiesce ? 1U : 2U;
        AS_CHECK(chain.accepts == calls,
                 "a permanently retired arm follows text only with the incumbent policy");
        AS_CHECK(selector.stats(0).tokens == 2U, "base emissions are unchanged");
    }
}

void test_qwen_declared_arms() {
    World world;
    world.prompt = {2U, 3U, 4U, 5U, 6U, 7U};
    for (std::uint32_t i = 0; i < 128; ++i) world.response.push_back(2U + i % 17U);
    sp::BlockSetup setup;
    setup.max_rows = 8U;
    setup.tune = [](sp::BlockConfig& config) { config.clock_ms = [] { return g_clock; }; };
    sp::ArmSelectorConfig policy;
    policy.clock_ms = [] { return g_clock; };
    for (const auto names : {
             std::span<const std::string_view>(strix::model_data::qwen3_8_27b::drafter::arms),
             std::span<const std::string_view>(strix::model_data::qwen3_8_flash_next::drafter::arms)}) {
        for (const bool checkpoint_has_mtp : {false, true}) {
            for (const bool synchronized : {false, true}) {
                Chain chain(world, 0.8, 0.2, 64U, 0.0, 3.0);
                sp::DeclaredArms bound(names, setup, [&](std::string_view name) -> sp::ChainDrafter* {
                    return checkpoint_has_mtp && name == "mtp" ? &chain : nullptr;
                }, synchronized, policy);
                auto& selector = bound.selector();
                AS_CHECK(selector.size() == (checkpoint_has_mtp && !synchronized ? 2U : 1U), "Qwen arm count");
                AS_CHECK(selector.stats(0).name == (checkpoint_has_mtp ? "mtp" : "lookup"), "Qwen first arm");
                Target target(world);
                sp::BlockSpeculator spec(selector, target);
                std::vector<std::uint32_t> out{world.response.front()};
                selector.commit(world.prompt);
                selector.commit(out);
                spec.start(out.front());
                while (out.size() < world.response.size()) {
                    sp::StepParams step;
                    step.context = world.prompt.size() + target.committed;
                    step.max_rows = setup.max_rows;
                    step.remaining = static_cast<std::uint32_t>(world.response.size() - out.size());
                    AS_CHECK(spec.step(out, step).emitted > 0U, "Qwen step emitted nothing");
                }
                AS_CHECK(out == world.response && target.committed + 1U == out.size(), "Qwen verified stream or commit differs");
                if (checkpoint_has_mtp) AS_CHECK(chain.drafts != 0U, "bundled MTP was never offered");
                if (selector.size() == 2U) AS_CHECK(selector.stats(1).passes != 0U, "lookup was never probed");
            }
        }
    }
}

// Constant passes (no noise): arm 0 emits 3 tokens in 100 ms; arm 1 (wins_ties) the same tokens at 100 / ratio ms.
PolicyRun run_constant(double ratio, std::uint32_t passes) {
    sp::BlockConfig bc;
    bc.clock_ms = [] { return g_clock; };
    sp::BlockDrafter a0(bc), a1(bc);
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    sp::ArmSelector sel(cfg);
    sel.add(a0, "bundled");
    sel.add(a1, "block", 0.0, {}, true);
    const std::vector<std::uint32_t> emitted(3U, 5U);
    PolicyRun r;
    for (std::uint32_t i = 0; i < passes; ++i) {
        const auto arm = sel.begin_pass();
        const double ms = arm == 0 ? 100.0 : 100.0 / ratio;
        sel.end_pass(arm, emitted, ms);
        r.tokens += 3.0;
        r.ms += ms;
    }
    r.switches = sel.switches();
    r.probes1 = sel.stats(1).probes;
    r.passes1 = sel.stats(1).passes;
    r.final_active = sel.active();
    return r;
}

void test_cold_probe_warmup() {
    sp::ArmSelectorConfig cfg;
    cfg.warmup_passes = 2U;
    cfg.first_probe = cfg.probe_passes = cfg.probe_passes_max = 1U;
    const std::vector<std::uint32_t> emitted(3U, 5U);
    sp::ArmSelector selector(cfg);
    selector.add("incumbent");
    selector.add("candidate");
    for (unsigned pass = 0; pass < 3U; ++pass) {
        const auto arm = selector.begin_pass();
        AS_CHECK(arm == 0U, "incumbent establishes its warm rate first");
        selector.end_pass(arm, emitted, 10.0);
    }
    for (unsigned pass = 0; pass < 2U; ++pass) {
        const auto arm = selector.begin_pass();
        AS_CHECK(arm == 1U, "probe continues through affordable cold passes");
        selector.end_pass(arm, emitted, 12.0);
        AS_CHECK(selector.active() == 0U && selector.rate(1U) == 0.0, "cold samples do not decide a probe");
    }
    const auto warm = selector.begin_pass();
    AS_CHECK(warm == 1U, "candidate needs a warm measurement");
    selector.end_pass(warm, emitted, 6.0);
    AS_CHECK(selector.active() == 1U && selector.rate(1U) == 0.5 && selector.probe_ledger_ms() > 3.9,
             "warm rate decides while cold wall consumes probe credit");

    sp::ArmSelector expensive(cfg);
    expensive.add("incumbent");
    expensive.add("candidate");
    for (unsigned pass = 0; pass < 3U; ++pass)
        expensive.end_pass(expensive.begin_pass(), emitted, 10.0);
    const auto cold = expensive.begin_pass();
    AS_CHECK(cold == 1U, "first probe opens");
    expensive.end_pass(cold, emitted, 40.0);
    AS_CHECK(expensive.probing() == sp::ArmSelector::kNone && expensive.active() == 0U &&
             expensive.rate(1U) == 0.0 && expensive.begin_pass() == 0U, "over-budget cold probe stops and backs off");
}

void test_wins_ties_lower_edge() {
    // an arm 5 % slower sits inside the inconclusive band (0.909..1.01 x the active rate) for its whole episode; wins_ties
    // must not hand it the decode (it keeps losing its probes); an equal arm still takes the tie
    const auto slower = run_constant(0.95, 400);
    AS_CHECK(slower.probes1 >= 1, "the slower wins_ties arm was never probed");
    AS_CHECK(slower.final_active == 0 && slower.switches == 0, "a 5 %% slower wins_ties arm took over (switches %llu)",
             (unsigned long long)slower.switches);
    const auto equal = run_constant(1.0, 400);
    AS_CHECK(equal.final_active == 1 && equal.switches >= 1, "an equal wins_ties arm did not take the tie");
    bool threw = false;
    try {
        sp::ArmSelectorConfig c;
        c.tie_band = 1.0;
        sp::ArmSelector s(c);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    AS_CHECK(threw, "tie_band 1 accepted");
    std::printf("wins_ties edge: 0.95x arm kept off (probes %llu), equal arm switches %llu\n",
                (unsigned long long)slower.probes1, (unsigned long long)equal.switches);
}

// RTX one card (Inkling 2 Mini CLI FAST, code, 256 tokens): the block drafter leads (arm 0) at 5.1 tokens per 28.9 ms
// pass (176.7 tok/s); the bundled sidecar (arm 1) emits 4.81 per 28.1 ms pass (171.2 tok/s). Mirror gate at 2 tokens
// per pass: the sidecar is never probed while the block arm emits ~5; when the block arm's drafts are rejected (1.05
// per 10.6 ms pass, synthetic regime) the sidecar is probed again and takes over.
const Shape kRtxBlock{5.1, 28.9}, kRtxSidecar{4.81, 28.1}, kRtxBlockLow{1.05, 10.6}, kRtxSidecarLow{2.2, 15.0};

void test_upper_gate() {
    const auto gated = run_policy(60, 0.0, [](std::uint32_t) { return std::pair{kRtxBlock, kRtxSidecar}; }, 3, false, 2.0);
    AS_CHECK(gated.probes1 == 0 && gated.passes1 == 0, "sidecar probed %llu times above its ceiling",
             (unsigned long long)gated.probes1);
    const auto open = run_policy(60, 0.0, [](std::uint32_t) { return std::pair{kRtxBlock, kRtxSidecar}; }, 3, false);
    AS_CHECK(open.probes1 >= 1, "the unmeasured sidecar was never probed without a ceiling");
    // regime change: the block arm falls to ~1 token per pass after pass 40; the sidecar opens and takes over
    const auto low = run_policy(160, 0.0, [](std::uint32_t i) {
        return i < 40 ? std::pair{kRtxBlock, kRtxSidecar} : std::pair{kRtxBlockLow, kRtxSidecarLow};
    }, 3, false, 2.0);
    AS_CHECK(low.probes1 >= 1 && low.final_active == 1, "sidecar not probed / not active below its ceiling (probes %llu)",
             (unsigned long long)low.probes1);
    bool threw = false;
    try {
        sp::BlockConfig bc;
        sp::BlockDrafter d(bc);
        sp::ArmSelector s;
        (void)s.add(d, "x", 3.0, {}, false, 2.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    AS_CHECK(threw, "probe_max_tokens below probe_min_tokens accepted");
    std::printf("upper gate: gated %.2f tok/s (probes 0), ungated %.2f (probes %llu), regime change probes %llu\n",
                gated.tokens / gated.ms * 1000.0, open.tokens / open.ms * 1000.0, (unsigned long long)open.probes1,
                (unsigned long long)low.probes1);
}

void test_config_refused() {
    bool threw = false;
    try {
        sp::ArmSelectorConfig c;
        c.switch_in = 0.9;
        sp::ArmSelector s(c);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    AS_CHECK(threw, "switch_in below 1 accepted");
}

void test_shared_frontier_arms() {
    sp::ArmSelectorConfig config;
    config.first_probe = 2;
    config.probe_passes = 2;
    sp::ArmSelector selector(config);
    const auto mtp = selector.add("mtp");
    const auto plain = selector.add("plain");
    bool can_copy = true;
    const auto copy = selector.add("copy", 0.0, [&](std::uint64_t, std::uint32_t) { return can_copy; });
    const std::array<std::uint32_t, 2> mtp_tokens{7, 8};
    const std::array<std::uint32_t, 4> copy_tokens{7, 8, 9, 10};
    for (unsigned i = 0; i < 10; ++i) {
        const auto arm = selector.begin_pass();
        const std::span<const std::uint32_t> ids =
            arm == copy ? std::span<const std::uint32_t>(copy_tokens)
                        : std::span<const std::uint32_t>(mtp_tokens).first(arm == mtp ? 2U : 1U);
        selector.end_pass(arm, ids, 1.0);
    }
    AS_CHECK(selector.stats(plain).probes > 0 && selector.active() == copy, "copy should win the measured regime");
    can_copy = false;
    AS_CHECK(selector.begin_pass() == mtp, "unavailable copy must fall back to MTP");
}

void test_verify_preserves_greedy_prefix_and_stop() {
    const std::array<std::uint32_t, 4> greedy{7, 8, 9, 10};
    const std::array<std::uint32_t, 3> exact{7, 8, 9};
    const std::array<std::uint32_t, 3> divergent{7, 42, 9};
    std::vector<std::uint32_t> out;
    auto verify = [&](std::span<const std::uint32_t> drafts, std::uint32_t stop, std::size_t expected_reads) {
        std::size_t reads = 0;
        const auto accepted = sp::greedy_verified_tokens(drafts,
            [&](std::size_t row) {
                AS_CHECK(row == reads && reads++ < expected_reads, "read a rejected or terminal row");
                return greedy.at(row);
            },
            [&](std::uint32_t token) { return token == stop; }, out);
        AS_CHECK(reads == expected_reads, "incorrect committed row count");
        AS_CHECK(out == std::vector<std::uint32_t>(greedy.begin(), greedy.begin() +
                 static_cast<std::ptrdiff_t>(expected_reads)), "emission differs from one-row greedy");
        return accepted;
    };
    AS_CHECK(verify(exact, 0, 4) == 3, "full acceptance");
    AS_CHECK(verify(divergent, 0, 2) == 1, "partial acceptance");
    AS_CHECK(verify(exact, 8, 2) == 2, "accepted stop");
    AS_CHECK(verify(divergent, 8, 2) == 1, "replacement stop");
    AS_CHECK(verify(std::span(divergent).subspan(1), 0, 1) == 0, "first row rejection");
    const std::array<std::uint32_t, 1> stops{8};
    AS_CHECK(sp::greedy_verified_rows(exact, greedy, 4) == 4, "full prefix and bonus");
    AS_CHECK(sp::greedy_verified_rows(divergent, greedy, 4) == 2, "prefix and correction");
    AS_CHECK(sp::greedy_verified_rows(exact, greedy, 4, stops) == 2, "stop stays pending");
    AS_CHECK(sp::greedy_verified_rows(exact, greedy, 2) == 2, "output budget bounds keep");
    AS_CHECK(sp::greedy_verified_rows(exact, std::span(greedy).first(1), 4) == 1, "only decided rows are kept");
    AS_CHECK(sp::greedy_verified_rows({}, greedy, 4) == 1, "padding is never consumed");
}

void test_external_window_selection() {
    sp::ArmSelectorConfig config;
    config.first_probe = 1;
    config.probe_passes = 1;
    sp::ArmSelector selector(config);
    selector.add("mtp");
    selector.add("lookup");
    const std::array<std::uint32_t, 3> ids{7, 8, 9};
    auto arm = selector.begin_pass(10, 8);
    AS_CHECK(arm == 0, "model arm starts");
    selector.end_pass(arm, std::span(ids).first(1), 2.0);
    arm = selector.begin_pass(11, 8);
    AS_CHECK(arm == 1, "lookup is probed");
    selector.end_pass(arm, ids, 1.0);
    AS_CHECK(selector.begin_pass(14, 8) == 1 && selector.switches() == 1, "faster verified window wins");
}

void test_resident_width_prices() {
    sp::ArmSelector selector;
    const auto arm = selector.add("draft");
    const sp::ResidentArmRegime steady{1U, 2U, 3U, 4U, 1U, true, false};
    const sp::ResidentArmRegime cold{1U, 2U, 3U, 4U, 1U, true, true};
    const std::array<std::uint32_t, 4> ids{7U, 8U, 9U, 10U};
    const auto pass = [&](const sp::ResidentArmRegime& regime, const sp::ResidentArmWindow& window, std::size_t count) {
        AS_CHECK(selector.begin_pass(10U, window.width) == arm, "resident arm is available");
        selector.end_resident_pass(arm, regime, window, std::span(ids).first(count));
    };
    pass(steady, {1U, 0U, 0U, 2.0, {}}, 1U);
    pass(steady, {2U, 1U, 0U, 5.0, {.verify = 3.0}}, 1U);
    pass(steady, {4U, 3U, 2U, 4.0, {.verify = 2.0, .commit = 0.2}}, 3U);
    pass(steady, {8U, 3U, 3U, 12.0, {}}, 4U);
    pass(cold, {4U, 3U, 3U, 12.0, {}}, 4U);
    AS_CHECK(selector.best_resident_width(arm, steady, 8U) == 4U, "full-wall rate wins over acceptance alone");
    AS_CHECK(selector.best_resident_width(arm, steady, 3U) == 1U, "remaining room limits the selected width");
    AS_CHECK(selector.best_resident_width(arm, cold, 8U) == 1U, "cold prices do not borrow the steady serial rate");
    const auto* stats = selector.resident_window_stats(arm, steady, 4U);
    AS_CHECK(stats && stats->tokens == 3U && stats->rejects[2] == 1U && stats->stages.verify == 2.0,
             "window receipt preserves physical width, rejection depth and stage wall");
}

void test_batched_arms() {
    sp::ArmSelectorConfig config;
    config.first_probe = 1;
    config.probe_passes = 1;
    sp::CohortDraftArms lane(true, 64, config);
    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 1, 2};
    const std::vector<std::uint32_t> emitted{3, 4, 5};
    lane.commit(prompt);
    const auto model = lane.choose(1, 6, 3, true, 2);
    AS_CHECK(model.source == sp::Source::model, "model starts a regime when ready");
    lane.observe(model, emitted, 4);
    const auto serial = lane.choose(1, 6, 3, true, 2);
    AS_CHECK(serial.source == sp::Source::serial, "probe the plain arm");
    lane.observe(serial, std::span(emitted).first(1), 4);
    const auto copy = lane.choose(1, 6, 3, true, 2);
    AS_CHECK(copy.source == sp::Source::lookup && lane.copy().size() == 2 && lane.copy()[0] == 3,
             "probe a real copy proposal");
    lane.observe(copy, emitted, 1);
    AS_CHECK(lane.choose(1, 6, 1, true, 2).arm == sp::ArmSelector::kNone, "no room for any proposal");
    AS_CHECK(lane.choose(1, 6, 3, true, 2).source == sp::Source::lookup, "copy wins its measured regime");
    AS_CHECK(lane.choose(8, 6, 2, true, 2).source == sp::Source::model, "eight-lane regime has its own rates");
    AS_CHECK(sp::cohort_draft_rows(8, 16, 4) == 8 && sp::cohort_draft_rows(8, 16, 8) == 9 &&
             sp::cohort_draft_rows(8, 8, 8) == 8, "reserve a verify row at saturation within capacity");

    struct Row { std::uint32_t slot, token; };
    const Row rows[] = {{0, 3}, {0, 9}, {0, 5}};
    const auto kept = 1 + sp::greedy_matching_prefix(std::span<const Row>(rows), emitted, &Row::token);
    AS_CHECK(kept == 2 && emitted[kept - 1] == 4, "reject the bad row and emit the exact correction");
    AS_CHECK(sp::greedy_matching_prefix(std::span<const Row>{}, emitted, &Row::token) == 0, "keep the anchor alone");
}
}  // namespace

// Fast exit (every engine): a non-base arm whose drafts are all rejected (one token per pass) leaves after exit_after
// passes: a probe ends as lost, an active arm hands back to arm 0; ids never depend on it (scheduling only).
void test_fast_exit() {
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    cfg.first_probe = 2;
    sp::ArmSelector sel(cfg);
    sel.add("lookup");
    sel.add("dspark");
    const std::vector<std::uint32_t> one{7U}, three{7U, 8U, 9U};
    std::uint32_t probe_passes = 0;
    for (std::uint32_t i = 0; i < 12; ++i) {
        const auto arm = sel.begin_pass();
        if (arm == 1U) ++probe_passes;
        sel.end_pass(arm, arm == 1U ? std::span<const std::uint32_t>(one) : std::span<const std::uint32_t>(three),
                     40.0);
    }
    AS_CHECK(sel.exits() == 1U && probe_passes == cfg.exit_after && sel.active() == 0U,
             "probe exit: exits %llu passes %u", static_cast<unsigned long long>(sel.exits()), probe_passes);
    // an active arm that turns dry hands back to arm 0 after exit_after passes
    sp::ArmSelectorConfig c2 = cfg;
    c2.switch_in = 1.0;
    c2.drop = 0.01;  // no regime probe: the dry active arm leaves by the fast exit once it is losing to the base
    sp::ArmSelector s2(c2);
    s2.add("lookup");
    s2.add("dspark");
    bool dry = false;
    std::uint32_t dry_passes = 0;
    for (std::uint32_t i = 0; i < 200 && s2.exits() == 0U; ++i) {
        const auto arm = s2.begin_pass();
        if (arm == 1U && s2.active() == 1U && s2.probing() == sp::ArmSelector::kNone) dry = true;
        const bool good = arm == 0U || !dry;  // the base emits 3 tokens per 40 ms pass: the dry block arm loses to it
        if (arm == 1U && dry) ++dry_passes;
        s2.end_pass(arm, good ? std::span<const std::uint32_t>(three) : std::span<const std::uint32_t>(one),
                    arm == 1U ? 20.0 : 40.0);
    }
    AS_CHECK(s2.exits() == 1U && s2.active() == 0U && dry_passes >= c2.exit_after && dry_passes < 40U,
             "active exit: exits %llu dry %u", static_cast<unsigned long long>(s2.exits()), dry_passes);
    sp::ArmSelectorConfig off = cfg;
    off.exit_after = 0;
    sp::ArmSelector s3(off);
    s3.add("lookup");
    s3.add("dspark");
    for (std::uint32_t i = 0; i < 12; ++i) {
        const auto arm = s3.begin_pass();
        s3.end_pass(arm, arm == 1U ? std::span<const std::uint32_t>(one) : std::span<const std::uint32_t>(three), 40.0);
    }
    AS_CHECK(s3.exits() == 0U, "exit_after 0 still exits");
}

// Retirement (every engine, distinct from the fast exit): retire_after fast exits, an expired arm, or retire() take an arm
// out for the rest of the request; its callback fires once and it is never probed again.
void test_retirement() {
    const std::vector<std::uint32_t> one{7U}, three{7U, 8U, 9U};
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    cfg.first_probe = 2;
    cfg.probe_every = 4;
    cfg.probe_max = 8;
    sp::ArmSelector sel(cfg);
    sel.add("lookup");
    sel.add("dspark");
    int fired = 0;
    sel.on_retire(1, [&] { ++fired; });
    std::uint64_t after = 0;
    for (std::uint32_t i = 0; i < 400; ++i) {
        const auto arm = sel.begin_pass();
        if (sel.retired(1) && arm == 1U) ++after;
        sel.end_pass(arm, arm == 1U ? std::span<const std::uint32_t>(one) : std::span<const std::uint32_t>(three), 40.0);
    }
    AS_CHECK(sel.exits() == cfg.retire_after && sel.retired(1) && fired == 1 && after == 0U && sel.retirements() == 1U,
             "retire after exits: exits %llu fired %d", static_cast<unsigned long long>(sel.exits()), fired);
    // expired predicate: retired at the first pass past the frontier, also while active
    sp::ArmSelector s2(cfg);
    s2.add("lookup");
    s2.add("dspark");
    int f2 = 0;
    s2.on_retire(1, [&] { ++f2; }, [](std::uint64_t context) { return context >= 50U; });
    for (std::uint64_t c = 0; c < 100; ++c) {
        const auto arm = s2.begin_pass(c);
        AS_CHECK(!(c >= 50U && arm == 1U), "expired arm ran at %llu", static_cast<unsigned long long>(c));
        s2.end_pass(arm, std::span<const std::uint32_t>(three), arm == 1U ? 20.0 : 40.0);
    }
    AS_CHECK(s2.retired(1) && f2 == 1 && s2.active() == 0U, "expired retirement");
    bool threw = false;
    try { s2.retire(0); } catch (const std::out_of_range&) { threw = true; }
    AS_CHECK(threw, "arm 0 retired");
    // a base arm other than arm 0: the block drafter starts, its dry passes hand back to the lookup base
    sp::ArmSelectorConfig c3 = cfg;
    c3.first_probe = 100;
    sp::ArmSelector s3(c3);
    s3.add("dspark");
    s3.add("lookup");
    s3.set_base(1);
    for (std::uint32_t i = 0; i < 3; ++i) s3.end_pass(s3.begin_pass(), std::span<const std::uint32_t>(one), 40.0);
    AS_CHECK(s3.active() == 1U && s3.exits() == 1U, "the starting arm exits to the base arm");
    threw = false;
    try { s3.retire(1); } catch (const std::out_of_range&) { threw = true; }
    AS_CHECK(threw, "base arm retired");
}

void test_plain_skip_schedule() {
    sp::PlainDraftSkip skip;
    AS_CHECK(!skip.defer(), "initial offer is allowed");
    for (const auto steps : {1U, 2U, 3U, 3U}) {
        skip.observe(true);
        for (std::uint32_t k = 0U; k < steps; ++k)
            AS_CHECK(skip.defer(), "defer the step after a priced plain decision");
        AS_CHECK(!skip.defer(), "deferred steps do not extend the streak");
    }
    skip.observe(false);
    AS_CHECK(!skip.defer(), "a bought draft ends the streak");
    skip.observe(true);
    AS_CHECK(skip.defer() && !skip.defer(), "the next plain decision starts over");
}

// ArmSelectorConfig::probe_drafts: a probe episode measures the probed arm drafting. (1) A fresh learned arbiter answers
// serial (its plain row is unmeasured); under set_probe it drafts, and answers serial only with no drafting window.
// (2) The selector marks only the probed arm, for exactly its episode; without the row nothing is marked.
void test_probe_drafts() {
    const std::array<double, 3> draft_ms{5.0, 6.0, 7.0};
    sp::StepInput in;
    in.model_max_k = 3;
    in.model_draft_ms = draft_ms;
    in.remaining = 64;
    in.max_rows = 8;
    in.context = 100;
    sp::Arbiter cold;
    AS_CHECK(cold.decide(in).source == sp::Source::serial, "fresh arbiter: serial measures the plain row first");
    sp::Arbiter probed;
    probed.set_probe(true);
    const auto d = probed.decide(in);
    AS_CHECK(d.source == sp::Source::model && d.k >= 1 && d.rows == d.k + 1U, "probe: the arm drafts (source %d k %u)",
             int(d.source), d.k);
    probed.set_probe(false);
    AS_CHECK(!probed.probing() && probed.decide(in).source == sp::Source::serial, "after the probe: recorded policy");
    in.max_rows = 1;  // no drafting window is legal: serial even in a probe
    probed.set_probe(true);
    AS_CHECK(probed.decide(in).source == sp::Source::serial, "probe without a drafting window");

    for (const bool on : {false, true}) {
        sp::BlockConfig bc;
        sp::BlockDrafter a0(bc), a1(bc);
        sp::ArmSelectorConfig cfg;
        cfg.probe_drafts = on;
        sp::ArmSelector s(cfg);
        s.add(a0, "a0");
        s.add(a1, "a1");
        const std::vector<std::uint32_t> two{1, 2}, one{3};
        std::uint32_t probe_passes = 0;
        bool ended = false;
        for (std::uint32_t pass = 0; pass < 40 && !ended; ++pass) {
            const auto arm = s.begin_pass(100 + pass, 8);
            AS_CHECK(!a0.arbiter().probing(), "the active arm is never marked");
            AS_CHECK(a1.arbiter().probing() == (on && arm == 1U), "probe mark (on %d arm %zu pass %u)", int(on), arm, pass);
            if (arm == 1U) ++probe_passes;
            s.end_pass(arm, arm == 1U ? std::span<const std::uint32_t>(one) : std::span<const std::uint32_t>(two), 50.0);
            ended = probe_passes > 0U && arm == 0U;
        }
        AS_CHECK(probe_passes > 0U && ended, "one probe episode ran and ended (%u passes)", probe_passes);
        AS_CHECK(!a1.arbiter().probing(), "the mark ends with the episode");
    }
}

void test_reprobe_after_plain_base() {
    sp::ArmSelectorConfig cfg;
    cfg.min_arm_passes = cfg.probe_passes;
    cfg.reprobe_plain_every = 16U;
    cfg.retire_after = 0U;
    cfg.probe_loss = 0.0;
    for (const bool lookup_proposes : {false, true}) {
        sp::ArmSelector selector(cfg);
        const auto model = selector.add("model");
        const auto lookup = selector.add("lookup");
        selector.set_base(lookup);
        const std::uint32_t one[] = {7U}, three[] = {7U, 8U, 9U};
        for (std::uint32_t pass = 0; pass < cfg.min_arm_passes; ++pass) {
            AS_CHECK(selector.begin_pass() == model, "cold model left after %u samples", pass);
            selector.end_pass(model, one, 10.0);
        }
        AS_CHECK(selector.active() == lookup, "slow model should yield to the base");
        for (std::uint32_t pass = 0; pass < cfg.reprobe_plain_every; ++pass) {
            AS_CHECK(selector.begin_pass() == lookup, "premature re-probe after %u base passes", pass);
            selector.end_pass(lookup, one, 3.0, {}, lookup_proposes);
        }
        if (lookup_proposes) {
            AS_CHECK(selector.begin_pass() == lookup, "the anchor-only exception interrupted the lookup drafter");
            continue;
        }
        for (std::uint32_t pass = 0; pass < cfg.probe_passes; ++pass) {
            AS_CHECK(selector.begin_pass() == model, "model probe cut before measuring pass %u", pass);
            if (pass < 2U) selector.end_pass(model, one, 10.0);
            else selector.end_pass(model, three, 2.0);
        }
        AS_CHECK(selector.active() == model && selector.switches() == 1U,
                 "model did not recover when the completion regime changed");
    }
}

void test_reprobe_after_cold_demotion() {
    sp::ArmSelectorConfig cfg;
    cfg.cold_reprobe_every = 16U;
    cfg.first_probe = 8U;
    cfg.probe_passes = 2U;
    sp::ArmSelector selector(cfg);
    const auto incumbent = selector.add("incumbent");
    const auto challenger = selector.add("challenger");
    const std::uint32_t ids[] = {7U, 8U, 9U};
    for (std::uint32_t pass = 0; pass < cfg.first_probe; ++pass) {
        AS_CHECK(selector.begin_pass() == incumbent, "incumbent measures its cold passes");
        selector.end_pass(incumbent, ids, 65.0);
    }
    for (std::uint32_t pass = 0; pass < cfg.probe_passes; ++pass) {
        AS_CHECK(selector.begin_pass() == challenger, "first probe measures the challenger");
        selector.end_pass(challenger, ids, 60.0);
    }
    for (std::uint32_t pass = 0; pass < cfg.cold_reprobe_every; ++pass) {
        AS_CHECK(selector.begin_pass() == challenger, "cold recheck waits its cadence after demotion");
        selector.end_pass(challenger, ids, 60.0);
    }
    for (std::uint32_t pass = 0; pass < cfg.probe_passes; ++pass) {
        AS_CHECK(selector.begin_pass() == incumbent, "recheck the demoted cold arm at pass 16");
        selector.end_pass(incumbent, ids, 55.0);
    }
    AS_CHECK(selector.active() == incumbent && selector.switches() == 2U, "the fresh warm rate wins");
}

void test_backoff_after_incomplete_probe() {
    const std::uint32_t one[] = {7U}, three[] = {7U, 8U, 9U};
    for (const auto cadence : {0U, 16U}) {
        for (const auto credit : {0.01, 0.10}) {
            sp::ArmSelectorConfig cfg;
            cfg.first_probe = 2U;
            cfg.cold_reprobe_every = cadence;
            cfg.probe_loss = credit;
            cfg.exit_after = 0U;
            sp::ArmSelector selector(cfg);
            const auto base = selector.add("base");
            const auto draft = selector.add("draft");
            for (std::uint32_t pass = 0; pass < cfg.first_probe; ++pass)
                selector.end_pass(selector.begin_pass(), one, 40.6);
            for (std::uint32_t pass = 0; pass < 2U; ++pass) {
                AS_CHECK(selector.begin_pass() == draft, "measure the initial two-pass loss");
                selector.end_pass(draft, one, 75.0);
            }
            AS_CHECK(selector.probing() == sp::ArmSelector::kNone, "the early stop closed the probe");
            const auto wait = cadence == 0U ? 2U * cfg.probe_every : cadence;
            for (std::uint32_t pass = 0; pass < wait; ++pass) {
                AS_CHECK(selector.begin_pass() == base, "probe may not run before its recheck");
                selector.end_pass(base, one, 40.6);
            }
            if (credit < 0.10) {
                AS_CHECK(selector.begin_pass() == base, "early recheck still has to repay the probe ledger");
                continue;
            }
            for (std::uint32_t pass = 0; pass < cfg.probe_passes; ++pass) {
                AS_CHECK(selector.begin_pass() == draft, "recheck the drafter after %u passes", wait);
                selector.end_pass(draft, three, 75.0);
            }
            AS_CHECK(selector.active() == draft, "a drafter that recovers has a chance to win");
        }
    }
}

void test_declared_probe_prices() {
    World world;
    Chain chain(world, 0.1, 0.1, 0U, 9.2, 0.0);
    const auto choose = [&](bool enabled, bool seed, double incumbent_ms, std::uint32_t room) {
        sp::BlockConfig config;
        config.fixed_costs = true;
        config.chain_seed_flush_ms = 9.2;
        config.chain_seed_step_ms = 0.0;
        config.arbiter.windows = {1U, 2U, 4U};
        config.max_block = 4U;
        config.chain_max_k = 3U;
        sp::BlockDrafter drafter(config, &chain);
        const std::array<double, 3> survival{0.1, 0.1, 0.1};
        drafter.seed_chain_survival(survival, 32.0);
        drafter.seed_verify_ms(1U, 21.0);
        if (seed) drafter.seed_verify_ms(2U, 25.0);
        drafter.seed_verify_ms(4U, 70.0);
        sp::ArmSelectorConfig policy;
        policy.first_probe = 1U;
        policy.price_model_probes = enabled;
        sp::ArmSelector selector(policy);
        const auto base = selector.add("base");
        selector.add(drafter, "priced", 2.0);
        const std::uint32_t ids[] = {7U, 8U, 9U};
        selector.end_pass(base, ids, incumbent_ms);
        return selector.begin_pass(1024U, room);
    };
    AS_CHECK(choose(false, true, 63.0, 4U) == 1U, "the opt-out keeps first-probe behavior");
    AS_CHECK(choose(true, true, 63.0, 4U) == 0U, "decline a drafter whose expected tokens do not pay");
    AS_CHECK(choose(true, false, 63.0, 4U) == 1U, "a missing absolute window price leaves the probe eligible");
    AS_CHECK(choose(true, true, 100.0, 1U) == 0U, "there is no legal draft at width one");
    AS_CHECK(choose(true, true, 100.0, 2U) == 1U, "the affordable shallow width opens when the incumbent slows");
}

void test_calibrated_arm_selection() {
    const auto run = [](std::array<double, 2> wall) {
        sp::ArmSelectorConfig cfg;
        cfg.first_probe = 1U;
        cfg.probe_passes = cfg.probe_passes_max = 2U;
        sp::ArmSelector selector(cfg);
        selector.add("base");
        selector.add("challenger");
        std::vector<std::size_t> arms;
        const std::uint32_t tokens[] = {7U, 8U};
        for (auto pass = 0U; pass < 10U; ++pass) {
            const auto arm = selector.begin_pass();
            arms.push_back(arm);
            selector.end_pass(arm, tokens, wall[arm], {}, true, arm == 0U ? 24.0 : 20.0);
        }
        AS_CHECK(selector.active() == 1U, "calibrated challenger wins");
        AS_CHECK(selector.stats(1U).ms == wall[1U] * static_cast<double>(selector.stats(1U).passes),
                 "telemetry still records the actual wall");
        return arms;
    };
    AS_CHECK(run({1.0, 1000.0}) == run({1000.0, 1.0}), "wall noise cannot steer calibrated arms");
}

void test_calibrated_padded_depths() {
    sp::ArbiterConfig cfg;
    cfg.windows = {1U, 4U, 8U};
    cfg.fixed_verify_ms = {25.0, 26.0, 28.0, 30.0, 45.0, 46.0, 47.0, 48.0};
    cfg.model_position_prior = {0.92, 0.1, 0.1};
    sp::Arbiter arbiter(cfg);
    arbiter.set_probe(true);
    const std::array draft{2.0, 20.0, 33.0};
    sp::StepInput input;
    input.model_max_k = 3U;
    input.model_draft_ms = draft;
    auto decision = arbiter.decide(input);
    AS_CHECK(decision.k == 1U && decision.rows == 4U && decision.expected_ms == 32.0 && !decision.probe,
             "all draft depths in a shared physical bucket compete at their own draft price");
    const std::array unaffordable{40.0, 45.0, 50.0};
    input.model_draft_ms = unaffordable;
    decision = arbiter.decide(input);
    AS_CHECK(decision.source == sp::Source::serial && decision.rows == 1U,
             "a probe cannot force a calibrated model depth below the serial return");
    const std::uint32_t emitted[] = {7U, 8U};
    arbiter.observe({sp::Source::model, 0U, 3U, 1U, 4U, 1234.0, 5678.0}, emitted);
    AS_CHECK(arbiter.survival(sp::Source::model, 0U, 1U) > 0.92 &&
             arbiter.survival(sp::Source::model, 0U, 2U) < 0.1 &&
             arbiter.survival(sp::Source::model, 0U, 3U) == 0.1 && arbiter.verify_ms(4U) == 30.0,
             "learn one accept and the first rejection, with later positions censored and time ignored");
}

void test_steady_arm_reprobe() {
    const World world{};
    Chain sidecar(world, 1.0, 1.0, 0U, 0.0, 0.0), block(world, 1.0, 1.0, 0U, 0.0, 0.0);
    sp::BlockConfig bc;
    bc.max_block = 5U;
    bc.copy = false;
    bc.fixed_costs = true;
    bc.chain_max_k = 4U;
    bc.arbiter.windows = {1U, 2U, 3U, 4U, 5U};
    bc.arbiter.fixed_verify_ms = {25.0, 30.0, 35.0, 40.0, 45.0};
    bc.fixed_chain_ms = {5.0, 5.0, 5.0, 5.0};
    bc.arbiter.model_position_prior = {0.8, 0.65, 0.05, 0.05};
    sp::BlockDrafter bundled(bc, &sidecar);
    bc.arbiter.model_position_prior = {0.91, 0.90, 0.85, 0.80};
    sp::BlockDrafter parallel(bc, &block);
    bc.copy = true;
    sp::BlockDrafter lookup(bc);
    sp::ArmSelectorConfig config;
    config.steady_probe_tokens = 9U;
    sp::ArmSelector selector(config);
    selector.add(bundled, "bundled");
    selector.add(parallel, "block");
    selector.add(lookup, "lookup");
    sp::StepParams params;
    params.context = 4000U;
    params.remaining = params.max_rows = 5U;
    const std::array<std::uint32_t, 4> ids{11, 12, 13, 14};

    params.live_lanes = 2U;
    AS_CHECK(!selector.begin_steady_pass(params), "a wide decode keeps its existing arm scheduler");
    params.live_lanes = 1U;
    params.tree_rows = 5U;
    AS_CHECK(!selector.begin_steady_pass(params), "a tree decode keeps its existing arm scheduler");
    params.tree_rows = 0U;
    auto turn = selector.begin_steady_pass(params);
    AS_CHECK(turn && turn->arm == 1U && turn->plan.chain_depth == 4U && selector.probing() == sp::ArmSelector::kNone,
             "start at the best prior and its optimal depth, regardless of registration order");
    selector.end_pass(turn->arm, std::span(ids).first(1U), 9999.0, {}, false);
    ++params.context;
    AS_CHECK(selector.exits() == 1U && selector.rate(1U) == 1.0 / 25.0,
             "an empty draft immediately takes the plain price");
    turn = selector.begin_steady_pass(params);
    AS_CHECK(turn && turn->arm == 0U && turn->plan.chain_depth == 2U && selector.probing() == sp::ArmSelector::kNone,
             "an empty offer hands the next pass to the other drafter");
    selector.end_pass(turn->arm, std::span(ids).first(3U), 0.1);
    params.context += 3U;
    turn = selector.begin_steady_pass(params);
    AS_CHECK(turn && turn->arm == 1U && turn->plan.chain_depth == 4U && selector.probing() == 1U,
             "a previously profitable drafter can recover after a transient empty offer");
    selector.end_pass(turn->arm, ids, 300.0);
    params.context += ids.size();
    for (unsigned pass = 0U; pass < 2U; ++pass) {
        turn = selector.begin_steady_pass(params);
        AS_CHECK(turn && turn->arm == 1U && selector.probing() == sp::ArmSelector::kNone,
                 "wait for the losing arm's nine-token budget");
        selector.end_pass(turn->arm, ids, 9999.0);
        params.context += ids.size();
    }
    turn = selector.begin_steady_pass(params);
    AS_CHECK(turn && turn->arm == 0U && turn->plan.chain_depth == 2U && selector.probing() == 0U,
             "revisit the losing arm at its modeled optimum after crossing nine committed tokens");
    selector.end_pass(turn->arm, std::span(ids).first(3U), 0.1);
    AS_CHECK(selector.stats(0U).probe_passes == 1U && selector.stats(1U).probe_passes == 1U &&
             selector.stats(2U).passes == 0U, "two explicit probes with no pass wasted on empty lookup");
}

void test_steady_probe_regret() {
    World world;
    Chain chain(world, 1.0, 1.0, 0U, 0.0, 0.0);
    const auto first_probe = [&](double draft_ms, double timing_noise, bool floor = false) {
        sp::BlockConfig config;
        config.max_block = 2U;
        config.chain_max_k = 1U;
        config.copy = false;
        config.fixed_costs = true;
        config.arbiter.windows = {1U, 2U};
        config.arbiter.fixed_verify_ms = {25.0, 35.0};
        config.arbiter.model_position_prior = {0.5};
        config.fixed_chain_ms = {draft_ms};
        sp::BlockDrafter plain(config), challenger(config, &chain);
        sp::ArmSelectorConfig policy;
        policy.steady_probe_tokens = 128U;
        policy.steady_probe_regret = true;
        policy.steady_plain_floor = floor;
        policy.steady_plain_floor_allowance_tokens = 0.0;
        policy.steady_plain_floor_recheck_tokens = 0U;
        sp::ArmSelector selector(policy);
        selector.add(plain, "plain");
        selector.add(challenger, "challenger");
        sp::StepParams params;
        params.remaining = params.max_rows = 2U;
        const std::uint32_t token = 7U;
        for (; params.context < 256U; ++params.context) {
            const auto turn = selector.begin_steady_pass(params);
            AS_CHECK(turn.has_value(), "a calibrated singleton has a priced pass");
            if (!turn) return params.context;
            if (turn->arm != 0U) return params.context;
            selector.end_pass(turn->arm, std::span(&token, 1U), timing_noise, {}, false);
        }
        return params.context;
    };
    AS_CHECK(first_probe(4.5, 1000.0) == 32U && first_probe(4.5, 0.01) == 32U,
             "a close candidate waits for credit and is indifferent to request wall time");
    AS_CHECK(first_probe(42.5, 0.01) == 256U,
             "a candidate whose expected regret exceeds the budget stays off");
    AS_CHECK(first_probe(4.5, 0.01, true) == 256U,
             "plain passes never finance a scheduled challenger under the floor");
}

void test_steady_plain_floor() {
    const World world{};
    Chain chain(world, 1.0, 1.0, 0U, 0.0, 0.0);
    sp::BlockConfig config;
    config.max_block = 2U;
    config.chain_max_k = 1U;
    config.copy = false;
    config.fixed_costs = true;
    config.arbiter.windows = {1U, 2U};
    config.arbiter.fixed_verify_ms = {25.0, 35.0};
    config.arbiter.model_position_prior = {0.95};
    config.fixed_chain_ms = {5.0};
    const auto run = [&](bool floor, bool empty, bool start_with_win) {
        sp::BlockDrafter model(config, &chain), plain(config);
        sp::ArmSelectorConfig policy;
        policy.steady_probe_tokens = 128U;
        policy.steady_probe_regret = true;
        policy.steady_plain_floor = floor;
        policy.steady_plain_floor_allowance_tokens = 0.0;  // the strict close: no allowance, no recheck
        policy.steady_plain_floor_recheck_tokens = 0U;
        sp::ArmSelector selector(policy);
        selector.add(model, "model");
        selector.set_base(selector.add(plain, "plain"));
        sp::StepParams params;
        params.remaining = params.max_rows = 2U;
        const std::array<std::uint32_t, 2> ids{7U, 8U};
        auto turn = selector.begin_steady_pass(params);
        AS_CHECK(turn && turn->arm == 0U && turn->plan.block.decision.k == 1U,
                 "buy the profitable prior at its priced depth");
        if (start_with_win) {
            selector.end_pass(turn->arm, ids, 300.0, {}, true, 40.0);
            params.context += ids.size();
            AS_CHECK(selector.plain_savings_ms() == 10.0, "fund the next pass with committed tokens");
            turn = selector.begin_steady_pass(params);
            AS_CHECK(turn && turn->arm == 0U, "a profitable model keeps running");
        }
        selector.end_pass(turn->arm, std::span(ids).first(1U), 0.1, {}, !empty, empty ? 30.0 : 40.0);
        ++params.context;
        AS_CHECK(selector.plain_floor_reached() == floor, "one loss can exhaust the floor");
        if (!floor) {
            turn = selector.begin_steady_pass(params);
            AS_CHECK(turn && turn->arm == 0U, "off keeps the incumbent proposal policy");
            return;
        }
        AS_CHECK(selector.plain_savings_ms() == (empty || start_with_win ? -5.0 : -15.0),
                 "charge the actual priced work, including a paid empty draft");
        for (unsigned pass = 0U; pass < 256U; ++pass) {
            turn = selector.begin_steady_pass(params);
            AS_CHECK(turn && turn->arm == 1U && turn->plan.block.decision.k == 0U,
                     "the next pass and every later pass stay plain");
            selector.end_pass(turn->arm, std::span(ids).first(1U), 25.0, {}, false, 25.0);
            ++params.context;
        }
        AS_CHECK(selector.stats(0U).probe_passes == 0U, "waiting on plain cannot reopen the floor");
    };
    run(true, false, false);
    run(true, true, false);
    run(true, false, true);
    run(false, false, false);
}

// One low-acceptance opening spends the allowance instead of closing the
// floor; a deficit past it closes the floor until the recheck, which reopens
// it with bounded credit, and the closed floor holds only until then.
void test_steady_plain_floor_allowance() {
    const World world{};
    Chain chain(world, 1.0, 1.0, 0U, 0.0, 0.0);
    sp::BlockConfig config;
    config.max_block = 2U;
    config.chain_max_k = 1U;
    config.copy = false;
    config.fixed_costs = true;
    config.arbiter.windows = {1U, 2U};
    config.arbiter.fixed_verify_ms = {25.0, 35.0};
    config.arbiter.model_position_prior = {0.95};
    config.fixed_chain_ms = {5.0};
    sp::BlockDrafter model(config, &chain), plain(config);
    sp::ArmSelectorConfig policy;
    policy.steady_probe_tokens = 128U;
    policy.steady_probe_regret = true;
    policy.steady_plain_floor = true;
    policy.steady_plain_floor_allowance_tokens = 1.0;  // 25 ms
    policy.steady_plain_floor_recheck_tokens = 32U;
    sp::ArmSelector selector(policy);
    selector.add(model, "model");
    selector.set_base(selector.add(plain, "plain"));
    sp::StepParams params;
    params.remaining = params.max_rows = 2U;
    const std::array<std::uint32_t, 2> ids{7U, 8U};
    // Each losing pass: 40 ms paid for one token worth 25 ms plain = -15 ms.
    auto turn = selector.begin_steady_pass(params);
    AS_CHECK(turn && turn->arm == 0U, "buy the profitable prior");
    selector.end_pass(turn->arm, std::span(ids).first(1U), 0.1, {}, true, 40.0);
    ++params.context;
    AS_CHECK(!selector.plain_floor_reached() && selector.plain_savings_ms() == -15.0,
             "one losing opening spends the allowance");
    turn = selector.begin_steady_pass(params);
    AS_CHECK(turn && turn->arm == 0U, "a pass the remaining allowance covers still runs");
    selector.end_pass(turn->arm, std::span(ids).first(1U), 0.1, {}, true, 40.0);
    ++params.context;
    AS_CHECK(selector.plain_floor_reached(), "a deficit past the allowance closes the floor");
    const auto closed = params.context;
    AS_CHECK(selector.plain_floor_holds(closed + 31U) && !selector.plain_floor_holds(closed + 32U),
             "the closed floor holds until its recheck");
    for (; params.context < closed + 32U; ++params.context) {
        turn = selector.begin_steady_pass(params);
        AS_CHECK(turn && turn->arm == 1U && turn->plan.block.decision.k == 0U, "plain until the recheck");
        selector.end_pass(turn->arm, std::span(ids).first(1U), 25.0, {}, false, 25.0);
    }
    turn = selector.begin_steady_pass(params);
    AS_CHECK(!selector.plain_floor_reached() && selector.plain_savings_ms() == -25.0 + 25.0 * 32.0 / 16.0,
             "the recheck reopens with the allowance plus a bounded share of the wait");
    AS_CHECK(turn && turn->arm == 0U, "the reopened floor offers the model again");
}

void test_steady_position_evidence() {
    sp::ArbiterConfig config;
    config.separate_model_positions = true;
    config.model_position_prior.assign(12U, 0.5);
    sp::Arbiter arbiter(config);
    std::array<std::uint32_t, 9> ids{};
    arbiter.observe({sp::Source::model, 0U, 12U, 8U, 13U, 0.0, 0.0}, ids);
    AS_CHECK(arbiter.survival(sp::Source::model, 0U, 8U) > 0.5 &&
             arbiter.survival(sp::Source::model, 0U, 9U) < 0.5 &&
             arbiter.survival(sp::Source::model, 0U, 10U) == 0.5,
             "a verified rejection updates only its position past the shallow depth classes");
}

void test_adaptive_draft() {
    constexpr std::uint64_t boundary = 96U;
    constexpr std::uint32_t c1 = 7U, c8 = 2U;
    const auto resolve = [](std::string_view value, bool fast) {
        return sp::resolve_adaptive_draft(value, fast, 8, boundary, {c1, c8});
    };
    const auto policy = resolve("", true);
    const auto exact = resolve("auto", false);
    const auto off = resolve("off", true);
    sp::DraftAcceptance acceptance;
    AS_CHECK(policy.enabled() && resolve("auto", true).enabled(), "FAST/TURBO default and explicit auto");
    AS_CHECK(!exact.enabled() && !off.enabled() && exact.depth(12U, 8U, acceptance) == 12U,
             "EXACT and off retain incumbent drafts");
    AS_CHECK(policy.arm(boundary - 1U, true, true) == sp::DraftArmKind::block &&
             policy.arm(boundary, true, true) == sp::DraftArmKind::sidecar, "frontier selects the drafter");
    AS_CHECK(policy.arm(boundary, true, false) == sp::DraftArmKind::block &&
             policy.arm(0U, false, true) == sp::DraftArmKind::sidecar &&
             policy.arm(0U, false, false) == sp::DraftArmKind::other, "asset fallback in either context");
    AS_CHECK(policy.depth(64U, 1U, acceptance) == c1 && policy.depth(64U, 8U, acceptance) == c8 &&
             policy.verify_rows(2U, 1U, acceptance) == 2U && policy.verify_rows(0U, 1U, acceptance) == 0U,
             "descriptor, concurrency and available window bound depth");
    const auto gated = sp::resolve_adaptive_draft("auto", true, 5, 16, {20U, 0U});
    AS_CHECK(gated.depth(64U, 1U, acceptance) == 4U && gated.verify_rows(64U, 8U, acceptance) == 1U,
             "non-Inkling descriptor and explicit zero occupancy cap");
    for (unsigned i = 0; i < 32U; ++i) acceptance.observe(7U, 0U);
    AS_CHECK(policy.depth(64U, 1U, acceptance) == 1U, "rejections lower depth while retaining a probe");
    const auto before = acceptance.rate();
    acceptance.observe(0U, 0U);
    AS_CHECK(acceptance.rate() == before, "target-only rounds create no acceptance evidence");
    for (unsigned i = 0; i < 32U; ++i) acceptance.observe(1U, 1U);
    AS_CHECK(policy.depth(64U, 1U, acceptance) == c1, "accepted drafts recover depth");
    bool invalid = false;
    try {
        (void)resolve("typo", true);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    AS_CHECK(invalid, "unknown adaptive mode is rejected");

    sp::ArmSelector selector;
    bool sidecar_available = true;
    const auto sidecar = selector.add("sidecar", 0.0, [&](auto, auto) { return sidecar_available; });
    const auto block = selector.add("block");
    const std::array offers{sp::ChainArm{.name = "sidecar", .kind = sp::DraftArmKind::sidecar},
                            sp::ChainArm{.name = "block", .kind = sp::DraftArmKind::block}};
    selector.bind_context_drafters(policy, offers);
    AS_CHECK(selector.begin_pass(boundary - 1U) == block, "short context takes block even if sidecar is registered first");
    selector.end_pass_count(block, 1U, 1.0);
    for (auto position = boundary; position < boundary + 20U; ++position) {
        AS_CHECK(selector.begin_pass(position) == sidecar, "long context takes sidecar across dry passes");
        selector.end_pass_count(sidecar, 1U, 100.0);
    }
    sidecar_available = false;
    AS_CHECK(selector.begin_pass(boundary + 20U) == block, "unavailable preferred arm falls back");
}

static void test_greedy_arm_competition() {
    using Policy = sp::GreedyArmSelector;
    Policy policy(Policy::Pricing::measured);
    std::array<unsigned, 3> idle{};
    std::array<std::uint32_t, 8> ids{};
    auto phase = [&](std::array<unsigned, 3> yield, std::array<double, 3> cost, Policy::Arm winner) {
        for (unsigned round = 0; round < 256; ++round) {
            const auto arm = policy.begin();
            for (auto& age : idle) ++age;
            idle[arm] = 0;
            for (auto age : idle) AS_CHECK(age <= 36U, "starved arm for %u passes", age);
            policy.finish(arm, std::span(ids).first(yield[arm]), cost[arm]);
        }
        AS_CHECK(policy.selector().active() == winner, "wrong regime winner %zu", policy.selector().active());
    };
    phase({3, 2, 1}, {2, 3, 1}, Policy::mtp);      // prose
    phase({3, 8, 1}, {2, 3, 1}, Policy::block);    // code
    phase({4, 8, 1}, {2, 3, 1}, Policy::block);    // structured output
    phase({1, 1, 1}, {2, 3, 1}, Policy::plain);    // no acceptance
    phase({3, 3, 1}, {2, 3, 1}, Policy::mtp);
    phase({3, 8, 1}, {2, 1000, 1}, Policy::mtp);   // even costly arms get another probe

    Policy ties(Policy::Pricing::measured);
    Policy left(Policy::Pricing::deterministic), right(Policy::Pricing::deterministic);
    for (unsigned round = 0; round < 512; ++round) {
        const auto challenger = ties.begin();
        ties.finish(challenger, std::span(ids).first(1), challenger == Policy::mtp ? 1.0 : 0.96);
        AS_CHECK(ties.selector().switches() == 0, "near tie changed incumbent");
        const auto arm = left.begin();
        AS_CHECK(arm == right.begin(), "timing changed deterministic choice");
        const auto count = arm == Policy::block && round < 256 ? 8U : 1U;
        const auto emitted = std::span(ids).first(count);
        left.finish(arm, emitted, arm == Policy::block ? 100.0 : 0.01);
        right.finish(arm, emitted, arm == Policy::block ? 0.01 : 100.0);
        AS_CHECK(left.selector().rate(arm) == right.selector().rate(arm), "wall entered frozen cost");
    }
    AS_CHECK(left.selector().stats(Policy::block).wins && left.selector().active() == Policy::plain,
             "frozen prices must still respond to acceptance");
}

void test_conditional_fallback_not_retired_while_base_unavailable() {
    bool primary_ok = true;
    sp::ArmSelector selector;  // default retire_after = 2, exit_after = 3
    const auto primary = selector.add("primary", 0.0, [&](std::uint64_t, std::uint32_t) { return primary_ok; });
    const auto fallback = selector.add("fallback", 0.0, [&](std::uint64_t, std::uint32_t) { return !primary_ok; });
    AS_CHECK(primary == 0U && fallback == 1U && selector.base() == 0U, "primary is default base");
    const std::uint32_t one[] = {7U}, four[] = {7U, 8U, 9U, 10U};
    for (std::uint32_t i = 0; i < 4U; ++i) {
        AS_CHECK(selector.begin_pass(i, 8U) == primary, "primary runs when available");
        selector.end_pass(primary, four, 20.0);
    }
    primary_ok = false;
    for (std::uint32_t i = 0; i < 10U; ++i) {
        AS_CHECK(selector.begin_pass(10U + i, 8U) == fallback, "fallback serves while primary is unavailable");
        selector.end_pass(fallback, one, 20.0);
    }
    AS_CHECK(!selector.retired(fallback) && selector.retirements() == 0U,
             "fallback must not be retired when base arm is unavailable");
    primary_ok = true;
    AS_CHECK(selector.begin_pass(25U, 8U) == primary, "control returns to primary once available again");
}

int main() {
    {
        sp::ArmSelector selector;
        selector.add("plain");
        selector.end_compute_pass(selector.begin_pass(), 1, 5.0, {3, 100, 2.0});
        selector.end_pass_count(selector.begin_pass(), 1, 11.0);
        AS_CHECK(selector.stats(0).ms == 22.0, "charge exposed waits exactly once");
    }
    test_greedy_arm_competition();
    test_adaptive_draft();
    test_calibrated_arm_selection();
    test_calibrated_padded_depths();
    test_steady_arm_reprobe();
    test_steady_probe_regret();
    test_steady_plain_floor();
    test_steady_plain_floor_allowance();
    test_steady_position_evidence();
    test_plain_skip_schedule();
    test_config_refused();
    test_external_window_selection();
    test_resident_width_prices();
    test_prose_gate();
    test_prose_ungated();
    test_upper_gate();
    test_code_switch();
    test_regime_change();
    test_equal_arms_bounded();
    test_cold_probe_warmup();
    test_wins_ties_lower_edge();
    test_context_limit();
    test_speculator_two_arms();
    test_speculator_two_arms(16U);
    test_speculator_two_arms(0U, true);
    test_adaptive_measured_arms();
    test_shared_frontier_arms();
    test_verify_preserves_greedy_prefix_and_stop();
    test_qwen_declared_arms();
    test_batched_arms();
    test_fast_exit();
    test_retirement();
    test_conditional_fallback_not_retired_while_base_unavailable();
    test_retired_follow();
    test_probe_drafts();
    test_timed_pass_prices_idle_follow();
    test_reprobe_after_plain_base();
    test_reprobe_after_cold_demotion();
    test_backoff_after_incomplete_probe();
    test_declared_probe_prices();
    std::printf("strix-spec-arm-selector-tests PASS\n");
    return 0;
}
