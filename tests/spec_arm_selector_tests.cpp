// ArmSelector (strix/spec/arm_selector.hpp): per-regime choice between two drafters of one decode.
// Policy tests drive end_pass with synthetic per-regime rates (the measured Hy4 one-node shapes: bundled head vs block
// drafter on prose and code); the integration test runs BlockSpeculator over two chain drafters and checks the ids
// equal the target's greedy stream and that the idle arm's chain followed every pass.
#include "strix/spec/arm_selector.hpp"
#include "strix/spec/block_drafter.hpp"
#include "strix/spec/greedy_prefix.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/spec/declared_arms.hpp"
#include "strix/spec/cohort_arms.hpp"
#include "strix/spec/greedy_prefix.hpp"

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
    std::uint64_t switches = 0, probes1 = 0, passes1 = 0;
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
    AS_CHECK(r.switches >= 2, "switches %llu (expected code -> block, prose -> bundled)", (unsigned long long)r.switches);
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
    }
};

void test_speculator_two_arms() {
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
    sp::BlockDrafter d0(bc, &c0), d1(bc, &c1);
    for (std::uint32_t r = 1; r <= 8; ++r) {
        d0.seed_verify_ms(r, 50.0 + 10.0 * r);
        d1.seed_verify_ms(r, 50.0 + 10.0 * r);
    }
    sp::ArmSelectorConfig cfg;
    cfg.clock_ms = [] { return g_clock; };
    sp::ArmSelector sel(cfg);
    sel.add(d0, "bundled");
    sel.add(d1, "block");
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
        const auto r = spec.step(out, p);
        AS_CHECK(r.emitted > 0, "step emitted nothing");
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

int main() {
    test_config_refused();
    test_external_window_selection();
    test_prose_gate();
    test_prose_ungated();
    test_upper_gate();
    test_code_switch();
    test_regime_change();
    test_equal_arms_bounded();
    test_wins_ties_lower_edge();
    test_context_limit();
    test_speculator_two_arms();
    test_shared_frontier_arms();
    test_verify_preserves_greedy_prefix_and_stop();
    test_qwen_declared_arms();
    test_batched_arms();
    std::printf("strix-spec-arm-selector-tests PASS\n");
    return 0;
}
