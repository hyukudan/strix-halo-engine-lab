// Parallel block drafter contract (strix/spec/block_parallel.hpp): block layout, row visibility, presets, the controller
// binding through ChainDrafter with a synthetic drafter of controlled accuracy (emitted ids == serial greedy decode for
// every policy / accuracy / source mix, ONE forward per draft, anchor position tracked through every step kind), the flat
// cost config, and the MoE verify pricing used in the HY4 break-even table.
#include "strix/spec/block_parallel.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/numeric/declared.hpp"
#include "../src/inkling2/inkling2_mini_verify_cost.hpp"
#include "strix/spec/draft/pick_confidence.hpp"
#include "strix/spec/draft/draft_reference.hpp"
#include "strix/ernie/draft.hpp"
#include "core/multimax_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sp = strix::spec;

namespace {
#define BP_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

double g_clock = 0.0;  // virtual ms

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

struct World {
    std::vector<std::uint32_t> prompt, response;
};
World make_world(std::uint32_t n, std::uint64_t seed) {
    World w;
    for (std::uint32_t i = 0; i < 40; ++i) w.prompt.push_back(std::uint32_t(mix(seed * 977 + i) % 5000U) + 10U);
    // phrases repeat every so often, so the copy source fires too
    for (std::uint32_t i = 0; i < n + 64; ++i) {
        const std::uint64_t h = mix(seed + i);
        w.response.push_back(h % 4 == 0 && i >= 24 ? w.response[i - 24] : std::uint32_t(h % 5000U) + 10U);
    }
    return w;
}

struct Target final : sp::VerifyTarget {
    const World& w;
    std::uint32_t committed = 0;  // response rows in the target (the anchor excluded)
    std::vector<std::uint32_t> last;
    explicit Target(const World& world) : w(world) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        greedy.clear();
        for (std::size_t i = 0; i < tokens.size(); ++i) greedy.push_back(w.response[committed + i + 1]);
        last.assign(tokens.begin(), tokens.end());
        g_clock += 10.0 + 0.4 * double(tokens.size());
    }
    void commit(std::uint32_t k) override {
        BP_CHECK(k >= 1 && k <= last.size(), "commit %u of %zu", k, last.size());
        committed += k;
    }
};

// Synthetic drafter: knows the response, each position is right with probability `acc` (deterministic per position).
struct Forward final : sp::BlockForward {
    const World& w;
    sp::BlockPolicy p;
    double acc;
    bool overconfident = false;
    std::uint64_t anchor_pos;  // its own view, advanced by accept()
    std::uint64_t forwards = 0, proposals = 0;
    Forward(const World& world, const sp::BlockPolicy& policy, double a)
        : w(world), p(policy), acc(a), anchor_pos(world.prompt.size()) {}
    void forward(const sp::BlockRequest& req, std::vector<std::uint32_t>& out, std::vector<float>& conf) override {
        ++forwards;
        BP_CHECK(req.anchor_pos == anchor_pos, "anchor pos %llu vs %llu", (unsigned long long)req.anchor_pos, (unsigned long long)anchor_pos);
        const std::uint64_t a = anchor_pos - w.prompt.size();
        BP_CHECK(req.ids.size() == sp::rows_needed(p, req.prefix, req.k), "rows %zu", req.ids.size());
        BP_CHECK(req.ids[0] == w.response[a], "row 0 must be the anchor");
        for (std::size_t r = 1 + req.prefix; r < req.ids.size(); ++r) BP_CHECK(req.ids[r] == p.fill_token, "fill row %zu", r);
        BP_CHECK(req.k >= 1 && req.k <= sp::max_drafts(p, req.prefix), "k %u", req.k);
        for (std::uint32_t j = 0; j < req.k; ++j) {
            const std::uint64_t pos = a + 1 + req.prefix + j;
            const bool right = double(mix(pos * 0x9E3779B97F4A7C15ULL + 7) % 1000U) < acc * 1000.0;
            out.push_back(right ? w.response[pos] : 3U);
            conf.push_back((right || overconfident) ? 1.0f : 0.0f);
        }
        proposals += req.k;
        g_clock += 2.0;  // one pass, any k
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        const std::uint64_t a = anchor_pos - w.prompt.size();
        for (std::size_t i = 0; i < emitted.size(); ++i) BP_CHECK(emitted[i] == w.response[a + 1 + i], "accepted id %zu", i);
        anchor_pos += emitted.size();
    }
};

void layout_tests() {
    for (const auto& p : {sp::hy4_dfly2(), sp::hy4_dfly2_v41(), sp::ds41_dspark(), sp::g4_dflash()}) sp::validate(p);
    const auto h = sp::hy4_dfly2();
    const auto h41 = sp::hy4_dfly2_v41();
    BP_CHECK(sp::max_drafts(h) == 5 && sp::proposal_row(h, 0) == 1 && sp::proposal_row(h, 4) == 5, "dfly2 rows");
    BP_CHECK(sp::max_drafts(h41) == 7 && h41.block == 7 && h41.anchor_proposes &&
             sp::proposal_row(h41, 0) == 0 && sp::proposal_row(h41, 6) == 6 &&
             h41.mask == sp::BlockMask::causal && h41.fusion == sp::Fusion::fuse012 &&
             !h41.correction && h41.logit_correction && h41.prefix_in_block, "dfly2 v4.1 policy");
    {
        std::vector<std::uint32_t> h41_ids;
        const std::uint32_t pre41[2] = {55U, 66U};
        sp::block_ids(h41, 77U, pre41, 5U, h41_ids);
        BP_CHECK(h41_ids.size() == 7U && h41_ids[0] == 77U && h41_ids[1] == 55U && h41_ids[2] == 66U &&
                 h41_ids[3] == 120009U && h41_ids[6] == 120009U, "dfly2 v4.1 causal hybrid block_ids");
        BP_CHECK(sp::max_drafts(h41, 2U) == 5U && sp::rows_needed(h41, 2U, 5U) == 7U &&
                 sp::rows_needed(h41, 2U, 1U) == 3U, "dfly2 v4.1 causal hybrid rows_needed");
        const auto h41_cfg = sp::parallel_block_config(h41, 4.5);
        BP_CHECK(h41_cfg.hybrid && h41_cfg.chain_max_k == 7U, "dfly2 v4.1 parallel_block_config hybrid enabled");
    }
    BP_CHECK(sp::max_drafts(sp::ds41_dspark()) == 5 && sp::proposal_row(sp::ds41_dspark(), 0) == 0, "dspark rows");
    BP_CHECK(sp::max_drafts(sp::g4_dflash()) == 7, "dflash rows");
    BP_CHECK(h.mask == sp::BlockMask::causal && h.correction, "dfly2 publisher numerics: causal block, hidden_correction chain on");
    auto b = h;
    b.mask = sp::BlockMask::bidirectional;
    std::vector<std::uint32_t> ids;
    sp::block_ids(b, 77, {}, 2, ids);  // bidirectional: the whole block runs even for k = 2
    BP_CHECK(ids.size() == 6 && ids[0] == 77 && ids[1] == 120009 && ids[5] == 120009, "dfly2 ids");
    BP_CHECK(sp::row_visible(b, 1, 5) && sp::row_visible(b, 5, 0) && !sp::row_visible(b, 6, 0), "bidirectional");
    auto c = h;
    c.mask = sp::BlockMask::causal;
    c.prefix_in_block = true;
    sp::block_ids(c, 77, {}, 2, ids);
    BP_CHECK(ids.size() == 3, "causal k=2 runs anchor + 2 rows, got %zu", ids.size());
    const std::uint32_t pre[2] = {5, 6};
    sp::block_ids(c, 77, pre, 3, ids);
    BP_CHECK(ids.size() == 6 && ids[1] == 5 && ids[2] == 6 && ids[3] == 120009, "prefix rows");
    BP_CHECK(sp::max_drafts(c, 2) == 3 && !sp::row_visible(c, 1, 2) && sp::row_visible(c, 2, 1), "causal");
    bool threw = false;
    try { (void)sp::max_drafts(h, 1); } catch (const std::invalid_argument&) { threw = true; }
    BP_CHECK(threw, "dfly2 takes no prefix");
    auto bad = h;
    bad.target_layer_count = 4;
    threw = false;
    try { sp::validate(bad); } catch (const std::invalid_argument&) { threw = true; }
    BP_CHECK(threw, "share needs one source per draft layer");
    bad = sp::g4_dflash();
    bad.ring = 0;
    threw = false;
    try { sp::validate(bad); } catch (const std::invalid_argument&) { threw = true; }
    BP_CHECK(threw, "own ring needs entries");
}

void boundary_window_tests() {
    struct CodeForward final : sp::BlockForward {
        void forward(const sp::BlockRequest& req, std::vector<std::uint32_t>& ids,
                     std::vector<float>& conf) override {
            ids.assign(req.k, 42U);
            conf.assign(req.k, 1.0f);
        }
        void accept(std::span<const std::uint32_t>) override {}
    } forward;
    sp::BlockDrafter prices;
    for (const unsigned rows : {5U, 6U, 7U}) {
        sp::ParallelBlockDrafter chain(sp::hy4_dfly2_v41(), forward);
        chain.start(1U, 68U);
        const std::array curve{1.0, 1.1, 1.2, 1.3, 1.9, 2.5, 3.1, 3.7};
        chain.bind_row_prior_curve(curve, {});
        std::vector<std::uint32_t> out;
        chain.price_verify(prices.arbiter(), 68, {0.0, 2.0, 1.0});
        chain.draft({}, 7U, out);
        BP_CHECK(out.size() == 3U, "initial price should select R4");
        chain.accept(std::array{42U, 42U, 42U, 17U});
        BP_CHECK(chain.row_prior(1.0f, 3U) < chain.row_prior(1.0f, 2U), "miss must still inform slot four");
        // The fourth proposal missed. Earlier and later slots share its confidence bin.
        for (unsigned round = 0; round < 3U; ++round) {
            chain.draft({}, rows - 1U, out);
            BP_CHECK(out.size() + 1U == rows, "boundary miss narrowed R%u to R%zu", rows, out.size() + 1U);
            out.push_back(42U);
            chain.accept(out);
        }
    }
}

void prefix_tests() {  // hybrid extension: copy tokens fill the leading rows, the block holds the rest (clamped)
    auto c = sp::hy4_dfly2();
    c.mask = sp::BlockMask::causal;
    c.prefix_in_block = true;
    const auto w = make_world(64, 5);
    Forward f(w, c, 1.0);
    sp::ParallelBlockDrafter pbd(c, f);
    pbd.start(w.response[0], w.prompt.size());
    const std::uint32_t pre[2] = {w.response[1], w.response[2]};
    std::vector<std::uint32_t> out;
    pbd.draft(pre, 5, out);
    BP_CHECK(out.size() == 3 && out[0] == w.response[3] && out[2] == w.response[5] && pbd.passes() == 1, "prefix draft %zu", out.size());
    BP_CHECK(pbd.last_confidence().size() == 3, "confidence per proposal");
    pbd.draft({}, 0, out);
    BP_CHECK(out.empty() && pbd.passes() == 1, "k = 0 runs no pass");
    {
        Forward online(w, c, 1.0);
        sp::ParallelBlockDrafter adaptive(c, online);
        adaptive.enable_logit_offset();
        adaptive.start(w.response[0], w.prompt.size());
        const std::array flat{1.0, 1.0, 1.0, 1.0};
        adaptive.bind_row_prior_curve(flat, {});
        const double cold = adaptive.row_prior(0.3f);
        for (unsigned i = 0; i < 4; ++i) {
            adaptive.draft({}, 3, out);
            adaptive.accept(std::span(w.response).subspan(1 + i * 3, 3));
        }
        BP_CHECK(adaptive.row_prior(0.3f) > cold, "prefix hits inform unseen bins");
        adaptive.start(w.response[0], w.prompt.size());
        BP_CHECK(adaptive.row_prior(0.3f) == cold, "new request resets offset");
        online.anchor_pos = w.prompt.size();
        online.acc = 0.0;
        online.overconfident = true;
        for (unsigned i = 0; i < 10; ++i) {
            adaptive.draft({}, 3, out);
            adaptive.accept(std::span(w.response).subspan(1 + i * 3, 3));
            if (i == 6) BP_CHECK(adaptive.row_prior(0.3f) == cold, "ignore rows after first miss");
        }
        BP_CHECK(adaptive.row_prior(0.3f) < cold, "overconfidence lowers unseen priors");
    }
    sp::BlockDrafter prices;
    const std::array curve{1.0, 3.0, 5.0, 5.5, 6.0, 6.5};
    pbd.bind_row_prior_curve(curve, {.half_life = 1.0, .explore_every = 0U});
    pbd.price_verify(prices.arbiter(), 0, {100.0, 1.0, 0.4});
    pbd.draft(pre, 3, out);
    BP_CHECK(out.size() == 3U, "paid hybrid extension must not discount prefix survival again");
    pbd.price_verify(prices.arbiter(), 0, {100.0, 2.0, 1.0});
    pbd.draft(pre, 3, out);
    BP_CHECK(out.size() == 3U, "high run rate must not collapse a paid hybrid extension");
    for (const unsigned keep : {0U, 1U}) {
        Forward boundary_forward(w, c, 1.0);
        sp::ParallelBlockDrafter boundary(c, boundary_forward);
        boundary.start(w.response[0], w.prompt.size());
        const std::array cliff{1.0, keep ? 1.75 : 3.0, 5.0, 7.0};
        boundary.bind_row_prior_curve(cliff, {.explore_every = 0U});
        // Slot zero can beat serial at a 0.75 ms increment, but cannot beat the running rate.
        boundary.price_verify(prices.arbiter(), 0, {100.0, 2.0, 1.0});
        boundary.draft({}, 3, out);
        BP_CHECK(out.size() == keep, "paid pure block must retain slot zero exactly when it beats serial");
        boundary.accept(std::span(w.response).subspan(1, keep + 1));
        const double hits = keep + 1.0;
        BP_CHECK(std::fabs(boundary.row_prior(1.0f, keep) - (hits + 2.0 * 0.984375) / (hits + 2.0)) < 1e-12,
                 "score the first discarded proposal after a matching prefix");
    }
    pbd.price_verify(prices.arbiter(), 0, {100.0, 1.0, 1.0});
    pbd.draft(pre, 3, out);
    BP_CHECK(out.size() == 3U, "hybrid retains the planned rows");
    pbd.accept(std::span(w.response).subspan(1, 5));
    BP_CHECK(std::fabs(pbd.row_prior(1.0f) - (3.0 + 2.0 * 0.984375) / 5.0) < 1e-12,
             "only model rows label the bin, all with equal weight");
    sp::ParallelBlockDrafter strict(sp::hy4_dfly2(), f);
    bool threw = false;
    try { strict.draft(pre, 3, out); } catch (const std::invalid_argument&) { threw = true; }
    BP_CHECK(threw, "a no-prefix policy rejects a prefix");
    BP_CHECK(strict.max_extension(2U, 5U) == 0U && strict.max_extension(0U, 5U) == 5U,
             "max_extension returns 0 for prefix on no-prefix policy without throwing");
}

// BlockDrafter::plan() with block = 5 < max_rows - 1 = 7 must cap hybrid extension room by
// ParallelBlockDrafter::max_extension() so it never overrides a winning 5-token draft with
// copy = 5, chain_depth = 2 clamped to k = 0, and never pollutes learn_chain_ms().
void test_plan_caps_hybrid_room_by_block_capacity() {
    sp::BlockPolicy policy = sp::hy4_dfly2_v41();
    policy.block = 5U;          // max_drafts(policy, 0) == 5, max_drafts(policy, 5) == 0, max_drafts(policy, 3) == 2
    policy.anchor_proposes = true;
    policy.prefix_in_block = true;
    BP_CHECK(sp::max_drafts(policy, 0U) == 5U && sp::max_drafts(policy, 5U) == 0U && sp::max_drafts(policy, 3U) == 2U,
             "5-row block policy capacity");

    struct CountingForward final : sp::BlockForward {
        std::uint64_t calls = 0;
        void forward(const sp::BlockRequest& req, std::vector<std::uint32_t>& proposals,
                     std::vector<float>&) override {
            ++calls;
            proposals.assign(req.k, 77U);
        }
        void accept(std::span<const std::uint32_t>) override {}
    };

    const auto warm_lookup = [](sp::BlockDrafter& d, const std::vector<std::uint32_t>& match_prefix,
                                const std::vector<std::uint32_t>& body, std::uint32_t passes,
                                std::uint32_t accept_n, std::uint32_t& sep) {
        // Seed one occurrence, then repeat match_prefix + plan + observe so Arbiter::track_lookup
        // learns real per-depth evidence across depths 1..body.size().
        d.commit(match_prefix);
        d.commit(body);
        d.commit(std::array<std::uint32_t, 1>{sep++});
        sp::StepParams p;
        p.remaining = 32U;
        p.max_rows = 8U;
        for (std::uint32_t i = 0; i < passes; ++i) {
            d.commit(match_prefix);
            p.context = 64U + i * 16U;
            auto plan = d.plan(p);
            std::vector<std::uint32_t> emitted;
            for (std::uint32_t j = 0; j < accept_n && j < body.size(); ++j) emitted.push_back(body[j]);
            emitted.push_back(sep++);
            d.observe(plan.block, std::min<std::uint32_t>(accept_n, static_cast<std::uint32_t>(plan.block.drafts.size())),
                      50.0 + 4.0 * double(plan.block.drafts.size()), emitted, p.context);
        }
    };
    const auto warm_model = [](sp::BlockDrafter& d, std::uint32_t k, std::uint32_t passes, std::uint32_t accepted) {
        sp::Block b;
        b.source = sp::Source::model;
        b.ext = k;
        b.drafts.assign(k, 42U);
        b.decision = sp::Decision{sp::Source::model, k, k + 1U, false, double(k + 1U), 51.0 + 4.0 * double(k), false};
        std::vector<std::uint32_t> emitted(accepted + 1U, 42U);
        if (accepted < k) emitted.back() = 99U;
        for (std::uint32_t i = 0; i < passes; ++i) d.observe(b, accepted, 50.0 + 4.0 * double(k), emitted, 16U + i);
    };

    // Case A: Model wins with k = 5 while lookup also has a proven 5-token match (max_rows - 1 = 7 > block = 5).
    // Without the max_extension cap, plan() priced room = 7 - 5 = 2 and overrode the winning 5-token
    // model draft with copy = 5, chain_depth = 2 (which then clamped to k = 0 in ParallelBlockDrafter::draft).
    {
        CountingForward fwd;
        sp::ParallelBlockDrafter pbd(policy, fwd);
        pbd.start(10U, 100U);
        double clk = 1.0;
        sp::BlockConfig base;
        base.max_block = 8U;
        base.arbiter.windows = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
        base.copy = true;
        base.hybrid = true;
        base.fixed_costs = true;
        base.arbiter.min_lookup_evidence = 0.0;
        base.arbiter.min_model_passes = 0U;
        base.arbiter.model_prior = {100.0, 1.0};
        base.arbiter.lookup_prior = {1.0, 1.0};
        base.clock_ms = [&] { clk += 0.5; return clk; };
        auto cfg = sp::parallel_block_config(policy, 0.5, base, 0.0);
        BP_CHECK(cfg.chain_max_k == 5U && cfg.hybrid, "parallel_block_config keeps hybrid and chain_max_k=5");
        sp::BlockDrafter drafter(cfg, &pbd);
        for (std::uint32_t r = 1U; r <= 8U; ++r) drafter.seed_verify_ms(r, 50.0 + 4.0 * double(r - 1U));
        const std::vector<std::uint32_t> prefix{1U, 2U, 10U};
        const std::vector<std::uint32_t> body{11U, 12U, 13U, 14U, 15U};
        std::uint32_t sep = 500U;
        warm_lookup(drafter, prefix, body, 6U, 5U, sep);
        warm_lookup(drafter, prefix, body, 3U, 3U, sep);
        warm_model(drafter, 5U, 12U, 5U);
        // Trigger a fresh 5-token lookup proposal ([11..15]) after [1, 2, 10].
        drafter.commit(prefix);
        sp::StepParams params;
        params.remaining = 32U;
        params.max_rows = 8U;  // max_rows - 1 = 7 > block = 5
        params.context = 256U;
        const auto plan = drafter.plan(params);
        const auto& lk = drafter.arbiter().last_arms()[std::size_t(sp::Source::lookup)];
        BP_CHECK(lk.k == 5U && drafter.arbiter().last_arm_scores()[std::size_t(sp::Source::lookup)] > 0.0,
                 "lookup arm priced at k=5 alongside winning model (got lk.k=%u)", lk.k);
        BP_CHECK(plan.block.decision.source == sp::Source::model && plan.block.decision.k == 5U,
                 "arbiter selects winning 5-token model draft (got source=%d k=%u)",
                 int(plan.block.decision.source), plan.block.decision.k);
        BP_CHECK(plan.block.source == sp::Source::model && plan.block.copy == 0U && plan.chain_depth == 5U,
                 "plan must NOT override winning 5-token model draft with copy=5 chain_depth=2 (got source=%d copy=%u depth=%u)",
                 int(plan.block.source), plan.block.copy, plan.chain_depth);
    }

    // Case B: Lookup wins with k = 5 (max_rows - 1 = 7 > block = 5).
    // plan() must keep chain_depth == 0 so ParallelBlockDrafter::draft is never invoked for k = 0 and
    // learn_chain_ms() is never polluted at steps = 7.
    {
        CountingForward fwd;
        sp::ParallelBlockDrafter pbd(policy, fwd);
        pbd.start(10U, 100U);
        double clk = 1.0;
        sp::BlockConfig base;
        base.max_block = 8U;
        base.arbiter.windows = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
        base.copy = true;
        base.hybrid = true;
        base.fixed_costs = false;
        base.arbiter.min_lookup_evidence = 0.0;
        base.arbiter.min_model_passes = 0U;
        base.arbiter.lookup_prior = {1.0, 1.0};
        base.arbiter.model_prior = {90.0, 10.0};
        base.clock_ms = [&] { clk += 0.5; return clk; };
        auto cfg = sp::parallel_block_config(policy, 1.0, base, 0.0);
        sp::BlockDrafter drafter(cfg, &pbd);
        for (std::uint32_t r = 1U; r <= 8U; ++r) drafter.seed_verify_ms(r, 50.0 + 4.0 * double(r - 1U));
        const std::vector<std::uint32_t> prefix{1U, 2U, 10U};
        const std::vector<std::uint32_t> body{11U, 12U, 13U, 14U, 15U};
        std::uint32_t sep = 600U;
        warm_lookup(drafter, prefix, body, 10U, 5U, sep);
        warm_model(drafter, 5U, 6U, 4U);
        drafter.commit(prefix);
        sp::StepParams params;
        params.remaining = 32U;
        params.max_rows = 8U;
        params.context = 256U;
        auto plan = drafter.plan(params);
        BP_CHECK(plan.block.source == sp::Source::lookup && plan.block.copy == 5U && plan.chain_depth == 0U,
                 "lookup k=5 with block=5 must have chain_depth=0 (got source=%d copy=%u depth=%u)",
                 int(plan.block.source), plan.block.copy, plan.chain_depth);
        const auto block = drafter.run(std::move(plan), params, nullptr);
        BP_CHECK(block.source == sp::Source::lookup && block.copy == 5U && block.ext == 0U && fwd.calls == 0U,
                 "no phantom draft call when block capacity is exhausted");
        BP_CHECK(drafter.measured_chain_ms(7U).samples == 0U, "learn_chain_ms not polluted at phantom depth 7");
    }

    // Case C: Lookup proposes n = 3 tokens with block = 5, max_rows = 8 -> room capped to 2 (not 7 - 3 = 4).
    {
        CountingForward fwd;
        sp::ParallelBlockDrafter pbd(policy, fwd);
        pbd.start(10U, 100U);
        sp::BlockConfig base;
        base.max_block = 8U;
        base.arbiter.windows = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
        base.copy = true;
        base.hybrid = true;
        base.fixed_costs = true;
        base.arbiter.min_lookup_evidence = 0.0;
        base.arbiter.min_model_passes = 0U;
        base.arbiter.lookup_prior = {1.0, 1.0};
        base.arbiter.model_prior = {9.0, 1.0};
        auto cfg = sp::parallel_block_config(policy, 1.0, base, 0.0);
        sp::BlockDrafter drafter(cfg, &pbd);
        for (std::uint32_t r = 1U; r <= 8U; ++r) drafter.seed_verify_ms(r, 50.0 + 4.0 * double(r - 1U));
        const std::vector<std::uint32_t> prefix{1U, 2U, 10U};
        const std::vector<std::uint32_t> body{11U, 12U, 13U};
        std::uint32_t sep = 700U;
        warm_lookup(drafter, prefix, body, 10U, 3U, sep);
        warm_model(drafter, 5U, 10U, 2U);
        drafter.commit(prefix);
        sp::StepParams params;
        params.remaining = 32U;
        params.max_rows = 8U;
        params.context = 256U;
        const auto plan = drafter.plan(params);
        BP_CHECK(plan.block.copy == 3U && plan.chain_depth == 2U,
                 "n=3 with block=5 caps extension to 2 (got copy=%u depth=%u)", plan.block.copy, plan.chain_depth);
    }
    std::printf("plan hybrid room cap by ParallelBlockDrafter capacity PASS\n");
}

struct Stats { std::uint64_t steps = 0, model = 0, hybrid = 0, forwards = 0, proposals = 0; };

Stats run(const World& w, std::uint32_t n, const sp::BlockPolicy& p, double acc, bool copy, bool fixed) {
    Forward f(w, p, acc);
    sp::ParallelBlockDrafter pbd(p, f);
    sp::BlockConfig base;
    base.copy = copy;
    base.fixed_costs = fixed;
    base.clock_ms = [] { return g_clock; };
    const auto cfg = sp::parallel_block_config(p, 2.0, base);
    sp::BlockDrafter drafter(cfg, &pbd);
    for (std::uint32_t r = 1; r <= 32; ++r) drafter.seed_verify_ms(r, 10.0 + 0.4 * double(r));
    Target t(w);
    drafter.commit(w.prompt);
    std::vector<std::uint32_t> out{w.response[0]};
    drafter.commit(std::span<const std::uint32_t>(out.data(), 1));
    pbd.start(out[0], w.prompt.size());
    sp::BlockSpeculator spec(drafter, t);
    spec.start(out[0]);
    Stats s;
    while (out.size() < n) {
        sp::StepParams sp_params;
        sp_params.remaining = n - std::uint32_t(out.size());
        sp_params.context = w.prompt.size() + out.size();
        const auto forwards = f.forwards;
        const auto rec = spec.step(out, sp_params);
        BP_CHECK(rec.emitted >= 1, "no progress");
        ++s.steps;
        s.model += rec.source == sp::Source::model;
        s.hybrid += rec.copy > 0 && rec.ext > 0;
        BP_CHECK(f.forwards - forwards <= 1, "one forward per draft, got %llu", (unsigned long long)(f.forwards - forwards));
        BP_CHECK(rec.ext <= sp::max_drafts(p, rec.copy > 0 && p.prefix_in_block ? rec.copy : 0), "ext %u", rec.ext);
        BP_CHECK(t.committed + 1 == out.size(), "committed %u emitted %zu", t.committed, out.size());
        BP_CHECK(pbd.anchor_pos() == w.prompt.size() + t.committed, "drafter anchor position");
    }
    for (std::uint32_t i = 0; i < n; ++i) BP_CHECK(out[i] == w.response[i], "token %u differs", i);
    s.forwards = f.forwards;
    s.proposals = f.proposals;
    BP_CHECK(pbd.passes() == f.forwards, "passes");
    return s;
}

// Pick confidence (strix/spec/draft/pick_confidence.hpp): the chunked device form equals a direct softmax, an invalid
// pick or a non-finite score gives 0.
void pick_confidence_tests() {
    namespace pc = sp::pick_confidence;
    std::vector<float> row(5000);
    for (std::size_t i = 0; i < row.size(); ++i) row[i] = float(int(mix(i + 3) % 2000U) - 1000) / 97.0f;
    row[17] = std::numeric_limits<float>::quiet_NaN();
    row[4321] = 31.0f;  // the argmax
    const unsigned n = unsigned(row.size()), chunk = 256U, count = pc::chunks(n, chunk);
    std::vector<float> partials(2U * count);
    for (unsigned c = 0; c < count; ++c) pc::PickConfidencePartials{row.data(), n, chunk, partials.data()}(c);
    double m = -1e30, s = 0.0;
    for (const float x : row) if (std::isfinite(x)) m = std::max(m, double(x));
    for (const float x : row) if (std::isfinite(x)) s += std::exp(double(x) - m);
    for (const std::uint32_t id : {4321U, 0U, 17U, 5000U}) {
        float p = -1.0f;
        pc::PickConfidence{row.data(), &id, partials.data(), n, count, &p}(0);
        const double want = id < n && std::isfinite(row[id]) ? std::exp(double(row[id]) - m) / s : 0.0;
        BP_CHECK(std::fabs(double(p) - want) <= 1e-5 * std::max(1.0, want), "pick %u: %g vs %g", id, double(p), want);
    }
    const float edges[4] = {1.0f, 3.0f, std::numeric_limits<float>::infinity(), 2.0f};
    const double e = std::exp(1.0) + std::exp(3.0) + std::exp(2.0);
    BP_CHECK(std::fabs(double(pc::candidate_confidence(edges, 4, 1)) - std::exp(3.0) / e) < 1e-6, "candidate softmax");
    BP_CHECK(pc::candidate_confidence(edges, 4, 2) == 0.0f && pc::candidate_confidence(edges, 4, 4) == 0.0f,
             "non-finite / out-of-range candidate");

    // price_verify binds the confidence row prior on the arbiter's walls; one-shot: a draft without a price this call
    // keeps its block whole. Every proposal is wrong at confidence 0, so the priced blocks trim once the bin has evidence.
    const auto w = make_world(400, 5);
    const auto policy = sp::hy4_dfly2();
    Forward fwd(w, policy, 0.0);
#if defined(_WIN32)
    _putenv_s("STRIX_DRAFT_ROW_PRIOR", "1");
#else
    setenv("STRIX_DRAFT_ROW_PRIOR", "1", 1);
#endif
    sp::ParallelBlockDrafter ctl(policy, fwd);  // reads the switch at construction
#if defined(_WIN32)
    _putenv_s("STRIX_DRAFT_ROW_PRIOR", "");
#else
    unsetenv("STRIX_DRAFT_ROW_PRIOR");
#endif
    sp::BlockDrafter prices;
    for (std::uint32_t r = 1; r <= 16; ++r) prices.seed_verify_ms(r, 10.0 + 8.0 * double(r));
    ctl.start(w.response[0], w.prompt.size());
    std::vector<std::uint32_t> out;
    const std::uint32_t k = std::min<std::uint32_t>(4U, sp::max_drafts(policy, 0));
    for (int round = 0; round < 40; ++round) {
        ctl.price_verify(prices.arbiter(), w.prompt.size(), {2.0});
        ctl.draft({}, k, out);
        const std::uint64_t a = fwd.anchor_pos - w.prompt.size();
        const std::vector<std::uint32_t> emitted{w.response[a + 1]};  // first row rejected: the correction only
        ctl.accept(emitted);  // advances the anchor and the forward
    }
    BP_CHECK(ctl.trimmed() > 0U, "priced blocks of rejected confidence-0 rows must trim");
    const auto before = ctl.trimmed();
    ctl.draft({}, k, out);
    BP_CHECK(out.size() == k && ctl.trimmed() == before, "an unpriced draft is never trimmed");
    std::printf("pick confidence + priced row prior PASS (trimmed %llu of 40)\n", (unsigned long long)before);
}

void controller_tests() {
    auto causal = sp::hy4_dfly2();
    causal.mask = sp::BlockMask::causal;
    causal.prefix_in_block = true;
    const sp::BlockPolicy policies[] = {sp::hy4_dfly2(), sp::ds41_dspark(), sp::g4_dflash(), causal};
    int cases = 0;
    std::uint64_t hybrids = 0;
    for (std::uint32_t pi = 0; pi < 4; ++pi)
        for (const double acc : {0.0, 0.6, 0.95})
            for (const bool copy : {false, true})
                for (const bool fixed : {false, true}) {
                    const auto w = make_world(500, 11 + pi);
                    g_clock = 0.0;
                    const auto s = run(w, 500, policies[pi], acc, copy, fixed);
                    if (acc >= 0.95 && !copy) BP_CHECK(s.model > 0 && s.steps < 250, "acc .95: %llu steps", (unsigned long long)s.steps);
                    if (pi < 3) BP_CHECK(s.hybrid == 0, "no-prefix policy must not run hybrid blocks");
                    hybrids += s.hybrid;
                    ++cases;
                }
    std::printf("controller: %d cases PASS (hybrid blocks with a prefix policy: %llu)\n", cases, (unsigned long long)hybrids);
}

void ernie_draft_layout() {
    const auto& policy = strix::ernie::dspark_block_policy;
    const auto& declaration = strix::ernie::dspark_declaration;
    sp::validate(policy);
    BP_CHECK(sp::max_drafts(policy) == 7 && declaration.max_k == 7, "DSpark proposes from all seven rows");
    BP_CHECK(policy.target_layers[0] == 40 && policy.target_layers[1] == 41 && policy.target_layers[2] == 42,
             "DSpark takes three late target taps");
    BP_CHECK(policy.kv == sp::KvSource::own_ring && policy.ring == 128 && declaration.shares.size() == 2,
             "DSpark owns its context ring and shares the target vocabulary weights");
    std::vector<std::uint32_t> ids;
    sp::block_ids(policy, 17, {}, 2, ids);
    BP_CHECK(ids.size() == 7 && ids.front() == 17 &&
             std::ranges::all_of(std::span(ids).subspan(1), [](auto id) { return id == 1024; }),
             "DSpark fills the complete block even when fewer proposals are requested");
    BP_CHECK(sp::proposal_row(policy, 0) == 0 && sp::proposal_row(policy, 6) == 6 && sp::row_visible(policy, 0, 6),
             "the anchor predicts first and sees trailing noise rows");
    static_assert(strix::ernie::echo_mtp_layers == 0, "Preview only has the bundled block drafter");
}

void draft_reference_cases() {
    std::array<float, 2> mean{};
    constexpr std::array post{1.0F, 3.0F, 5.0F, 7.0F};
    sp::draft_stream_mean_bf16_reference(post, mean);
    BP_CHECK((mean == std::array{3.0F, 5.0F}), "target tap averages across streams");
    constexpr std::array feature_matrix{0.0F, 0.2F, 0.0F, 0.0F};
    constexpr std::array gain{1.0F, 1.0F};
    std::array<float, 2> context{};
    sp::draft_project_norm_bf16_reference(feature_matrix, mean, gain, 0.5F, context);
    BP_CHECK((context == std::array{1.0F, 0.0F}), "projected target taps are normalized");

    constexpr float mask = -std::numeric_limits<float>::infinity();
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr std::array ranges{0.0F, 0.0F, 0.0F, 0.0F}, strengths{0.0F, 0.0F, 0.0F, -1.0F};
    std::array special{mask, -2.0F, nan};
    strix::core::multimax_f32_reference(special, ranges, strengths, true);
    BP_CHECK(special[0] == mask && special[1] == -2.0F && std::isnan(special[2]),
             "the hinge transform preserves masks and NaNs");

}

void bundled_markov_verify() {
    struct MarkovForward final : sp::BlockForward {
        std::vector<std::uint32_t> accepted;
        std::size_t calls = 0;
        void forward(const sp::BlockRequest& req, std::vector<std::uint32_t>& proposals,
                     std::vector<float>&) override {
            BP_CHECK(req.ids.size() == 7 && req.ids[0] == 2 && req.k == 2 && req.anchor_pos == 2 &&
                     std::ranges::all_of(req.ids.subspan(1), [](auto id) { return id == 1024; }),
                     "one complete bundled block starts from the target anchor");
            constexpr float mask = -std::numeric_limits<float>::infinity();
            constexpr std::array<float, 7 * 3> raw{0.0F, 0.5F, mask, 0.0F, 1.0F, mask};
            constexpr std::array by_rank{10.0F, 20.0F, 30.0F, -1.0F, 0.0F, 1.0F};
            constexpr std::array head{0.0F, 0.5F, 0.0F, 1.0F, 0.0F, 0.0F};
            proposals.resize(req.k);
            sp::draft_markov_greedy_reference(raw, 3, by_rank, head, req.ids[0], proposals, [&](auto row) {
                constexpr std::array before{0.5F, 1.5F, -0.5F, 0.0F};
                constexpr std::array ranges{0.0F, 0.0F, 0.0F, 0.0F}, strengths{0.0F, 0.0F, 0.0F, -1.0F};
                BP_CHECK(calls < req.k && row[0] == before[2 * calls] && row[1] == before[2 * calls + 1],
                         "the transform receives the anchor or previous proposal's bias");
                ++calls;
                strix::core::multimax_f32_reference(row, ranges, strengths);
                row[2] = 100.0F;  // A masked id cannot win even if the transform increases its score.
            });
        }
        void accept(std::span<const std::uint32_t> emitted) override {
            accepted.assign(emitted.begin(), emitted.end());
        }
    } forward;
    const auto& policy = strix::ernie::dspark_block_policy;
    sp::ParallelBlockDrafter parallel(policy, forward);
    sp::BlockConfig config;
    config.copy = false;
    config.fixed_costs = true;
    config.arbiter.model_prior = {100.0, 1.0};
    sp::BlockDrafter drafter(sp::parallel_block_config(policy, 0.1, config), &parallel);
    for (std::uint32_t rows = 1; rows <= 3; ++rows) drafter.seed_verify_ms(rows, 10.0);
    const World world{{4, 5}, {2, 0, 2, 1}};
    Target target(world);
    drafter.commit(world.prompt);
    std::vector<std::uint32_t> emitted{world.response.front()};
    drafter.commit(emitted);
    parallel.start(emitted.front(), world.prompt.size());
    sp::BlockSpeculator speculator(drafter, target);
    speculator.start(emitted.front());
    const auto step = speculator.step(emitted, {.remaining = 3, .max_rows = 3, .context = world.prompt.size()});
    BP_CHECK(step.accepted == 1 && target.committed == 2 && target.last == std::vector<std::uint32_t>({2, 0, 1}) &&
             emitted == std::vector<std::uint32_t>({2, 0, 2}) && forward.accepted == std::vector<std::uint32_t>({0, 2}),
             "verify keeps the matching Markov proposal and commits the target continuation");
    BP_CHECK(parallel.passes() == 1 && parallel.anchor_pos() == 4 && forward.calls == 2,
             "one block, one scores transform per proposal, and a committed anchor advance");
}

void cost_tests() {
    const auto cfg = sp::parallel_block_config(sp::hy4_dfly2(), 2.5);
    BP_CHECK(cfg.chain_max_k == 5 && cfg.chain_seed_flush_ms == 2.5 && cfg.chain_seed_step_ms == 0.0 && !cfg.hybrid, "config");
    auto online = cfg;
    online.fixed_costs = false;
    online.arbiter.regime_acceptance = false;
    online.learn_chain_costs = true;
    sp::BlockDrafter learning(online, nullptr);
    const auto observe = [&](std::uint32_t depth, double ms) {
        sp::BlockDrafter::Plan plan;
        plan.chain_depth = depth;
        plan.chain_ids.assign(depth, 1U);
        plan.chain_wall_ms = ms;
        (void)learning.complete(std::move(plan), {});
    };
    observe(1U, 100.0);
    BP_CHECK(learning.chain_cost_ms(1U) == 2.5, "cold parallel pass preserves seed");
    observe(1U, 3.0);
    observe(2U, 200.0);
    BP_CHECK(learning.chain_cost_ms(2U) == 3.0 && learning.chain_cost_ms(3U) == 3.0,
             "first visit at another depth must not change cost or slope");
    observe(2U, 4.0);
    BP_CHECK(learning.chain_cost_ms(2U) == 4.0 && learning.chain_cost_ms(3U) == 5.0,
             "warm parallel passes update cost and slope");

    auto fixed = cfg;
    fixed.fixed_costs = true;
    sp::BlockDrafter d(fixed, nullptr);
    BP_CHECK(d.chain_cost_ms(1) == 2.5 && d.chain_cost_ms(5) == 2.5, "flat cost in k");
    fixed.max_block = 4U;
    fixed.hybrid = true;
    const auto corrected = sp::parallel_block_config(sp::hy4_dfly2(), 2.5, fixed, 0.5);
    BP_CHECK(corrected.chain_max_k == 3U && !corrected.hybrid, "corrected block respects verifier width and rejects copy prefixes");
    sp::BlockDrafter serial_correction(corrected, nullptr);
    BP_CHECK(serial_correction.chain_cost_ms(1) == 2.5 && serial_correction.chain_cost_ms(3) == 3.5,
             "one block plus sequential correction slots");
}

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

void inkling_price_tests() {
    const auto& bytes = strix::inkling2::kMiniVerifyBytes;
    BP_CHECK(bytes.experts == 128U && bytes.top_k == 8U && bytes.moe_layers == 48U, "Inkling TOML geometry");
    constexpr double plain_ms = 27.0;
    constexpr double gbps = 207.0;
    const auto seeds = sp::moe_verify_seed_ms(bytes, plain_ms, gbps, 8U);
    auto shape = sp::moe_verify_seed_shape(bytes, 8U);
    const double fixed_ms = plain_ms - sp::verify_gb(bytes, 1U) * 1000.0 / gbps;
    for (std::uint32_t r = 1U; r <= 8U; ++r) {
        const double distinct = 128.0 * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(r)));
        const double weight_gb = 48.0 * distinct * bytes.expert_gb;
        const double total_gb = bytes.fixed_gb + static_cast<double>(r) * bytes.per_row_gb + weight_gb;
        BP_CHECK(near(seeds[r - 1U], fixed_ms + total_gb * 1000.0 / gbps, 1e-10),
                 "closed-form verify price at R=%u", r);
        BP_CHECK(near(shape[r - 1U], total_gb / sp::verify_gb(bytes, 1U), 1e-12),
                 "relative verify shape at R=%u", r);
    }
    const double r2 = shape[1];
    sp::Arbiter arbiter;
    const double cold = arbiter.verify_ms(2U, 4096U);
    arbiter.seed_verify_shape(std::move(shape));
    BP_CHECK(arbiter.verify_ms(2U, 4096U) == cold, "an unmeasured context keeps its cold fallback");
    arbiter.observe({.rows = 1U, .verify_ms = 20.0, .context = 1024U}, {});
    BP_CHECK(near(arbiter.verify_ms(2U, 1024U), 20.0 * r2, 1e-10), "measured anchor sets the seed scale");
    BP_CHECK(arbiter.verify_ms(2U, 4096U) == cold, "walls do not cross context bands");
    arbiter.seed_cost(1U, 30.0, 4096U);
    BP_CHECK(near(arbiter.verify_ms(2U, 4096U), 30.0 * r2, 1e-10), "persisted anchor sets the seed scale");
    arbiter.seed_cost(2U, 41.0, 4096U);
    BP_CHECK(arbiter.verify_ms(2U, 4096U) == 41.0, "explicit width price wins over the model seed");
}

void test_plain_skip_ids() {
    struct LowConfidence final : sp::BlockForward {
        void forward(const sp::BlockRequest& req, std::vector<std::uint32_t>& proposals,
                     std::vector<float>& confidence) override {
            g_clock += 0.5;
            proposals.assign(req.k, 0U);
            confidence.assign(req.k, 0.0F);
        }
        void accept(std::span<const std::uint32_t>) override {}
    };
    constexpr std::uint32_t steps = 16U;
    const auto world = make_world(steps, 97U);
    const auto run = [&](bool skip) {
        g_clock = 0.0;
        LowConfidence forward;
        const auto policy = sp::hy4_dfly2();
        sp::ParallelBlockDrafter chain(policy, forward);
        sp::ParallelBlockDrafter::RowPriorConfig row_config;
        row_config.explore_every = 0U;
        row_config.plain_skip = skip;
        const std::array prices{10.0, 100.0, 200.0, 300.0, 400.0, 500.0};
        chain.bind_row_prior_curve(prices, row_config);
        sp::BlockConfig config;
        config.copy = false;
        config.fixed_costs = true;
        config.arbiter.model_prior = {100.0, 1.0};
        config.arbiter.min_model_passes = steps + 1U;
        config.clock_ms = [] { return g_clock; };
        sp::BlockDrafter drafter(sp::parallel_block_config(policy, 0.5, config), &chain);
        for (std::uint32_t r = 1U; r <= prices.size(); ++r) drafter.seed_verify_ms(r, 10.0);
        drafter.commit(world.prompt);
        std::vector<std::uint32_t> ids{world.response.front()};
        drafter.commit(ids);
        Target target(world);
        chain.start(ids.front(), world.prompt.size());
        sp::BlockSpeculator speculator(drafter, target);
        speculator.start(ids.front());
        const auto initial = drafter.arbiter().survival(sp::Source::model, 0U, 1U);
        while (ids.size() <= steps) {
            const auto step = speculator.step(ids, {.remaining = steps + 1U - static_cast<std::uint32_t>(ids.size()),
                .max_rows = 6U, .context = world.prompt.size() + ids.size()});
            BP_CHECK(step.rows == 1U && step.emitted == 1U, "low-confidence offer verifies only the anchor");
        }
        BP_CHECK(std::ranges::equal(ids, std::span(world.response).first(steps + 1U)), "same complete greedy IDs");
        BP_CHECK(drafter.arbiter().survival(sp::Source::model, 0U, 1U) == initial,
                 "a zero-keep model pass must not charge an unverified miss");
        return chain.passes();
    };
    const auto deferred = run(true), every_step = run(false);
    // The final token has room for only the anchor in both schedules.
    BP_CHECK(deferred == 5U && every_step == steps - 1U, "plain skip forwards %llu vs %llu",
             static_cast<unsigned long long>(deferred), static_cast<unsigned long long>(every_step));
}

void pricing_tests() {
    BP_CHECK(near(sp::uniform_distinct_experts(512, 16, 1), 16.0, 1e-9), "1 row");
    const double d6 = sp::uniform_distinct_experts(512, 16, 6);
    BP_CHECK(near(d6, 88.80, 0.01) && d6 < 96.0, "6 rows %.3f", d6);
    // HY4 one node (hy4_hipbind-STATE s4 bytes): fixed 7.60 GB, experts 41 layers x 4.26 MB (2.80 GB for 16), KV ~46 MB/row.
    sp::MoeVerifyBytes m;
    m.fixed_gb = 7.60 - 0.046;
    m.per_row_gb = 0.046;
    m.expert_gb = 2.80 / (16.0 * 41.0);
    m.experts = 512; m.top_k = 16; m.moe_layers = 41;
    BP_CHECK(near(sp::verify_gb(m, 1), 10.40, 1e-6), "plain bytes %.4f", sp::verify_gb(m, 1));
    std::printf("pricing: rows | distinct experts | verify GB | break-even E (bytes, BF16 draft 2.43 GB)\n");
    for (std::uint32_t r = 1; r <= 6; ++r) {
        const double gb = sp::verify_gb(m, r);
        std::printf("  %u | %.1f | %.2f | %.2f\n", r, sp::uniform_distinct_experts(512, 16, r), gb,
                    sp::break_even_emitted(sp::verify_gb(m, 1), gb, r > 1 ? 2.43 : 0.0));
    }
    BP_CHECK(near(sp::verify_gb(m, 6), 23.37, 0.01), "6-row verify %.3f", sp::verify_gb(m, 6));
    BP_CHECK(near(sp::break_even_emitted(10.40, 23.37, 2.43), 2.481, 0.001), "break-even");
    BP_CHECK(near(sp::expected_emitted(0.75, 6), 3.2881, 1e-4) && sp::expected_emitted(0.5, 1) == 1.0, "emitted");
}

// HY4 verify seed table: bytes give the shape, the measured plain wall (57.7 ms, EXACT one node) the scale. Invariant:
// priced with the measured DFly2 survival (CPU reference), prose never pays for 3+ verify rows and copy-heavy text does.
void seed_tests() {
    const sp::MoeVerifyBytes m = sp::hy4_verify_bytes();
    BP_CHECK(near(sp::verify_gb(m, 1), 10.56, 0.01), "hy4 plain bytes %.4f (trace 10.56)", sp::verify_gb(m, 1));
    BP_CHECK(near(m.expert_gb * 1e3, 4.5896, 1e-3), "expert MB %.4f", m.expert_gb * 1e3);
    const std::vector<double> ms = sp::moe_verify_seed_ms(m, 57.7, 207.0, 8);
    BP_CHECK(ms.size() == 8U && near(ms[0], 57.7, 1e-9), "row 1 = plain wall %.4f", ms[0]);
    for (std::size_t r = 1; r < ms.size(); ++r) BP_CHECK(ms[r] > ms[r - 1], "monotone at %zu", r + 1);
    // Each extra row reads ~15 new experts of 41 layers: +12..+15 ms per row, verify(4) ~ 1.7 x plain (not ~1.1 x).
    BP_CHECK(ms[1] - ms[0] > 12.0 && ms[1] - ms[0] < 15.0, "row 2 marginal %.3f", ms[1] - ms[0]);
    BP_CHECK(ms[3] > 1.6 * ms[0] && ms[3] < 1.8 * ms[0], "verify(4) %.3f", ms[3]);
    const double prose[5] = {0.53, 0.10, 0.02, 0.0, 0.0}, golden[5] = {0.90, 0.83, 0.66, 0.45, 0.21};
    const double draft_ms = 13.0;  // DFly2 device pass prior: 2.43 GB at ~207 GB/s + launches
    const auto best = [&](const double (&run)[5], double& score) {
        std::uint32_t pick = 1;
        score = 1.0 / ms[0];
        double emitted = 1.0;
        for (std::uint32_t r = 2; r <= 6; ++r) {
            emitted += run[r - 2];
            const double s = emitted / (ms[r - 1] + draft_ms);
            if (s > score) score = s, pick = r;
        }
        return pick;
    };
    double sp_, sg = 0.0;
    const std::uint32_t rp = best(prose, sp_), rg = best(golden, sg);
    std::printf("hy4 seeds ms R1..8:");
    for (const double v : ms) std::printf(" %.1f", v);
    std::printf("\nhy4 best rows: prose %u (%.1f tok/s), golden %u (%.1f tok/s), plain %.1f\n", rp, 1e3 * sp_, rg, 1e3 * sg,
                1e3 / ms[0]);
    BP_CHECK(rp <= 2U && 1e3 * sp_ < 1.10 * 1e3 / ms[0], "prose picks %u at %.2f tok/s", rp, 1e3 * sp_);
    BP_CHECK(rg >= 4U && rg <= 6U && sg > 1.6 / ms[0], "golden picks %u at %.2f tok/s", rg, 1e3 * sg);
    bool threw = false;
    try { (void)sp::moe_verify_seed_ms(m, 40.0, 207.0, 4); } catch (const std::invalid_argument&) { threw = true; }
    BP_CHECK(threw, "bytes above the plain wall must throw");
}
}  // namespace

// ---- byte-priced verify cost: seed identity, online fit, stall, determinism ----

// One node, class BASE, measured verify walls (forward_rows bitwise, R = 1 / 2 / 4 / 8); linear between, last slope beyond.
double measured_wall(std::uint32_t r) {
    const double rr[4] = {1.0, 2.0, 4.0, 8.0}, ms[4] = {57.84, 73.80, 111.24, 187.55};
    const double x = double(r);
    std::size_t i = 0;
    while (i < 2 && x > rr[i + 1]) ++i;
    return ms[i] + (ms[i + 1] - ms[i]) * (x - rr[i]) / (rr[i + 1] - rr[i]);
}

void moe_cost_tests() {
    const sp::MoeVerifyBytes m = sp::hy4_verify_bytes();
    const sp::MoeVerifyCost c = sp::moe_verify_cost(m, 57.7, 207.0);
    const std::vector<double> ms = sp::moe_verify_seed_ms(m, 57.7, 207.0, 8);
    for (std::uint32_t r = 1; r <= 8; ++r)
        BP_CHECK(near(sp::seed_ms(c, r), ms[r - 1], 1e-9), "seed R %u: %.12f vs %.12f", r, sp::seed_ms(c, r), ms[r - 1]);
    // Ungrouped kernel (every row reads its own experts): same R = 1, steeper rows; TP2 halves the streamed part and pays
    // the exchanges once per pass.
    const sp::MoeVerifyCost u = sp::moe_verify_cost(m, 57.7, 207.0, 1, 0.0, 0, false);
    BP_CHECK(near(sp::seed_ms(u, 1), 57.7, 1e-9) && sp::seed_ms(u, 4) > sp::seed_ms(c, 4), "ungrouped seed");
    const sp::MoeVerifyCost t2 = sp::moe_verify_cost(m, 40.0, 207.0, 2, 0.07, 84);
    BP_CHECK(near(sp::seed_ms(t2, 1), 40.0, 1e-9), "tp2 R 1 = its plain wall");
    BP_CHECK(near(sp::seed_ms(t2, 2) - sp::seed_ms(t2, 1), 0.5 * (sp::seed_ms(c, 2) - sp::seed_ms(c, 1)), 1e-9),
             "tp2 row marginal = half the one-node marginal");
    bool threw = false;
    try { (void)sp::moe_verify_cost(m, 20.0, 207.0); } catch (const std::invalid_argument&) { threw = true; }
    BP_CHECK(threw, "bytes above the plain wall must throw");
    std::printf("moe verify cost: seed identity R 1..8, ungrouped, TP2 PASS\n");
}

void fit_tests() {
    const sp::MoeVerifyBytes m = sp::hy4_verify_bytes();
    const sp::MoeVerifyCost seed = sp::moe_verify_cost(m, 57.7, 207.0);  // uniform-overlap seeds
    const double row_reads = 16.0 * 41.0;                                 // today's rows path: no expert dedup
    {
        sp::BlockConfig cfg;
        cfg.fixed_costs = true;
        cfg.copy = false;
        cfg.arbiter.windows = {1, 2, 3, 4, 5, 6, 7, 8};
        cfg.max_block = 8;
        sp::BlockDrafter live(cfg);
        for (auto r : cfg.arbiter.windows) live.seed_verify_ms(r, sp::seed_ms(seed, r));
        live.bind_moe_fit(seed);
        const std::array emitted{1U};
        const double cold = live.arbiter().verify_ms(1, 100);
        live.observe({}, 0, cold * 1.1, emitted, 100);
        const double warm = live.arbiter().verify_ms(1, 100);
        BP_CHECK(warm > cold, "measured verify pass reprices short context");
        live.observe({}, 0, cold * 0.9, emitted, 16000);
        BP_CHECK(live.arbiter().verify_ms(1, 100) == warm, "KV wall must not reprice base");
    }
    {
        sp::ProposerConfig cfg;
        cfg.dual_sam.mode = sp::SamMode::off;
        sp::ContextProposer eager(cfg);
        cfg.defer_index = true;
        sp::ContextProposer lazy(cfg);
        const std::array ids{1U, 2U, 3U, 1U, 2U};
        eager.commit(ids);
        lazy.commit(std::span(ids).first(3));
        lazy.commit(std::span(ids).last(2));
        BP_CHECK(lazy.bytes() < eager.bytes() && lazy.tokens() == ids.size(), "lookup deferred");
        BP_CHECK(lazy.propose({}, 3).tokens == eager.propose({}, 3).tokens &&
                 lazy.bytes() == eager.bytes(), "first lookup replays all commits");
    }
    // (a) today's walls through the online fit: the price follows the measured curve at every R seen.
    sp::MoeVerifyFit fit(seed);
    const std::uint32_t order[8] = {2, 1, 4, 2, 8, 2, 4, 1};
    for (std::uint32_t i = 0; i < 400; ++i) {
        const std::uint32_t r = order[i % 8];
        fit.observe(r, row_reads * double(r), measured_wall(r));
    }
    for (const std::uint32_t r : {1U, 2U, 4U, 8U})
        BP_CHECK(std::fabs(fit.verify_ms(r) / measured_wall(r) - 1.0) < 0.04, "fit R %u: %.2f vs %.2f", r, fit.verify_ms(r),
                 measured_wall(r));
    std::printf("fit on measured walls R1..8:");
    for (const double v : fit.table(8)) std::printf(" %.1f", v);
    const auto cur = fit.current();
    std::printf(" (fixed %.2f, row %.3f, expert %.4f ms; seed %.2f / %.3f / %.4f)\n", cur.fixed_ms, cur.per_row_ms,
                cur.per_expert_ms, seed.fixed_ms, seed.per_row_ms, seed.per_expert_ms);
    // (b) one window only (collinear): the wall sets the scale, the seed keeps the shape (no invented slope).
    sp::MoeVerifyFit one(seed);
    for (std::uint32_t i = 0; i < 200; ++i) one.observe(2, sp::seed_ms(seed, 2) + 7.0);
    BP_CHECK(near(one.verify_ms(2), sp::seed_ms(seed, 2) + 7.0, 0.5), "single window price %.3f", one.verify_ms(2));
    const double shift8 = one.verify_ms(8) - sp::seed_ms(seed, 8);
    BP_CHECK(shift8 > 5.0 && shift8 < 9.0, "single window: R 8 shifted %.3f ms (seed shape kept)", shift8);
    // (c) route overlap: the engine counts 60 % of the uniform bound; learned at the seen R, extended to unseen R.
    sp::MoeVerifyFit ov(seed);
    for (std::uint32_t i = 0; i < 200; ++i) {
        const std::uint32_t r = i % 2 == 0 ? 2U : 4U;
        const double reads = 0.6 * sp::prior_reads(seed, r);
        ov.observe(r, reads, sp::verify_ms(seed, r, reads));
    }
    BP_CHECK(near(ov.reads(4), 0.6 * sp::prior_reads(seed, 4), 1e-6), "reads(4) %.3f", ov.reads(4));
    BP_CHECK(near(ov.reads(6), 0.6 * sp::prior_reads(seed, 6), 1e-6), "reads(6) from the nearest seen R");
    const double truth6 = sp::verify_ms(seed, 6, 0.6 * sp::prior_reads(seed, 6));
    BP_CHECK(std::fabs(ov.verify_ms(6) / truth6 - 1.0) < 0.02, "overlap R 6 %.2f vs %.2f", ov.verify_ms(6), truth6);
    // (d) one stall is not folded; a repeated one is clipped.
    const auto before = fit.table(8);
    fit.observe(4, row_reads * 4.0, 5.0 * measured_wall(4));
    BP_CHECK(fit.table(8) == before && fit.skipped() == 1U, "an isolated stall must not move the price");
    fit.observe(4, row_reads * 4.0, 5.0 * measured_wall(4));
    BP_CHECK(fit.verify_ms(4) < 1.02 * before[3], "a repeated stall moves R 4 by %.3f", fit.verify_ms(4) / before[3]);
    // (e) determinism and monotone table.
    sp::MoeVerifyFit a(seed), b(seed);
    for (std::uint32_t i = 0; i < 300; ++i) {
        const std::uint32_t r = 1U + std::uint32_t(mix(i) % 8U);
        const double ms = measured_wall(r) * (1.0 + 0.03 * (double(mix(i + 99) % 1000U) / 1000.0 - 0.5));
        a.observe(r, row_reads * double(r), ms);
        b.observe(r, row_reads * double(r), ms);
    }
    const auto ta = a.table(32), tb = b.table(32);
    BP_CHECK(ta == tb, "same walls must give bitwise the same prices");
    for (std::size_t r = 1; r < ta.size(); ++r) BP_CHECK(ta[r] >= ta[r - 1], "monotone at %zu", r + 1);
    std::printf("moe verify fit: measured curve, single window, overlap, stall, determinism PASS\n");
}

// ---- controller replay on the CPU-reference DFly2 acceptance (P(run >= k), k = 1..5) ----

struct Content {
    const char* name;
    std::array<double, 5> run;
};
const Content prose_run{"prose", {0.53, 0.10, 0.02, 0.0, 0.0}};
const Content golden_run{"golden", {0.90, 0.83, 0.66, 0.45, 0.21}};

double conditional(const Content& c, std::uint32_t depth) {
    const double prev = depth == 1U ? 1.0 : c.run[depth - 2U];
    return prev > 0.0 ? c.run[depth - 1U] / prev : 0.0;
}

double expected_ids(const Content& c, std::uint32_t rows) {
    double e = 1.0;
    for (std::uint32_t j = 1; j < rows && j <= 5U; ++j) e += c.run[j - 1U];
    return e;
}

struct Topology {
    const char* name;
    std::vector<double> truth;  // [R - 1] device wall
    double draft_ms;
    sp::MoeVerifyCost seed;     // what the controller starts from
    bool grouped;               // reads the engine counts
};

// Block j of the pass anchored at position a is right with the content's conditional acceptance at its depth; its
// confidence is 0.5 +- 0.4 sep around the truth with a uniform spread (sep 0: no information).
struct ReplayForward final : sp::BlockForward {
    const World& w;
    const Content& c;
    double sep, draft_ms;
    std::uint64_t anchor_pos;
    ReplayForward(const World& world, const Content& content, double s, double d)
        : w(world), c(content), sep(s), draft_ms(d), anchor_pos(world.prompt.size()) {}
    void forward(const sp::BlockRequest& req, std::vector<std::uint32_t>& out, std::vector<float>& conf) override {
        const std::uint64_t a = anchor_pos - w.prompt.size();
        for (std::uint32_t j = 0; j < req.k; ++j) {
            const std::uint64_t pos = a + 1 + req.prefix + j;
            const double u = double(mix(pos * 0x9E3779B97F4A7C15ULL + j) % 10000U) / 10000.0;
            const bool right = u < conditional(c, req.prefix + j + 1U);
            out.push_back(right ? w.response[pos] : 3U);
            const double v = double(mix(pos * 0xC2B2AE3D27D4EB4FULL + j) % 1000U) / 1000.0;
            conf.push_back(float(std::clamp(0.5 + sep * (right ? 0.4 : -0.4) + 0.5 * (v - 0.5), 0.0, 1.0)));
        }
        g_clock += draft_ms;
    }
    void accept(std::span<const std::uint32_t> emitted) override { anchor_pos += emitted.size(); }
};

struct ReplayTarget final : sp::VerifyTarget {
    const World& w;
    const std::vector<double>& truth;
    std::uint32_t committed = 0;
    ReplayTarget(const World& world, const std::vector<double>& t) : w(world), truth(t) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        greedy.clear();
        for (std::size_t i = 0; i < tokens.size(); ++i) greedy.push_back(w.response[committed + i + 1]);
        g_clock += truth[tokens.size() - 1];
    }
    void commit(std::uint32_t k) override { committed += k; }
};

struct Replay {
    double tok_s = 0.0, clock = 0.0;
    std::uint32_t mode_rows = 0;
    std::array<std::uint64_t, 33> rows{};
    std::uint64_t trimmed = 0;
};

// learn: the controller's prices follow MoeVerifyFit on the device walls (else the seeds stay); prior: the confidence
// trim is bound.
Replay replay(const Topology& t, const Content& c, bool learn, bool prior, double sep, std::uint32_t n = 800U,
              double prior_weight = sp::ParallelBlockDrafter::RowPriorConfig{}.prior_weight) {
    const auto w = make_world(n, 5);
    g_clock = 0.0;
    ReplayForward f(w, c, sep, t.draft_ms);
    sp::ParallelBlockDrafter pbd(sp::hy4_dfly2(), f);
    sp::BlockConfig base;
    base.copy = false;
    base.fixed_costs = true;
    base.clock_ms = [] { return g_clock; };
    sp::BlockDrafter drafter(sp::parallel_block_config(sp::hy4_dfly2(), t.draft_ms, base), &pbd);
    sp::MoeVerifyFit fit(t.seed);
    const auto reseed = [&] {
        const auto tab = fit.table(32);
        for (std::uint32_t r = 1; r <= 32; ++r) drafter.seed_verify_ms(r, tab[r - 1]);
    };
    reseed();
    if (prior) {
        sp::ParallelBlockDrafter::RowPriorConfig rc;
        rc.draft_ms = t.draft_ms;
        rc.prior_weight = prior_weight;
        if (learn) pbd.bind_row_prior([&fit](std::uint32_t r) { return fit.verify_ms(r); }, rc);
        else pbd.bind_row_prior_curve(fit.table(32), rc);
    }
    ReplayTarget target(w, t.truth);
    std::vector<std::uint32_t> out{w.response[0]};
    drafter.commit(w.prompt);
    drafter.commit(std::span<const std::uint32_t>(out.data(), 1));
    pbd.start(out[0], w.prompt.size());
    sp::BlockSpeculator spec(drafter, target);
    spec.start(out[0]);
    Replay res;
    while (out.size() < n) {
        sp::StepParams params;
        params.remaining = n - std::uint32_t(out.size());
        params.context = w.prompt.size() + out.size();
        const auto rec = spec.step(out, params);
        BP_CHECK(rec.emitted >= 1, "no progress");
        ++res.rows[std::min<std::uint32_t>(rec.rows, 32U)];
        if (learn) {
            const double reads = t.grouped ? sp::prior_reads(t.seed, rec.rows) : 16.0 * 41.0 * double(rec.rows);
            fit.observe(rec.rows, reads, t.truth[rec.rows - 1]);
            reseed();
        }
    }
    for (std::uint32_t i = 0; i < n; ++i) BP_CHECK(out[i] == w.response[i], "emitted id %u differs from greedy", i);
    for (std::uint32_t r = 2; r <= 32; ++r)
        if (res.rows[r] > res.rows[res.mode_rows]) res.mode_rows = r;
    if (res.mode_rows == 0U) res.mode_rows = 1U;
    res.clock = g_clock;
    res.tok_s = 1000.0 * double(n) / g_clock;
    res.trimmed = pbd.trimmed();
    return res;
}

std::vector<double> table_of(const sp::MoeVerifyCost& c, bool truth_measured) {
    std::vector<double> t(32);
    for (std::uint32_t r = 1; r <= 32; ++r) t[r - 1] = truth_measured ? measured_wall(r) : sp::seed_ms(c, r);
    return t;
}

std::uint32_t best_rows(const Topology& t, const Content& c, double& rate) {
    std::uint32_t pick = 1;
    rate = 1.0 / t.truth[0];
    for (std::uint32_t r = 2; r <= 6; ++r) {
        const double s = expected_ids(c, r) / (t.truth[r - 1] + t.draft_ms);
        if (s > rate) rate = s, pick = r;
    }
    return pick;
}

void replay_tests() {
    const sp::MoeVerifyBytes m = sp::hy4_verify_bytes();
    const double row_gb = sp::verify_gb(m, 1);
    // Topologies. One node today: device = the measured walls, controller seeded with the uniform-overlap bytes (the
    // incumbent). Reachable / TP2: PREDICTED byte tables (device = seed): per-rank bytes at the stated rate + fixed time.
    std::vector<Topology> tops;
    const sp::MoeVerifyCost today = sp::moe_verify_cost(m, 57.7, 207.0);
    tops.push_back({"1node-today", table_of(today, true), 7.5, today, false});
    const sp::MoeVerifyCost reach = sp::moe_verify_cost(m, row_gb / 225.0 * 1e3 + 4.2, 225.0);
    tops.push_back({"1node-reach", table_of(reach, false), 7.5, reach, true});
    const sp::MoeVerifyCost tp2t = sp::moe_verify_cost(m, row_gb / 2.0 / 207.0 * 1e3 + 7.7 + 84.0 * 0.070, 207.0, 2, 0.070, 84, false);
    tops.push_back({"tp2-today", table_of(tp2t, false), 4.5, tp2t, false});
    const sp::MoeVerifyCost tp2r = sp::moe_verify_cost(m, row_gb / 2.0 / 225.0 * 1e3 + 4.2 + 84.0 * 0.050, 225.0, 2, 0.050, 84);
    tops.push_back({"tp2-reach", table_of(tp2r, false), 4.5, tp2r, true});
    for (const auto& t : tops) {
        std::printf("replay %-11s verify ms R1..6:", t.name);
        for (std::uint32_t r = 1; r <= 6; ++r) std::printf(" %.1f", t.truth[r - 1]);
        std::printf("\n");
        for (const Content* c : {&prose_run, &golden_run}) {
            double best = 0.0;
            const std::uint32_t br = best_rows(t, *c, best);
            const Replay inc = replay(t, *c, false, false, 0.0), fit = replay(t, *c, true, false, 0.0);
            const double fixed5 = 1e3 * expected_ids(*c, 6) / (t.truth[5] + t.draft_ms);
            std::printf("  %-6s best R %u %.1f | seeds R %u %.1f | fit R %u %.1f tok/s | fixed-5 %.1f | plain %.1f\n", c->name,
                        br, 1e3 * best, inc.mode_rows, inc.tok_s, fit.mode_rows, fit.tok_s, fixed5, 1e3 / t.truth[0]);
            BP_CHECK(fit.mode_rows != 6U || c == &golden_run, "%s %s: a fixed block of 5 on prose", t.name, c->name);
            BP_CHECK(fit.tok_s >= 0.995 * inc.tok_s, "%s %s: fit %.2f below seeds %.2f", t.name, c->name, fit.tok_s, inc.tok_s);
            BP_CHECK(fit.tok_s >= 0.95 * 1e3 * best, "%s %s: fit %.2f vs best %.2f", t.name, c->name, fit.tok_s, 1e3 * best);
            if (c == &prose_run) BP_CHECK(fit.mode_rows == 2U && fit.tok_s > fixed5, "%s prose rows %u", t.name, fit.mode_rows);
            if (c == &golden_run) BP_CHECK(fit.mode_rows + 1U >= br && fit.mode_rows <= br + 1U, "%s golden rows %u vs %u",
                                           t.name, fit.mode_rows, br);
        }
    }
    // Determinism under fixed_costs: the same replay gives the same clock bitwise.
    const Replay d1 = replay(tops[0], prose_run, true, false, 0.0), d2 = replay(tops[0], prose_run, true, false, 0.0);
    BP_CHECK(d1.clock == d2.clock && d1.rows == d2.rows, "replay must be deterministic");
    // Confidence prior: never worse than the controller alone (uninformative within 1 %), better when informative.
    for (const Content* c : {&prose_run, &golden_run})
        for (const double sep : {0.0, 1.0}) {
            const Replay off = replay(tops[0], *c, true, false, sep), on = replay(tops[0], *c, true, true, sep);
            std::printf("  prior %-6s sep %.0f: %.2f -> %.2f tok/s (%+.1f %%), trimmed %llu\n", c->name, sep, off.tok_s,
                        on.tok_s, 100.0 * (on.tok_s / off.tok_s - 1.0), (unsigned long long)on.trimmed);
            BP_CHECK(on.tok_s >= (sep > 0.0 ? 1.0 : 0.99) * off.tok_s, "prior %s sep %.0f: %.2f vs %.2f", c->name, sep,
                     on.tok_s, off.tok_s);
        }
    {  // the row price before any label: evidence-only refuses, the midpoint prior reads the bin midpoint
        const auto w0 = make_world(16U, 5);
        ReplayForward f0(w0, prose_run, 0.0, 1.0);
        sp::ParallelBlockDrafter p0(sp::hy4_dfly2(), f0);
        BP_CHECK(p0.row_prior(0.3f) < 0.0, "unbound row prior must not price");
        const std::vector<double> curve{10.0, 20.0, 30.0};
        sp::ParallelBlockDrafter::RowPriorConfig rc0;
        rc0.prior_weight = 0.0;
        p0.bind_row_prior_curve(curve, rc0);
        BP_CHECK(p0.row_prior(0.3f) < 0.0, "evidence-only bin without labels must not price");
        rc0.prior_weight = 2.0;
        p0.bind_row_prior_curve(curve, rc0);
        BP_CHECK(std::fabs(p0.row_prior(0.3f) - 0.3125) < 1e-12 && std::fabs(p0.row_prior(1.0f) - 0.984375) < 1e-12 &&
                     std::fabs(p0.row_prior(0.0f) - 0.0625) < 1e-12,
                 "midpoint prior must price the bin midpoint before labels");
        BP_CHECK(p0.row_prior(0.50f) == 0.5625 && p0.row_prior(0.624f) == 0.5625 &&
                     p0.row_prior(0.625f) == 0.6875 && p0.row_prior(0.749f) == 0.6875,
                 "default bins split the third quartile at 0.625");
        rc0.prior_weight = -1.0;
        bool threw = false;
        try {
            p0.bind_row_prior_curve(curve, rc0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        BP_CHECK(threw, "negative prior_weight must throw");
    }
    // Cold start (a 128-token request, the bench length): with prior_weight 0 every bin needs min_evidence labels before
    // it prices a row and one unpriced row keeps the whole block, so most of a short request verifies whole blocks; the
    // midpoint prior prices rows from the first block. Informative confidence: never slower, trims more blocks.
    for (const Content* c : {&prose_run, &golden_run})
        for (const double sep : {0.0, 1.0}) {
            const Replay off = replay(tops[0], *c, true, false, sep, 128U);
            const Replay legacy = replay(tops[0], *c, true, true, sep, 128U, 0.0);
            const Replay mid = replay(tops[0], *c, true, true, sep, 128U, 2.0);
            std::printf("  cold %-6s sep %.0f: off %.2f | evidence-only %.2f (trimmed %llu) | midpoint prior %.2f (trimmed %llu)\n",
                        c->name, sep, off.tok_s, legacy.tok_s, (unsigned long long)legacy.trimmed, mid.tok_s,
                        (unsigned long long)mid.trimmed);
            if (sep > 0.0) {
                BP_CHECK(mid.tok_s >= legacy.tok_s, "cold %s: midpoint prior %.2f below evidence-only %.2f", c->name, mid.tok_s,
                         legacy.tok_s);
                BP_CHECK(mid.trimmed >= legacy.trimmed, "cold %s: midpoint prior trims less", c->name);
            }
        }
    std::printf("controller replay: emitted == greedy on every run, prose R 2, determinism, confidence prior PASS\n");
}

void block_chain_tests() {
    namespace bc = sp::block_chain;
    // 1. Traits geometry queries for v4.0 (hidden_residual) and v4.1 (logit_low_rank)
    bc::BlockChainTraits t40;
    t40.fusion = sp::Fusion::slot0;
    t40.correction = bc::ChainCorrection::hidden_residual;
    t40.anchor_proposes = false;
    t40.confidence_with_lc = false;
    t40.hidden = 3072U;
    t40.vocab = 120832U;
    t40.candidates = 256U;
    bc::validate(t40);
    BP_CHECK(bc::proposal_row_offset(t40) == 1U && bc::min_block_rows(t40) == 2U, "v4.0 row offset/min");
    BP_CHECK(bc::block_rows_for(t40, 5U) == 6U && bc::max_proposals_for_rows(t40, 8U) == 7U, "v4.0 rows/proposals");
    BP_CHECK(bc::gather_width(t40) == 3072U && bc::confidence_width(t40) == 3072U && bc::fusion_slots(t40, 6U) == 1U, "v4.0 widths");

    bc::BlockChainTraits t41;
    t41.fusion = sp::Fusion::fuse012;
    t41.correction = bc::ChainCorrection::logit_low_rank;
    t41.anchor_proposes = true;
    t41.confidence_with_lc = true;
    t41.hidden = 3072U;
    t41.vocab = 120832U;
    t41.candidates = 256U;
    t41.lc_ff = 3072U;
    t41.lc_rank = 128U;
    t41.lc_slots = 7U;
    bc::validate(t41);
    BP_CHECK(bc::proposal_row_offset(t41) == 0U && bc::min_block_rows(t41) == 1U, "v4.1 row offset/min");
    BP_CHECK(bc::block_rows_for(t41, 7U) == 7U && bc::block_rows_for(t41, 1U) == 1U && bc::max_proposals_for_rows(t41, 7U) == 7U, "v4.1 rows/proposals");
    BP_CHECK(bc::gather_width(t41) == 128U && bc::confidence_width(t41) == 3200U, "v4.1 24x smaller gather + 3200 conf");
    BP_CHECK(bc::fusion_slots(t41, 1U) == 1U && bc::fusion_slots(t41, 2U) == 2U && bc::fusion_slots(t41, 7U) == 3U, "v4.1 fuse012 slots");

    // Validation failures
    {
        auto bad = t41;
        bad.lc_rank = 0U;
        bool threw = false;
        try { bc::validate(bad); } catch (const std::invalid_argument&) { threw = true; }
        BP_CHECK(threw, "logit_low_rank with lc_rank=0 must throw");
    }
    {
        auto bad = t40;
        bad.confidence_with_lc = true;
        bool threw = false;
        try { bc::validate(bad); } catch (const std::invalid_argument&) { threw = true; }
        BP_CHECK(threw, "confidence_with_lc without logit_low_rank must throw");
    }

    // 2. override_block_policy and arm_draft_rows
    const auto p40_8 = bc::override_block_policy(sp::hy4_dfly2(), 8U, 8U);
    BP_CHECK(p40_8.block == 8U && !p40_8.anchor_proposes, "v4.0 block override 6 -> 8 allowed");
    const auto p41_default = bc::override_block_policy(sp::hy4_dfly2_v41(), 0U, 8U);
    BP_CHECK(p41_default.block == 7U && p41_default.anchor_proposes, "v4.1 default block=7");
    const auto p41_5 = bc::override_block_policy(sp::hy4_dfly2_v41(), 5U, 8U);
    BP_CHECK(p41_5.block == 5U && p41_5.anchor_proposes, "v4.1 shrink block=5 allowed");
    {
        bool threw = false;
        try { (void)bc::override_block_policy(sp::hy4_dfly2_v41(), 8U, 8U); } catch (const std::invalid_argument&) { threw = true; }
        BP_CHECK(threw, "v4.1 block override > 7 (lc_slots) must throw");
    }
    BP_CHECK(bc::arm_draft_rows(sp::hy4_dfly2(), 1U) == 0U && bc::arm_draft_rows(sp::hy4_dfly2(), 2U) == 2U &&
             bc::arm_draft_rows(sp::hy4_dfly2(), 8U) == 6U, "v4.0 arm_draft_rows");
    BP_CHECK(bc::arm_draft_rows(sp::hy4_dfly2_v41(), 1U) == 0U && bc::arm_draft_rows(sp::hy4_dfly2_v41(), 2U) == 1U &&
             bc::arm_draft_rows(sp::hy4_dfly2_v41(), 8U) == 7U, "v4.1 arm_draft_rows");

    // 3. select_top_candidates, pick_best_candidate, pick_logit_corrected_candidate (ties + BF16 rounding + NaN rejection)
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> logits{1.0F, 3.0F, nan_v, 3.0F, 2.0F, -1.0F};
    std::vector<std::uint32_t> top;
    bc::select_top_candidates(logits, 3U, top);
    BP_CHECK(top == (std::vector<std::uint32_t>{1U, 3U, 4U}), "top-3 ties prefer lower id and ignore NaN");
    const std::vector<std::uint32_t> cands{3U, 1U, 4U};
    const std::vector<float> scores{5.0F, 5.0F, 4.0F};
    BP_CHECK(bc::pick_best_candidate(cands, scores) == 1U, "pick_best_candidate breaks ties by lower token id");
    const std::vector<float> base{0.0F, 1.0F, 0.0F, 1.0F, 2.0F, 0.0F};
    const std::vector<float> deltas{1.5F, 1.5001F, -0.25F};  // 1.5001 rounds to BF16 1.5 -> ties with id 3, picks lower id 1
    BP_CHECK(bc::pick_logit_corrected_candidate(cands, base, deltas, 2.0F) == 1U,
             "pick_logit_corrected_candidate rounds delta to BF16 and breaks ties by lower id");
    {
        bool threw = false;
        const std::vector<float> bad_scores{1.0F, nan_v, 2.0F};
        try { (void)bc::pick_best_candidate(cands, bad_scores); } catch (const std::runtime_error&) { threw = true; }
        BP_CHECK(threw, "pick_best_candidate rejects NaN");
    }

    // 4. fuse_slots_bf16 + concat_scaled_bf16 + confidence_probability
    std::vector<float> x{1.0F, 2.0F, 0.5F, -0.5F, 0.5F, -0.5F, 0.5F, -0.5F};  // 4 rows x hidden=2
    const std::vector<float> eh0{0.25F, -0.75F};
    const std::vector<float> g0{2.0F, 1.0F}, g1{0.5F, 2.0F}, g2{-1.0F, 0.5F};
    bc::fuse_slots_bf16(x, eh0, g0, g1, g2, 2U, 3U);
    const auto rbf = [](float v) { return strix::numeric::round_to_bf16(v); };
    BP_CHECK(x[0] == rbf(1.0F + rbf(2.0F * 0.25F)) && x[1] == rbf(2.0F + rbf(1.0F * -0.75F)), "fuse slot 0");
    BP_CHECK(x[2] == rbf(0.5F + rbf(0.5F * 0.25F)) && x[3] == rbf(-0.5F + rbf(2.0F * -0.75F)), "fuse slot 1");
    BP_CHECK(x[4] == rbf(0.5F + rbf(-1.0F * 0.25F)) && x[5] == rbf(-0.5F + rbf(0.5F * -0.75F)), "fuse slot 2");
    BP_CHECK(x[6] == 0.5F && x[7] == -0.5F, "fuse leaves slot 3 untouched");

    const std::vector<float> y{1.25F, -2.5F};
    const std::vector<float> lc{0.33333334F, -1.75F};
    std::vector<float> conf_in(4U, 0.0F);
    bc::concat_scaled_bf16(y, lc, 1.5F, conf_in);
    BP_CHECK(conf_in[0] == 1.25F && conf_in[1] == -2.5F &&
             conf_in[2] == rbf(1.5F * lc[0]) && conf_in[3] == rbf(1.5F * lc[1]), "concat_scaled_bf16");
    BP_CHECK(bc::confidence_probability(0.0F, 0.0F) == 0.5F, "confidence_probability(0,0)=0.5");
    {
        bool threw = false;
        try { (void)bc::confidence_probability(nan_v, 0.0F); } catch (const std::runtime_error&) { threw = true; }
        BP_CHECK(threw, "confidence_probability rejects NaN");
    }
    std::printf("block_chain traits/fusion/scoring/confidence tests PASS\n");
}

int main() {
    layout_tests();
    block_chain_tests();
    ernie_draft_layout();
    draft_reference_cases();
    bundled_markov_verify();
    cost_tests();
    boundary_window_tests();
    prefix_tests();
    test_plan_caps_hybrid_room_by_block_capacity();
    pricing_tests();
    inkling_price_tests();
    test_plain_skip_ids();
    seed_tests();
    pick_confidence_tests();
    controller_tests();
    moe_cost_tests();
    fit_tests();
    // The replay goldens score the unpriced row fit; the confidence row prior (default on since integ17) is measured
    // on the device. With it on, this host replay predicts 1node-reach golden 33.0 vs best 35.3 tok/s (drf_dspark).
#if defined(_WIN32)
    _putenv_s("STRIX_DRAFT_ROW_PRIOR", "0");
#else
    setenv("STRIX_DRAFT_ROW_PRIOR", "0", 1);
#endif
    replay_tests();
#if defined(_WIN32)
    _putenv_s("STRIX_DRAFT_ROW_PRIOR", "");
#else
    unsetenv("STRIX_DRAFT_ROW_PRIOR");
#endif
    std::printf("spec block_parallel tests PASS\n");
    return 0;
}
