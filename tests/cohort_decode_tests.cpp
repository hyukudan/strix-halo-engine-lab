#include "strix/profile/decline.hpp"
// Host-only tests for the shared multi-request decoder (strix/serve/cohort_decode.hpp) over a fake engine.
// Invariant: every request's ids equal its solo greedy run, whatever joins, leaves, drafts or row plans happen.
#include "strix/device_allocation_error.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/group_member_outcomes.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/prefill_chunk_fallback.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/spec/draft/draft_depth.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "serve/thinking_loop_guard.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/spec/round_receipt.hpp"
#include "strix/token_sampling_device.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <iostream>
#include <map>
#include <new>
#include <numeric>
#include <set>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace strix::serve;

namespace {
int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) { ++failures; std::cerr << "FAIL: " << label << '\n'; }
}

// Deterministic "model": the next id depends only on the lane's own context (batch invariant by construction).
// A small vocabulary makes the sequences periodic, so the context drafter finds copies and drafts get accepted.
// A context that starts with an id >= vocab is "prose": the next id hashes the position, so a copied n-gram
// continuation is right only by chance (about 1 / vocab) and drafts are mostly rejected.
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx, std::uint32_t vocab) {
    if (!ctx.empty() && ctx.front() >= vocab) {
        const auto n = static_cast<std::uint32_t>(ctx.size());
        return ((n * 2654435761U) ^ (ctx.back() * 40503U) ^ (n >> 3)) % vocab;
    }
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const std::uint32_t parity = static_cast<std::uint32_t>(ctx.size() % 2U);  // position enters: a wrong commit shows
    return (a * 5U + 1U + parity * (a % 2U)) % vocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r, std::uint32_t vocab) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(ctx, vocab);
        out.push_back(t);
        ctx.push_back(t);
        bool stop = false;
        for (const auto s : r.stop) stop = stop || s == t;
        if (stop) break;
    }
    return out;
}

class FakeBackend : public CohortBackend {
public:
    FakeBackend(std::uint32_t lanes, std::uint32_t rows, std::uint32_t vocab, std::uint32_t max_pos = 4096)
        : lanes_(lanes), rows_(rows), vocab_(vocab), max_pos_(max_pos), ctx_(lanes) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_positions() const override { return max_pos_; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
        ++prefills;
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "verify with an open window");
        std::set<std::uint32_t> seen;
        std::uint32_t total = 0;
        std::size_t base = 0;
        for (const auto& g : groups) {
            check(seen.insert(g.lane).second, "a lane twice in one forward");
            check(g.rows >= 1, "empty group");
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c, vocab_);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            base += g.rows;
            total += g.rows;
        }
        check(base == tokens.size() && tokens.size() == top.size(), "token / top sizes");
        check(total <= rows_, "rows of a forward above the cap");
        max_total = std::max(max_total, total);
        max_groups = std::max<std::size_t>(max_groups, groups.size());
        ++forwards;
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size(); ++g) {
            check(accept[g] >= 1 && accept[g] <= window_[g].second.size(), "keep out of range");
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
        }
        window_.clear();
    }
    void release(std::uint32_t lane) override { ctx_.at(lane).clear(); ++releases; }

    std::uint32_t max_total = 0;
    std::size_t max_groups = 0;
    std::uint64_t forwards = 0, prefills = 0, releases = 0;

protected:
    std::uint32_t lanes_, rows_, vocab_, max_pos_;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
};

void test_lane_thinking_close() {
    struct Window : FakeBackend {
        Window() : FakeBackend(1, 3, 64) {}
        std::array<unsigned, 3> inputs{}, targets{};
        bool sample_window(unsigned, strix::TokenSampler& sampler, std::uint64_t,
                           std::span<unsigned> picks) override {
            std::ranges::copy(targets, picks.begin());
            strix::patch_target_rows(sampler.history.get(), picks.size(),
                [&](std::size_t i) { return inputs[i]; },
                [&](std::size_t i, const strix::LogitPatch& patch) {
                    if (patch.force != UINT32_MAX) picks[i] = patch.force;
                });
            return true;
        }
    };
    constexpr unsigned close = 63;
    for (const auto policy : {strix::guarded_greedy_policy(), strix::TokenSamplingPolicy{0.6F, 10U}})
    for (unsigned cap : {15U, 8U}) {
        Window backend;
        strix::TokenSamplerOptions options;
        options.acceptance = strix::SampledAcceptance::coupled;
        strix::TokenSampler sampler(policy, options);
        auto metrics = std::make_shared<LoopMetrics>();
        auto guard = std::make_shared<ThinkingLoopGuard>(close, cap, metrics);
        sampler.history = guard;
        CohortLaneTarget target(backend, 0, &sampler);
        std::vector<unsigned> picks;
        const unsigned before = cap == 15 ? 11U : 7U;
        for (unsigned i = 1; i <= before; ++i) sampler.count(strix::TokenDecision{i});
        // A rejected suffix containing a close must not end reasoning.
        backend.inputs = {before, 40, 41};
        backend.targets = {12, close, 42};
        target.verify(backend.inputs, picks);
        target.commit(1);
        check(std::string_view(guard->closure_reason()) == "off", "discarded close ignored");
        // Natural close matches the draft. Forced close replaces a mismatched draft.
        const bool natural = cap == 15;
        backend.inputs = {12, natural ? close : 13U, 20};
        backend.targets = {natural ? close : 14U, 20, 21};
        target.verify(backend.inputs, picks);
        check(picks.front() == close, "lane selected close");
        target.commit(natural ? 3U : 1U);
        check(std::string_view(guard->closure_reason()) == (natural ? "natural" : "budget"),
              "lane committed the selected close");
        for (unsigned i = 0; i < 2; ++i) {
            backend.inputs = {i == 0 && !natural ? close : 21U, 19, 20};
            backend.targets = {19, 20, 21};
            target.verify(backend.inputs, picks);
            check(std::ranges::equal(picks, backend.targets), "answer stays unforced past cap");
            target.commit(3);
        }
        check(metrics->answer == (natural ? 8U : 6U), "only kept answer rows counted");
    }
}

class ResidentLaneFixture : public FakeBackend {
public:
    ResidentLaneFixture() : FakeBackend(1U, 8U, 23U) {}
    [[nodiscard]] bool resident_draft_available(bool sampled) const override { return sampled || greedy; }
    [[nodiscard]] std::uint32_t max_window(std::uint32_t) const override { return 8U; }
    [[nodiscard]] bool samples_on_device() const override { return true; }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        FakeBackend::verify(groups, tokens, top);
        sampled_token = top.front();
    }
    std::uint32_t sample_final(std::uint32_t, strix::TokenSampler&, std::uint64_t) override { return sampled_token; }

    strix::exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t lane, std::uint32_t anchor,
        std::uint64_t position, std::uint32_t room, std::span<const std::uint32_t> stops,
        strix::TokenSampler* sampler) override {
        ++native_attempts;
        if (fail) throw std::runtime_error("injected device failure");
        if (decline) return {};
        check(greedy ? sampler == nullptr : sampler && sampler->policy().temperature == 0.6F,
              "resident hook receives the request sampling mode");
        auto& ctx = ctx_.at(lane);
        check(ctx.size() == position, "resident hook consumes the committed frontier");
        const auto width = std::min(room, 4U);
        strix::exec::ResidentDraftVerifyOutput reply{};
        reply.proposed = width - 1U;
        reply.status = strix::exec::ResidentDraftVerifyStatus::committed;
        auto pending = anchor;
        for (std::uint32_t i = 0; i < width; ++i) {
            ctx.push_back(pending);
            pending = next_id(ctx, vocab_);
            reply.ids[reply.keep++] = pending;
            if (std::ranges::find(stops, pending) != stops.end()) {
                reply.stop = true;
                break;
            }
        }
        reply.accepted = std::min(reply.keep, reply.proposed);
        reply.frontier = static_cast<std::uint32_t>(ctx.size());
        ++native_passes;
        return reply;
    }
    std::vector<strix::spec::ChainArm> lane_chain_arms(std::uint32_t, std::uint32_t, std::uint64_t) override {
        ++chain_probes;
        return {};
    }

    std::uint32_t sampled_token = 0U, native_passes = 0U, native_attempts = 0U, chain_probes = 0U;
    bool fail = false, greedy = false, decline = false;
};

class ProposalDepthFixture : public FakeBackend {
public:
    ProposalDepthFixture(std::uint32_t lanes, std::uint32_t budget)
        : FakeBackend(lanes, 3U * lanes, 97U), proposal_budget_(budget) {}
    std::uint32_t max_batch_verify_rows() const override { return rows_; }
    bool device_drafts() const override { return true; }
    bool proposes_in_round() const override { return true; }
    bool prefill_emits_first() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane), vocab_); }
    PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = lanes_, .rows = lanes_, .member_rows = 1U, .burst_rows = lanes_};
    }

    void propose_round(std::span<const CohortProposal> lanes) override {
        for (const auto& lane : lanes) proposed_rows_ += lane.room;
    }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (proposal_budget_ != 0U)
            check(proposed_rows_ + groups.size() <= proposal_budget_, "proposed draft rows fit after reserving anchors");
        proposed_rows_ = 0U;
        FakeBackend::verify(groups, tokens, top);
    }

    void propose(const CohortProposal& lane, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probability) override {
        auto ctx = ctx_.at(lane.lane);
        check(ctx.size() == lane.position, "proposal sees the committed prefix");
        const bool predict = ctx.front() < vocab_;
        ctx.push_back(lane.pending);
        ids.clear();
        probability.assign(lane.room, 1.0);
        for (std::uint32_t d = 0; d < lane.room; ++d) {
            const auto target = next_id(ctx, vocab_);
            const auto id = predict ? target : (target + 1U) % vocab_;
            ids.push_back(id);
            ctx.push_back(id);
        }
        proposed[predict ? 0U : 1U] += lane.room;
    }

    std::array<std::uint64_t, 2> proposed{};

private:
    std::uint32_t proposal_budget_;
    std::uint32_t proposed_rows_ = 0U;
};

void test_deterministic_mixed_rounds() {
    using Window = std::pair<std::uint32_t, std::uint32_t>;
    struct PricedVerify : ProposalDepthFixture {
        PricedVerify(std::uint32_t width, double extra_ms, bool invariant)
            : ProposalDepthFixture(width, 0U), draft_ms(extra_ms), batch_invariant(invariant) {}

        void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) override {
            ProposalDepthFixture::verify(groups, tokens, top);
            auto& shape = shapes.emplace_back();
            for (const auto& group : groups) shape.emplace_back(group.lane, group.rows);
            const bool drafted = tokens.size() > groups.size();
            if (drafted) {
                // Model a target whose rounding can change a pick in a wider pass.
                if (!batch_invariant) top.back() = (top.back() + 1U) % vocab_;
                if (groups.size() == lanes_) ++full_width_mixed_passes;
            }
            decoder->advance_fake_clock(10.0 + (drafted ? draft_ms : 0.0) + 0.1 * static_cast<double>(tokens.size()));
        }

        CohortDecoder* decoder = nullptr;
        double draft_ms;
        bool batch_invariant;
        std::uint32_t full_width_mixed_passes = 0U;
        std::vector<std::vector<Window>> shapes;
    };

    for (const auto width : {4U, 64U}) {
        const auto run = [width](bool deterministic, double draft_ms, bool batch_invariant = false) {
            PricedVerify backend(width, draft_ms, batch_invariant);
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.burst_admission = true;
            cfg.prompt_group.max_members = width;
            cfg.prior = {20.0, 0.1, 0.0, 0.0};
            cfg.max_draft = 2U;
            cfg.lane_speculation.enabled = true;
            cfg.lane_speculation.max_live = width;
            cfg.lane_speculation.max_rows = cfg.max_draft + 1U;
            cfg.lane_speculation.select_by_live = true;
            cfg.lane_speculation.batch_verify = true;
            cfg.price_mixed_rows = true;
            cfg.adaptive_draft_depth = true;
            cfg.deterministic_mixed_rounds = deterministic;
            CohortDecoder decoder(backend, cfg);
            backend.decoder = &decoder;
            decoder.set_fake_clock(1e-6);
            for (std::uint32_t lane = 0; lane < width; ++lane) decoder.submit({lane, {lane + 1U}, 128U, {}});
            decoder.run();
            auto results = decoder.take_finished();
            check(results.size() == width && backend.max_groups == width, "mixed determinism reaches the requested width");
            check(backend.full_width_mixed_passes > 0U, "mixed determinism exercises drafted passes at the requested width");
            std::vector<std::vector<std::uint32_t>> ids(width);
            for (auto& result : results) {
                check(result.error.empty() && result.ids.size() == 128U, "mixed determinism finishes each request");
                ids.at(result.id) = std::move(result.ids);
            }
            return std::pair{std::move(backend.shapes), std::move(ids)};
        };

        const auto cheap = run(false, 0.0);
        const auto expensive = run(false, 300.0);
        check(cheap.first != expensive.first && cheap.second != expensive.second,
              "clock-priced mixed passes can change both verify geometry and IDs");
        check(run(true, 0.0) == run(true, 300.0), "deterministic mixed rounds repeat the verify geometry and every ID");
        const auto fixed_cheap = run(false, 0.0, true);
        const auto fixed_expensive = run(false, 300.0, true);
        check(fixed_cheap.first != fixed_expensive.first && fixed_cheap.second == fixed_expensive.second &&
                  fixed_cheap.second == run(true, 0.0, true).second,
              "both policies preserve complete IDs with batch-invariant target picks");
    }
}

std::array<std::uint64_t, 2> run_proposal_depth(std::uint32_t lanes, bool dynamic) {
    const auto budget = 2U * lanes + 4U;
    const bool unified = unified_token_budget_enabled();
    ProposalDepthFixture backend(lanes, unified && dynamic_draft_depth_enabled(dynamic) ? budget : 0U);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.burst_admission = true;
    cfg.prompt_group.max_members = lanes;
    cfg.dynamic_draft_depth = dynamic;
    cfg.round_class_price = false;  // the control drafts to the structural room (the pre-draft pricing under test is dynamic K)
    cfg.learn_cost = false;
    cfg.accept_prior = 0.9;
    cfg.prior = {32.0, 1.0, 0.0, 0.0};
    cfg.round_arms.enabled = false;
    cfg.verify_first_device_draft = lanes == 64U;
    cfg.max_num_batched_tokens = budget;
    CohortDecoder decoder(backend, cfg);
    std::vector<CohortRequest> requests;
    for (std::uint32_t i = 0; i < backend.lanes(); ++i) {
        const auto first = i < lanes / 2U ? i + 1U : i + 97U;
        requests.push_back({i, {first}, 128U, {}});
        decoder.submit(requests.back());
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == requests.size(), "dynamic K completes each request");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(requests.at(result.id), 97U), "dynamic K preserves greedy IDs");
    check(backend.max_groups == lanes, "dynamic K reached " + std::to_string(lanes) + " decoding lanes");
    check(backend.max_total <= (unified ? budget : backend.rows_per_round()), "dynamic K stays within the active verify budget");
    return backend.proposed;
}

void test_decode_regime_draft_cap() {
    struct RegimeBackend final : ProposalDepthFixture {
        RegimeBackend(std::uint32_t width, bool scale_drafts) : ProposalDepthFixture(width, 0U), scaled(scale_drafts) {}
        std::uint32_t draft_cap_by_width(std::span<const std::uint32_t> active,
                                         std::uint32_t incumbent) const override {
            return scaled && active.size() > 16U ? 3U : incumbent;
        }
        std::uint32_t bind_decode_round(std::span<const std::uint32_t> active, std::uint32_t offered,
                                        std::uint32_t /*spare*/) override {
            round_width = active.size();
            widest = std::max(widest, round_width);
            if (round_width == lanes()) full_width_offer = std::max(full_width_offer, offered);
            return active.size() > 8U && !(scaled && active.size() > 16U) ? 0U : offered;
        }
        void propose_round(std::span<const CohortProposal> proposals) override {
            if (round_width == lanes()) full_width_proposals += proposals.size();
            ProposalDepthFixture::propose_round(proposals);
        }
        void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) override {
            if (groups.size() > 8U && !(scaled && groups.size() > 16U))
                check(tokens.size() == groups.size(), "a target-only regime offers one row per lane");
            ProposalDepthFixture::verify(groups, tokens, top);
        }
        std::size_t round_width = 0U, widest = 0U, full_width_proposals = 0U;
        std::uint32_t full_width_offer = 0U;
        bool scaled;
    };
    for (const auto& [width, scaled] : std::array{std::pair{8U, false}, std::pair{9U, false}, std::pair{16U, false},
            std::pair{17U, false}, std::pair{64U, false}, std::pair{17U, true}, std::pair{64U, true}}) {
        RegimeBackend backend(width, scaled);
        CohortConfig cfg;
        cfg.burst_admission = true;
        cfg.prompt_group.max_members = width;
        cfg.context_draft = false;
        cfg.learn_cost = false;
        cfg.round_arms.enabled = false;
        cfg.max_draft = 2U;
        if (scaled) cfg.max_draft_by_live.assign(width, 1U);
        cfg.verify_first_device_draft = true;
        cfg.prior = {32.0, 0.1, 0.0, 0.0};
        CohortDecoder decoder(backend, cfg);
        std::vector<CohortRequest> requests;
        for (std::uint32_t i = 0; i < width; ++i) {
            requests.push_back({i, {i + 1U}, 24U, {}});
            decoder.submit(requests.back());
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == width && backend.max_groups == width && backend.widest == width,
              "target-only or speculative rounds see the full decode cohort");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(requests.at(result.id), 97U),
                  "the per-round draft cap preserves every request's greedy IDs");
        check((backend.full_width_proposals != 0U) == (width == 8U || scaled), "regime controls full-width proposals");
        if (scaled) check(backend.full_width_offer == 2U, "the width cap raises the offer within the configured maximum");
    }
}

void test_proposal_depth() {
    for (const auto width : {8U, 64U}) {
        const auto control = run_proposal_depth(width, false);
        const auto dynamic = run_proposal_depth(width, true);
        if (dynamic_draft_depth_enabled(true) && !dynamic_draft_depth_enabled(false))
            check(dynamic[0] != 0U && dynamic[1] < control[1] / 2U, "dynamic K saves proposals on rejecting requests");
    }

    // At C64 a short budget goes to accepting lanes. A periodic probe reaches
    // a rejecting lane even when its estimate would otherwise keep it plain.
    std::array<double, 7> tried, accepted, rejected{};
    tried.fill(16.0);
    accepted.fill(16.0);
    std::array<ProposalDepthLane, 64> lanes;
    std::array<std::uint32_t, 64> rooms;
    rooms.fill(7U);
    for (std::size_t i = 0; i < lanes.size(); ++i)
        lanes[i] = {tried, i < 32U ? std::span<const double>(accepted) : std::span<const double>(rejected)};
    ProposalDepthPlanner planner;
    planner.plan(rooms, lanes, 64U, 32U, CycleCost{32.0, 1.0}, 0.8, 2.0);
    check(rooms[0] > rooms[32] && rooms[32] == 1U && rooms[33] == 0U, "content-aware grants and bounded probe at C64");
    check(std::accumulate(rooms.begin(), rooms.end(), 0U) <= 64U, "C64 proposal budget includes the probe");
    observe_proposal_depth(tried.front(), rejected.front(), true, true);
    check(tried.front() == 2.0 && rejected.front() == 1.0, "a successful probe discounts stale rejection history");
    const std::array<double, 1> cold{};
    lanes.fill({cold, cold});
    rooms.fill(7U);
    planner.plan(rooms, lanes, 64U, 0U, CycleCost{1.0, 100.0}, 0.8, 2.0);
    check(std::ranges::all_of(rooms, [](auto room) { return room == 1U; }), "cold lanes sample one draft within the budget");
    check(padded_verify_width(33U, 64U) == 48U && padded_verify_width(49U, 64U) == 64U &&
          padded_verify_width(96U, 512U) == 96U && padded_verify_width(97U, 512U) == 128U &&
          padded_verify_width(129U, 512U) == 192U && padded_verify_width(193U, 512U) == 256U &&
          padded_verify_width(320U, 512U) == 384U && padded_verify_width(385U, 512U) == 512U &&
          padded_verify_width(513U, 1024U) == 768U && padded_verify_width(769U, 1024U) == 1024U,
          "mixed verify rounds choose the smallest fitting class from live rows");
    check(padded_verify_width(0U, 64U) == 0U && padded_verify_width(42U, 32U) == 0U &&
          padded_verify_width(1025U, 2048U) == 0U, "mixed verify rejects empty or oversized rounds");
    check(padded_verify_width(42U, 45U) == 42U && padded_verify_width(129U, 160U) == 129U,
          "mixed verify can replay live rows at a capacity between classes");
}

void test_resident_width_prices() {
    const std::array<std::uint32_t, 3> supported{1U, 3U, 7U};
    strix::spec::RoundDepth prices(supported);
    check(prices.choose(true).depth == 0U, "resident width measures plain first");
    prices.observe(0U, 0.0, 10.0);
    check(prices.choose(true, 1.0, 1U).depth == 1U, "resident width probes only an admitted window");
    prices.observe(1U, 0.8, 14.0);
    check(prices.choose(true).depth == 3U, "resident width probes physical width four after two");
    prices.observe(3U, 1.9, 18.0);
    prices.observe(7U, 2.4, 30.0);
    check(prices.choose(false).depth == 3U, "resident width maximizes tokens per measured cycle wall");
    check(prices.choose(false, 1.0, 2U).depth == 1U, "resident width clips to replayable rows");

    strix::spec::RoundDepth rejecting(supported);
    rejecting.observe(0U, 0.0, 10.0);
    for (const auto depth : supported) rejecting.observe(depth, 0.0, 12.0);
    check(rejecting.choose(false).depth == 0U, "resident width returns to plain on sustained rejection");
}

class ResidentRoundFixture : public ProposalDepthFixture {
public:
    ResidentRoundFixture(std::uint32_t lanes, std::uint32_t budget, bool enabled)
        : ProposalDepthFixture(lanes, budget), budget_(budget), enabled_(enabled) {}

    bool reserve_resident_round(std::span<CohortProposal> lanes, std::size_t stop_ids) override {
        check(stop_ids <= 1U, "resident scheduler accounts for the stop table");
        if (!enabled_ || forwards < 2U || forwards % 3U == 0U) return false;
        for (auto& lane : lanes) {
            check(lane.room != 0U && lane.position == ctx_.at(lane.lane).size(), "resident offer uses a committed lease");
            lane.room = resident_proposal_depth(lane.room, 1U + lane.lane % 2U);
        }
        ++reserves;
        reserved_ = true;
        return true;
    }

    void propose_round(std::span<const CohortProposal> lanes) override {
        check(!reserved_, "resident round bypasses batched host proposals");
        ++foreground_rounds;
        ProposalDepthFixture::propose_round(lanes);
    }

    void propose(const CohortProposal& lane, std::vector<std::uint32_t>& ids, std::vector<double>& probability) override {
        check(!reserved_, "resident round bypasses per-lane host proposal readback");
        ProposalDepthFixture::propose(lane, ids, probability);
    }

    void verify_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
        check(reserved_, "resident target consumes the active reservation");
        if (budget_ != 0U) check(tokens.size() <= budget_, "resident target receives at most the configured token budget");
        reserved_ = false;
        std::vector<std::uint32_t> device(tokens.begin(), tokens.end());
        std::size_t offset = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& group = groups[i];
            auto ctx = ctx_.at(group.lane);
            ctx.push_back(tokens[offset]);
            const bool stale = stale_offers == 0U && group.rows > 1U;
            usable[i] = stale ? 1U : group.rows;
            if (stale) ++stale_offers;
            resident_rows += usable[i] - 1U;
            for (std::uint32_t row = 1U; row < usable[i]; ++row) {
                check(tokens[offset + row] == tokens[offset], "only anchors and shape cross the planner boundary");
                device[offset + row] = next_id(ctx, vocab_);
                ctx.push_back(device[offset + row]);
            }
            offset += group.rows;
        }
        verify(groups, device, top);
        offset = 0U;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            keep[i] = greedy_window_keep(std::span(device).subspan(offset, usable[i]),
                                         top.subspan(offset, usable[i]), stops[i]);
            offset += groups[i].rows;
        }
    }

    unsigned reserves = 0U, stale_offers = 0U, resident_rows = 0U, foreground_rounds = 0U;

private:
    std::uint32_t budget_;
    bool enabled_;
    bool reserved_ = false;
};

void test_resident_round_inputs() {
    const std::array rooms{0U, 3U, 1U};
    check(resident_round_fits(rooms, 7U) && !resident_round_fits(rooms, 6U) &&
          !resident_round_fits(rooms, 2U), "resident geometry reserves anchors before proposal rows");
    namespace spec = strix::spec;
    const spec::RoundFrontier ready{9U, 32U, 4U, 7U, true}, wanted{9U, 32U, 4U, 3U, true};
    check(spec::matches_round_draft(ready, wanted, 3U) && !spec::matches_round_draft(ready, wanted, 4U),
          "resident proposals can shrink without changing the submitted width");
    check(!spec::matches_round_draft({8U, 32U, 4U, 7U, true}, wanted, 3U) &&
          !spec::matches_round_draft({9U, 31U, 4U, 7U, true}, wanted, 3U) &&
          !spec::matches_round_draft({9U, 32U, 5U, 7U, true}, wanted, 3U) &&
          !spec::matches_round_draft({9U, 32U, 4U, 7U, false}, wanted, 3U),
          "resident proposals reject changed leases, changed frontiers and unavailable picks");

    const bool unified = unified_token_budget_enabled();
    struct Mode {
        std::uint32_t lanes;
        bool resident, lookup, observe_lookup;
    };
    for (const auto mode : {Mode{8U, false, false, false}, Mode{8U, true, false, false},
                            Mode{8U, true, true, false}, Mode{8U, true, true, true}, Mode{64U, true, true, true}}) {
        const auto budget = 2U * mode.lanes + 4U;
        ResidentRoundFixture backend(mode.lanes, unified ? budget : 0U, mode.resident);
        CohortConfig cfg;
        cfg.context_draft = mode.lookup;
        cfg.resident_drafts_with_lookup = mode.observe_lookup;
        cfg.device_greedy_prefix = true;
        cfg.burst_admission = true;
        cfg.prompt_group.max_members = backend.lanes();
        cfg.dynamic_draft_depth = true;
        cfg.learn_cost = false;
        cfg.accept_prior = 0.9;
        cfg.prior = {32.0, 1.0, 0.0, 0.0};
        cfg.max_num_batched_tokens = budget;
        std::vector<CohortRequest> requests;
        CohortDecoder decoder(backend, cfg);
        for (std::uint32_t i = 0; i < backend.lanes(); ++i) {
            requests.push_back({i, {i + 1U}, 40U + i, {}});
            if (i == 0U) requests.back().stop.push_back(solo(requests.back(), 97U)[7]);
            decoder.submit(requests.back());
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == requests.size(), "resident greedy fixture completes all requests");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(requests.at(result.id), 97U),
                  "resident greedy inputs preserve target IDs, including stopped and unavailable offers");
        check(backend.max_total <= (unified ? cfg.max_num_batched_tokens : backend.rows_per_round()),
              "resident windows fit the active verify budget");
        check(backend.max_groups == mode.lanes, "resident fixture reaches the requested live width");
        const bool can_observe_lookup = mode.observe_lookup &&
            strix::envcfg::flag("STRIX_SERVE_RESIDENT_DRAFT_OVER_LOOKUP", true, strix::EnvFlagMatch::exact);
        if (mode.resident && resident_round_inputs_enabled() && dynamic_draft_depth_enabled() &&
            (!mode.lookup || can_observe_lookup))
            check(backend.reserves != 0U && backend.resident_rows != 0U && backend.stale_offers != 0U,
                  "resident fixture exercises verified and unavailable offers");
        else check(backend.reserves == 0U, "unbound or disabled resident inputs use foreground proposals");
        check(backend.foreground_rounds != 0U, "declined resident reservations still run foreground proposals");
    }
}

// A backend that owns a single-request cycle (CohortBackend::native_cycle): the decoder runs a lone greedy lane
// through it on the default (cohort) route, with the anchor and frontier it holds, and never with two live lanes or
// for a sampled lane. Ids equal the serial reference on every arm; off = the cohort pass.
class NativeCycleFixture final : public FakeBackend {
public:
    explicit NativeCycleFixture(bool on) : FakeBackend(2U, 8U, 23U), on_(on) {}
    [[nodiscard]] std::uint32_t max_window(std::uint32_t) const override { return 4U; }
    [[nodiscard]] bool native_cycle_available(std::uint32_t lane) const override {
        return on_ && lane < lanes_ && !ctx_[lane].empty();
    }
    NativeCycle native_cycle(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position, std::uint32_t room,
                             std::span<const std::uint32_t> stops, std::vector<std::uint32_t>& out) override {
        check(on_ && room >= 1U, "native cycle only when offered, with room");
        std::uint32_t live = 0U;
        for (const auto& c : ctx_) live += c.empty() ? 0U : 1U;
        check(live == 1U, "native cycle only for a lone live lane");
        auto& ctx = ctx_.at(lane);
        check(ctx.size() == position, "native cycle consumes the committed frontier");
        // A cycle wider than the cohort owner (wide copy): up to 6 rows, bounded only by the room.
        const auto width = std::min(room, 6U);
        max_width = std::max(max_width, width);
        out.clear();
        auto pending = anchor;
        for (std::uint32_t i = 0; i < width; ++i) {
            ctx.push_back(pending);
            pending = next_id(ctx, vocab_);
            out.push_back(pending);
            if (std::ranges::find(stops, pending) != stops.end()) break;
        }
        ++cycles;
        NativeCycle record;
        record.proposed = width - 1U;
        record.accepted = static_cast<std::uint32_t>(out.size()) - 1U;
        record.rows = width;
        return record;
    }
    std::uint32_t cycles = 0U, max_width = 0U;

private:
    bool on_;
};

void test_native_cycle_lone_lane() {
    CohortConfig cfg;  // decode_route = cohort: the own cycle does not depend on the native route
    cfg.context_draft = false;
    CohortRequest request;
    request.id = 1U;
    request.prompt = {1U, 3U, 4U, 5U};
    request.max_tokens = 29U;
    const auto reference = solo(request, 23U);
    {
        NativeCycleFixture backend(true);
        CohortDecoder decoder(backend, cfg);
        decoder.submit(request);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1U && results.front().error.empty() && results.front().ids == reference,
              "native cycle: a lone greedy lane keeps the serial ids");
        check(backend.cycles > 0U && results.front().native_steps == backend.cycles && backend.max_width > 4U,
              "native cycle: the lone lane runs the backend's own cycle, wider than its cohort window");
    }
    {
        NativeCycleFixture backend(true);
        CohortDecoder decoder(backend, cfg);
        auto second = request;
        second.id = 2U;
        second.prompt = {2U, 7U, 9U};
        second.max_tokens = 17U;
        decoder.submit(request);
        decoder.submit(second);
        decoder.run();
        auto results = decoder.take_finished();
        std::ranges::sort(results, {}, &CohortResult::id);
        check(results.size() == 2U && results[0].error.empty() && results[1].error.empty() &&
              results[0].ids == reference && results[1].ids == solo(second, 23U),
              "native cycle: two live lanes keep the serial ids");
        check(backend.forwards > 0U, "native cycle: two live lanes run the cohort pass");
    }
    {
        NativeCycleFixture backend(true);
        CohortDecoder decoder(backend, cfg);
        auto sampled = request;
        sampled.sampling.temperature = 0.6F;
        decoder.submit(sampled);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1U && backend.cycles == 0U, "native cycle: a sampled lane keeps the cohort pass");
    }
    {
        NativeCycleFixture backend(false);
        CohortDecoder decoder(backend, cfg);
        decoder.submit(request);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1U && results.front().error.empty() && results.front().ids == reference &&
              backend.cycles == 0U && results.front().native_steps == 0U && backend.forwards > 0U,
              "native cycle off: the cohort pass, same ids");
    }
}

void test_sampled_resident_lane() {
    ResidentLaneFixture backend;
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.lane_speculation.enabled = true;
    cfg.lane_speculation.max_live = 1U;
    cfg.lane_speculation.max_rows = 8U;
    CohortDecoder decoder(backend, cfg);
    CohortRequest request;
    request.id = 1U;
    request.prompt = {1U, 3U, 4U, 5U};
    request.max_tokens = 13U;
    request.sampling.temperature = 0.6F;
    decoder.submit(request);
    decoder.run();
    auto results = decoder.take_finished();
    check(results.size() == 1U && results.front().error.empty() && results.front().ids == solo(request, 23U),
          "resident sampled lane preserves model IDs across multi-row and tail steps");
    check(backend.native_passes > 0U && backend.forwards > 0U && results.size() == 1U &&
          results.front().drafted > 0U && results.front().lane_speculation.find("resident") != std::string::npos,
          "resident sampled lane reports actual drafts");
    ResidentLaneFixture off;
    cfg.sampled_drafts = false;
    CohortDecoder plain(off, cfg);
    plain.submit(request);
    plain.run();
    const auto control = plain.take_finished();
    check(control.size() == 1U && control.front().error.empty() && control.front().ids == solo(request, 23U) &&
          control.front().drafted == 0U && off.native_passes == 0U,
          "the sampled draft off switch also covers the resident owner");
    backend.fail = true;
    ++request.id;
    decoder.submit(request);
    decoder.run();
    results = decoder.take_finished();
    check(results.size() == 1U && !results.front().error.empty() && results.front().ids.empty() && backend.releases == 2U,
          "failed resident window retires only its request");
}

void test_named_block_lane() {
    CohortRequest request{1U, {1U, 3U, 4U, 5U}, 12U, {}};
    request.stop.push_back(solo(request, 23U)[8]);
    const auto expected = solo(request, 23U);
    for (const bool decline : {false, true}) {
        ResidentLaneFixture backend;
        backend.greedy = true;
        backend.decline = decline;
        CohortConfig config;
        config.context_draft = true;
        config.lane_speculation.enabled = true;
        config.lane_speculation.model_only = true;
        config.exact_schedule = true;
        CohortDecoder decoder(backend, config);
        decoder.submit(request);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1U && results.front().error.empty() && results.front().ids == expected &&
              expected.back() == request.stop.front(), "named block preserves greedy IDs and stop across fallback");
        check(backend.native_attempts > 0U && backend.chain_probes == 0U,
              "named block never starts a foreground lookup probe");
        check(decline ? backend.native_passes == 0U && backend.max_total == 1U : backend.native_passes > 0U,
              "a declined resident transaction leaves one ordinary target row");
    }
}

class SampledWindowFixture final : public FakeBackend {
public:
    explicit SampledWindowFixture(bool batch, bool resident = false, std::uint32_t lanes = 3U,
                                  std::uint32_t rows = 24U)
        : FakeBackend(lanes, rows, 23U), batch_(batch), resident_(resident) {}
    [[nodiscard]] bool supports_final_logits() const override { return true; }
    [[nodiscard]] bool reads_window_rows() const override { return true; }
    [[nodiscard]] bool samples_on_device() const override { return device_rows; }
    [[nodiscard]] bool samples_windows_in_round() const override { return batch_; }
    [[nodiscard]] bool samples_rejection_windows() const override { return rejection_windows; }
    [[nodiscard]] bool device_drafts() const override { return true; }
    [[nodiscard]] std::uint32_t max_window(std::uint32_t) const override { return 8U; }
    [[nodiscard]] PrefillGroupCapacity prompt_group_capacity() const override {
        return group_prompts ? PrefillGroupCapacity{.members = lanes_, .rows = rows_}
                             : CohortBackend::prompt_group_capacity();
    }

    [[nodiscard]] bool supports_resident_sampled() const override { return resident_; }
    [[nodiscard]] bool proposes_in_round() const override { return resident_; }
    [[nodiscard]] std::uint32_t max_batch_verify_rows() const override { return resident_ ? rows_ : 0U; }

    bool reserve_resident_round(std::span<CohortProposal> lanes, std::size_t) override {
        check(resident_ && !lanes.empty(), "sampled fixture receives a resident grant");
        offers_.assign(lanes.begin(), lanes.end());
        return true;
    }

    void verify_resident_sampled(std::span<const CohortGroup> groups, std::span<std::uint32_t> tokens,
                                std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>>,
                                std::span<std::uint32_t> usable) override {
        ++resident_passes;
        std::size_t offset = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto group = groups[i];
            const auto offer = std::ranges::find(offers_, group.lane, &CohortProposal::lane);
            usable[i] = 1U;
            if (group.rows > 1U && group.lane == 2U) {
                ++unavailable;
            } else if (group.rows > 1U && offer != offers_.end()) {
                std::vector<std::uint32_t> ids;
                std::vector<double> probabilities;
                propose(*offer, ids, probabilities);
                const auto count = group.rows - 1U;
                check(ids.size() >= count, "resident fixture respects the grant");
                std::ranges::copy(std::span(ids).first(count), tokens.subspan(offset + 1U).begin());
                usable[i] += count;
                resident_rows += count;
            }
            offset += group.rows;
        }
        offers_.clear();
        verify(groups, tokens, top);
    }

    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, strix::TokenSampler& sampler,
                             std::uint64_t position) override {
        ++row_reads;
        return sampler.decide(scores(lane, row), position, nullptr).token;
    }
    std::uint32_t sample_final(std::uint32_t lane, strix::TokenSampler& sampler, std::uint64_t position) override {
        return sample_row(lane, 0U, sampler, position);
    }

    void propose(const CohortProposal& p, std::vector<std::uint32_t>& ids, std::vector<double>& prob) override {
        auto ctx = ctx_.at(p.lane);
        ctx.push_back(p.pending);
        for (std::uint32_t row = 0; row < p.room; ++row) {
            auto id = next_id(ctx, vocab_);
            if ((ctx.size() + p.lane) % 4U == 0U) id = (id + 1U) % vocab_;
            ids.push_back(id);
            prob.push_back(0.9);
            ctx.push_back(id);
        }
    }

    std::span<const float> read_final_logits(std::uint32_t lane) override {
        return read_row_logits(lane, 0U);
    }
    std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t row) override {
        ++row_reads;
        return scores(lane, row);
    }

    void sample_windows(std::span<CohortSampleWindow> windows) override {
        max_sample_lanes = std::max(max_sample_lanes, windows.size());
        std::size_t submission_rows = 0;
        for (auto& sample : windows) {
            if (sample.lane == 2U) continue;  // leave a window on the reference path
            const auto rows = sample.drafts.size() + 1U;
            if (submission_rows + rows > strix::spec::sampled_window_batch_max_rows) {
                ++overflow_windows;
                continue;
            }
            submission_rows += rows;
            for (std::uint32_t row = 0; row <= sample.drafts.size(); ++row) {
                const bool has_draft = row < sample.drafts.size();
                const auto draft = has_draft ? sample.drafts[row] : 0U;
                const auto position = sample.position + row;
                const double mass = 1.0;
                const strix::TokenDraft point{position, draft,
                    strix::make_token_distribution_from_probabilities(std::span(&draft, 1U), std::span(&mass, 1U)), {}};
                const bool reject = !sample.sampler->coupled();
                const auto decision = sample.sampler->decide_uncounted(scores(sample.lane, row), position,
                    reject && has_draft ? &point : nullptr);
                const bool accepted = has_draft && (reject ? decision.accepted : decision.token == draft);
                const bool stop = std::ranges::find(sample.stop, decision.token) != sample.stop.end();
                if (accepted && !stop) continue;
                sample.result = {row + 1U, decision};
                if (has_draft && !accepted) ++rejections;
                break;
            }
        }
    }

    bool device_rows = false, group_prompts = false, rejection_windows = false;
    std::size_t max_sample_lanes = 0, row_reads = 0, rejections = 0;
    std::size_t overflow_windows = 0;
    std::size_t resident_passes = 0, resident_rows = 0, unavailable = 0;

private:
    std::span<const float> scores(std::uint32_t lane, std::uint32_t row) {
        const auto w = std::ranges::find_if(window_, [&](const auto& entry) { return entry.first == lane; });
        if (w == window_.end() || row >= w->second.size()) throw std::logic_error("fixture missing window score row");
        auto ctx = ctx_.at(lane);
        ctx.insert(ctx.end(), w->second.begin(), w->second.begin() + row + 1U);
        logits_.fill(-100.0F);
        logits_[next_id(ctx, vocab_)] = 0.0F;
        return logits_;
    }

    bool batch_;
    bool resident_;
    std::vector<CohortProposal> offers_;
    std::array<float, 23U> logits_{};
};

void test_batched_sampled_windows() {
    SampledWindowFixture device(true), reference(false);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.max_draft = 5U;
    cfg.verify_first_device_draft = true;
    CohortDecoder on(device, cfg), off(reference, cfg);
    // The planner prices draft windows from elapsed time. Give both arms
    // the same clock when comparing their exact draft and acceptance counts.
    on.set_fake_clock(1.0);
    off.set_fake_clock(1.0);
    for (std::uint32_t lane = 0; lane < 3U; ++lane) {
        CohortRequest request;
        request.id = 7U + lane;
        request.prompt = {1U, 2U, 7U, lane + 1U};
        request.max_tokens = 13U;
        request.sampling.temperature = 0.6F;
        request.sampling.seed = 123U + lane;
        request.sampler_options.acceptance = lane == 1U ? strix::SampledAcceptance::rejection
                                                        : strix::SampledAcceptance::coupled;
        if (lane == 1U) {
            const auto greedy = solo(request, 23U);
            request.stop = {greedy[4]};
        }
        on.submit(request);
        off.submit(request);
    }
    on.run();
    off.run();
    auto batched = on.take_finished();
    auto solo_rows = off.take_finished();
    std::ranges::sort(batched, {}, &CohortResult::id);
    std::ranges::sort(solo_rows, {}, &CohortResult::id);
    check(batched.size() == 3U && batched.size() == solo_rows.size(), "all sampled windows finish");
    for (std::size_t i = 0; i < std::min(batched.size(), solo_rows.size()); ++i) {
        const auto& a = batched[i];
        const auto& b = solo_rows[i];
        check(a.error.empty() && b.error.empty() && a.ids == b.ids && a.finish == b.finish && a.accepted == b.accepted &&
              a.drafted == b.drafted && a.sampling_receipt == b.sampling_receipt, "sampled prefix, stop and counters match");
    }
    check(device.max_sample_lanes > 1U && device.row_reads > 0U && device.row_reads < reference.row_reads &&
          device.rejections > 0U, "batch has concurrent windows, a rejection and a reference fallback");
}

void test_wide_nonresident_sampled_windows() {
    constexpr std::uint32_t lanes = 128U, rows = 768U;
    SampledWindowFixture device(true, false, lanes, rows), reference(false, false, lanes, rows);
    device.device_rows = reference.device_rows = true;
    device.group_prompts = reference.group_prompts = true;
    CohortConfig cfg;
    cfg.max_num_seqs = lanes;
    cfg.max_num_batched_tokens = rows;
    cfg.prompt_group.max_members = lanes;
    cfg.prompt_group.max_rows = rows;
    cfg.prompt_slice = rows;
    cfg.context_draft = false;
    cfg.max_draft = 5U;
    cfg.verify_first_device_draft = true;
    cfg.prior = {1000.0, 0.01, 0.0, 0.0};
    cfg.learn_cost = false;
    cfg.round_arms.enabled = false;
    CohortDecoder on(device, cfg), off(reference, cfg);
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        CohortRequest request;
        request.id = lane;
        request.prompt = {1U, 2U, 7U, lane % 23U};
        request.max_tokens = 13U;
        request.sampling.temperature = 0.6F;
        request.sampling.seed = 123U + lane;
        request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
        on.submit(request);
        off.submit(request);
    }
    on.run();
    off.run();
    auto batched = on.take_finished();
    auto solo_rows = off.take_finished();
    std::ranges::sort(batched, {}, &CohortResult::id);
    std::ranges::sort(solo_rows, {}, &CohortResult::id);
    check(batched.size() == lanes && batched.size() == solo_rows.size(), "wide sampled windows all finish");
    for (std::size_t i = 0; i < std::min(batched.size(), solo_rows.size()); ++i) {
        const auto& a = batched[i];
        const auto& b = solo_rows[i];
        check(a.error.empty() && b.error.empty() && a.ids == b.ids && a.accepted == b.accepted &&
              a.drafted == b.drafted && a.sampling_receipt == b.sampling_receipt,
              "wide non-resident sampling preserves IDs, accepted prefixes and counters");
    }
    const bool wide = strix::envcfg::flag("STRIX_SERVE_BATCH_SAMPLED_WINDOWS_WIDE", false,
                                          strix::EnvFlagMatch::exact);
    check(device.max_total > strix::spec::sampled_window_batch_max_rows && device.resident_passes == 0U,
          "wide test scores over one sampler submission in a non-resident verify");
    check((device.overflow_windows == 0U) == wide,
          "bounded window submissions avoid overflow fallback only with wide batching enabled");
    std::cout << "wide sampled windows rows " << device.max_total << " overflow " << device.overflow_windows << '\n';
}

void test_sampled_resident_round() {
    SampledWindowFixture backend(true, true);
    CohortConfig cfg;
    cfg.context_draft = true;
    cfg.device_greedy_prefix = true;
    cfg.burst_admission = true;
    cfg.prompt_group.max_members = backend.lanes();
    cfg.dynamic_draft_depth = true;
    cfg.learn_cost = false;
    cfg.accept_prior = 0.9;
    cfg.prior = {32.0, 1.0, 0.0, 0.0};
    cfg.max_num_batched_tokens = 20U;
    CohortDecoder decoder(backend, cfg);
    std::vector<CohortRequest> jobs;
    for (std::uint32_t lane = 0U; lane < backend.lanes(); ++lane) {
        jobs.push_back({lane, {1U, lane + 1U}, 32U, {}});
        auto& request = jobs.back();
        request.sampling.temperature = lane == 1U ? 0.0F : 0.6F;
        request.sampling.seed = 123U + lane;
        request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
        if (lane == 0U) request.stop = {solo(request, 23U)[7]};
        decoder.submit(request);
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == jobs.size(), "sampled resident fixture completes all requests");
    for (const auto& result : results) {
        check(result.error.empty(), "sampled resident request succeeds: " + result.error);
        check(result.ids == solo(jobs.at(result.id), 23U),
              "sampled resident input, stop, and anchor-only fallback preserve target IDs");
    }
    if (resident_round_inputs_enabled() && dynamic_draft_depth_enabled() &&
        strix::device_draft_sampling_enabled(jobs.front().sampling) &&
        strix::envcfg::flag("STRIX_SERVE_RESIDENT_SAMPLED_DRAFTS", true))
        check(backend.resident_passes > 0U && backend.resident_rows > 0U && backend.unavailable > 0U,
              "fixture stages sampled and greedy resident IDs and exercises an unavailable lane");
    else
        check(backend.resident_passes == 0U, "resident sample off switch uses foreground proposals");
}

// Coupled window admission (SampledWindowMode::coupled: the resident decoder default where one-row sampled turns
// already use the device CDF). Coupled sampled lanes draft in the resident round. A rejection lane keeps its one-row
// turns, so its seeded stream is the stream it has without any window. With rejection windows admitted too (the
// explicit opt-in), the same lane drafts.
void test_coupled_window_admission() {
    const auto job = [](std::uint32_t lane) {
        CohortRequest request{lane, {1U, lane + 1U}, 32U, {}};
        request.sampling.temperature = lane == 1U ? 0.0F : 0.6F;
        request.sampling.seed = 311U + lane;
        request.sampler_options.acceptance = lane == 3U ? strix::SampledAcceptance::rejection
                                                        : strix::SampledAcceptance::coupled;
        return request;
    };
    const auto run = [&](bool rejection_windows) {
        SampledWindowFixture backend(true, true, 4U);
        backend.device_rows = true;
        backend.rejection_windows = rejection_windows;
        CohortConfig cfg;
        cfg.context_draft = true;
        cfg.device_greedy_prefix = true;
        cfg.burst_admission = true;
        cfg.prompt_group.max_members = backend.lanes();
        cfg.dynamic_draft_depth = true;
        cfg.learn_cost = false;
        cfg.accept_prior = 0.9;
        cfg.prior = {32.0, 1.0, 0.0, 0.0};
        cfg.max_num_batched_tokens = 24U;
        CohortDecoder decoder(backend, cfg);
        for (std::uint32_t lane = 0U; lane < backend.lanes(); ++lane) decoder.submit(job(lane));
        decoder.run();
        std::map<std::uint64_t, CohortResult> results;
        for (auto& result : decoder.take_finished()) results[result.id] = std::move(result);
        return std::pair{std::move(results), backend.resident_rows};
    };
    const auto [coupled, coupled_rows] = run(false);
    const auto [all, all_rows] = run(true);
    check(coupled.size() == 4U && all.size() == 4U, "coupled window admission completes every request");
    for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
        const auto& result = coupled.at(lane);
        check(result.error.empty(), "coupled window request succeeds: " + result.error);
        check(result.ids == solo(job(lane), 23U),
              "coupled window admission keeps the one-row stream of lane " + std::to_string(lane));
    }
    check(coupled.at(3U).drafted == 0U, "a rejection lane holds one row under coupled window admission");
    check(all.at(3U).drafted != 0U, "the explicit window opt-in also drafts the rejection lane");
    if (resident_round_inputs_enabled() && dynamic_draft_depth_enabled() &&
        strix::device_draft_sampling_enabled(job(0U).sampling) &&
        strix::envcfg::flag("STRIX_SERVE_RESIDENT_SAMPLED_DRAFTS", true))
        check(coupled_rows != 0U && all_rows != 0U && coupled.at(0U).drafted != 0U,
              "coupled sampled lanes draft in the resident round beside a rejection lane");
}

std::vector<CohortRequest> requests(std::uint32_t count, std::uint32_t vocab) {
    std::vector<CohortRequest> out;
    for (std::uint32_t i = 0; i < count; ++i) {
        CohortRequest r;
        r.id = 100 + i;
        const std::uint32_t len = 3 + (i * 11U) % 40U;  // 3..42 tokens: several prompt slices for the long ones
        for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((i * 13U + k * 5U) % vocab);
        r.max_tokens = 20 + (i * 17U) % 50U;
        if (i % 3 == 2) r.stop = {(i * 7U) % vocab};
        out.push_back(r);
    }
    return out;
}

void run_identity(bool draft, std::uint32_t lanes, std::uint32_t rows, const char* name) {
    const std::uint32_t vocab = 23;
    FakeBackend be(lanes, rows, vocab);
    CohortConfig cfg;
    cfg.context_draft = draft;
    cfg.prompt_slice = 8;
    cfg.prior = {13.3, 0.113, 0.13, 0.0};
    CohortDecoder dec(be, cfg);
    const auto reqs = requests(9, vocab);
    // a staggered arrival: half now, the rest while the first ones decode (join at step boundaries)
    for (std::size_t i = 0; i < reqs.size() / 2; ++i) dec.submit(reqs[i]);
    for (int s = 0; s < 5; ++s) dec.step();
    for (std::size_t i = reqs.size() / 2; i < reqs.size(); ++i) dec.submit(reqs[i]);
    dec.run();
    auto res = dec.take_finished();
    check(res.size() == reqs.size(), std::string(name) + ": every request finished");
    std::map<std::uint64_t, const CohortResult*> by_id;
    for (const auto& r : res) by_id[r.id] = &r;
    std::uint64_t drafted = 0, accepted = 0, tokens = 0;
    for (const auto& q : reqs) {
        const auto it = by_id.find(q.id);
        if (it == by_id.end()) { check(false, std::string(name) + ": missing result"); continue; }
        check(it->second->error.empty(), std::string(name) + ": no error");
        check(it->second->ids == solo(q, vocab), std::string(name) + ": ids == solo for request " + std::to_string(q.id));
        drafted += it->second->drafted;
        accepted += it->second->accepted;
        tokens += it->second->ids.size();
    }
    check(dec.peak_live() <= std::min(lanes, rows), std::string(name) + ": live lanes within the backend");
    check(be.max_total <= rows, std::string(name) + ": rows within the forward cap");
    check(be.releases == reqs.size(), std::string(name) + ": every lane released (leave)");
    if (std::min(lanes, rows) >= 2) check(be.max_groups >= 2, std::string(name) + ": requests shared a forward");
    if (draft) {
        check(drafted > 0 && accepted > 0, std::string(name) + ": drafts verified and accepted");
        check(be.forwards < tokens, std::string(name) + ": fewer forwards than tokens with accepted drafts");
    } else {
        check(drafted == 0, std::string(name) + ": no drafts when off");
    }
    std::cout << name << ": tokens " << tokens << " forwards " << be.forwards << " drafted " << drafted << " accepted "
              << accepted << " peak_live " << dec.peak_live() << " max_rows " << be.max_total << '\n';
}

void test_admission_bytes() {
    const std::uint32_t vocab = 23;
    FakeBackend be(8, 32, vocab);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.position_bytes = 1000;
    cfg.lane_bytes = 5000;
    cfg.max_draft = 0;
    // a request reserves (prompt + max_tokens + 1) * 1000 + 5000; with prompt 10 and 30 tokens: 46,000 bytes
    cfg.memory_budget = 100000;  // two of them fit, a third waits
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> rs;
    for (std::uint32_t i = 0; i < 5; ++i) {
        CohortRequest r;
        r.id = i;
        for (std::uint32_t k = 0; k < 10; ++k) r.prompt.push_back((i + k) % vocab);
        r.max_tokens = 30;
        rs.push_back(r);
        dec.submit(r);
    }
    CohortRequest big;
    big.id = 99;
    big.prompt = {1, 2, 3};
    big.max_tokens = 200;  // 209,000 bytes > budget: refused, never runs
    dec.submit(big);
    dec.run();
    const auto res = dec.take_finished();
    check(dec.peak_live() == 2, "bytes: two requests at once");
    bool refused = false;
    for (const auto& r : res) {
        if (r.id == 99) refused = !r.error.empty() && r.ids.empty();
        else check(r.ids == solo(rs.at(r.id), vocab), "bytes: ids == solo");
    }
    check(refused, "bytes: oversized request refused");
    check(res.size() == 6, "bytes: all answered");
}

void test_zero_output_refusal() {
    // Zero output must be rejected before draft headroom arithmetic or any backend work.
    FakeBackend be(2, 8, 23);
    CohortConfig cfg;
    CohortDecoder dec(be, cfg);
    CohortRequest zero;
    zero.id = 42;
    zero.prompt = {1, 2, 3};
    zero.max_tokens = 0;
    dec.submit(zero);
    check(dec.idle(), "zero output: refused before lane admission");
    const auto rejected = dec.take_finished();
    check(rejected.size() == 1 && rejected[0].id == zero.id && !rejected[0].error.empty() &&
              rejected[0].ids.empty(), "zero output: explicit refusal, no emitted tokens");
    check(be.forwards == 0 && be.prefills == 0 && be.releases == 0,
          "zero output: no backend work or lane allocation");

    CohortRequest one = zero;
    one.id = 43;
    one.max_tokens = 1;
    dec.submit(one);
    dec.run();
    const auto answered = dec.take_finished();
    check(answered.size() == 1 && answered[0].error.empty() && answered[0].ids == solo(one, 23),
          "one output: exact identity with solo preserved");
    check(be.forwards == 1 && be.releases == 1, "one output: one decode and one release");
}

void test_short_first() {
    const std::uint32_t vocab = 23;
    FakeBackend be(4, 16, vocab);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 4;
    cfg.short_first_rows = 16;  // the 60-row prompt is in the long class: the 3-row one overtakes it
    CohortDecoder dec(be, cfg);
    dec.set_fake_clock(1.0);
    CohortRequest longp, shortp;
    longp.id = 1;
    for (std::uint32_t k = 0; k < 60; ++k) longp.prompt.push_back(k % vocab);
    longp.max_tokens = 4;
    shortp.id = 2;
    shortp.prompt = {5, 6, 7};
    shortp.max_tokens = 4;
    dec.submit(longp);  // older and long
    dec.submit(shortp);
    dec.run();
    double first_long = 0, first_short = 0;
    for (const auto& r : dec.take_finished()) (r.id == 1 ? first_long : first_short) = r.first_ms;
    check(first_short > 0 && first_short < first_long, "short-first: the short prompt's first token comes first");
}

// Odd and heterogeneous cohorts (C = 3, 4, 5, 7) served in prompt slices: one heavy prompt (scaled 32K: 400 rows)
// arrives first, then light ones (scaled 512: 12 rows, three 4-row slices each). The recording backend lists the
// lanes of every forward and every release, so finished lanes are seen leaving the very next forward.
class HeteroTraceBackend : public FakeBackend {
public:
    using FakeBackend::FakeBackend;
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        FakeBackend::verify(groups, tokens, top);
        std::vector<std::uint32_t> riding;
        for (const auto& g : groups) {
            riding.push_back(g.lane);
            check(!released.contains(g.lane), "hetero: a released lane rode a later forward (ghost row)");
        }
        forward_lanes.push_back(std::move(riding));
    }
    void release(std::uint32_t lane) override {
        FakeBackend::release(lane);
        released.insert(lane);
        forwards_at_release.push_back(forward_lanes.size());
    }
    std::vector<std::vector<std::uint32_t>> forward_lanes;
    std::vector<std::size_t> forwards_at_release;
    std::set<std::uint32_t> released;
};

struct HeteroOutcome {
    bool light_after_heavy = false;  // some light prompt's first id came after the heavy prompt's
    std::vector<CohortResult> results;
};

HeteroOutcome run_hetero(unsigned lights, OvertakeUnit unit) {
    const std::uint32_t vocab = 23;
    const unsigned lanes = lights + 1U;
    HeteroTraceBackend be(lanes, 16, vocab);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 4;
    cfg.short_first_rows = 16;  // light prompts are in the short class, the heavy one is not
    cfg.overtake_unit = unit;
    CohortDecoder dec(be, cfg);
    dec.set_fake_clock(1.0);
    std::vector<CohortRequest> requests;
    CohortRequest heavy;
    heavy.id = 100;
    for (std::uint32_t k = 0; k < 400; ++k) heavy.prompt.push_back(k % vocab);
    heavy.max_tokens = 12;
    requests.push_back(heavy);
    for (unsigned i = 1; i <= lights; ++i) {
        CohortRequest light;
        light.id = i;
        for (std::uint32_t k = 0; k < 12; ++k) light.prompt.push_back((k * 3U + i) % vocab);
        light.max_tokens = 2;
        requests.push_back(light);
    }
    for (const auto& r : requests) dec.submit(r);  // the heavy prompt is the oldest
    dec.run();
    HeteroOutcome out;
    out.results = dec.take_finished();
    const std::string tag = "hetero C=" + std::to_string(lanes) + ": ";
    check(out.results.size() == requests.size(), tag + "every request finished");
    double heavy_first = 0.0;
    for (const auto& r : out.results) {
        const auto it = std::ranges::find(requests, r.id, &CohortRequest::id);
        check(it != requests.end() && r.error.empty() && r.ids == solo(*it, vocab), tag + "ids == solo");
        if (r.id == heavy.id) heavy_first = r.first_ms;
    }
    for (const auto& r : out.results)
        if (r.id != heavy.id && r.first_ms > heavy_first) out.light_after_heavy = true;
    // Compaction: once the light lanes are released, every later forward carries the heavy lane alone (C -> 1).
    check(be.forwards_at_release.size() == lanes, tag + "one release per lane");
    if (be.forwards_at_release.size() == lanes) {
        const auto after_lights = be.forwards_at_release[lights - 1U];
        check(after_lights < be.forward_lanes.size(), tag + "the heavy lane decodes after the light lanes left");
        for (std::size_t f = after_lights; f < be.forward_lanes.size(); ++f)
            check(be.forward_lanes[f].size() == 1U, tag + "compacted to one lane after the light lanes finished");
    }
    for (const auto& lanes_of_forward : be.forward_lanes)
        check(lanes_of_forward.size() <= lanes, tag + "no forward wider than the live lanes");
    return out;
}

void test_hetero_odd_cohorts() {
    for (const unsigned lights : {2U, 3U, 4U, 6U}) {  // C = 3, 4, 5, 7
        const auto fixed = run_hetero(lights, OvertakeUnit::request);
        check(!fixed.light_after_heavy, "hetero: every light prompt's first id precedes the heavy prompt's");
        // Negative control: the incumbent step unit ages the heavy prompt after eight light slices. With more than
        // eight (C >= 4) a light prompt then waits behind the heavy prefill; with six (C = 3) both units agree.
        const auto incumbent = run_hetero(lights, OvertakeUnit::step);
        check(incumbent.light_after_heavy == (lights * 3U > kMaxQueueOvertakes),
              "hetero: the step unit parks a light prompt behind the heavy prefill exactly when slices pass the bound");
    }
}

// Cost fit at a steady cohort size: 8 lanes for most steps (rows 8..12 from drafting, some jitter) and a short tail of
// 7..1 lanes whose steps carry an overhead the linear model does not have. The three-term fit then gives a negative
// lane cost; clamping it to 0 kept lanes * |lane_ms| (~2 ms here, ~20 ms on the RTX t1 receipt) in the fixed cost. At
// the planned lane count the folded cost must predict the steady steps, and every term must be non-negative.
void test_cost_fit_steady_cohort() {
    const double fixed = 13.3, row = 0.113;
    CycleLedger::FitSums s;
    double steady_ms = 0.0, steady_rows = 0.0;
    auto add = [&](double r, double l, double y) {
        s.n += 1.0, s.r += r, s.l += l, s.rr += r * r, s.rl += r * l, s.ll += l * l;
        s.y += y, s.ry += r * y, s.ly += l * y, s.yy += y * y;
    };
    for (int i = 0; i < 120; ++i) {
        const double r = 8.0 + static_cast<double>(i % 5);
        const double y = fixed + row * r + ((i % 7 == 0) ? 0.4 : 0.0);
        add(r, 8.0, y);
        steady_ms += y / 120.0, steady_rows += r / 120.0;
    }
    for (int l = 7; l >= 1; --l) add(static_cast<double>(l), static_cast<double>(l), fixed + row * l + 1.5);
    const auto raw = CycleLedger::fit(s);
    check(raw.terms == 3 && raw.lane_ms < 0.0 && raw.fixed_ms > fixed + 1.5, "fixture: negative lane cost, inflated fixed");
    CohortConfig config;
    config.prior = {48.0, 7.5, 0.0, 0.113};
    const CycleCost c = CohortDecoder::fitted_cost(s, config, 8);
    check(c.lane_ms >= 0.0 && c.row_ms > 0.0 && c.fixed_ms != config.prior.fixed_ms, "fit used, terms non-negative");
    const double predicted = c.fixed_ms + c.row_ms * steady_rows;
    check(predicted > steady_ms - 0.1 && predicted < steady_ms + 0.1, "folded cost predicts the steady 8-lane steps");
    check(c.fixed_ms > fixed - 0.5 && c.fixed_ms < fixed + 0.5, "folded fixed cost near the true one");
    // Positive lane costs are kept as fitted; learn_cost off keeps the prior.
    CycleLedger::FitSums p;
    for (int i = 0; i < 40; ++i) {
        const double r = 4.0 + static_cast<double>(i % 6), l = 1.0 + static_cast<double>(i % 4);
        const double y = fixed + row * r + 0.13 * l;
        p.n += 1.0, p.r += r, p.l += l, p.rr += r * r, p.rl += r * l, p.ll += l * l;
        p.y += y, p.ry += r * y, p.ly += l * y, p.yy += y * y;
    }
    const CycleCost q = CohortDecoder::fitted_cost(p, config, 3);
    check(q.lane_ms > 0.12 && q.lane_ms < 0.14 && q.fixed_ms > fixed - 0.01 && q.fixed_ms < fixed + 0.01, "positive lane cost kept");
    CohortConfig no_learn = config;
    no_learn.learn_cost = false;
    check(CohortDecoder::fitted_cost(s, no_learn, 8).fixed_ms == config.prior.fixed_ms, "learn_cost off keeps the prior");
}

// Mixed traffic, nothing waiting (the cohort drains): prose lanes reject almost every draft, copy lanes accept most.
// The kept histogram stops buying the prose drafts and drain pacing stops the copy lanes once they are ahead of the
// prose lanes, so draft=on costs about the rows of draft=off and never more steps; a copy-only cohort keeps its drafts.
struct DrainRun {
    std::uint64_t forwards = 0, rows = 0, drafted = 0, prose_drafted = 0;
};

DrainRun run_drain(bool draft, std::uint32_t copy_lanes, std::uint32_t prose_lanes, bool outside = false) {
    const std::uint32_t vocab = 23, lanes = copy_lanes + prose_lanes;
    FakeBackend be(lanes, 32, vocab);
    CohortConfig cfg;
    cfg.context_draft = draft;
    cfg.prompt_slice = 64;
    cfg.prior = {13.3, 0.113, 0.13, 0.0};  // the RTX C8 decode prior; host timings would make the plan noisy
    cfg.learn_cost = false;
    CohortDecoder dec(be, cfg);
    dec.set_fake_clock(1e-6);  // Draft pricing still samples elapsed time with the prior frozen.
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < lanes; ++i) {
        CohortRequest r;
        r.id = 200 + i;
        const bool prose = i >= copy_lanes;
        if (prose) r.prompt.push_back(vocab + 1U);
        for (std::uint32_t k = 0; k < 20; ++k) r.prompt.push_back((i * 13U + k * 5U) % vocab);
        r.max_tokens = 120;
        reqs.push_back(r);
        dec.submit(r);
    }
    // outside: one request waits in the owner's queue at every step (step's external_queued)
    while (!dec.idle()) dec.step(outside ? 1U : 0U);
    DrainRun out;
    for (const auto& r : dec.take_finished()) {
        const auto& q = reqs.at(r.id - 200);
        check(r.error.empty() && r.ids == solo(q, vocab), "drain: ids == solo for request " + std::to_string(r.id));
        out.drafted += r.drafted;
        if (r.id - 200 >= copy_lanes) out.prose_drafted += r.drafted;
    }
    out.forwards = be.forwards;
    out.rows = dec.physical_rows();
    return out;
}

void test_mixed_drain() {
    const DrainRun off = run_drain(false, 2, 2), on = run_drain(true, 2, 2);
    // A request waiting outside the decoder (the session's queue, every lane taken): a lane that ends early frees a
    // lane for it, so the copy lanes keep buying their drafts (no drain pacing); ids stay solo.
    const DrainRun outside = run_drain(true, 2, 2, true);
    check(outside.drafted - outside.prose_drafted > on.drafted - on.prose_drafted,
          "outside waiting: the copy lanes keep their drafts (no drain pacing)");
    std::cout << "mixed drain: off forwards " << off.forwards << " rows " << off.rows << "; on forwards " << on.forwards
              << " rows " << on.rows << " drafted " << on.drafted << " (prose " << on.prose_drafted << ")\n";
    check(on.forwards <= off.forwards, "mixed drain: draft=on never takes more steps");
    // before the kept histogram and drain pacing: 212 drafted rows (183 on the copy lanes), rows +8.5 %, same steps
    check(on.rows * 100 <= off.rows * 105, "mixed drain: draft=on buys at most 5 % more rows than draft=off");
    check(on.drafted <= 24U && on.drafted - on.prose_drafted <= 4U,
          "mixed drain: the copy lanes stop once ahead, the prose lanes stop after their rejections");
    const DrainRun copy_off = run_drain(false, 4, 0), copy_on = run_drain(true, 4, 0);
    std::cout << "copy drain: off forwards " << copy_off.forwards << "; on forwards " << copy_on.forwards << " drafted "
              << copy_on.drafted << "\n";
    check(copy_on.forwards * 3 < copy_off.forwards, "copy drain: drafts keep their gain (36 of 124 steps before)");
}

// Prefill drain (CohortConfig::prefill_drain_tokens): a burst of prompts arriving beside a decoding lane is served
// before the next decode round instead of one prompt per round. Scheduling only: ids are unchanged.
struct PrefillDrainRun {
    std::uint64_t forwards_at_burst_end = 0;
    std::vector<CohortResult> results;
};
PrefillDrainRun run_prefill_drain(std::uint32_t drain_tokens) {
    const std::uint32_t vocab = 29;
    FakeBackend be(4, 16, vocab);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 4;
    cfg.prefill_drain_tokens = drain_tokens;
    CohortDecoder dec(be, cfg);
    dec.set_fake_clock(1.0);
    CohortRequest lead;
    lead.id = 1;
    lead.prompt = {3, 4, 5, 6};
    lead.max_tokens = 24;
    dec.submit(lead);
    while (be.forwards < 2U && !dec.idle()) dec.step();
    for (std::uint64_t id = 2; id <= 4; ++id) {
        CohortRequest r;
        r.id = id;
        for (std::uint32_t k = 0; k < 4U; ++k) r.prompt.push_back(static_cast<std::uint32_t>(id * 7U + k) % vocab);
        r.max_tokens = 6;
        dec.submit(r);
    }
    const auto before = be.prefills;
    PrefillDrainRun out;
    while (!dec.idle() && be.prefills < before + 3U) dec.step();
    out.forwards_at_burst_end = be.forwards;
    dec.run();
    out.results = dec.take_finished();
    std::sort(out.results.begin(), out.results.end(),
              [](const CohortResult& a, const CohortResult& b) { return a.id < b.id; });
    return out;
}

void test_prefill_drain() {
    const auto off = run_prefill_drain(0U), on = run_prefill_drain(64U);
    std::cout << "prefill drain: decode forwards before the burst is in: off " << off.forwards_at_burst_end << " on "
              << on.forwards_at_burst_end << std::endl;
    check(on.forwards_at_burst_end < off.forwards_at_burst_end,
          "prefill drain: the burst's prompts prefill before the next decode round");
    check(on.results.size() == 4U && off.results.size() == 4U, "prefill drain: every request finishes");
    for (std::size_t i = 0; i < on.results.size() && i < off.results.size(); ++i)
        check(on.results[i].ids == off.results[i].ids, "prefill drain: scheduling only, ids unchanged");
    const auto tight = run_prefill_drain(4U);
    check(tight.forwards_at_burst_end <= off.forwards_at_burst_end,
          "prefill drain: a one-slice budget never holds the decode round beyond the default");
}

void test_owner_callbacks_and_boundary() {
    FakeBackend be(2, 2, 13, 32);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 2;
    cfg.learn_cost = false;
    CohortDecoder decoder(be, cfg);
    CohortRequest cancelled;
    cancelled.id = 901;
    cancelled.prompt = {1, 2, 3};
    cancelled.max_tokens = 4;
    cancelled.cancelled = [] { return true; };
    decoder.submit(cancelled);

    CohortRequest streaming;
    streaming.id = 902;
    streaming.prompt = {2, 3, 4, 5, 6};
    streaming.max_tokens = 8;
    std::vector<std::uint64_t> progress;
    std::vector<std::uint32_t> published;
    streaming.prefilled = [&](std::uint64_t rows) { progress.push_back(rows); };
    streaming.publish = [&](std::span<const std::uint32_t> ids) {
        published.insert(published.end(), ids.begin(), ids.end());
        return false;
    };
    decoder.submit(streaming);
    decoder.run();
    const auto finished = decoder.take_finished();
    check(finished.size() == 2U, "both cancelled requests retire");
    for (const auto& result : finished) {
        check(result.cancelled && result.error.empty(), "callback cancellation is distinct from a backend error");
        if (result.id == cancelled.id) check(result.ids.empty(), "pre-step cancellation emits no tokens");
        else {
            check(result.ids == published && result.ids.size() == 1U, "publish=false retires after the committed prefix");
            check(result.ids.front() == solo(streaming, 13).front(), "published prefix equals solo generation");
        }
    }
    check(progress == std::vector<std::uint64_t>{2U, 4U}, "prefill callback reports cumulative completed prompt slices");
    check(be.releases == 1U && be.forwards == 1U, "queued cancellation takes no slot or forward");

    CohortRequest boundary;
    boundary.id = 903;
    boundary.prompt = {1, 2, 3, 4, 5};
    boundary.max_tokens = 27;
    decoder.submit(boundary);
    auto too_long = boundary;
    too_long.id = 904;
    too_long.max_tokens = 28;
    decoder.submit(too_long);
    auto overflow = boundary;
    overflow.id = 905;
    overflow.max_tokens = UINT32_MAX;
    decoder.submit(overflow);
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 3U, "boundary requests all finish or refuse");
    for (const auto& result : results) {
        if (result.id == boundary.id)
            check(result.error.empty() && result.ids == solo(boundary, 13), "exact context boundary reuses a retired lane");
        else check(!result.error.empty() && result.ids.empty(), "over-capacity requests refuse before generation");
    }
}

}  // namespace

// Bounded slices keep the bits (CohortConfig::prompt_slice_decoding). PieceBackend chunks each prefill call like a
// resident decoder: chunks of kChunk rows, a remainder of up to kTail rows rides in the final chunk when it is longer
// than kShort rows (the key-split bound); a row's bits are its route form: short chunk or not, and its kAlign-row wave
// tile [start, end) counted from its chunk start. For every prompt length and several patterns of a decoding lane
// (decoding throughout, finishing mid-prompt, arriving mid-prompt, absent), the served prompt rows take the forms of
// ONE prefill call over the whole prompt (the CLI), the ids equal the solo run, and while another lane is live no call
// runs more than one decoding slice (+ a short remainder) nor more than ONE backend pass (chunk).
struct RowForm {
    bool short_chunk = false;
    std::uint64_t tile_start = 0, tile_end = 0;
    bool operator==(const RowForm&) const = default;
};
class PieceBackend final : public CohortBackend {
public:
    static constexpr std::uint32_t kChunk = 64, kTail = 8, kShort = 4, kAlign = 4, kVocab = 23, kMarker = 100;
    std::uint32_t lanes() const override { return 2; }
    std::uint32_t rows_per_forward() const override { return 2; }
    std::uint32_t max_positions() const override { return 4096; }
    bool prefill_emits_first() const override { return true; }
    std::uint32_t prompt_tail_rows() const override { return kTail; }
    PromptPieceRule prompt_piece_rule() const override { return {kAlign, kShort}; }
    std::uint64_t prompt_call_chunk(std::uint64_t rows) const override {
        if (slice_chunk != 0U && rows == kChunk) return slice_chunk;   // contract breach: the slice is not one chunk
        if (odd_chunk != 0U && rows > kChunk) return odd_chunk;        // contract breach: a call of three chunks
        return chunks(rows).front();
    }
    std::uint64_t slice_chunk = 0, odd_chunk = 0;
    // The decoder's chunks of one call of `rows` rows.
    static std::vector<std::uint64_t> chunks(std::uint64_t rows) {
        const std::uint64_t r = rows % kChunk;
        const bool absorb = rows > kChunk && r > kShort && r <= kTail;
        std::vector<std::uint64_t> out;
        for (std::uint64_t left = rows; left != 0;) {
            const std::uint64_t take = absorb && left == kChunk + r ? left : std::min<std::uint64_t>(left, kChunk);
            out.push_back(take);
            left -= take;
        }
        return out;
    }
    static void record(std::vector<RowForm>& forms, std::uint64_t at, std::uint64_t rows) {
        for (const auto c : chunks(rows)) {
            for (std::uint64_t p = at; p < at + c; ++p) {
                const std::uint64_t tile = at + (p - at) / kAlign * kAlign;
                forms.at(p) = {c <= kShort, tile, std::min<std::uint64_t>(tile + kAlign, at + c)};
            }
            at += c;
        }
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        auto& c = ctx_.at(lane);
        if (first) {
            c.clear();
            live_.at(lane) = true;
            watched_.at(lane) = tokens.front() != kMarker;
        }
        if (watched_.at(lane)) {
            if (first) forms.assign(prompt_rows, RowForm{});
            record(forms, c.size(), tokens.size());
            if (live_.at(1U - lane)) {
                busy_calls.push_back(tokens.size());
                max_busy_call = std::max<std::uint64_t>(max_busy_call, tokens.size());
                max_busy_passes = std::max<std::uint64_t>(max_busy_passes, chunks(tokens.size()).size());
            }
            ++calls;
            trace += 'P';
        }
        c.insert(c.end(), tokens.begin(), tokens.end());
        top_ = next_id(c, kVocab);
        if (clock)  // modelled cost: every backend pass pays the fixed cost, every row its row cost
            clock->advance_fake_clock(pass_ms * static_cast<double>(chunks(tokens.size()).size()) +
                                      row_ms * static_cast<double>(tokens.size()));
    }
    // Controlled clock (optional): the decoder whose fake clock the modelled pass and decode costs advance.
    CohortDecoder* clock = nullptr;
    double pass_ms = 0.0, row_ms = 0.0, decode_ms = 0.0;
    std::uint32_t prefill_top(std::uint32_t) override { return top_; }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        window_.clear();
        for (std::size_t g = 0; g < groups.size(); ++g) {
            check(groups[g].rows == 1U, "piece backend: one row per lane");
            if (!watched_.at(groups[g].lane)) trace += 'D';  // a decode round of the other lane
            auto c = ctx_.at(groups[g].lane);
            c.push_back(tokens[g]);
            top[g] = next_id(c, kVocab);
            window_.emplace_back(groups[g].lane, tokens[g]);
        }
        if (clock) clock->advance_fake_clock(decode_ms);
    }
    void commit(std::span<const std::uint32_t>) override {
        for (const auto& [lane, token] : window_) ctx_.at(lane).push_back(token);
        window_.clear();
    }
    void release(std::uint32_t lane) override { live_.at(lane) = false; }

    std::uint64_t prompt_rows = 0, max_busy_call = 0, max_busy_passes = 0, calls = 0;
    std::vector<std::uint64_t> busy_calls;  // rows of each watched prefill call beside a live lane, in order
    std::vector<RowForm> forms;
    std::string trace;  // P = a prefill call of the watched prompt, D = a decode round of the other lane

private:
    std::vector<std::vector<std::uint32_t>> ctx_ = std::vector<std::vector<std::uint32_t>>(2);
    std::vector<bool> live_ = std::vector<bool>(2, false), watched_ = std::vector<bool>(2, false);  // watched: lane B
    std::vector<std::pair<std::uint32_t, std::uint32_t>> window_;
    std::uint32_t top_ = 0;
};

// Stepped units (CohortPrefillScope::prompt): a backend whose prefill plans on the whole prompt and runs it in
// indivisible units (a tiled prompt: kUnit-row blocks from position 0, the rest one tail unit) declares that any cut
// keeps its bits ({1, 0}) because it runs only the units the handed rows reach. Beside a decoding lane the decoder hands
// pieces of kUnit rows: the backend starts on the first piece from the whole prompt the call carries, runs ONE unit
// per piece with a decode round of the other lane between, and the unit sequence and ids equal the one-call (solo)
// prompt. STRIX_SERVE_PROMPT_PIECES=0 binds no pieces: whole prompt calls.
class UnitBackend final : public CohortBackend {
public:
    static constexpr std::uint32_t kUnit = 48, kVocab = 29, kMarker = 100;
    std::uint32_t lanes() const override { return 2; }
    std::uint32_t rows_per_forward() const override { return 2; }
    std::uint32_t max_positions() const override { return 4096; }
    bool prefill_emits_first() const override { return true; }
    PromptPieceRule prompt_piece_rule() const override { return {1U, 0U}; }
    static std::vector<std::uint64_t> units(std::uint64_t rows) {
        std::vector<std::uint64_t> out;
        for (std::uint64_t at = 0; at < rows; at += kUnit) out.push_back(at);
        return out;
    }
    void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {
        check(false, "unit backend: every prompt call carries its scope");
    }
    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const CohortPrefillScope& scope) override {
        auto& l = lane_.at(lane);
        check(scope.prompt.size() == scope.prompt_rows && scope.prompt.size() >= tokens.size(),
              "unit backend: the call carries the whole prompt");
        if (first) {
            l = {};
            live_.at(lane) = true;
            l.watched = scope.prompt.front() != kMarker;
            l.prompt.assign(scope.prompt.begin(), scope.prompt.end());
        }
        check(std::equal(tokens.begin(), tokens.end(), l.prompt.begin() + static_cast<std::ptrdiff_t>(l.handed)),
              "unit backend: the piece is the next rows of the whole prompt");
        l.handed += tokens.size();
        const std::uint64_t until = scope.final ? l.prompt.size() : l.handed;
        std::uint64_t ran = 0;
        while (l.pos < until) {
            if (l.watched) ran_units.push_back(l.pos);
            const std::uint64_t end = std::min<std::uint64_t>(l.pos + kUnit, l.prompt.size());
            l.ctx.insert(l.ctx.end(), l.prompt.begin() + static_cast<std::ptrdiff_t>(l.pos),
                         l.prompt.begin() + static_cast<std::ptrdiff_t>(end));
            l.pos = end;
            ++ran;
        }
        if (l.watched) {
            ++calls;
            trace += 'P';
            if (live_.at(1U - lane)) max_busy_units = std::max(max_busy_units, ran);
        }
        if (scope.final) check(l.pos == l.prompt.size(), "unit backend: the last piece ends the prompt");
        top_ = next_id(l.ctx, kVocab);
    }
    std::uint32_t prefill_top(std::uint32_t) override { return top_; }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        window_.clear();
        for (std::size_t g = 0; g < groups.size(); ++g) {
            if (!lane_.at(groups[g].lane).watched) trace += 'D';
            auto c = lane_.at(groups[g].lane).ctx;
            c.push_back(tokens[g]);
            top[g] = next_id(c, kVocab);
            window_.emplace_back(groups[g].lane, tokens[g]);
        }
    }
    void commit(std::span<const std::uint32_t>) override {
        for (const auto& [lane, token] : window_) lane_.at(lane).ctx.push_back(token);
        window_.clear();
    }
    void release(std::uint32_t lane) override { live_.at(lane) = false; }

    std::vector<std::uint64_t> ran_units;  // start row of every unit the watched prompt ran, in order
    std::uint64_t calls = 0, max_busy_units = 0;
    std::string trace;

private:
    struct Lane {
        std::vector<std::uint32_t> prompt, ctx;
        std::uint64_t handed = 0, pos = 0;
        bool watched = false;
    };
    std::vector<Lane> lane_ = std::vector<Lane>(2);
    std::vector<bool> live_ = std::vector<bool>(2, false);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> window_;
    std::uint32_t top_ = 0;
};

class PromptPiecesTestOverride {
public:
    explicit PromptPiecesTestOverride(const char* setting) {
        if (const char* prior = ::strix::levers::raw("STRIX_SERVE_PROMPT_PIECES")) previous_ = prior;
        set(setting);
    }
    ~PromptPiecesTestOverride() { set(previous_ ? previous_->c_str() : nullptr); }

private:
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("STRIX_SERVE_PROMPT_PIECES", value ? value : "");
#else
        if (value) setenv("STRIX_SERVE_PROMPT_PIECES", value, 1);
        else unsetenv("STRIX_SERVE_PROMPT_PIECES");
#endif
    }
    std::optional<std::string> previous_;
};

void test_stepped_units_keep_bits() {
    using B = UnitBackend;
    for (const char* pieces : {static_cast<const char*>(nullptr), "0"})
    for (std::uint32_t prompt = 1; prompt <= 300; prompt += 7) {
        // pattern 0: A decodes throughout; 1: A finishes while B reads; 2: A arrives after B's first call; 3: B alone
        for (int pattern = 0; pattern < 4; ++pattern) {
            const PromptPiecesTestOverride env(pieces);
            B be;
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.max_draft = 0;
            cfg.prompt_slice = be.max_positions();
            cfg.prompt_share = 0.0;
            bind_mixed_service(cfg, {B::kUnit, 0.0}, be.prompt_piece_rule(), be.max_positions());
            check(cfg.prompt_slice_decoding == (pieces ? 0U : B::kUnit), "stepped units: the binder's pieces and off switch");
            CohortDecoder dec(be, cfg);
            CohortRequest a, b;
            a.id = 1;
            a.prompt = {B::kMarker, 4};
            a.max_tokens = pattern == 1 ? 3U : 400U;
            b.id = 2;
            b.prompt.resize(prompt);
            for (std::uint32_t k = 0; k < prompt; ++k) b.prompt[k] = (k * 5U + 3U) % B::kVocab;
            b.max_tokens = 2;
            if (pattern == 0 || pattern == 1) {
                dec.submit(a);
                dec.step();
            }
            dec.submit(b);
            if (pattern == 2) {
                dec.step();
                dec.submit(a);
            }
            dec.run();
            const std::string at = " P=" + std::to_string(prompt) + " pattern " + std::to_string(pattern) +
                                   (pieces ? " pieces off" : "");
            check(be.ran_units == B::units(prompt), "stepped units: the solo unit sequence" + at);
            for (const auto& r : dec.take_finished())
                check(r.error.empty() && r.ids == solo(r.id == 1 ? a : b, B::kVocab), "stepped units: ids == solo" + at);
            if (pieces || pattern == 3) {
                check(be.calls == 1U, "stepped units: off or alone, one whole prompt call" + at);
                continue;
            }
            check(be.max_busy_units <= 1U, "stepped units: beside a decoding lane one unit per call" + at);
            if (pattern == 0 && prompt > B::kUnit) {
                check(be.calls == B::units(prompt).size(), "stepped units: one call per unit beside a decoding lane" + at);
                check(be.trace.find("PDP") != std::string::npos, "stepped units: a decode round between two pieces" + at);
            }
        }
    }
}

void test_prompt_piece_rows() {
    const PromptPieceRule rule{16, 16};
    check(prompt_piece_rows(8192, 1024, 8192, rule) == 1024, "piece: a whole aligned step");
    check(prompt_piece_rows(1029, 1024, 8192, rule) == 1029, "piece: a 5-row remainder rides in the piece");
    check(prompt_piece_rows(1041, 1024, 8192, rule) == 1024, "piece: a 17-row remainder is its own piece");
    check(prompt_piece_rows(1000, 1024, 8192, rule) == 1000, "piece: the chunk's rest fits the bound");
    check(prompt_piece_rows(8196, 8192, 8192, rule) == 8176, "piece: no ride above the call cap, shrink one tile");
    check(prompt_piece_rows(1030, 1030, 8192, rule) == 1030 && prompt_piece_rows(1100, 1030, 8192, rule) == 1024,
          "piece: the step is a multiple of the alignment");
    check(prompt_piece_rows(500, 100, 8192, PromptPieceRule{}) == 500, "piece: an uncuttable chunk runs whole");
    // The shared mixed-service sizes: the policy's rows where the rule cuts a larger chunk, else whole chunks.
    static_assert(kMixedServiceShortPieces.piece_rows == 128U && kMixedServiceLongPieces.piece_rows == 1024U);
    check(mixed_service_piece_rows(kMixedServiceLongPieces, {32, 32}, 8192) == 1024U &&
              mixed_service_piece_rows(kMixedServiceShortPieces, {32, 32}, 8192) == 128U,
          "mixed service: the policy's rows inside a larger chunk");
    check(mixed_service_piece_rows(kMixedServiceLongPieces, {32, 32}, 1024) == 0U &&
              mixed_service_piece_rows(kMixedServiceLongPieces, PromptPieceRule{}, 8192) == 0U &&
              mixed_service_piece_rows(MixedServicePieces{}, {32, 32}, 8192) == 0U,
          "mixed service: whole chunks when the chunk fits, the rule cannot cut or the policy has no pieces");
    // bind_mixed_service: the pieces, and the policy's share only where its pieces bind (STRIX_SERVE_PROMPT_SHARE unset).
    CohortConfig bound;
    bind_mixed_service(bound, kMixedServiceLongPieces, {32, 32}, 8192);
    CohortConfig whole;
    bind_mixed_service(whole, kMixedServiceLongPieces, {32, 32}, 1024);
    CohortConfig short_pieces;
    bind_mixed_service(short_pieces, kMixedServiceShortPieces, {32, 32}, 8192);
    check(bound.prompt_slice_decoding == 1024U && bound.prompt_share == 0.0 && whole.prompt_slice_decoding == 0U &&
              whole.prompt_share == 1.0 && short_pieces.prompt_slice_decoding == 128U && short_pieces.prompt_share == 1.0,
          "mixed service: a policy's share binds with its pieces");
}

// A priced grant never dispatches more rows than the grant when ANY bit-safe cut <= grant exists; only when none
// exists the smallest bit-safe piece runs, flagged. Exhaustive over chunks of 1..256 rows x every grant x declared cut
// rules (align x short). `piece(chunk_left, grant, rule)` -> {rows, over}; returns the first violation (empty = holds).
template <class Piece>
std::string priced_piece_violation(Piece piece) {
    for (const std::uint32_t align : {0U, 1U, 2U, 4U, 8U, 16U})
        for (const std::uint32_t shorter : {0U, 1U, 3U, 4U, 8U, 16U}) {
            const PromptPieceRule rule{align, shorter};
            for (std::uint64_t left = 1; left <= 256U; ++left) {
                // the bit-safe pieces: the whole rest, or an aligned cut longer than short leaving more than short
                std::vector<std::uint64_t> safe;
                for (std::uint64_t p = 1; p < left; ++p)
                    if (align != 0U && p % align == 0U && p > shorter && left - p > shorter) safe.push_back(p);
                safe.push_back(left);
                std::size_t fit = 0;  // safe[0, fit) <= grant
                for (std::uint64_t grant = 1; grant <= left + 2U; ++grant) {
                    while (fit < safe.size() && safe[fit] <= grant) ++fit;
                    const std::uint64_t expect = fit != 0U ? safe[fit - 1U] : safe.front();
                    const PromptPieceChoice got = piece(left, grant, rule);
                    if (got.rows != expect || got.over != (fit == 0U))
                        return "chunk " + std::to_string(left) + " grant " + std::to_string(grant) + " align " +
                               std::to_string(align) + " short " + std::to_string(shorter) + ": " +
                               std::to_string(got.rows) + (got.over ? " (over)" : "") + ", expected " +
                               std::to_string(expect) + (fit == 0U ? " (over)" : "");
                }
            }
        }
    return {};
}

void test_priced_piece_property() {
    const std::string bad = priced_piece_violation(prompt_piece_within);
    check(bad.empty(), "priced piece: the largest bit-safe cut within the grant (" + bad + ")");
    static_assert(prompt_piece_within(64, 62, {4, 4}).rows == 56 && !prompt_piece_within(64, 62, {4, 4}).over);
    static_assert(prompt_piece_within(9216, 8192, {16, 16}).rows == 8192);  // an absorbed tail is cut, not ridden
    static_assert(prompt_piece_within(20, 12, {4, 4}).rows == 12 && prompt_piece_within(12, 7, {4, 4}).rows == 12 &&
                  prompt_piece_within(12, 7, {4, 4}).over);
    // The rule of f3a30e230 (prompt_piece_rows under the grant, the remainder riding to the call cap) breaks it:
    // grant 62 of a 64-row chunk dispatched 64 although 56 + 8 fits.
    const std::string old = priced_piece_violation([](std::uint64_t left, std::uint64_t grant, PromptPieceRule rule) {
        const std::uint64_t rows = prompt_piece_rows(left, grant, 256U, rule);
        return PromptPieceChoice{rows, rows > grant};
    });
    check(!old.empty(), "priced piece: the property rejects the old ride-to-cap rule");
    std::cout << "priced piece: exhaustive property (chunks <= 256 x grants x cut rules)\n";
}

// A priced grant bounds the actual piece beside a decoding lane (controlled clock: pass 20 ms, 1 ms/row, decode 18 ms,
// target 100.5 ms -> a grant of 62 rows once a floor-sized pass priced a row). Geometry 1: a 64-row chunk under 62 ->
// 56 + 8 (f3a30e230 dispatched 64, priced 102 ms). Geometry 2 (target 1000 ms, grant = the 64-row cap): the absorbed
// final chunk 64 + 6 -> 64 + 6 (f3a30e230: 70 through the region-start return). Rows keep the CLI's forms, the ids
// equal the solo run and no overshoot is recorded.
void test_priced_grant_geometries() {
    using B = PieceBackend;
    struct Geometry { std::uint32_t prompt; double gap; std::vector<std::uint64_t> calls; };
    for (const Geometry& g : {Geometry{300, 100.5, {16, 48, 56, 8, 56, 8, 56, 8, 44}},
                              Geometry{134, 1000.0, {16, 48, 64, 6}}}) {
        const std::string at = " (prompt " + std::to_string(g.prompt) + ")";
        B be;
        be.prompt_rows = g.prompt;
        be.pass_ms = 20.0;
        be.row_ms = 1.0;
        be.decode_ms = 18.0;
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = B::kChunk;
        cfg.prompt_slice_decoding = 16;
        cfg.prompt_gap_ms = g.gap;
        cfg.prompt_pass_fixed_ms = 20.0;
        cfg.prompt_share = 0.0;
        CohortDecoder dec(be, cfg);
        dec.set_fake_clock(1e-6);
        be.clock = &dec;
        CohortRequest a, b;
        a.id = 1;
        a.prompt = {B::kMarker, 4};
        a.max_tokens = 2000;
        b.id = 2;
        b.prompt.resize(g.prompt);
        for (std::uint32_t k = 0; k < g.prompt; ++k) b.prompt[k] = (k * 7U + 1U) % B::kVocab;
        b.max_tokens = 2;
        dec.submit(a);
        dec.step();
        dec.submit(b);
        bool done = false;
        for (int k = 0; k < 4000 && !done; ++k) {
            dec.step();
            for (const auto& r : dec.take_finished())
                if (r.id == 2) {
                    done = true;
                    check(r.error.empty() && r.ids == solo(b, B::kVocab), "priced grant: solo ids" + at);
                }
        }
        check(done, "priced grant: the prompt finishes beside a decoding lane" + at);
        check(be.busy_calls == g.calls, "priced grant: no piece above its grant when a bit-safe cut fits" + at);
        std::vector<RowForm> cli(g.prompt);
        B::record(cli, 0, g.prompt);
        check(be.forms == cli, "priced grant: the rows keep the forms of one call over the prompt" + at);
        check(dec.gap_overshoots() == 0U, "priced grant: no overshoot recorded when a cut fits" + at);
        dec.run();
    }
    std::cout << "priced grant: 64-row chunk under 62 -> 56 + 8, absorbed 70 under the 64 cap -> 64 + 6\n";
}

// The row cost is learned from calls of ONE backend pass: lane A's 68-row prompt runs alone as one call of two passes
// (64 + a 4-row short chunk, two fixed costs: 108 ms) and would price a row at 1.29 ms, so B's first piece beside A
// would be 48 rows instead of the floor (no one-pass sample yet). f3a30e230 learned from it.
void test_gap_row_cost_one_pass() {
    using B = PieceBackend;
    B be;
    be.prompt_rows = 300;
    be.pass_ms = 20.0;
    be.row_ms = 1.0;
    be.decode_ms = 18.0;
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = B::kChunk;
    cfg.prompt_slice_decoding = 16;
    cfg.prompt_gap_ms = 100.5;
    cfg.prompt_pass_fixed_ms = 20.0;
    cfg.prompt_share = 0.0;
    CohortDecoder dec(be, cfg);
    dec.set_fake_clock(1e-6);
    be.clock = &dec;
    CohortRequest a, b;
    a.id = 1;
    a.prompt.assign(68, 3U);
    a.prompt.front() = B::kMarker;
    a.max_tokens = 2000;
    b.id = 2;
    b.prompt.resize(300);
    for (std::uint32_t k = 0; k < 300; ++k) b.prompt[k] = (k * 7U + 1U) % B::kVocab;
    b.max_tokens = 2;
    dec.submit(a);
    dec.step();
    dec.submit(b);
    for (int k = 0; k < 4000 && be.busy_calls.empty(); ++k) dec.step();
    check(!be.busy_calls.empty() && be.busy_calls.front() == 16U,
          "gap row cost: a call of two backend passes does not price the next piece");
    dec.run();
    std::cout << "gap row cost: learned from one-pass calls only\n";
}

// Grouped company under a priced gap (review r17 P2): floor 32, slice 64, pass 20 ms, 1 ms/row, decode 10 ms, target
// 46 ms -> 16 rows fit, the floored grant is 32. A 12-row prompt alone costs 42 ms; a second 12-row prompt joining it
// costs 54 ms. Company is capped by the unfloored room, so both run alone and nothing overshoots; with a 100 ms target
// the same two prompts share a pass (the fixture reaches the group path).
class GroupGapBackend final : public CohortBackend {
public:
    static constexpr std::uint32_t kVocab = 29;
    std::uint32_t lanes() const override { return 3; }
    std::uint32_t rows_per_forward() const override { return 3; }
    std::uint32_t max_positions() const override { return 4096; }
    bool prefill_emits_first() const override { return true; }
    PromptPieceRule prompt_piece_rule() const override { return {4, 4}; }
    PrefillGroupCapacity prompt_group_capacity() const override {
        return {.max_rows_per_pass = 64U, .max_members_per_pass = 3U};
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_.at(lane).end(), tokens.begin(), tokens.end());
        clock->advance_fake_clock(20.0 + static_cast<double>(tokens.size()));
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane), kVocab); }
    void prefill_group(std::span<const CohortPrompt> members) override {
        std::uint64_t rows = 0;
        for (const auto& m : members) {
            ctx_.at(m.lane).assign(m.tokens.begin(), m.tokens.end());
            rows += m.tokens.size();
        }
        group_rows.push_back(rows);
        clock->advance_fake_clock(20.0 + static_cast<double>(rows));
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        window_.clear();
        for (std::size_t g = 0; g < groups.size(); ++g) {
            auto c = ctx_.at(groups[g].lane);
            c.push_back(tokens[g]);
            top[g] = next_id(c, kVocab);
            window_.emplace_back(groups[g].lane, tokens[g]);
        }
        clock->advance_fake_clock(10.0);
    }
    void commit(std::span<const std::uint32_t>) override {
        for (const auto& [lane, token] : window_) ctx_.at(lane).push_back(token);
        window_.clear();
    }
    void release(std::uint32_t) override {}
    CohortDecoder* clock = nullptr;
    std::vector<std::uint64_t> group_rows;  // rows of each group pass

private:
    std::vector<std::vector<std::uint32_t>> ctx_ = std::vector<std::vector<std::uint32_t>>(3);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> window_;
};

class RollingPrefillTestOverride {
public:
    explicit RollingPrefillTestOverride(const char* setting) {
        if (const char* prior = ::strix::levers::raw("STRIX_SERVE_ROLLING_PREFILL")) previous_ = prior;
        set(setting);
    }
    ~RollingPrefillTestOverride() { set(previous_ ? previous_->c_str() : nullptr); }

private:
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("STRIX_SERVE_ROLLING_PREFILL", value ? value : "");
#else
        if (value) setenv("STRIX_SERVE_ROLLING_PREFILL", value, 1);
        else unsetenv("STRIX_SERVE_ROLLING_PREFILL");
#endif
    }
    std::optional<std::string> previous_;
};

void test_group_gap_room(bool rolling) {
    const RollingPrefillTestOverride setting(rolling ? "1" : "0");
    for (const double gap : {46.0, 100.0}) {
        const std::string at = " (target " + std::to_string(gap) + " ms)";
        GroupGapBackend be;
        CohortConfig cfg;
        cfg.rolling_prefill = rolling;
        cfg.unified_token_budget = true;
        cfg.context_draft = false;
        cfg.prompt_slice = 64;
        cfg.prompt_slice_decoding = 32;
        cfg.prompt_gap_ms = gap;
        cfg.prompt_pass_fixed_ms = 20.0;
        cfg.prompt_share = 0.0;
        CohortDecoder dec(be, cfg);
        dec.set_fake_clock(1e-6);
        be.clock = &dec;
        CohortRequest a, b, c;
        a.id = 1;  // the decoding lane: its 40-row prompt (one pass, >= the floor) prices a row at 1 ms
        a.prompt.assign(40, 5U);
        a.max_tokens = 2000;
        b.id = 2;
        c.id = 3;
        for (std::uint32_t k = 0; k < 12; ++k) {
            b.prompt.push_back((k * 3U + 1U) % GroupGapBackend::kVocab);
            c.prompt.push_back((k * 5U + 2U) % GroupGapBackend::kVocab);
        }
        b.max_tokens = c.max_tokens = 2;
        dec.submit(a);
        for (int k = 0; k < 3; ++k) dec.step();  // A's prompt, then decode rounds price the round
        dec.submit(b);
        dec.submit(c);
        int done = 0;
        for (int k = 0; k < 400 && done < 2; ++k) {
            dec.step();
            for (const auto& r : dec.take_finished()) {
                ++done;
                check(r.error.empty() && r.ids == solo(r.id == 2 ? b : c, GroupGapBackend::kVocab), "group gap: solo ids" + at);
            }
        }
        check(done == 2, "group gap: both short prompts finish beside a decoding lane" + at);
        if (gap < 50.0)
            check(be.group_rows.empty() && dec.gap_overshoots() == 0U,
                  "group gap: company never takes a pass past the unfloored room (12 + 12 rows = 54 ms > 46 ms)");
        else
            check(be.group_rows == std::vector<std::uint64_t>{24U} && dec.gap_overshoots() == 0U,
                  "group gap: company that fits shares the pass");
        dec.run();
    }
    std::cout << "group gap: company capped by the unfloored room\n";
}

// Sub-pass groups (PrefillGroupCapacity::passes): a burst of whole prompts waiting together is ONE group work of up to
// passes x one slice unit of rows while no lane decodes (so every lane starts decoding together); beside a decoding lane,
// and with passes 1, the group stays within one slice unit as before. Prompts of 666 and 1885 rows, 8 lanes, slice 4096.
class GroupPassesBackend final : public CohortBackend {
public:
    static constexpr std::uint32_t kVocab = 31;
    explicit GroupPassesBackend(std::uint32_t passes) : passes_(passes) {}
    std::uint32_t lanes() const override { return 9; }
    std::uint32_t rows_per_forward() const override { return 9; }
    std::uint32_t max_positions() const override { return 8192; }
    bool prefill_emits_first() const override { return true; }
    bool live_decode_weight_routes() const override { return track_weights; }
    bool live_decode_weight_widths() const override { return track_weight_widths; }
    const char* request_weight_route_scoped(std::uint32_t, const strix::serve::CohortPrefillScope& scope) override {
        if (!track_weights) return nullptr;
        weight_turns.push_back(scope.live_lanes);
        if (scope.live_lanes > 1U)
            weight_extents.emplace_back(scope.min_decode_positions, scope.max_decode_positions);
        compact_ = scope.live_lanes == 1U;
        return compact_ ? "compact" : "dense";
    }
    PrefillGroupCapacity prompt_group_capacity() const override {
        PrefillGroupCapacity capacity;
        capacity.members = 9;
        capacity.rows = 3U * 4096U;
        capacity.member_rows = 4096;
        capacity.passes = passes_;
        capacity.max_members_per_pass = one_pass_members;  // 0: no certified one-pass limits (the default fake)
        capacity.max_rows_per_pass = one_pass_members != 0U ? 4096U : 0U;
        return capacity;
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_.at(lane).end(), tokens.begin(), tokens.end());
        ++solo_prefills;
        used_lanes.insert(lane);
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane), kVocab); }
    void prefill_group(std::span<const CohortPrompt> members) override {
        if (on_group) on_group();
        if (fence_fails) return fail_fence(members);
        if (native_units) return native_group(members);
        std::uint64_t rows = 0;
        for (const auto& m : members) {
            used_lanes.insert(m.lane);
            signalled += m.cancelled != nullptr && static_cast<bool>(*m.cancelled) ? 1U : 0U;
            if (m.cancelled && *m.cancelled && (*m.cancelled)()) {  // the lane is abandoned inside the pass
                abandoned.push_back(m.lane);
                continue;
            }
            ctx_.at(m.lane).assign(m.tokens.begin(), m.tokens.end());
            rows += m.tokens.size();
        }
        group_members.push_back(members.size());
        group_rows.push_back(rows);
    }
    bool lane_retired(std::uint32_t lane) const override { return lane < retired_lanes.size() && retired_lanes[lane] != 0; }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(!compact_ || groups.size() == 1U, "only one lane may decode on the compact route");
        window_.clear();
        for (std::size_t g = 0; g < groups.size(); ++g) {
            auto c = ctx_.at(groups[g].lane);
            c.push_back(tokens[g]);
            top[g] = next_id(c, kVocab);
            window_.emplace_back(groups[g].lane, tokens[g]);
        }
    }
    void commit(std::span<const std::uint32_t>) override {
        for (const auto& [lane, token] : window_) ctx_.at(lane).push_back(token);
        window_.clear();
    }
    void release(std::uint32_t) override {}
    unsigned solo_prefills = 0;
    std::uint64_t one_pass_members = 0;
    bool track_weights = false;
    bool track_weight_widths = false;
    std::vector<std::uint32_t> weight_turns;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> weight_extents;
    std::vector<std::size_t> group_members;
    std::vector<std::uint64_t> group_rows;
    std::function<void()> on_group;        // runs at the start of every grouped pass (a cancel arriving mid-pass)
    std::vector<std::uint32_t> abandoned;  // members whose request was cancelled inside the pass
    unsigned signalled = 0;                // members that carried a cancel signal into the pass
    std::vector<char> retired_lanes;       // lane_retired
    std::set<std::uint32_t> used_lanes;
    // The HIP runner's grouped loop in miniature (native_units): each member runs its own native unit through the
    // shared serve::run_group_prompts; the HTTP cancel of the member with a signal (native_cancel) arrives while its unit runs alone and the
    // unit's cancel point throws KnownPrefillCancelled, as the runner's default cancel point does.
    bool native_units = false;
    bool native_cancel = false;            // the member with a cancel signal meets its cancel point
    std::function<void()> on_native_unit;  // the HTTP cancel arriving inside the unit
    unsigned boundary_cancels = 0;         // members ended at a native cancel point
    // An indeterminate fence (fence_fails): every member is retired through the shared serve::retire_failed_slots and
    // the report of the first member fails with std::bad_alloc (the runner formatting the error with no memory).
    bool fence_fails = false;
    std::vector<std::uint32_t> reported;  // lanes whose request the failure report reached

private:
    void native_group(std::span<const CohortPrompt> members) {
        struct Unit {
            const CohortPrompt* prompt;
            bool prefilling;
        };
        std::vector<Unit> units;
        for (const auto& m : members) units.push_back({&m, true});
        const auto requested = [](const Unit& u) {
            return u.prompt->cancelled != nullptr && *u.prompt->cancelled && (*u.prompt->cancelled)();
        };
        strix::serve::run_group_prompts(
            [&]() -> Unit* {
                for (auto& u : units)
                    if (u.prefilling) return &u;
                return nullptr;
            },
            [&](Unit& u) {
                used_lanes.insert(u.prompt->lane);
                if (native_cancel && u.prompt->cancelled != nullptr && *u.prompt->cancelled) {
                    if (on_native_unit) on_native_unit();
                    if (requested(u)) throw strix::KnownPrefillCancelled{};  // the native unit's cancel point
                }
                ctx_.at(u.prompt->lane).assign(u.prompt->tokens.begin(), u.prompt->tokens.end());
                u.prefilling = false;
            },
            requested,
            [&](Unit& u, bool boundary) {
                u.prefilling = false;
                boundary_cancels += boundary ? 1U : 0U;
                abandoned.push_back(u.prompt->lane);
            });
        group_members.push_back(members.size());
    }
    void fail_fence(std::span<const CohortPrompt> members) {
        fence_fails = false;
        if (retired_lanes.size() < ctx_.size()) retired_lanes.resize(ctx_.size(), 0);
        std::vector<std::uint32_t> lanes;
        for (const auto& m : members) {
            lanes.push_back(m.lane);
            used_lanes.insert(m.lane);
        }
        const std::uint32_t oom = lanes.front();
        strix::serve::retire_failed_slots(
            lanes, [](std::uint32_t) noexcept { return true; },
            [this](std::uint32_t lane) noexcept { retired_lanes[lane] = 1; },
            [this, oom](std::uint32_t lane) {
                if (lane == oom) throw std::bad_alloc();
                reported.push_back(lane);
            });
        throw std::runtime_error("fence indeterminate");
    }
    std::uint32_t passes_;
    bool compact_ = false;
    std::vector<std::vector<std::uint32_t>> ctx_ = std::vector<std::vector<std::uint32_t>>(9);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> window_;
};

CohortConfig passes_config() {
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 4096;
    cfg.prompt_group.short_rows = 4097;  // whole prompts of up to one slice group
    cfg.prompt_group.max_rows = 3U * 4096U;
    return cfg;
}

// One-pass burst (CohortConfig::burst_one_pass): nine 50-row prompts waiting on an executor that certifies nine members
// x 4,096 rows in one physical pass. Off: the policy's 8-member group, the ninth later. On: ONE pass of all nine.
// Ids equal solo either way (scheduling only).
void test_burst_one_pass() {
    for (const bool on : {false, true}) {
        GroupPassesBackend be(1U);
        be.one_pass_members = 9U;
        auto cfg = passes_config();
        cfg.burst_one_pass = on;
        CohortDecoder dec(be, cfg);
        check(dec.burst_one_pass() == on, "burst one pass: the engine data resolves");
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 9; ++i) {
            CohortRequest r;
            r.id = i + 1U;
            r.max_tokens = 3;
            for (std::uint32_t k = 0; k < 50U; ++k)
                r.prompt.push_back((k * 5U + static_cast<std::uint32_t>(i) * 3U) % GroupPassesBackend::kVocab);
            burst.push_back(std::move(r));
        }
        for (const auto& r : burst) dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 9U, "burst one pass: all nine finish");
        for (const auto& r : done)
            check(r.error.empty() && r.ids == solo(burst.at(r.id - 1U), GroupPassesBackend::kVocab),
                  "burst one pass: ids == solo");
        if (on)
            check(be.group_members == std::vector<std::size_t>{9U} && be.group_rows == std::vector<std::uint64_t>{450U} &&
                      be.solo_prefills == 0U,
                  "burst one pass: the whole burst is ONE pass of nine members");
        else
            check(!be.group_members.empty() && be.group_members.front() == 8U,
                  "burst one pass off: the policy's 8-member group");
    }
    std::cout << "burst one pass: nine members in one pass, ids == solo\n";
}

// A request cancelled inside a grouped prompt pass reaches the backend through CohortPrompt::cancelled; the decoder ends
// that lane alone as cancelled (no first id, no error) and the other members keep their solo ids. A lane the backend
// retired is never selected by admission; with every lane retired the waiting requests end with an error (no hang).
void test_group_cancel_and_retired_lanes() {
    const auto make = [](std::uint64_t id, std::uint32_t rows) {
        CohortRequest r;
        r.id = id;
        r.max_tokens = 3;
        for (std::uint32_t k = 0; k < rows; ++k) r.prompt.push_back((k * 7U + static_cast<std::uint32_t>(id)) % GroupPassesBackend::kVocab);
        return r;
    };
    {
        GroupPassesBackend be(3U);
        CohortDecoder dec(be, passes_config());
        bool cancel = false;
        be.on_group = [&cancel] { cancel = true; };
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 3; ++i) burst.push_back(make(i + 1U, 200U));
        burst[1].cancelled = [&cancel] { return cancel; };
        for (const auto& r : burst) dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 3U && be.group_members == std::vector<std::size_t>{3U} && be.solo_prefills == 0U,
              "group cancel: one grouped pass of three, every request finishes");
        check(be.signalled == 1U && be.abandoned.size() == 1U, "group cancel: the signal reaches the pass for its member only");
        for (const auto& r : done) {
            if (r.id == 2U)
                check(r.cancelled && r.finish == "cancelled" && r.error.empty() && r.ids.empty(),
                      "group cancel: the cancelled member ends cancelled, with no first id");
            else
                check(!r.cancelled && r.error.empty() && r.ids == solo(burst.at(r.id - 1U), GroupPassesBackend::kVocab),
                      "group cancel: the other members keep their solo ids");
        }
    }
    {
        GroupPassesBackend be(3U);
        be.retired_lanes.assign(9U, 0);
        be.retired_lanes[0] = 1;
        CohortDecoder dec(be, passes_config());
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 3; ++i) burst.push_back(make(i + 1U, 100U));
        for (const auto& r : burst) dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 3U && !be.used_lanes.empty() && !be.used_lanes.contains(0U),
              "retired lane: admission never selects it");
        for (const auto& r : done)
            check(r.error.empty() && r.ids == solo(burst.at(r.id - 1U), GroupPassesBackend::kVocab), "retired lane: ids == solo");
    }
    {
        GroupPassesBackend be(3U);
        be.retired_lanes.assign(9U, 1);
        CohortDecoder dec(be, passes_config());
        dec.submit(make(1U, 100U));
        dec.submit(make(2U, 100U));
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 2U && be.used_lanes.empty(), "all lanes retired: nothing runs, nothing hangs");
        for (const auto& r : done)
            check(r.finish == "error" && r.error.find("no usable lane") != std::string::npos && r.ids.empty(),
                  "all lanes retired: each waiting request ends with the named error");
    }
    std::cout << "group cancel and retired lanes: cancel ends one member, retired lanes never admitted\n";
}

// cx-revcache6 HIGH 1: an HTTP cancel that reaches a member while its native unit runs alone inside a grouped pass
// (the unit's cancel point throws KnownPrefillCancelled) ends that member alone: zero ids, peers keep their solo ids,
// the pass and the decoder continue, and the next requests (on the same lanes) are admitted and complete.
// cx-revcache6 HIGH 2: an indeterminate fence whose failure report runs out of memory for one member still retires
// every member before any report; the next admission never selects a retired lane.
void test_native_cancel_and_fence_oom() {
    const auto make = [](std::uint64_t id, std::uint32_t rows) {
        CohortRequest r;
        r.id = id;
        r.max_tokens = 3;
        for (std::uint32_t k = 0; k < rows; ++k)
            r.prompt.push_back((k * 11U + static_cast<std::uint32_t>(id) * 5U) % GroupPassesBackend::kVocab);
        return r;
    };
    {
        GroupPassesBackend be(3U);
        be.native_units = true;
        CohortDecoder dec(be, passes_config());
        bool cancel = false;
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 3; ++i) burst.push_back(make(i + 1U, 200U));
        burst[1].cancelled = [&cancel] { return cancel; };
        for (const auto& r : burst) dec.submit(r);
        // The cancelled request's unit is the one whose cancel point fires.
        be.native_cancel = true;
        be.on_native_unit = [&cancel] { cancel = true; };
        bool escaped = false;
        try {
            dec.run();
        } catch (const strix::KnownPrefillCancelled&) {
            escaped = true;
        }
        check(!escaped, "native cancel: the cancel point never escapes the grouped pass");
        const auto done = dec.take_finished();
        check(done.size() == 3U && be.group_members == std::vector<std::size_t>{3U},
              "native cancel: one grouped pass of three, every request finishes");
        check(be.boundary_cancels == 1U && be.abandoned.size() == 1U,
              "native cancel: only the cancelled member ends at its native boundary");
        for (const auto& r : done) {
            if (r.id == 2U)
                check(r.cancelled && r.finish == "cancelled" && r.error.empty() && r.ids.empty(),
                      "native cancel: the cancelled member ends cancelled with zero ids");
            else
                check(!r.cancelled && r.error.empty() && r.ids == solo(burst.at(r.id - 1U), GroupPassesBackend::kVocab),
                      "native cancel: the peers keep their solo ids");
        }
        be.native_cancel = false;
        const std::uint32_t cancelled_lane = be.abandoned.front();
        be.used_lanes.clear();
        std::vector<CohortRequest> next;
        for (std::uint64_t i = 0; i < 3; ++i) next.push_back(make(i + 10U, 150U));
        for (const auto& r : next) dec.submit(r);
        dec.run();
        const auto again = dec.take_finished();
        check(again.size() == 3U && be.used_lanes.contains(cancelled_lane), "native cancel: the cancelled lane is admitted again");
        for (const auto& r : again)
            check(!r.cancelled && r.error.empty() && r.ids == solo(next.at(r.id - 10U), GroupPassesBackend::kVocab),
                  "native cancel: the next admission completes with solo ids");
    }
    {
        GroupPassesBackend be(3U);
        be.fence_fails = true;  // the first member's report fails before any later member is reported
        CohortDecoder dec(be, passes_config());
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 3; ++i) burst.push_back(make(i + 1U, 100U));
        for (const auto& r : burst) dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 3U, "fence oom: every member of the failed pass ends");
        for (const auto& r : done) check(!r.error.empty() && r.ids.empty(), "fence oom: the failed members end with an error");
        const std::set<std::uint32_t> poisoned = be.used_lanes;
        check(poisoned.size() == 3U, "fence oom: the failed pass held three lanes");
        for (const auto lane : poisoned)
            check(lane < be.retired_lanes.size() && be.retired_lanes[lane] != 0,
                  "fence oom: every poisoned lane is retired although a report ran out of memory");
        check(be.reported.size() == 2U, "fence oom: the reports after the failing one still run");
        be.used_lanes.clear();
        std::vector<CohortRequest> next;
        for (std::uint64_t i = 0; i < 3; ++i) next.push_back(make(i + 10U, 100U));
        for (const auto& r : next) dec.submit(r);
        dec.run();
        const auto again = dec.take_finished();
        check(again.size() == 3U, "fence oom: the next requests finish");
        for (const auto lane : be.used_lanes)
            check(!poisoned.contains(lane), "fence oom: the next admission never selects a poisoned lane");
        for (const auto& r : again)
            check(r.error.empty() && r.ids == solo(next.at(r.id - 10U), GroupPassesBackend::kVocab),
                  "fence oom: the next requests complete with solo ids");
    }
    std::cout << "native cancel and fence oom: one member cancelled at its native boundary, poisoned lanes retired\n";
}

void test_group_passes() {
    const auto make = [](std::uint64_t id, std::uint32_t rows) {
        CohortRequest r;
        r.id = id;
        r.max_tokens = 3;
        for (std::uint32_t k = 0; k < rows; ++k) r.prompt.push_back((k * 7U + static_cast<std::uint32_t>(id)) % GroupPassesBackend::kVocab);
        return r;
    };
    // 4 x 666 and 4 x 1885 rows (10,204): passes 3 -> one group of all eight; passes 1 -> groups within 4096 rows
    for (const std::uint32_t passes : {3U, 1U}) {
        GroupPassesBackend be(passes);
        CohortDecoder dec(be, passes_config());
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 8; ++i) burst.push_back(make(i + 1U, i % 2U == 0U ? 666U : 1885U));
        for (const auto& r : burst) dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 8U, "group passes: all eight finish");
        for (const auto& r : done) check(r.error.empty() && r.ids == solo(burst.at(r.id - 1U), GroupPassesBackend::kVocab),
                                          "group passes: ids == solo");
        const std::string at = " (passes " + std::to_string(passes) + ")";
        if (passes == 3U) {
            check(be.group_members == std::vector<std::size_t>{8U} && be.group_rows == std::vector<std::uint64_t>{10204U} &&
                      be.solo_prefills == 0U && dec.prompt_groups() == 1U,
                  "group passes: the whole burst is ONE group work of eight members" + at);
        } else {
            std::uint64_t members = be.solo_prefills;
            bool within = true;
            for (std::size_t g = 0; g < be.group_members.size(); ++g) {
                members += be.group_members[g];
                within = within && be.group_rows[g] <= 4096U && be.group_members[g] < 8U;
            }
            check(members == 8U && within && be.group_members.size() >= 2U,
                  "group passes: passes 1 keeps the one-slice groups" + at);
        }
    }
    {
        GroupPassesBackend be(3U);
        auto cfg = passes_config();
        cfg.prompt_group_one_pass = true;
        CohortDecoder dec(be, cfg);
        unsigned first_ids = 0;
        for (std::uint64_t i = 1U; i <= 8U; ++i) {
            auto request = make(i, 1885U);
            request.max_tokens = 1U;
            request.publish = [&](std::span<const std::uint32_t>) { ++first_ids; return true; };
            dec.submit(std::move(request));
        }
        dec.step();
        check(first_ids == 2U && be.group_rows == std::vector<std::uint64_t>{3770U},
              "latency-first grouping publishes both first ids before another physical prefill pass");
        dec.run();
        check(first_ids == 8U, "latency-first grouping finishes all queued prompts");
    }
    for (const bool by_width : {false, true}) {
        GroupPassesBackend be(1U);
        be.track_weights = true;
        be.track_weight_widths = by_width;
        CohortDecoder dec(be, passes_config());
        auto first = make(1U, 40U);
        first.max_tokens = 6U;
        dec.submit(first);
        dec.step();
        check(be.weight_turns.empty(), "decode weights are selected after prompt-first publication");
        dec.step();
        dec.submit(make(2U, 40U));
        dec.run();
        const auto done = dec.take_finished();
        const auto expected_turns = by_width ? std::vector<std::uint32_t>{1U, 2U, 2U, 1U} :
                                               std::vector<std::uint32_t>{1U, 2U, 1U};
        check(be.weight_turns == expected_turns,
              "a running solo lane widens on overlap and returns to the solo route after it clears");
        std::vector<std::pair<std::uint64_t, std::uint64_t>> expected_extents{{0U, 0U}};
        if (by_width) expected_extents.emplace_back(43U, 46U);
        check(be.weight_extents == expected_extents, "the width-aware policy gets both extents once both lanes decode");
        const auto result = std::ranges::find(done, 1U, &CohortResult::id);
        check(result != done.end() && result->error.empty() && result->ids == solo(first, GroupPassesBackend::kVocab) &&
                  std::string_view(result->weight_route ? result->weight_route : "") == "mixed",
              "an overlapping request reports both decode weight routes");
    }
    // a decoding lane: the group stays within one slice unit even with passes 3
    {
        GroupPassesBackend be(3U);
        CohortDecoder dec(be, passes_config());
        CohortRequest decoding = make(100U, 40U);
        decoding.max_tokens = 400;
        dec.submit(decoding);
        for (int k = 0; k < 3; ++k) dec.step();  // its prompt, then it decodes
        std::vector<CohortRequest> burst;
        for (std::uint64_t i = 0; i < 8; ++i) burst.push_back(make(i + 1U, i % 2U == 0U ? 666U : 1885U));
        for (const auto& r : burst) dec.submit(r);
        for (int k = 0; k < 40 && be.group_members.size() + be.solo_prefills < 8U; ++k) dec.step();
        bool within = true;
        for (std::size_t g = 0; g < be.group_members.size(); ++g)
            within = within && be.group_rows[g] <= 4096U && be.group_members[g] < 8U;
        check(within && be.solo_prefills + be.group_members.size() >= 2U,
              "group passes: beside a decoding lane the groups stay within one slice unit");
        dec.run();
        for (const auto& r : dec.take_finished()) {
            if (r.id == 100U) check(r.ids == solo(decoding, GroupPassesBackend::kVocab), "group passes: decoding lane ids == solo");
            else check(r.error.empty() && r.ids == solo(burst.at(r.id - 1U), GroupPassesBackend::kVocab),
                       "group passes: burst ids == solo beside a decoding lane");
        }
    }
    // burst follow-up: two prompts group and hold their first ids; six more arrive before any decode pass -> ONE group of
    // six (all lanes then decode together). After one decode pass ran, the plan is today's (one-slice groups).
    for (const bool decode_first : {false, true}) {
        GroupPassesBackend be(3U);
        CohortDecoder dec(be, passes_config());
        std::vector<CohortRequest> all;
        for (std::uint64_t i = 0; i < 8; ++i) all.push_back(make(i + 1U, i % 2U == 0U ? 666U : 1885U));
        // the first two lanes outlive the burst (a lane that retired leaves only undecoded lanes: a new burst)
        all[0].max_tokens = all[1].max_tokens = 64U;
        dec.submit(all[0]);
        dec.submit(all[1]);
        dec.step();  // the first two prompts: one group, first ids emitted
        if (decode_first) dec.step();  // their first decode pass
        for (std::size_t i = 2; i < 8; ++i) dec.submit(all[i]);
        for (int k = 0; !decode_first && k < 40 && be.group_members.size() < 2U; ++k) dec.step();
        if (!decode_first) {
            check(be.group_members == std::vector<std::size_t>({2U, 6U}) && be.solo_prefills == 0U,
                  "burst follow-up: six more arrivals before any decode pass are ONE group");
        }
        dec.run();
        if (decode_first) {
            // the planner's plan: the priced gap may run the next heads alone (solo prefills, possibly sliced), and no
            // later group passes one slice unit
            bool within = !be.group_members.empty() && be.group_members[0] == 2U;
            for (std::size_t g = 1; g < be.group_members.size(); ++g)
                within = within && be.group_rows[g] <= 4096U && be.group_members[g] < 6U;
            check(within, "burst follow-up: after a decode pass the groups stay within one slice unit");
        }
        for (const auto& r : dec.take_finished())
            check(r.error.empty() && r.ids == solo(all.at(r.id - 1U), GroupPassesBackend::kVocab),
                  "burst follow-up: ids == solo");
    }
    std::cout << "group passes: a burst is one group work while nothing decodes\n";
}

// Cold start under a priced gap (review r19 P2): the decoding lane's 8-row prompt is below the 32-row sampling floor,
// so no row cost is learned. Fixed pass 20 ms + decode round 10 ms = 30 ms already exceed a 25 ms target: a lone
// 12-row arrival runs (the head pass is necessary) and is recorded as an overshoot; two 12-row arrivals get no company
// and both head passes are recorded. With a 100 ms target the same lower bound fits: company joins, nothing overshoots.
void test_group_gap_cold() {
    for (const double gap : {25.0, 100.0})
        for (const bool pair : {false, true}) {
            const std::string at = " (target " + std::to_string(gap) + " ms, " + (pair ? "two" : "one") + " arrival)";
            GroupGapBackend be;
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.prompt_slice = 64;
            cfg.prompt_slice_decoding = 32;
            cfg.prompt_gap_ms = gap;
            cfg.prompt_pass_fixed_ms = 20.0;
            cfg.prompt_share = 0.0;
            CohortDecoder dec(be, cfg);
            dec.set_fake_clock(1e-6);
            be.clock = &dec;
            CohortRequest a, b, c;
            a.id = 1;
            a.prompt.assign(8, 5U);  // below the floor: no row-cost sample
            a.max_tokens = 2000;
            b.id = 2;
            c.id = 3;
            for (std::uint32_t k = 0; k < 12; ++k) {
                b.prompt.push_back((k * 3U + 1U) % GroupGapBackend::kVocab);
                c.prompt.push_back((k * 5U + 2U) % GroupGapBackend::kVocab);
            }
            b.max_tokens = c.max_tokens = 2;
            dec.submit(a);
            for (int k = 0; k < 3; ++k) dec.step();  // A's prompt, then decode rounds price the round
            check(dec.gap_overshoots() == 0U, "cold gap: nothing recorded before a prompt runs beside a decoding lane" + at);
            dec.submit(b);
            if (pair) dec.submit(c);
            const int want = pair ? 2 : 1;
            int done = 0;
            for (int k = 0; k < 400 && done < want; ++k) {
                dec.step();
                for (const auto& r : dec.take_finished()) {
                    ++done;
                    check(r.error.empty() && r.ids == solo(r.id == 2 ? b : c, GroupGapBackend::kVocab),
                          "cold gap: solo ids" + at);
                }
            }
            check(done == want, "cold gap: the short prompts finish beside a decoding lane" + at);
            if (gap < 30.0) {
                check(be.group_rows.empty(), "cold gap: no company when fixed + decode exceed the target" + at);
                check(dec.gap_overshoots() == static_cast<std::uint64_t>(want) && dec.gap_overshoot_ms() >= 4.99,
                      "cold gap: every necessary head pass is recorded (lower bound 30 ms > 25 ms)" + at);
            } else {
                check(be.group_rows == (pair ? std::vector<std::uint64_t>{24U} : std::vector<std::uint64_t>{}),
                      "cold gap: company joins when the lower bound fits" + at);
                check(dec.gap_overshoots() == 0U, "cold gap: no overshoot under a fitting lower bound" + at);
            }
            dec.run();
        }
    // The planner's no-unit gap selector with a row cost too small to move the price returns at once (review r19 P2).
    StepPlanner planner;
    StepLimits limits;
    limits.max_decode_gap_ms = 1.0;
    limits.prompt_pass_fixed_ms = 1.0;
    limits.prompt_row_ms = 1e-30;
    StepLane d, p;
    d.lane = 0;
    p.lane = 1;
    p.prompt = true;
    p.prompt_remaining = 1ULL << 40;  // above the 32-bit unit cap: the grant itself is seen
    const StepLane lanes[2] = {d, p};
    const StepPlan plan = planner.plan(lanes, limits);
    check(plan.prompt.size() == 1U && plan.prompt.front().rows == UINT32_MAX,
          "cold gap: planner selector at a 1e-30 ms row cost takes the cap without walking it");
    std::cout << "cold gap: fixed + decode bound the first passes\n";
}

// The grant is the largest r whose FORWARD price fits (review r17 P3): an exact-target quotient that truncates below
// (120 rows at 0.009 ms -> 119.99999999999999) and a quotient whose forward price rounds above the target (72 rows at
// 0.001 ms against 0.072 ms) are corrected. Brute force over row costs x targets x fixed / decode costs.
void test_gap_forward_price() {
    const double t120 = 120.0 * 0.009;
    check(gap_bounded_rows(t120, 0.0, 0.009, 0.0, 0U, 160U) == 120U, "gap price: 120 rows priced at the target fit");
    check(prompt_piece_within(160U, gap_bounded_rows(t120, 0.0, 0.009, 0.0, 0U, 160U), {8, 4}).rows == 120U,
          "gap price: the 160-row chunk (align 8, short 4) dispatches 120, not 112");
    const std::uint64_t r72 = gap_bounded_rows(0.072, 0.0, 0.001, 0.0, 0U, 1000U);
    check(gap_pass_ms(0.0, 0.001, 0.0, r72) <= 0.072 && gap_pass_ms(0.0, 0.001, 0.0, r72 + 1U) > 0.072,
          "gap price: the grant's forward price fits and one more row does not");
    std::uint64_t cases = 0;
    for (const double row : {0.001, 0.009, 0.1, 0.3, 1.0 / 3.0, 0.7, 1.0, 7.0})
        for (const double fixed : {0.0, 20.0, 240.0})
            for (const double decode : {0.0, 10.0, 0.37})
                for (std::uint64_t k = 0; k <= 300U; ++k) {
                    const double gap = fixed + row * static_cast<double>(k) + decode;  // a target priced at k rows
                    for (const double target : {gap, std::nextafter(gap, 0.0), std::nextafter(gap, 1e300)}) {
                        const std::uint64_t floor = 4, cap = 256;
                        std::uint64_t expect = floor;
                        for (std::uint64_t r = floor + 1U; r <= cap; ++r)
                            if (gap_pass_ms(fixed, row, decode, r) <= target) expect = r;
                        const std::uint64_t got = gap_bounded_rows(target, fixed, row, decode, floor, cap);
                        ++cases;
                        if (got != expect) {
                            check(false, "gap price: row " + std::to_string(row) + " fixed " + std::to_string(fixed) +
                                             " decode " + std::to_string(decode) + " k " + std::to_string(k) + ": " +
                                             std::to_string(got) + ", expected " + std::to_string(expect));
                            return;
                        }
                    }
                }
    std::cout << "gap price: forward-consistent grant (" << cases << " cases)\n";
}

void test_gap_bounded_rows() {
    static_assert(gap_bounded_rows(1000.0, 240.0, 0.5, 60.0, 512, 8192) == 1400);  // (1000 - 240 - 60) / 0.5
    static_assert(gap_bounded_rows(1000.0, 240.0, 0.5, 600.0, 512, 8192) == 512);  // a slow decode round: the floor
    static_assert(gap_bounded_rows(10000.0, 240.0, 0.5, 60.0, 512, 8192) == 8192); // the unbounded call caps it
    static_assert(gap_bounded_rows(1000.0, 240.0, 0.0, 60.0, 512, 8192) == 512);   // nothing observed yet: the floor
    static_assert(gap_bounded_rows(0.0, 240.0, 0.5, 60.0, 512, 8192) == 512);      // no target: the floor
    // Evaluation cost at the extreme (review r19): a legal row cost too small to move the price (gap = fixed = 1 ms,
    // 1e-30 ms per row) must not walk the cap row by row; constant evaluation would exceed the compiler's loop limit.
    static_assert(gap_bounded_rows(1.0, 1.0, 1e-30, 0.0, 1U, UINT32_MAX) == UINT32_MAX);
    static_assert(gap_bounded_rows(1.0, 0.5, 0x1p-32, 0.0, 1U, UINT32_MAX) == 0x80000000ULL);  // exact: 0.5 + 2^31 x 2^-32
    constexpr std::uint64_t kU64 = std::numeric_limits<std::uint64_t>::max();
    constexpr std::uint64_t kTiny = gap_bounded_rows(1.0, 1.0, 1e-30, 0.0, 1U, kU64);
    static_assert(kTiny > 1U && kTiny < kU64 && gap_pass_ms(1.0, 1e-30, 0.0, kTiny) <= 1.0 &&
                  gap_pass_ms(1.0, 1e-30, 0.0, kTiny + 1U) > 1.0);  // the largest forward fit below a 64-bit cap
    check(gap_bounded_rows(1000.0, 0.0, 1.0, 0.0, 16, 64) == 64, "gap piece: within the cap");
    // The planner's max_decode_gap_ms selector uses the same calculation; with no pass or decode cost it is the old
    // floor(gap / row_ms) unit, at least one row.
    for (const double row : {0.3, 0.5, 1.0, 7.0})
        for (const double gap : {0.1, 1.0, 10.0, 100.0}) {
            StepPlanner planner;
            StepLimits limits;
            limits.max_decode_gap_ms = gap;
            limits.prompt_row_ms = row;
            StepLane d, p;
            d.lane = 0;
            p.lane = 1;
            p.prompt = true;
            p.prompt_remaining = 1000000;
            const StepLane lanes[2] = {d, p};
            const StepPlan plan = planner.plan(lanes, limits);
            const auto old_rows = static_cast<std::uint32_t>(std::max(1.0, std::floor(gap / row)));
            check(plan.prompt.size() == 1U && plan.prompt.front().rows == old_rows,
                  "planner gap selector: no pass cost == floor(gap / row)");
            limits.prompt_pass_fixed_ms = gap / 2.0;
            limits.decode_round_ms = gap / 4.0;
            StepPlanner priced;
            const StepPlan cut = priced.plan(lanes, limits);
            check(cut.prompt.size() == 1U &&
                      cut.prompt.front().rows == gap_bounded_rows(gap, gap / 2.0, row, gap / 4.0, 1U, UINT32_MAX),
                  "planner gap selector: the pass and decode costs come out of the gap");
        }
}

// Mixed load with a positive prompt share (CohortConfig::prompt_share): lane A decodes for longer than B's prompt takes.
// Controlled clock (1 ms per read: every prefill call and every decode round costs 1 ms). After each piece B owes A
// share x 1 ms of decode: the next piece runs only once the debt is repaid (debt <= 0 when it starts), A decodes
// ceil(share) rounds between two pieces, the debt stays bounded, and B finishes with its solo ids. A target shorter than
// one decode round leaves the floor as the only choice: every piece is the floor and is recorded as an overshoot.
void test_gap_debt() {
    using B = PieceBackend;
    struct Arm { double gap, share; };
    for (const Arm arm : {Arm{3.0, 1.0}, Arm{3.0, 2.0}, Arm{0.0, 1.0}, Arm{0.5, 0.0}, Arm{0.5, 1.0}}) {
        const std::string at = " gap " + std::to_string(arm.gap) + " share " + std::to_string(arm.share);
        B be;
        be.prompt_rows = 300;
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = B::kChunk;
        cfg.prompt_slice_decoding = 16;
        cfg.prompt_gap_ms = arm.gap;
        cfg.prompt_share = arm.share;
        CohortDecoder dec(be, cfg);
        dec.set_fake_clock(1.0);
        CohortRequest a, b;
        a.id = 1;
        a.prompt = {B::kMarker, 4};
        a.max_tokens = 2000;
        b.id = 2;
        b.prompt.resize(300);
        for (std::uint32_t k = 0; k < 300; ++k) b.prompt[k] = (k * 7U + 1U) % B::kVocab;
        b.max_tokens = 2;
        dec.submit(a);
        dec.step();
        dec.submit(b);
        bool b_done = false;
        double max_debt = 0.0;
        bool repaid = true;
        for (int k = 0; k < 20000 && !b_done; ++k) {
            const double debt = dec.prompt_debt_ms();
            const auto pieces = static_cast<std::size_t>(std::count(be.trace.begin(), be.trace.end(), 'P'));
            dec.step();
            if (pieces != 0U && std::count(be.trace.begin(), be.trace.end(), 'P') > static_cast<std::ptrdiff_t>(pieces) &&
                debt > 1e-9)
                repaid = false;  // a piece ran while decode time was still owed
            max_debt = std::max(max_debt, dec.prompt_debt_ms());
            for (const auto& r : dec.take_finished())
                if (r.id == 2) {
                    b_done = true;
                    check(r.error.empty() && r.ids == solo(b, B::kVocab), "gap debt: the prompt finishes with solo ids" + at);
                }
        }
        check(b_done, "gap debt: the prompt finishes beside a decoding lane" + at);
        check(repaid, "gap debt: a piece runs only after its debt is repaid" + at);
        check(max_debt <= arm.share * 1.0 + 1e-9, "gap debt: the debt stays one piece's share" + at);
        // decode rounds of A between two consecutive pieces of B
        const std::string& t = be.trace;
        std::size_t first = t.find('P'), last = t.rfind('P'), between_min = SIZE_MAX, between_max = 0;
        for (std::size_t i = first; i < last;) {
            const std::size_t next = t.find('P', i + 1);
            const auto rounds = static_cast<std::size_t>(std::count(t.begin() + static_cast<std::ptrdiff_t>(i),
                                                                    t.begin() + static_cast<std::ptrdiff_t>(next), 'D'));
            between_min = std::min(between_min, rounds);
            between_max = std::max(between_max, rounds);
            i = next;
        }
        const auto owed = static_cast<std::size_t>(std::ceil(arm.share));
        check(first != last && between_min >= std::max<std::size_t>(owed, 1U),
              "gap debt: the decoding lane advances between pieces" + at);
        check(between_max <= owed + 1U, "gap debt: no piece waits beyond its debt" + at);
        check(be.max_busy_passes <= 1U, "gap debt: one backend pass per piece" + at);
        if (arm.gap > 0.0 && arm.gap < 1.0) {  // a decode round (1 ms) is longer than the target: only the floor
            check(be.max_busy_call <= 16U + B::kShort, "gap debt: target below one decode round -> the floor" + at);
            check(dec.gap_overshoots() > 0U && dec.gap_overshoot_ms() > 0.5, "gap debt: the floor overshoot is recorded" + at);
        }
        dec.run();
    }
    std::cout << "gap debt: mixed load with a prompt share, pieces wait for their debt\n";
}

// The gap's row cost is learned from passes of at least the decoding floor. Fake clock (every pass 1 ms) with a fixed
// pass cost of 0.95 ms: lane A's own 2-row prompt would price a row at 0.025 ms and B's first piece at ~40 rows (the
// node case: a short lane prompt under-priced the first piece of an 8K prompt). The first piece beside A is the floor
// (no estimate yet); later pieces grow from the cost of floor-sized passes; B finishes with its solo ids.
void test_gap_row_cost_floor() {
    using B = PieceBackend;
    B be;
    be.prompt_rows = 300;
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = B::kChunk;
    cfg.prompt_slice_decoding = 16;
    cfg.prompt_gap_ms = 3.0;
    cfg.prompt_pass_fixed_ms = 0.95;
    cfg.prompt_share = 0.0;
    CohortDecoder dec(be, cfg);
    dec.set_fake_clock(1.0);
    CohortRequest a, b;
    a.id = 1;
    a.prompt = {B::kMarker, 4};
    a.max_tokens = 400;
    b.id = 2;
    b.prompt.resize(300);
    for (std::uint32_t k = 0; k < 300; ++k) b.prompt[k] = (k * 7U + 1U) % B::kVocab;
    b.max_tokens = 2;
    dec.submit(a);
    dec.step();
    dec.submit(b);
    dec.run();
    for (const auto& r : dec.take_finished())
        if (r.id == 2) check(r.error.empty() && r.ids == solo(b, B::kVocab), "gap row cost: the prompt finishes with solo ids");
    check(!be.busy_calls.empty() && be.busy_calls.front() <= 16U + B::kShort,
          "gap row cost: a pass below the decoding floor does not price the next piece");
    check(be.max_busy_call > 16U + B::kShort, "gap row cost: later pieces grow from the cost of floor-sized passes");
    check(be.max_busy_passes <= 1U, "gap row cost: one backend pass per piece");
    std::cout << "gap row cost: learned from passes of at least the decoding floor\n";
}

void test_bounded_slices_keep_forms() {
    using B = PieceBackend;
    std::uint64_t cases = 0;
    // gap 0: fixed 16-row pieces; gap 3 (fake clock, 1 ms per pass and per decode round): each piece about doubles the
    // previous one up to the prompt slice, so the cut points move with the observed cost and the forms must still hold.
    for (const double gap : {0.0, 3.0})
    for (std::uint32_t prompt = 1; prompt <= 300; ++prompt) {
        const std::uint32_t busy = 16U;
        // pattern 0: A decodes throughout; 1: A finishes while B reads; 2: A arrives after B's first slice; 3: B alone
        for (int pattern = 0; pattern < 4; ++pattern) {
            B be;
            be.prompt_rows = prompt;
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.prompt_slice = B::kChunk;
            cfg.prompt_slice_decoding = busy;
            cfg.prompt_gap_ms = gap;
            cfg.prompt_share = 0.0;
            CohortDecoder dec(be, cfg);
            if (gap > 0.0) dec.set_fake_clock(1.0);
            CohortRequest a, b;
            a.id = 1;
            a.prompt = {B::kMarker, 4};
            a.max_tokens = pattern == 1 ? 3U : 400U;
            b.id = 2;
            b.prompt.resize(prompt);
            for (std::uint32_t k = 0; k < prompt; ++k) b.prompt[k] = (k * 7U + 1U) % B::kVocab;
            b.max_tokens = 2;
            if (pattern == 0 || pattern == 1) {
                dec.submit(a);
                dec.step();
            }
            dec.submit(b);
            if (pattern == 2) {
                dec.step();
                dec.submit(a);
            }
            dec.run();
            std::vector<RowForm> cli(prompt);
            B::record(cli, 0, prompt);
            const std::string at = " P=" + std::to_string(prompt) + " pattern " + std::to_string(pattern);
            check(be.forms == cli, "bounded slices: served row forms == one-call prefill" + at);
            for (const auto& r : dec.take_finished())
                check(r.error.empty() && r.ids == solo(r.id == 1 ? a : b, B::kVocab), "bounded slices: ids == solo" + at);
            const std::uint64_t call_cap = gap > 0.0 ? B::kChunk + B::kTail : busy + B::kShort;
            check(be.max_busy_call <= call_cap, "bounded slices: a call beside a live lane within one slice" + at);
            // the grant prices one pass: never a chunk plus a remainder the backend runs on its own (64 + 4)
            check(be.max_busy_passes <= 1U, "bounded slices: a call beside a live lane runs ONE backend pass" + at);
            if (gap > 0.0 && pattern == 0 && prompt >= 200)
                check(be.max_busy_call > busy + B::kShort, "gap pieces: a later piece grows past the first" + at);
            if (pattern == 3) {  // alone: exactly the unbounded calls (prompt_slice + the admitted tail per call)
                std::uint64_t unbounded = 0;
                for (std::uint64_t read = 0; read < prompt; ++unbounded) {
                    const std::uint64_t left = prompt - read;
                    read += prompt_slice_rows(std::min<std::uint64_t>(B::kChunk, left), B::kChunk, left, B::kTail);
                }
                check(be.calls == unbounded, "bounded slices: alone, the prompt runs the unbounded calls" + at);
            }
            ++cases;
        }
    }
    // Configuration: a backend without a piece rule refuses bounded slices; so does a slice the rule cannot cut.
    FakeBackend plain(2, 4, 23);
    CohortConfig bad;
    bad.prompt_slice = 64;
    bad.prompt_slice_decoding = 16;
    validate_prompt_pieces(bad, {16U, 0U}, 64U);
    check(prompt_piece_rows(17U, 16U, 64U, {16U, 0U}) == 16U, "single aligned unit leaves a legal one-row tail");
    bool undersized = false;
    try { validate_prompt_pieces(bad, {17U, 0U}, 64U); } catch (const std::invalid_argument&) { undersized = true; }
    check(undersized, "bounded slices: refused below one aligned unit");
    bool refused = false;
    try { CohortDecoder d(plain, bad); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "bounded slices: refused without the backend's piece rule");
    PieceBackend pb;
    bad.prompt_slice_decoding = 12;  // 12 <= 2 * kShort + kAlign
    refused = false;
    try { CohortDecoder d(pb, bad); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "bounded slices: refused below the piece rule's shortest cut");
    PieceBackend split_slice;
    split_slice.slice_chunk = 32;
    bad.prompt_slice_decoding = 16;
    refused = false;
    try { CohortDecoder d(split_slice, bad); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "bounded slices: refused when the prompt slice is not one backend chunk");
    {
        PieceBackend three;
        three.odd_chunk = 4;  // a 70-row call: chunks 4 + 66, and 66 is not one chunk
        three.prompt_rows = 70;
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = PieceBackend::kChunk;
        cfg.prompt_slice_decoding = 16;
        cfg.prompt_share = 0.0;
        CohortDecoder dec(three, cfg);
        CohortRequest a, b;
        a.id = 1;
        a.prompt = {PieceBackend::kMarker, 4};
        a.max_tokens = 400;
        b.id = 2;
        b.prompt.assign(70, 3U);
        b.max_tokens = 2;
        dec.submit(a);
        dec.step();
        dec.submit(b);
        bool thrown = false;
        try { dec.run(); } catch (const std::logic_error&) { thrown = true; }
        check(thrown, "bounded slices: a call of more than two backend chunks is refused");
    }
    std::cout << "bounded slices: " << cases << " cases, served row forms == one-call prefill\n";
}

// The step trace (CohortConfig::trace_steps) is diagnostic only: the same steps, calls and ids with it on, for both
// prompt shares of the mixed-service policies.
void test_step_trace_changes_nothing() {
    using B = PieceBackend;
    for (const double share : {1.0, 0.0}) {
        std::uint64_t steps[2] = {}, calls[2] = {};
        std::vector<std::vector<std::uint32_t>> ids[2];
        for (int traced = 0; traced < 2; ++traced) {
            B be;
            be.prompt_rows = 200;
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.prompt_slice = B::kChunk;
            cfg.prompt_slice_decoding = 16;
            cfg.prompt_share = share;
            cfg.trace_steps = traced == 1;
            CohortDecoder dec(be, cfg);
            dec.set_fake_clock(1.0);
            CohortRequest a, b;
            a.id = 1;
            a.prompt = {B::kMarker, 4};
            a.max_tokens = 400;
            b.id = 2;
            b.prompt.resize(200);
            for (std::uint32_t k = 0; k < 200; ++k) b.prompt[k] = (k * 7U + 1U) % B::kVocab;
            b.max_tokens = 2;
            dec.submit(a);
            dec.step();
            dec.submit(b);
            dec.run();
            steps[traced] = dec.steps();
            calls[traced] = be.calls;
            for (const auto& r : dec.take_finished()) ids[traced].push_back(r.ids);
        }
        check(steps[0] == steps[1] && calls[0] == calls[1] && ids[0] == ids[1] && !ids[0].empty(),
              "step trace: the same schedule and ids with the trace on");
    }
}

// Burst admission (CohortConfig::burst_admission): 8 whole prompts arriving together are read back to back and all 8
// lanes take every decode round together (no thin rounds during the admission, no staggered tail: fewer forwards);
// without it each prompt pass is followed by a round of the lanes admitted so far. Ids equal the solo runs either way.
class GroupCountBackend : public FakeBackend {
public:
    using FakeBackend::FakeBackend;
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        widths.push_back(groups.size());
        FakeBackend::verify(groups, tokens, top);
    }
    std::vector<std::size_t> widths;
};

void test_sibling_fork() {
    struct ForkBackend final : FakeBackend {
        using FakeBackend::FakeBackend;
        unsigned forks = 0;
        bool supports_lane_fork() const override { return true; }
        bool fork_lane_from(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) override {
            check(ctx_[src].size() == rows, "fork at committed frontier");
            ctx_[dst] = ctx_[src];
            ++forks;
            return true;
        }
    };
    ForkBackend backend(4, 8, 23);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 64;
    CohortDecoder decoder(backend, cfg);
    auto boundary = std::make_shared<const std::size_t>(4);
    std::vector<std::vector<std::uint32_t>> reference;
    for (unsigned i = 0; i < 4; ++i) {
        CohortRequest request;
        request.id = i + 1;
        request.prompt = {1, 2, 3, 4, i, 9};
        request.max_tokens = 8;
        FakeBackend single(1, 8, 23);
        CohortDecoder solo(single, cfg);
        solo.submit(request);
        solo.run();
        reference.push_back(solo.take_finished().at(0).ids);
        request.fork_frontier = boundary;
        decoder.submit(request);
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 4 && backend.forks == 3, "one prefill and three sibling forks");
    for (const auto& result : results)
        check(result.ids == reference.at(result.id - 1), "fork preserves solo ids");

    // Aligned native fork (e.g. paged KV block_rows=4): fork_frontier=5 rounds down to 4 and forks cleanly.
    struct AlignedForkBackend final : FakeBackend {
        using FakeBackend::FakeBackend;
        unsigned forks = 0;
        std::uint64_t prefill_rows = 0;
        std::uint32_t paged_kv_block_rows() const override { return 4U; }
        bool supports_lane_fork() const override { return true; }
        void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool reset,
                             const CohortPrefillScope& scope) override {
            prefill_rows += prompt.size();
            FakeBackend::prefill_request(lane, prompt, reset, scope);
        }
        bool fork_lane_from(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) override {
            check(rows == 4U && ctx_[src].size() == 4U, "aligned native fork uses block-aligned frontier");
            ctx_[dst] = ctx_[src];
            ++forks;
            return true;
        }
    };
    AlignedForkBackend aligned_backend(4, 8, 23);
    CohortDecoder aligned_decoder(aligned_backend, cfg);
    auto unaligned_boundary = std::make_shared<const std::size_t>(5);
    std::vector<std::vector<std::uint32_t>> aligned_ref;
    for (unsigned i = 0; i < 4; ++i) {
        CohortRequest request;
        request.id = i + 1;
        request.prompt = {1, 2, 3, 4, 5, i, 9};
        request.max_tokens = 8;
        FakeBackend single(1, 8, 23);
        CohortDecoder solo(single, cfg);
        solo.submit(request);
        solo.run();
        aligned_ref.push_back(solo.take_finished().at(0).ids);
        request.fork_frontier = unaligned_boundary;
        aligned_decoder.submit(request);
    }
    aligned_decoder.run();
    const auto aligned_results = aligned_decoder.take_finished();
    check(aligned_results.size() == 4 && aligned_backend.forks == 3,
          "aligned native fork: one prefill and three sibling forks");
    check(aligned_backend.prefill_rows == 6U + 3U * 2U,
          "aligned native fork: shared 4-row prefix prefilled once");
    for (const auto& result : aligned_results)
        check(result.ids == aligned_ref.at(result.id - 1), "aligned native fork preserves solo ids");

    // Optional sibling fork OOM (host std::bad_alloc or device DeviceAllocationError) must fall back to
    // cold prefill rather than failing the follower request.
    for (const bool device_oom : {false, true}) {
        struct OomForkBackend final : FakeBackend {
            using FakeBackend::FakeBackend;
            bool throw_device = false;
            unsigned fork_attempts = 0;
            bool supports_lane_fork() const override { return true; }
            bool fork_lane_from(std::uint32_t, std::uint32_t, std::uint64_t) override {
                ++fork_attempts;
                if (throw_device) throw strix::DeviceAllocationError("device malloc: out of memory", 2);
                throw std::bad_alloc();
            }
        };
        OomForkBackend oom_backend(4, 8, 23);
        oom_backend.throw_device = device_oom;
        CohortDecoder oom_decoder(oom_backend, cfg);
        for (unsigned i = 0; i < 4; ++i) {
            CohortRequest request;
            request.id = i + 1;
            request.prompt = {1, 2, 3, 4, i, 9};
            request.max_tokens = 8;
            request.fork_frontier = boundary;
            oom_decoder.submit(request);
        }
        oom_decoder.run();
        const auto oom_results = oom_decoder.take_finished();
        check(oom_results.size() == 4 && oom_backend.fork_attempts >= 1,
              device_oom ? "device OOM fork attempted and completed" : "host OOM fork attempted and completed");
        for (const auto& result : oom_results) {
            check(result.error.empty() && result.ids == reference.at(result.id - 1),
                  device_oom ? "device OOM fork falls back to cold prefill"
                             : "host OOM fork falls back to cold prefill");
        }
    }
}

void test_sibling_frontier_checkpoint_home() {
    struct CountingBackend final : FakeBackend {
        using FakeBackend::FakeBackend;
        std::uint64_t prefill_rows = 0;
        std::function<void(std::uint32_t, std::uint64_t)> on_prefill;
        void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool reset,
                             const CohortPrefillScope& scope) override {
            prefill_rows += prompt.size();
            FakeBackend::prefill_request(lane, prompt, reset, scope);
            if (on_prefill) on_prefill(lane, ctx_.at(lane).size());
        }
        std::vector<std::uint32_t> snapshot_ctx(std::uint32_t lane) const { return ctx_.at(lane); }
        void restore_ctx(std::uint32_t lane, const std::vector<std::uint32_t>& rows) { ctx_[lane] = rows; }
    };
    struct CheckpointHome final : CohortLaneHome {
        CountingBackend& backend;
        std::vector<std::uint32_t> checkpoint_prompt;
        std::vector<std::uint32_t> checkpoint_ctx;
        std::vector<std::uint64_t> checkpoint_lengths;
        std::uint64_t restores = 0;
        explicit CheckpointHome(CountingBackend& b) : backend(b) {}
        std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override {
            if (checkpoint_prompt.empty() || !request.reuse || request.prompt.size() <= checkpoint_prompt.size())
                return 0;
            if (!std::equal(checkpoint_prompt.begin(), checkpoint_prompt.end(), request.prompt.begin())) return 0;
            backend.restore_ctx(lane, checkpoint_ctx);
            ++restores;
            return checkpoint_prompt.size();
        }
        void prompt_read(std::uint32_t lane, const CohortRequest&,
                         std::span<const std::uint32_t> committed) noexcept override {
            if (committed.empty()) return;
            checkpoint_prompt.assign(committed.begin(), committed.end());
            checkpoint_ctx = backend.snapshot_ctx(lane);
            checkpoint_lengths.push_back(committed.size());
        }
        void retire(std::uint32_t, const CohortRequest&, std::span<const std::uint32_t>, bool) noexcept override {}
    };

    // (a)+(b): Siblings wait for the leader to publish at the aligned frontier and restore it without fork_slot.
    {
        CountingBackend backend(4, 8, 23);
        check(!backend.supports_lane_fork(), "checkpoint-home frontier test runs without native fork_slot");
        CheckpointHome home(backend);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 64;
        cfg.lane_home = &home;
        cfg.burst_prefix_rows = 1;
        cfg.burst_prefix_align = 4;  // frontier 5 rounds down to 4
        CohortDecoder decoder(backend, cfg);
        auto boundary = std::make_shared<const std::size_t>(5);
        std::vector<std::vector<std::uint32_t>> reference;
        for (unsigned i = 0; i < 4; ++i) {
            CohortRequest request;
            request.id = i + 1;
            request.prompt = {1, 2, 3, 4, 5, i, 9};
            request.max_tokens = 8;
            FakeBackend single(1, 8, 23);
            CohortConfig solo_cfg;
            solo_cfg.context_draft = false;
            solo_cfg.prompt_slice = 64;
            CohortDecoder solo(single, solo_cfg);
            solo.submit(request);
            solo.run();
            reference.push_back(solo.take_finished().at(0).ids);
            request.fork_frontier = boundary;
            decoder.submit(request);
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 4, "checkpoint-home frontier: all 4 siblings finish");
        check(decoder.burst_prefix_waits() >= 1U, "checkpoint-home frontier: siblings wait for leader");
        check(decoder.burst_prefix_checkpoints() == 1U, "checkpoint-home frontier: leader publishes one checkpoint");
        check(!home.checkpoint_lengths.empty() && home.checkpoint_lengths.front() == 4U,
              "checkpoint-home frontier: frontier 5 rounded down to alignment 4");
        check(home.restores == 3U, "checkpoint-home frontier: three siblings restore from checkpoint");
        check(backend.prefill_rows == 6U + 3U * 2U,
              "checkpoint-home frontier: shared prefix prefilled once (" + std::to_string(backend.prefill_rows) + ")");
        std::uint64_t cold = 0;
        for (const auto& result : results) {
            check(result.error.empty() && result.ids == reference.at(result.id - 1),
                  "checkpoint-home frontier: preserves solo ids");
            if (result.restored == 0U) ++cold;
            else check(result.restored == 4U, "checkpoint-home frontier: restored rows equal aligned frontier");
        }
        check(cold == 1U, "checkpoint-home frontier: exactly one cold leader");
    }

    // (c): Leader cancels mid-prefill before publishing -> waiting sibling falls back to cold prefill without deadlock.
    {
        CountingBackend backend(2, 8, 23);
        CheckpointHome home(backend);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 2;  // smaller than frontier 4 so leader cancels after its first piece
        cfg.lane_home = &home;
        cfg.burst_prefix_rows = 1;
        bool cancel_leader = false;
        backend.on_prefill = [&](std::uint32_t lane, std::uint64_t rows) {
            if (lane == 0 && rows < 4U) cancel_leader = true;
        };
        CohortDecoder decoder(backend, cfg);
        auto boundary = std::make_shared<const std::size_t>(4);
        CohortRequest leader;
        leader.id = 1;
        leader.prompt = {1, 2, 3, 4, 0, 9};
        leader.max_tokens = 8;
        leader.fork_frontier = boundary;
        leader.cancelled = [&] { return cancel_leader; };

        CohortRequest sibling;
        sibling.id = 2;
        sibling.prompt = {1, 2, 3, 4, 1, 9};
        sibling.max_tokens = 8;
        FakeBackend single(1, 8, 23);
        CohortConfig solo_cfg;
        solo_cfg.context_draft = false;
        solo_cfg.prompt_slice = 2;
        CohortDecoder solo(single, solo_cfg);
        solo.submit(sibling);
        solo.run();
        const auto expected = solo.take_finished().at(0).ids;
        sibling.fork_frontier = boundary;

        decoder.submit(leader);
        decoder.submit(sibling);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 2, "checkpoint-home cancel fallback: both requests finish");
        check(decoder.burst_prefix_waits() >= 1U,
              "checkpoint-home cancel fallback: sibling waited on leader before cancellation");
        check(cancel_leader, "checkpoint-home cancel fallback: leader cancelled after first prefill piece");
        for (const auto& result : results) {
            if (result.id == 1) {
                check(result.cancelled && result.restored == 0U,
                      "checkpoint-home cancel fallback: leader cancelled without publishing");
            } else {
                check(result.error.empty() && result.restored == 0U && result.ids == expected,
                      "checkpoint-home cancel fallback: sibling runs cold prefill and matches solo ids");
            }
        }
        check(decoder.burst_prefix_checkpoints() == 0U,
              "checkpoint-home cancel fallback: no checkpoint published by cancelled leader");
    }
}

void test_burst_prefix_auto_non_ds41() {
    struct ScopedBurstPrefixEnv {
        std::optional<std::string> previous_;
        explicit ScopedBurstPrefixEnv(const char* value) {
            if (const char* prior = ::strix::levers::raw("STRIX_SERVE_BURST_PREFIX")) previous_ = prior;
            set(value);
        }
        ~ScopedBurstPrefixEnv() { set(previous_ ? previous_->c_str() : nullptr); }
        static void set(const char* value) {
#ifdef _WIN32
            _putenv_s("STRIX_SERVE_BURST_PREFIX", value ? value : "");
#else
            if (value) setenv("STRIX_SERVE_BURST_PREFIX", value, 1);
            else unsetenv("STRIX_SERVE_BURST_PREFIX");
#endif
        }
    };

    struct LaneStateMockBackend final : FakeBackend {
        bool supports_state = true;
        std::uint64_t restore_align = 16U;
        bool cuttable_pieces = false;
        std::uint64_t prefill_rows = 0U;
        LaneStateMockBackend(std::uint32_t lanes, std::uint32_t rows, std::uint32_t vocab,
                             bool state_ok, std::uint64_t align)
            : FakeBackend(lanes, rows, vocab), supports_state(state_ok), restore_align(align) {}
        bool lane_state_supported() const override { return supports_state; }
        std::uint64_t lane_restore_alignment() const override { return restore_align; }
        PromptPieceRule prompt_piece_rule() const override {
            return cuttable_pieces ? PromptPieceRule{4U, 4U} : PromptPieceRule{};
        }
        std::uint64_t prompt_call_chunk(std::uint64_t rows) const override {
            return cuttable_pieces ? std::min<std::uint64_t>(rows, 32U) : FakeBackend::prompt_call_chunk(rows);
        }
        void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool reset,
                             const CohortPrefillScope& scope) override {
            prefill_rows += prompt.size();
            FakeBackend::prefill_request(lane, prompt, reset, scope);
        }
        std::vector<std::uint32_t> snapshot_ctx(std::uint32_t lane) const { return ctx_.at(lane); }
        void restore_ctx(std::uint32_t lane, const std::vector<std::uint32_t>& rows) { ctx_[lane] = rows; }
    };

    struct MockCheckpointHome final : CohortLaneHome {
        LaneStateMockBackend& backend;
        bool checkpoints_on = true;
        std::vector<std::uint32_t> checkpoint_prompt;
        std::vector<std::uint32_t> checkpoint_ctx;
        std::uint64_t restores = 0U;
        MockCheckpointHome(LaneStateMockBackend& b, bool on) : backend(b), checkpoints_on(on) {}
        bool supports_prompt_checkpoints() const noexcept override { return checkpoints_on; }
        std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override {
            if (!checkpoints_on || checkpoint_prompt.empty() || !request.reuse ||
                request.prompt.size() <= checkpoint_prompt.size())
                return 0U;
            if (!std::equal(checkpoint_prompt.begin(), checkpoint_prompt.end(), request.prompt.begin())) return 0U;
            backend.restore_ctx(lane, checkpoint_ctx);
            ++restores;
            return checkpoint_prompt.size();
        }
        void prompt_read(std::uint32_t lane, const CohortRequest&,
                         std::span<const std::uint32_t> committed) noexcept override {
            if (!checkpoints_on || committed.empty()) return;
            checkpoint_prompt.assign(committed.begin(), committed.end());
            checkpoint_ctx = backend.snapshot_ctx(lane);
        }
        void retire(std::uint32_t, const CohortRequest&, std::span<const std::uint32_t>, bool) noexcept override {}
    };

    const std::uint32_t vocab = 23U;
    // Shared prefix of 90 tokens + unique 10-token suffix = 100 tokens total.
    // With alignment 16: aligned boundary = (90 / 16) * 16 = 80 (>= kDefaultBurstPrefixRows == 64).
    const std::uint64_t shared_len = 90U;
    const std::uint64_t suffix_len = 10U;
    const std::uint64_t align = 16U;
    const std::uint64_t expected_boundary = (shared_len / align) * align;  // 80

    const auto make_burst = [&](std::uint32_t count) {
        std::vector<CohortRequest> reqs;
        for (std::uint32_t i = 0; i < count; ++i) {
            CohortRequest r;
            r.id = i + 1U;
            r.max_tokens = 6U;
            for (std::uint64_t k = 0; k < shared_len; ++k) r.prompt.push_back(static_cast<std::uint32_t>((k * 7U + 3U) % vocab));
            for (std::uint64_t k = 0; k < suffix_len; ++k)
                r.prompt.push_back(static_cast<std::uint32_t>(((i + 1U) * 11U + k * 5U + 2U) % vocab));
            reqs.push_back(std::move(r));
        }
        return reqs;
    };

    const auto solo_ids = [&](const CohortRequest& req) {
        FakeBackend single(1, 8, vocab);
        CohortConfig scfg;
        scfg.context_draft = false;
        scfg.prompt_slice = 256;
        CohortDecoder solo(single, scfg);
        solo.submit(req);
        solo.run();
        return solo.take_finished().at(0).ids;
    };

    // 1. C = 2..8: non-DS41 backend with lane_state_supported() == true auto-enables burst prefix sharing.
    for (std::uint32_t c = 2U; c <= 8U; ++c) {
        const auto reqs = make_burst(c);
        std::vector<std::vector<std::uint32_t>> expected;
        for (const auto& r : reqs) expected.push_back(solo_ids(r));

        LaneStateMockBackend backend(c, std::max<std::uint32_t>(c, 8U), vocab, /*state_ok=*/true, align);
        MockCheckpointHome home(backend, /*on=*/true);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 256;
        cfg.lane_home = &home;
        // Intentionally leave cfg.burst_prefix_rows == 0 and cfg.burst_prefix_align == 0 (auto-enabled).
        CohortDecoder decoder(backend, cfg);
        for (const auto& r : reqs) decoder.submit(r);
        decoder.run();
        const auto results = decoder.take_finished();
        const std::string tag = "burst prefix auto C=" + std::to_string(c);
        check(results.size() == c, tag + ": all requests finish");
        check(decoder.burst_prefix_waits() >= 1U, tag + ": siblings waited for leader");
        check(decoder.burst_prefix_checkpoints() == 1U, tag + ": leader published one checkpoint");
        check(home.restores == c - 1U, tag + ": C-1 siblings restored from checkpoint (" + std::to_string(home.restores) + ")");
        // FakeBackend does not emit first token in prefill, so prefill reads prompt.size() - 1 rows for cold leader
        // and (prompt.size() - 1 - expected_boundary) rows for each restored sibling.
        const std::uint64_t cold_rows = shared_len + suffix_len - 1U;
        const std::uint64_t expected_prefill = cold_rows + (c - 1U) * (cold_rows - expected_boundary);
        check(backend.prefill_rows == expected_prefill,
              tag + ": shared prefix prefilled once (" + std::to_string(backend.prefill_rows) + " vs " +
                  std::to_string(expected_prefill) + ")");
        std::uint32_t cold_lanes = 0U;
        for (const auto& res : results) {
            check(res.error.empty() && res.ids == expected.at(static_cast<std::size_t>(res.id - 1U)),
                  tag + ": preserves solo ids for req " + std::to_string(res.id));
            if (res.restored == 0U) ++cold_lanes;
            else check(res.restored == expected_boundary, tag + ": restored aligned boundary");
        }
        check(cold_lanes == 1U, tag + ": exactly one cold leader");
    }

    // 2. Negative guard: backend without lane_state_supported() MUST NOT auto-enable burst prefix sharing.
    {
        const auto reqs = make_burst(4U);
        LaneStateMockBackend backend(4U, 8U, vocab, /*state_ok=*/false, align);
        MockCheckpointHome home(backend, /*on=*/true);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 256;
        cfg.lane_home = &home;
        CohortDecoder decoder(backend, cfg);
        for (const auto& r : reqs) decoder.submit(r);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 4U, "burst prefix guard (!lane_state_supported): all finish");
        check(decoder.burst_prefix_waits() == 0U && decoder.burst_prefix_checkpoints() == 0U && home.restores == 0U,
              "burst prefix guard (!lane_state_supported): never enabled without capture/restore");
        for (const auto& res : results)
            check(res.error.empty() && res.restored == 0U && res.ids == solo_ids(reqs.at(static_cast<std::size_t>(res.id - 1U))),
                  "burst prefix guard (!lane_state_supported): solo ids match");
    }

    // 3. Negative guard: home without supports_prompt_checkpoints() MUST NOT auto-enable burst prefix sharing.
    {
        const auto reqs = make_burst(4U);
        LaneStateMockBackend backend(4U, 8U, vocab, /*state_ok=*/true, align);
        MockCheckpointHome home(backend, /*on=*/false);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 256;
        cfg.lane_home = &home;
        CohortDecoder decoder(backend, cfg);
        for (const auto& r : reqs) decoder.submit(r);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 4U && decoder.burst_prefix_waits() == 0U && decoder.burst_prefix_checkpoints() == 0U,
              "burst prefix guard (!supports_prompt_checkpoints): never stalls without checkpoint home");
    }

    // 4. Env kill-switch STRIX_SERVE_BURST_PREFIX=0 disables auto burst prefix sharing.
    {
        ScopedBurstPrefixEnv off("0");
        const auto reqs = make_burst(4U);
        LaneStateMockBackend backend(4U, 8U, vocab, /*state_ok=*/true, align);
        MockCheckpointHome home(backend, /*on=*/true);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 256;
        cfg.lane_home = &home;
        CohortDecoder decoder(backend, cfg);
        for (const auto& r : reqs) decoder.submit(r);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 4U && decoder.burst_prefix_waits() == 0U && decoder.burst_prefix_checkpoints() == 0U &&
                  home.restores == 0U,
              "burst prefix guard (STRIX_SERVE_BURST_PREFIX=0): kill-switch disables sharing");
    }

    // 5. Cold system-prompt root (stable_prefix) + burst sharing together:
    //    alignments 1 and 16, C = 2..8, unbounded and bounded slices, plus 4-mark queue depth
    //    (stable_prefix + ephemeral_prefix + burst boundary + aligned_capture_boundary).
    {
        struct MockRootCheckpointHome final : CohortLaneHome {
            LaneStateMockBackend& backend;
            bool emit_aligned_boundary = true;
            std::vector<std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>> entries;
            std::vector<std::uint64_t> captured_lengths;
            std::uint64_t restores = 0U;
            MockRootCheckpointHome(LaneStateMockBackend& b, bool aligned_on)
                : backend(b), emit_aligned_boundary(aligned_on) {}
            bool supports_prompt_checkpoints() const noexcept override { return true; }
            bool supports_root_checkpoint() const noexcept override { return true; }
            std::uint64_t aligned_capture_boundary(const CohortRequest& request,
                                                   std::uint64_t prompt_start) const noexcept override {
                if (!emit_aligned_boundary || !request.retain || request.turn || request.prompt_scores) return 0U;
                const std::uint64_t suffix = backend.prefill_emits_first() ? 0U : 1U;
                if (request.prompt.size() <= suffix) return 0U;
                const std::uint64_t prompt_rows = request.prompt.size() - suffix;
                const std::uint64_t a = std::max<std::uint64_t>(backend.lane_restore_alignment(), 1U);
                if (a <= 1U || prompt_rows % a == 0U) return 0U;
                const std::uint64_t rows = (prompt_rows / a) * a;
                return rows > prompt_start ? rows : 0U;
            }
            std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override {
                if (!request.reuse) return 0U;
                std::size_t best_idx = entries.size();
                std::size_t best_len = 0U;
                for (std::size_t i = 0U; i < entries.size(); ++i) {
                    const auto& key = entries[i].first;
                    if (key.size() <= best_len || key.size() >= request.prompt.size()) continue;
                    if (std::equal(key.begin(), key.end(), request.prompt.begin())) {
                        best_len = key.size();
                        best_idx = i;
                    }
                }
                if (best_idx == entries.size()) return 0U;
                backend.restore_ctx(lane, entries[best_idx].second);
                ++restores;
                return best_len;
            }
            void prompt_read(std::uint32_t lane, const CohortRequest&,
                             std::span<const std::uint32_t> committed) noexcept override {
                if (committed.empty()) return;
                captured_lengths.push_back(committed.size());
                std::vector<std::uint32_t> key(committed.begin(), committed.end());
                auto snap = backend.snapshot_ctx(lane);
                for (auto& entry : entries) {
                    if (entry.first == key) {
                        entry.second = std::move(snap);
                        return;
                    }
                }
                entries.emplace_back(std::move(key), std::move(snap));
            }
            void retire(std::uint32_t, const CohortRequest&, std::span<const std::uint32_t>, bool) noexcept override {}
        };

        const auto has_mark = [](const std::vector<std::uint64_t>& marks, std::uint64_t target) {
            return std::ranges::find(marks, target) != marks.end();
        };

        const std::uint64_t root_len = 32U;
        const std::uint64_t cold_rows = shared_len + suffix_len - 1U;
        for (const std::uint64_t test_align : {std::uint64_t{1U}, std::uint64_t{16U}}) {
            const std::uint64_t want_boundary = (shared_len / test_align) * test_align;
            for (const bool bounded : {false, true}) {
                for (std::uint32_t c = 2U; c <= 8U; ++c) {
                    auto reqs = make_burst(c);
                    for (auto& r : reqs) r.stable_prefix = static_cast<std::uint32_t>(root_len);
                    std::vector<std::vector<std::uint32_t>> expected;
                    for (const auto& r : reqs) expected.push_back(solo_ids(r));

                    LaneStateMockBackend backend(c, std::max<std::uint32_t>(c, 8U), vocab, /*state_ok=*/true,
                                                 test_align);
                    backend.cuttable_pieces = bounded;
                    MockRootCheckpointHome home(backend, /*aligned_on=*/true);
                    CohortConfig cfg;
                    cfg.context_draft = false;
                    cfg.prompt_slice = bounded ? 32U : 256U;
                    cfg.prompt_slice_decoding = bounded ? 16U : 0U;
                    cfg.lane_home = &home;
                    CohortDecoder decoder(backend, cfg);
                    for (const auto& r : reqs) decoder.submit(r);
                    decoder.run();
                    const auto results = decoder.take_finished();
                    const std::string tag = "burst+root align=" + std::to_string(test_align) +
                                            (bounded ? " bounded" : " unbounded") + " C=" + std::to_string(c);
                    check(results.size() == c, tag + ": all requests finish");
                    check(decoder.burst_prefix_waits() >= 1U, tag + ": followers waited for leader");
                    check(home.restores == c - 1U,
                          tag + ": C-1 followers restored (" + std::to_string(home.restores) + ")");
                    check(has_mark(home.captured_lengths, root_len), tag + ": captured stable_prefix root mark");
                    check(has_mark(home.captured_lengths, want_boundary), tag + ": captured deeper burst boundary");
                    const std::uint64_t expected_prefill = cold_rows + (c - 1U) * (cold_rows - want_boundary);
                    check(backend.prefill_rows == expected_prefill,
                          tag + ": prefill rows saved at burst boundary (" + std::to_string(backend.prefill_rows) +
                              " vs " + std::to_string(expected_prefill) + ")");
                    std::uint32_t cold_lanes = 0U;
                    for (const auto& res : results) {
                        check(res.error.empty() && res.ids == expected.at(static_cast<std::size_t>(res.id - 1U)),
                              tag + ": preserves solo ids for req " + std::to_string(res.id));
                        if (res.restored == 0U) ++cold_lanes;
                        else check(res.restored == want_boundary,
                                   tag + ": follower restored burst boundary (" + std::to_string(res.restored) +
                                       " vs " + std::to_string(want_boundary) + ")");
                    }
                    check(cold_lanes == 1U, tag + ": exactly one cold leader");
                }
            }
        }

        // 4-mark queue depth check: stable_prefix (32) + ephemeral_prefix (48) + burst boundary (80) +
        // aligned_capture_boundary (96) must all survive in share_at + share_next[3].
        for (const bool bounded : {false, true}) {
            const std::uint32_t c = 4U;
            const std::uint64_t eph_len = 48U;
            const std::uint64_t want_boundary = (shared_len / align) * align;  // 80
            const std::uint64_t aligned_end = (cold_rows / align) * align;     // 96
            auto reqs = make_burst(c);
            for (auto& r : reqs) {
                r.stable_prefix = static_cast<std::uint32_t>(root_len);
                r.ephemeral_prefix = static_cast<std::uint32_t>(eph_len);
            }
            std::vector<std::vector<std::uint32_t>> expected;
            for (const auto& r : reqs) expected.push_back(solo_ids(r));

            LaneStateMockBackend backend(c, 8U, vocab, /*state_ok=*/true, align);
            backend.cuttable_pieces = bounded;
            MockRootCheckpointHome home(backend, /*aligned_on=*/true);
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.prompt_slice = bounded ? 32U : 256U;
            cfg.prompt_slice_decoding = bounded ? 16U : 0U;
            cfg.lane_home = &home;
            CohortDecoder decoder(backend, cfg);
            for (const auto& r : reqs) decoder.submit(r);
            decoder.run();
            const auto results = decoder.take_finished();
            const std::string tag = std::string("burst+root+ephemeral+aligned ") + (bounded ? "bounded" : "unbounded");
            check(results.size() == c, tag + ": all requests finish");
            check(has_mark(home.captured_lengths, root_len), tag + ": captured stable_prefix (32)");
            check(has_mark(home.captured_lengths, eph_len), tag + ": captured ephemeral_prefix (48)");
            check(has_mark(home.captured_lengths, want_boundary), tag + ": captured burst boundary (80)");
            check(has_mark(home.captured_lengths, aligned_end), tag + ": captured aligned boundary (96)");
            const std::uint64_t expected_prefill = cold_rows + (c - 1U) * (cold_rows - want_boundary);
            check(backend.prefill_rows == expected_prefill,
                  tag + ": prefill rows saved (" + std::to_string(backend.prefill_rows) + " vs " +
                      std::to_string(expected_prefill) + ")");
            for (const auto& res : results) {
                check(res.error.empty() && res.ids == expected.at(static_cast<std::size_t>(res.id - 1U)),
                      tag + ": preserves solo ids for req " + std::to_string(res.id));
                if (res.restored != 0U)
                    check(res.restored == want_boundary,
                          tag + ": follower restored burst boundary (" + std::to_string(res.restored) + ")");
            }
        }
    }
}

void test_burst_admission() {
    const std::uint32_t vocab = 23;
    std::vector<CohortRequest> burst;
    for (std::uint32_t i = 0; i < 8; ++i) {
        CohortRequest r;
        r.id = 1U + i;
        for (std::uint32_t k = 0; k < 10U + i; ++k) r.prompt.push_back((i * 13U + k * 5U + 1U) % vocab);
        r.max_tokens = 12;
        burst.push_back(r);
    }
    const auto config = [](bool on) {
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 64;  // a whole prompt per pass
        cfg.prompt_share = 0.0;
        cfg.burst_admission = on;
        return cfg;
    };
    std::vector<std::vector<std::uint32_t>> solo;
    for (const auto& r : burst) {
        FakeBackend be(8, 8, vocab);
        CohortDecoder dec(be, config(false));
        dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == 1U && done[0].error.empty(), "burst admission: solo run");
        solo.push_back(done[0].ids);
    }
    std::vector<std::size_t> widths[2];
    for (int on = 0; on < 2; ++on) {
        GroupCountBackend be(8, 8, vocab);
        CohortDecoder dec(be, config(on == 1));
        for (const auto& r : burst) dec.submit(r);
        dec.run();
        const auto done = dec.take_finished();
        check(done.size() == burst.size(), "burst admission: every request finishes");
        for (const auto& r : done)
            check(r.error.empty() && r.ids == solo.at(r.id - 1U), "burst admission: ids equal the solo run");
        widths[on] = be.widths;
    }
    const bool all_wide = std::ranges::all_of(widths[1], [](std::size_t w) { return w == 8U; });
    const bool thin_off = std::ranges::any_of(widths[0], [](std::size_t w) { return w < 8U; });
    check(all_wide && !widths[1].empty(), "burst admission: every decode round holds all 8 lanes");
    check(thin_off && widths[1].size() < widths[0].size(),
          "burst admission: without it thin rounds run, with it fewer forwards");
    std::cout << "burst admission: forwards " << widths[0].size() << " (off) -> " << widths[1].size() << " (on)\n";
}

void test_grouped_burst_before_decode() {
    class BurstBackend final : public GroupCountBackend {
    public:
        using GroupCountBackend::GroupCountBackend;
        bool prefill_emits_first() const override { return true; }
        std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_[lane], vocab_); }
        PrefillGroupCapacity prompt_group_capacity() const override {
            return {.members = lanes_, .rows = 240U, .member_rows = 120U, .passes = 2U,
                    .burst_rows = 120U, .burst_requires_admission = true};
        }
        PromptPieceRule prompt_piece_rule() const override { return {8U, 8U}; }
        void prefill_group(std::span<const CohortPrompt> members) override {
            check(members.size() == 3U || members.size() == 2U, "burst: packed whole members");
            auto& lanes = groups.emplace_back();
            for (const auto& member : members) lanes.push_back(member.lane);
            CohortBackend::prefill_group(members);
        }
        std::vector<std::vector<std::uint32_t>> groups;
    };

    constexpr std::array lengths{40U, 39U, 41U};
    for (const auto width : {8U, 32U, 64U}) {
        std::vector<CohortRequest> requests;
        for (std::uint32_t i = 0; i < width; ++i)
            requests.push_back({i, std::vector<std::uint32_t>(lengths[i % lengths.size()], i + 1U), 4U, {}});
        for (const bool burst : {false, true}) {
            BurstBackend backend(width, width, 97U);
            CohortConfig cfg;
            cfg.context_draft = false;
            cfg.prompt_slice = 120U;
            cfg.prompt_slice_decoding = 32U;
            cfg.prompt_group_one_pass = true;
            cfg.admission = QueueSelection::fifo;
            cfg.prompt_order = PromptOrder::shortest;
            cfg.prompt_share = 0.0;
            cfg.max_num_batched_tokens = 120U;
            cfg.burst_admission = burst;
            cfg.exact_schedule = true;
            CohortDecoder decoder(backend, cfg);
            decoder.set_fake_clock(1.0);
            for (const auto& request : requests) decoder.submit(request);
            decoder.step();
            check(decoder.live() == width && backend.widths.empty(), "burst: prompt pass admits all available slots");
            decoder.run();
            const auto results = decoder.take_finished();
            check(results.size() == width && !backend.widths.empty(), "burst: each lane decodes and finishes");
            for (const auto& result : results)
                check(result.error.empty() && result.ids == solo(requests.at(result.id), 97U),
                      "burst: grouped and solo IDs match");
            if (burst) {
                check(std::ranges::all_of(backend.widths, [width](auto lanes) { return lanes == width; }),
                      "burst: all admitted prompts, including a final singleton, start decode together");
                check(backend.groups.size() == width / 3U + (width % 3U == 2U ? 1U : 0U),
                      "burst: each pass uses its prompt row budget even with first IDs pending");
                check(backend.groups.size() >= 2U && backend.groups[0] == std::vector<std::uint32_t>{1U, 0U, 2U} &&
                          backend.groups[1] == std::vector<std::uint32_t>{3U, 4U, 5U},
                      "burst: follow-up observes admission order even when decode owes no time");
            } else {
                check(backend.widths.front() < width, "burst off preserves prompt/decode interleaving");
            }
        }
    }
}

void test_whole_burst_admission_long_prompts() {
    class LongBurstBackend final : public GroupCountBackend {
    public:
        using GroupCountBackend::GroupCountBackend;
        bool requires_admission = true;
        bool prefill_emits_first() const override { return true; }
        std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_[lane], vocab_); }
        PrefillGroupCapacity prompt_group_capacity() const override {
            return {.members = lanes_, .rows = 1024U, .member_rows = 1024U, .passes = 1U,
                    .burst_rows = 1024U, .burst_requires_admission = requires_admission};
        }
        PromptPieceRule prompt_piece_rule() const override { return {1U, 0U}; }
        void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
            prefill_calls.push_back({lane, tokens.size(), widths.size()});
            FakeBackend::prefill(lane, tokens, first);
        }
        struct Call {
            std::uint32_t lane;
            std::size_t rows;
            std::size_t decode_rounds_before;
        };
        std::vector<Call> prefill_calls;
    };

    constexpr std::uint32_t kVocab = 37U;
    for (const std::uint32_t width : {2U, 8U}) {
        for (const bool requires_admission : {false, true}) {
            for (const std::uint32_t slice : {4096U, 1024U}) {
                LongBurstBackend backend(width, width, kVocab, 4096U);
                backend.requires_admission = requires_admission;
                CohortConfig cfg;
                cfg.context_draft = false;
                cfg.burst_admission = true;
                cfg.prompt_share = 0.0;
                cfg.prompt_slice = slice;
                cfg.prompt_slice_decoding = 512U;
                cfg.prompt_group.max_rows = 1024U;
                cfg.prompt_group.short_rows = 1024U;
                CohortDecoder decoder(backend, cfg);
                std::vector<CohortRequest> requests;
                for (std::uint32_t i = 0; i < width; ++i) {
                    std::vector<std::uint32_t> prompt(2048U + i * 7U);
                    for (std::size_t k = 0; k < prompt.size(); ++k)
                        prompt[k] = static_cast<std::uint32_t>((i * 17U + k * 5U + 1U) % kVocab);
                    requests.push_back({i + 1U, std::move(prompt), 6U, {}});
                    decoder.submit(requests.back());
                }
                decoder.run();
                const auto results = decoder.take_finished();
                check(results.size() == width && !backend.widths.empty(),
                      "whole burst (>1024): every long prompt finishes and decodes");
                for (const auto& result : results)
                    check(result.error.empty() && result.ids == solo(requests.at(result.id - 1U), kVocab),
                          "whole burst (>1024): IDs are bit-exact with solo");
                check(std::ranges::all_of(backend.widths, [width](auto w) { return w == width; }),
                      "whole burst (>1024): every decode round holds all lanes (no mid-decode stalls)");
                check(std::ranges::all_of(backend.prefill_calls,
                                          [](const auto& call) { return call.decode_rounds_before == 0U; }),
                      "whole burst (>1024): all co-arrived prompts finish prefill before the first decode round");
                if (slice == 4096U) {
                    check(backend.prefill_calls.size() == width,
                          "whole burst (>1024): each co-arrived prompt runs in one full_slice pass, not prompt_slice_decoding");
                }
            }
        }
    }

    // Late mid-decode arrival still steps in bounded prompt_slice_decoding pieces once decode has started.
    LongBurstBackend backend(3U, 3U, kVocab, 4096U);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.burst_admission = true;
    cfg.prompt_share = 0.0;
    cfg.prompt_slice = 4096U;
    cfg.prompt_slice_decoding = 512U;
    cfg.prompt_group.max_rows = 1024U;
    cfg.prompt_group.short_rows = 1024U;
    CohortDecoder decoder(backend, cfg);
    std::vector<CohortRequest> initial;
    for (std::uint32_t i = 0; i < 2U; ++i) {
        std::vector<std::uint32_t> prompt(2048U, (i + 1U) % kVocab);
        initial.push_back({i + 1U, std::move(prompt), 12U, {}});
        decoder.submit(initial.back());
    }
    while (backend.widths.empty()) decoder.step();
    check(backend.widths.front() == 2U, "whole burst late-joiner: initial pair starts decode together");
    CohortRequest late{3U, std::vector<std::uint32_t>(2048U, 5U), 4U, {}};
    decoder.submit(late);
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 3U, "whole burst late-joiner: all 3 requests finish");
    for (const auto& result : results) {
        const auto& req = result.id == 3U ? late : initial.at(result.id - 1U);
        check(result.error.empty() && result.ids == solo(req, kVocab),
              "whole burst late-joiner: IDs are bit-exact with solo");
    }
    std::size_t late_calls = 0U;
    for (const auto& call : backend.prefill_calls) {
        if (call.decode_rounds_before > 0U) {
            ++late_calls;
            check(call.rows <= 512U, "whole burst late-joiner: mid-decode arrival is bounded by prompt_slice_decoding");
        }
    }
    check(late_calls == 4U, "whole burst late-joiner: 2048-row late arrival steps in 4 x 512-row pieces");
}


class RollingPrefillBackend final : public GroupCountBackend {
public:
    using GroupCountBackend::GroupCountBackend;
    bool prefill_emits_first() const override { return true; }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_[lane], vocab_); }
    PromptPieceRule prompt_piece_rule() const override { return {1U, 0U}; }
    std::uint32_t prompt_route_class(std::uint64_t rows) const override {
        return split_classes && rows == 934U ? 1U : 0U;
    }
    PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = lanes_, .rows = group_rows, .member_rows = member_rows,
                .passes = group_passes, .burst_rows = group_rows, .burst_requires_admission = true,
                .max_rows_per_pass = pass_rows, .max_members_per_pass = std::min<std::uint64_t>(lanes_, pass_members)};
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        record_pass(tokens.size(), 1U);
        FakeBackend::prefill(lane, tokens, first);
    }
    void prefill_group(std::span<const CohortPrompt> members) override {
        std::size_t rows = 0;
        for (const auto& member : members) {
            rows += member.tokens.size();
            FakeBackend::prefill(member.lane, member.tokens, member.first);
        }
        record_pass(rows, members.size());
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        GroupCountBackend::verify(groups, tokens, top);
        advance(model.decode_ms(groups.size()));
    }
    void advance(double ms) {
        wall_ms += ms;
        if (clock) clock->advance_fake_clock(ms);
    }

    CohortDecoder* clock = nullptr;
    RollingPrefillCost model{};
    double wall_ms = 0.0;
    std::uint32_t group_rows = 4096U, member_rows = 4096U, pass_rows = 4096U, pass_members = 64U, group_passes = 1U;
    bool split_classes = false;
    std::vector<std::size_t> passes;
    std::vector<std::size_t> members_per_call;

private:
    void record_pass(std::size_t rows, std::size_t members) {
        passes.push_back(rows);
        members_per_call.push_back(members);
        advance(model.prefill.ms(rows, members));
    }
};

// Release waves at scheduler boundaries to exercise both row ledgers. The
// timestamped replay below also models time between successive admissions.
void test_rolling_prefill() {
    struct Replay {
        std::uint32_t lanes;
        std::array<std::uint32_t, 3> waves;
        std::string_view prompts;
        std::size_t legacy_passes = 0;
        std::size_t rolling_passes = 0;
    };
    const auto run = [](Replay replay, bool rolling, std::uint32_t token_cap, bool group = true) {
        RollingPrefillBackend backend(replay.lanes, replay.lanes, 23U, 8192U);
        backend.model = {{1.0, 0.01, 0.25}, 1.0, 0.07};
        CohortConfig cfg;
        cfg.burst_admission = true;
        cfg.rolling_prefill = rolling;
        cfg.rolling_prefill_cost = backend.model;
        cfg.forward_prompts = false;
        cfg.context_draft = false;
        cfg.prompt_share = 0.0;
        cfg.prompt_slice = 4096U;
        cfg.prompt_slice_decoding = 1024U;
        cfg.prompt_group.max_rows = 4096U;
        cfg.prompt_group.short_rows = 2049U;
        cfg.max_num_batched_tokens = token_cap;
        if (!group) cfg.prompt_group.mode = PrefillGroupPolicy::Mode::off;
        CohortDecoder decoder(backend, cfg);
        decoder.set_fake_clock(1e-6);
        backend.clock = &decoder;
        std::vector<CohortRequest> requests;
        std::size_t prefill_since_decode = 0;
        std::size_t passes_since_decode = 0;
        std::size_t decode_before_last_prefill = 0;
        for (std::size_t step = 0; step < 256; ++step) {
            if (step < replay.waves.size()) {
                for (std::uint32_t i = 0; i < replay.waves[step]; ++i) {
                    const auto id = static_cast<std::uint32_t>(requests.size() + 1U);
                    const char shape = replay.prompts.at(id - 1U);
                    const auto rows = shape == 'x' ? 3300U : shape == 'l' ? 934U : 398U;
                    requests.push_back({id, std::vector<std::uint32_t>(rows, id + 29U), 96U, {}});
                    decoder.submit(requests.back());
                }
            } else if (decoder.idle()) {
                break;
            }
            const auto passes = backend.passes.size();
            const auto rounds = backend.widths.size();
            decoder.step();
            if (backend.passes.size() != passes) {
                check(backend.passes.size() == passes + 1U, "rolling prefill: at most one dispatch per turn");
                prefill_since_decode += backend.passes.back();
                ++passes_since_decode;
                decode_before_last_prefill = rounds;
            }
            if (rolling && (passes != backend.passes.size() || backend.widths.size() != rounds))
                check(passes_since_decode <= 2U, "rolling prefill: consecutive prefill dispatches are bounded");
            if (step == 0U && !group) prefill_since_decode = 0U;  // no cold grouped iteration to carry
            if (backend.widths.size() != rounds) {
                if (rolling)
                    check(prefill_since_decode + backend.widths.back() <= token_cap,
                          "rolling prefill: anchors and chunks share the iteration cap");
                prefill_since_decode = passes_since_decode = 0U;
            }
        }
        const auto done = decoder.take_finished();
        check(decoder.idle() && done.size() == replay.lanes, "rolling prefill: all requests make progress");
        for (const auto& result : done)
            check(result.error.empty() && result.ids == solo(requests.at(result.id - 1U), 23U),
                  "rolling prefill: ids equal solo per request");
        return std::pair{std::move(backend.passes), decode_before_last_prefill};
    };
    for (const auto& replay : {
        Replay{8, {8, 0, 0}, "slslslsl", 2, 2},
        Replay{32, {1, 13, 18}, "s" "sssssllllllll" "ssssssssssllllllll", 17, 7},
        Replay{64, {1, 3, 60}, "s" "sll" "sssssssssllsllslsllllssllsllllllll"
                             "ssssssssslssslssslllllllll", 51, 14}}) {
        const auto [legacy, legacy_rounds] = run(replay, false, 8192U);
        const auto [rolling, rolling_rounds] = run(replay, true, 8192U);
        check(std::ranges::all_of(rolling, [](auto rows) { return rows <= 4096U; }),
              "rolling prefill: one certified arena per dispatch");
        check(legacy.size() == replay.legacy_passes && rolling.size() == replay.rolling_passes,
              "rolling prefill: replay pass counts");
        std::cout << "rolling prefill C" << replay.lanes << ": " << legacy.size() << " -> " << rolling.size()
                  << " passes, " << legacy_rounds << " -> " << rolling_rounds << " decode turns before last prefill\n";
    }
    const auto [thin, thin_rounds] = run({3, {1, 0, 2}, "sss"}, true, 8192U);
    check(thin == std::vector<std::size_t>{398U, 796U} && thin_rounds == 1U,
          "rolling prefill: a small residual queue keeps its slice");
    const auto [limited, limited_rounds] = run({3, {1, 2, 0}, "sss"}, true, 1000U);
    check(limited == std::vector<std::size_t>{398U, 398U, 398U} && limited_rounds == 1U,
          "rolling prefill: a carried cold pass reduces the next grant");
    const auto [wide_piece, wide_rounds] = run({2, {1, 0, 1}, "sx"}, true, 8192U);
    check(wide_piece == std::vector<std::size_t>{398U, 3300U} && wide_rounds == 1U,
          "rolling prefill: long prompt uses a certified piece and a decode round");
    const auto [chunked, chunked_rounds] = run({2, {1, 1, 0}, "sx"}, true, 600U, false);
    check(chunked.size() == 7U && chunked_rounds == 5U &&
              std::ranges::all_of(chunked, [](auto rows) { return rows <= 599U; }),
          "rolling prefill: safe chunks leave room for the decode anchor");
}

struct TimedPrompt {
    double arrival_ms;
    std::uint32_t rows;
};

struct PrefillReplayResult {
    std::vector<std::size_t> calls;
    std::vector<double> ttft_ms;
    double max_gap_ms = 0.0;
    std::uint64_t gap_overshoots = 0U;
};

PrefillReplayResult replay_prefill(std::span<const TimedPrompt> arrivals, const RollingPrefillCost& cost,
        bool rolling, double gap_ms = 0.0, double gather_ms = 15.0, double first_boundary_idle_ms = 0.0,
        double visible_age = -1.0) {
    const auto width = static_cast<std::uint32_t>(arrivals.size());
    RollingPrefillBackend backend(width, width, 23U, 8192U);
    backend.model = cost;
    CohortConfig cfg;
    cfg.rolling_prefill = rolling;
    cfg.visible_prefill = visible_age >= 0.0;
    cfg.rolling_prefill_cost = cost;
    cfg.unified_token_budget = true;
    cfg.burst_admission = true;
    cfg.forward_prompts = cfg.context_draft = false;
    cfg.prompt_share = 0.0;
    cfg.prompt_slice = 4096U;
    cfg.prompt_slice_decoding = 1024U;
    cfg.prompt_gap_ms = gap_ms;
    cfg.prompt_group.max_rows = 4096U;
    cfg.prompt_group.short_rows = 2049U;
    cfg.max_num_batched_tokens = 8192U;
    CohortDecoder decoder(backend, cfg);
    decoder.set_fake_clock(1e-6);
    backend.clock = &decoder;

    PrefillReplayResult stats;
    stats.ttft_ms.resize(width, -1.0);
    std::vector<double> last_emit(width, -1.0);
    std::vector<CohortRequest> requests;
    std::size_t next = 0;
    backend.advance(std::min(gather_ms, arrivals.back().arrival_ms));
    for (std::size_t step = 0; step < 1024U && (next < arrivals.size() || !decoder.idle()); ++step) {
        if (decoder.idle() && next < arrivals.size())
            backend.advance(std::max(0.0, arrivals[next].arrival_ms - backend.wall_ms));
        while (next < arrivals.size() && arrivals[next].arrival_ms <= backend.wall_ms + 1e-9) {
            const auto i = next++;
            const auto key = static_cast<std::uint32_t>(i) + 32U;
            CohortRequest request{key, std::vector<std::uint32_t>(arrivals[i].rows, key), 128U, {}};
            request.visible_age_ms = [visible_age] { return visible_age; };
            request.publish = [&, i](auto) {
                if (last_emit[i] < 0.0) stats.ttft_ms[i] = backend.wall_ms - arrivals[i].arrival_ms;
                else stats.max_gap_ms = std::max(stats.max_gap_ms, backend.wall_ms - last_emit[i]);
                last_emit[i] = backend.wall_ms;
                return true;
            };
            decoder.submit(request);
            requests.push_back(std::move(request));
        }
        decoder.step();
        if (step == 0U) backend.advance(first_boundary_idle_ms);
    }
    const auto done = decoder.take_finished();
    check(decoder.idle() && done.size() == width, "timed rolling prefill: every admitted request finishes");
    for (const auto& result : done)
        check(result.error.empty() && result.ids == solo(requests.at(result.id - 32U), 23U),
              "timed rolling prefill: complete IDs match solo");
    stats.calls = std::move(backend.passes);
    stats.gap_overshoots = decoder.gap_overshoots();
    return stats;
}

void test_rolling_prefill_defaults_and_tail() {
    const RollingPrefillTestOverride unset(nullptr);
    RollingPrefillBackend backend(3U, 3U, 23U);
    backend.model = {{60.0, 0.06, 19.0}, 17.0, 1.5};
    CohortConfig cfg;
    cfg.rolling_prefill = true;
    cfg.unified_token_budget = cfg.burst_admission = true;
    cfg.forward_prompts = cfg.context_draft = false;
    cfg.prompt_slice = 4096U;
    cfg.prompt_slice_decoding = 1024U;
    cfg.prompt_group.max_rows = 4096U;
    cfg.prompt_group.short_rows = 2049U;
    {
        strix::profile::process_declines().clear();
        CohortDecoder unpriced(backend, cfg);
        const auto declines = strix::profile::process_declines().snapshot();
        check(std::ranges::any_of(declines, [](const auto& entry) {
            return entry.lever == "STRIX_SERVE_ROLLING_PREFILL" && entry.effective == "off";
        }), "unpriced configured rolling default has a refusal receipt");
    }
    cfg.rolling_prefill_cost = backend.model;
    CohortDecoder decoder(backend, cfg);
    decoder.set_fake_clock(1e-6);
    backend.clock = &decoder;
    const auto request = [](std::uint32_t id) {
        return CohortRequest{id, std::vector<std::uint32_t>(398U, id + 29U), 8U, {}};
    };
    decoder.submit(request(1U));
    decoder.submit(request(2U));
    decoder.step();
    check(backend.passes == std::vector<std::size_t>{796U} && backend.widths.empty(),
          "a cold group carries its pass across the next boundary");
    decoder.submit(request(3U));
    backend.advance(450.0);
    decoder.step();
    check(backend.passes.size() == 1U && backend.widths == std::vector<std::size_t>{2U},
          "an overdue singleton tail yields to the two waiting anchors");
    decoder.run();
    const auto done = decoder.take_finished();
    check(done.size() == 3U && backend.passes == std::vector<std::size_t>{796U, 398U},
          "the deferred tail gets its pass on a refreshed deadline");
    for (const auto& result : done)
        check(result.error.empty() && result.ids == solo(request(static_cast<std::uint32_t>(result.id)), 23U),
              "tail deferral keeps the complete solo continuation");
}

void test_rolling_prefill_deadline() {
    const RollingPrefillCost cost{{60.0, 0.06, 19.0}, 17.0, 1.5};
    const TimedPrompt arrivals[] = {{0.0, 398U}, {140.0, 398U}};
    const auto early = replay_prefill(arrivals, cost, true, 150.0, 0.0);
    const auto delayed = replay_prefill(arrivals, cost, true, 150.0, 0.0, 85.0);
    check(early.calls == delayed.calls && early.calls.size() == 2U && delayed.gap_overshoots == 0U,
          "deadline: an elapsed gap defers the second prefill to the next decode round");
    check(delayed.ttft_ms[1] > early.ttft_ms[1] && delayed.max_gap_ms <= 150.0,
          "deadline: charge time since publication before pricing prefill and decode");

    // Both these short prompts fit on a fresh decode deadline one at a time.
    // A group would cross it solely because of the extra per-member cost.
    const TimedPrompt company[] = {{0.0, 398U}, {95.0, 398U}, {95.0, 398U}};
    const auto priced = replay_prefill(company, cost, true, 141.0, 0.0);
    check(priced.calls == std::vector<std::size_t>{398U, 398U, 398U} &&
          priced.max_gap_ms <= 141.0 && priced.gap_overshoots == 0U,
          "explicit gap: price per-member work and keep active decode serviced");
    const TimedPrompt tight_arrivals[] = {{0.0, 398U}, {95.0, 3U}};
    for (const auto width : {4U, 8U}) {
        std::vector<TimedPrompt> staggered(width, {95.0, 64U});
        staggered.front() = {0.0, 398U};
        const auto together = replay_prefill(staggered, cost, true, 250.0, 0.0, 0.0, 0.0);
        check(together.calls == std::vector<std::size_t>{398U, (width - 1U) * 64U} &&
              together.gap_overshoots == 0U, "visible gap: one pass for a staggered short wave");
        const auto buffered = replay_prefill(staggered, cost, true, 250.0, 0.0, 0.0, 162.0);
        check(buffered.calls.size() > together.calls.size(), "buffered IDs cannot refresh visible slack");
    }
    const auto tight = replay_prefill(tight_arrivals, cost, true, 60.0, 0.0);
    check(tight.calls == std::vector<std::size_t>{398U, 1U, 1U, 1U} && tight.gap_overshoots == 3U,
          "deadline: an infeasible target still allows the smallest legal piece to progress");
}

void test_rolling_prefill_packing() {
    const GroupCandidate candidates[] = {{.id = 0U, .rows = 1500U, .arrival_seq = 0U},
        {.id = 1U, .rows = 1800U, .arrival_seq = 1U}, {.id = 2U, .rows = 1500U, .arrival_seq = 2U},
        {.id = 3U, .rows = 700U, .arrival_seq = 3U}};
    PrefillGroupPolicy policy;
    policy.short_rows = 2049U;
    policy.max_rows = 4096U;
    const PrefillGroupCapacity capacity;
    std::vector<std::uint64_t> ids;
    plan_prefill_group(candidates, policy, {}, 1000.0, capacity, ids, 4U);
    check(ids == std::vector<std::uint64_t>{0U, 1U, 3U}, "rolling packing fills a gap past an oversized follower");
    auto aged = std::to_array(candidates);
    aged[2].overtakes = kMaxQueueOvertakes;
    plan_prefill_group(aged, policy, {}, 1000.0, capacity, ids, 4U);
    check(ids == std::vector<std::uint64_t>{0U, 1U}, "rolling packing stops at an aged follower");

    const auto second_pass = [&](std::initializer_list<std::uint32_t> pending, std::uint32_t physical_rows = 4096U) {
        RollingPrefillBackend backend(8U, 8U, 23U);
        backend.pass_rows = physical_rows;
        backend.split_classes = true;
        backend.model = {{1.0, 0.01, 0.25}, 1.0, 0.07};
        CohortConfig cfg;
        cfg.rolling_prefill = true;
        cfg.rolling_prefill_cost = backend.model;
        cfg.burst_admission = true;
        cfg.forward_prompts = cfg.context_draft = false;
        cfg.prompt_slice = 4096U;
        cfg.prompt_slice_decoding = 1024U;
        cfg.prompt_order = PromptOrder::shortest;
        cfg.prompt_group = policy;
        cfg.prompt_group.route_lookahead = 4U;
        CohortDecoder decoder(backend, cfg);
        decoder.set_fake_clock(1e-6);
        backend.clock = &decoder;
        decoder.submit({1U, std::vector<std::uint32_t>(398U, 32U), 8U, {}});
        decoder.step();
        std::uint32_t id = 2U;
        for (const auto rows : pending)
            decoder.submit({id++, std::vector<std::uint32_t>(rows, 32U), 8U, {}});
        decoder.step();
        check(backend.passes.size() == 2U, "rolling packing makes progress beside decode");
        return backend.passes.back();
    };
    check(second_pass({398U, 934U, 398U, 934U, 934U}) == 796U,
          "rolling packing joins the eligible head class across a foreign route");
    check(second_pass({500U, 934U, 398U, 934U, 934U}) == 398U,
          "foreign backlog does not open the wide admission order for a thin head class");
    check(second_pass({398U, 398U, 398U, 398U, 398U}, 1024U) == 796U,
          "rolling packing respects the physical row ceiling with a wider burst offer");
}

void test_recorded_prefill_replay(const char* path) {
    std::ifstream input(path);
    RollingPrefillCost cost;
    if (!(input >> cost.prefill.a_ms >> cost.prefill.b_ms >> cost.prefill.member_ms
                >> cost.decode_fixed_ms >> cost.decode_lane_ms))
        throw std::invalid_argument("recorded prefill replay: missing calibration");
    std::map<std::string, std::vector<TimedPrompt>> cases;
    std::string name;
    TimedPrompt event{};
    while (input >> name >> event.arrival_ms >> event.rows) cases[name].push_back(event);
    if (!input.eof() || cases.empty()) throw std::invalid_argument("recorded prefill replay: invalid arrivals");
    for (const auto& [label, arrivals] : cases) {
        const auto n = arrivals.size();
        if ((n != 8U && n != 32U && n != 64U) || arrivals.front().arrival_ms != 0.0 ||
            !std::ranges::is_sorted(arrivals, {}, &TimedPrompt::arrival_ms))
            throw std::invalid_argument("recorded prefill replay: invalid cohort width or event order");
        const auto off = replay_prefill(arrivals, cost, false);
        const auto on = replay_prefill(arrivals, cost, true);
        const double off_ttft = *std::ranges::max_element(off.ttft_ms);
        const double on_ttft = *std::ranges::max_element(on.ttft_ms);
        const double bound = cost.prefill.ms(4096U, 8U) + cost.decode_ms(n);
        std::cout << label << " n=" << n << " calls=" << off.calls.size() << '/' << on.calls.size()
                  << " max_ttft_ms=" << off_ttft << '/' << on_ttft
                  << " max_gap_ms=" << off.max_gap_ms << '/' << on.max_gap_ms
                  << " bound_ms=" << bound << " overshoots=" << on.gap_overshoots << '\n';
        check(n == 8U ? on.calls.size() == 2U && off.calls.size() == 2U : on.calls.size() * 4U <= off.calls.size() * 3U,
              label + ": rolling preserves C8 and reduces calls at width");
        check(n == 8U ? on_ttft <= off_ttft + 0.01 : on_ttft <= off_ttft * 0.75,
              label + ": rolling preserves C8 TTFT and improves maximum TTFT at width in the replay");
        check(on.max_gap_ms <= bound + 0.01 && on.gap_overshoots == 0U, label + ": calibrated emission gap bound");
    }
}

void test_sliced_integer_prompts_run_solo() {
    class SlicedBackend final : public GroupCountBackend {
    public:
        using GroupCountBackend::GroupCountBackend;
        PrefillGroupCapacity prompt_group_capacity() const override {
            return {.members = lanes_, .rows = 128U, .member_rows = 64U,
                    .rejected_class_mask = kResidentGroupRejected, .route_refusal = resident_prefill_group_route_refusal};
        }
        std::uint32_t prompt_route_class(std::uint64_t rows) const override {
            return resident_prefill_group_route(0U, true, {.integer_class = rows == 18U});
        }
        void prefill_group(std::span<const CohortPrompt> members) override {
            for (const auto& member : members)
                check(member.tokens.size() != 18U, "sliced integer prompt never reaches the grouped executor");
            ++groups;
            CohortBackend::prefill_group(members);
        }
        unsigned groups = 0U;
    };
    SlicedBackend backend(4U, 4U, 97U);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 64U;
    cfg.admission = QueueSelection::fifo;
    cfg.prompt_order = PromptOrder::short_class;
    CohortDecoder decoder(backend, cfg);
    std::vector<CohortRequest> requests;
    for (const auto rows : {18U, 18U, 19U, 19U}) {
        requests.push_back({requests.size(), std::vector<std::uint32_t>(rows, 17U), 4U, {}});
        decoder.submit(requests.back());
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == requests.size() && backend.groups == 1U, "only the BF16 prompts reach the grouped executor");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(requests.at(result.id), 97U),
              "sliced integer refusal retains the solo IDs");
}

// The constructor's checks are one shared function a launcher can call before device work (validate_prompt_pieces).
void test_piece_validation() {
    const PromptPieceRule rule{16, 16};
    CohortConfig cfg;
    cfg.prompt_slice = 8192;
    cfg.prompt_slice_decoding = 512;
    cfg.prompt_gap_ms = 1000.0;
    cfg.prompt_share = 0.0;
    bool ok = true;
    try { validate_prompt_pieces(cfg, rule, 8192); } catch (const std::invalid_argument&) { ok = false; }
    check(ok, "validation: the gfx1151 schedule is admitted");
    const auto refused = [&](CohortConfig c, PromptPieceRule r, std::uint64_t chunk) {
        try { validate_prompt_pieces(c, r, chunk); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    CohortConfig c = cfg;
    c.prompt_slice_decoding = 32;  // 32 <= 2 x 16 + 16
    check(refused(c, rule, 8192), "validation: a decoding slice below the piece rule");
    c = cfg;
    c.prompt_slice_decoding = 8192;  // at the nominal chunk: no piece
    check(refused(c, rule, 8192), "validation: a decoding slice at the prompt slice");
    check(refused(cfg, PromptPieceRule{}, 8192), "validation: no piece rule");
    check(refused(cfg, rule, 4096), "validation: the prompt slice is not one backend chunk");
    c = cfg;
    c.prompt_slice_decoding = 0;
    check(refused(c, rule, 0), "validation: a gap without pieces");
    c = cfg;
    c.prompt_share = -1.0;
    check(refused(c, rule, 8192), "validation: a negative share");
    c = cfg;
    c.prompt_gap_ms = std::numeric_limits<double>::infinity();
    check(refused(c, rule, 8192), "validation: an infinite gap");
}

// The served chunk ladder (load_with_chunk_ladder): the largest candidate whose whole load keeps the incumbent's slot
// capacity; the returned service is the last one loaded; one line names a change. Slots per chunk are a table here.
void test_chunk_ladder() {
    struct Service {
        std::uint32_t chunk = 0;
    };
    using Admission = ChunkAdmission<Service>;
    const std::vector<std::uint32_t> chunks{8192U, 2048U, 128U};
    struct Case {
        const char* name;
        std::map<std::uint32_t, std::uint32_t> slots;  // admitted slots per chunk (0 = declined / refused)
        std::map<std::uint32_t, std::uint32_t> bound;  // host bound per chunk (default: the slots)
        bool oom_first;
        std::uint32_t kept;
        std::vector<std::uint32_t> loads;
        bool line;
    };
    const std::vector<Case> cases{
        {"roomy: the tall chunk at the cap",
         {{8192U, 32U}, {2048U, 32U}, {128U, 32U}}, {}, false, 8192U, {8192U}, false},
        {"tight: the tall chunk loses slots, 2048 keeps them",
         {{8192U, 20U}, {2048U, 30U}, {128U, 30U}}, {}, false, 2048U, {8192U, 128U, 2048U}, true},
        {"tighter: only the incumbent keeps its slots (bound skips 2048)",
         {{8192U, 10U}, {2048U, 20U}, {128U, 30U}}, {}, false, 128U, {8192U, 128U}, true},
        {"loose bound: 2048 loaded, short, the incumbent again",
         {{8192U, 10U}, {2048U, 20U}, {128U, 30U}}, {{2048U, 31U}}, false, 128U, {8192U, 128U, 2048U, 128U}, true},
        {"tall chunk refused by device memory, 2048 keeps the slots",
         {{8192U, 0U}, {2048U, 12U}, {128U, 12U}}, {}, true, 2048U, {8192U, 128U, 2048U}, true},
        {"capacity not memory bound: equal slots keep the tall chunk",
         {{8192U, 8U}, {2048U, 8U}, {128U, 8U}}, {}, false, 8192U, {8192U, 128U, 8192U}, false},
    };
    for (const auto& c : cases) {
        std::vector<std::uint32_t> loads;
        std::ostringstream log;
        const auto kept = load_with_chunk_ladder(std::span<const std::uint32_t>(chunks), 32U, log,
            [&](std::uint32_t chunk, bool last) {
                loads.push_back(chunk);
                if (c.oom_first && chunk == chunks.front()) throw strix::DeviceAllocationError("out of memory", 2);
                check(last == (chunk == chunks.back()),
                      std::string("ladder: only the incumbent is the last load: ") + c.name);
                return Admission{Service{chunk}, c.slots.at(chunk)};
            },
            [&](std::uint32_t chunk) { return c.bound.contains(chunk) ? c.bound.at(chunk) : c.slots.at(chunk); });
        check(kept.chunk == c.kept && kept.service.chunk == c.kept && kept.slots == c.slots.at(c.kept),
              std::string("ladder: kept chunk: ") + c.name);
        check(loads == c.loads, std::string("ladder: load order: ") + c.name);
        check(loads.back() == c.kept, std::string("ladder: the kept service is the last load: ") + c.name);
        check(log.str().empty() == !c.line, std::string("ladder: one line per change: ") + c.name);
    }
    // A pressure candidate must keep the incumbent's slot count, even when it could load with fewer.
    const auto ladder = prefill_chunk_ladder(8192U, 2048U, 128U, 4096U);
    std::vector<std::uint32_t> intermediate_loads;
    std::ostringstream intermediate_log;
    const auto intermediate = load_with_chunk_ladder(ladder.view(), 32U, intermediate_log,
        [&](std::uint32_t chunk, bool) {
            intermediate_loads.push_back(chunk);
            return Admission{Service{chunk}, chunk == 8192U ? 16U : 24U};
        }, [](std::uint32_t) { return 24U; });
    check(intermediate.chunk == 4096U && intermediate.slots == 24U &&
          intermediate_loads == std::vector<std::uint32_t>{8192U, 128U, 4096U},
          "ladder: intermediate keeps the incumbent capacity");
    check(prefill_chunk_ladder(4096U, 2048U, 128U, 4096U).count == 3U &&
          prefill_chunk_ladder(8192U, 0U, 128U, 4096U).count == 1U,
          "ladder: duplicate and explicit intermediates are ignored");
    // One candidate (an explicit chunk): one load, the caller's refusals apply (last = true).
    std::ostringstream log;
    const std::array<std::uint32_t, 1> one{512U};
    bool final_load = false;
    const auto kept = load_with_chunk_ladder(std::span<const std::uint32_t>(one), 32U, log,
        [&](std::uint32_t chunk, bool last) { final_load = last; return Admission{Service{chunk}, 1U}; },
        [](std::uint32_t) { return 0U; });
    check(kept.chunk == 512U && final_load && log.str().empty(), "ladder: one candidate is the final load");

    // Auto capacity can keep the CLI chunk with fewer than its cap. A lower
    // memory limit searches the ladder for useful concurrency, then the best
    // capacity the incumbent can actually hold.
    const auto automatic = [&](std::array<std::uint32_t, 3> slots, std::uint32_t expected,
                               std::vector<std::uint32_t> order) {
        std::vector<std::uint32_t> loaded;
        std::ostringstream receipt;
        const auto capacity = [&](std::uint32_t chunk) {
            return slots[static_cast<std::size_t>(std::ranges::find(chunks, chunk) - chunks.begin())];
        };
        const auto chosen = load_with_chunk_ladder(std::span<const std::uint32_t>(chunks), 16U, receipt,
            [&](std::uint32_t chunk, bool) {
                loaded.push_back(chunk);
                return Admission{Service{chunk}, capacity(chunk)};
            }, capacity, 8U);
        check(chosen.chunk == expected && chosen.slots == capacity(expected) && loaded == order,
              "ladder: workload target under memory pressure");
    };
    automatic({16U, 16U, 16U}, 8192U, {8192U});
    automatic({8U, 16U, 16U}, 8192U, {8192U});
    automatic({7U, 9U, 16U}, 2048U, {8192U, 128U, 2048U});
    automatic({5U, 5U, 5U}, 8192U, {8192U, 128U, 8192U});
    automatic({5U, 7U, 16U}, 128U, {8192U, 128U});
}

// Fault injection: a backend that throws once at one chosen call. Every path must leave the decoder usable: the failing
// request is reported (or, for the optional prefix capture, still delivered), the lane is released, the reserved bytes
// return (a one-request budget admits the next request) and later requests decode their solo ids.
class FaultBackend final : public FakeBackend {
public:
    using FakeBackend::FakeBackend;
    bool bind = false, restore_throws = false, capture_throws = false, verify_throws = false, commit_throws = false;
    bool verify_contract = false, release_throws = false;
    void release(std::uint32_t lane) override {
        FakeBackend::release(lane);
        if (std::exchange(release_throws, false)) throw std::runtime_error("injected release failure");
    }
    void bind_lane(std::uint32_t, std::uint64_t, std::span<const std::uint32_t>) override {
        if (std::exchange(bind, false)) throw std::runtime_error("injected bind_lane failure");
    }
    std::uint64_t restore(std::uint32_t, std::span<const std::uint32_t>) override {
        if (std::exchange(restore_throws, false)) throw std::runtime_error("injected restore failure");
        return 0;
    }
    void capture(std::uint32_t, std::span<const std::uint32_t>) override {
        if (std::exchange(capture_throws, false)) throw std::runtime_error("injected capture failure");
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (std::exchange(verify_throws, false)) throw std::runtime_error("injected verify failure");
        if (std::exchange(verify_contract, false)) throw std::logic_error("injected verify contract violation");
        FakeBackend::verify(groups, tokens, top);
    }
    void commit(std::span<const std::uint32_t> accept) override {
        if (std::exchange(commit_throws, false)) {
            window_.clear();
            throw std::runtime_error("injected commit failure");
        }
        FakeBackend::commit(accept);
    }
};

CohortRequest fault_request(std::uint64_t id, std::uint32_t vocab) {
    CohortRequest r;
    r.id = id;
    for (std::uint32_t k = 0; k < 4; ++k) r.prompt.push_back((static_cast<std::uint32_t>(id) + k) % vocab);
    r.max_tokens = 6;
    r.traits = {1U};  // a request with traits reaches bind_lane
    return r;
}

// `failed`: how many of the first two requests must report an error; `both`: both requests share the failing forward.
void fault_scenario(const char* name, const std::function<void(FaultBackend&)>& arm, std::size_t failed, bool both) {
    const std::uint32_t vocab = 23;
    FaultBackend be(4, 32, vocab);
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.max_draft = 0;
    cfg.position_bytes = 1000;
    cfg.lane_bytes = 5000;
    cfg.memory_budget = both ? 32000 : 16000;  // (4 + 6 + 1) * 1000 + 5000 = 16000 per request
    CohortDecoder dec(be, cfg);
    arm(be);
    const auto a = fault_request(1, vocab), b = fault_request(2, vocab);
    dec.submit(a);
    dec.submit(b);
    bool threw = false;
    for (int s = 0; s < 200 && !dec.idle(); ++s) {
        try {
            dec.step();
        } catch (const std::exception&) {
            threw = true;
            break;
        }
    }
    check(!threw, std::string(name) + ": step() does not throw");
    check(dec.idle(), std::string(name) + ": decoder drained after the fault");
    check(dec.live() == 0, std::string(name) + ": no lane left mounted");
    // a later request is admitted into the freed lane and budget, and decodes its solo ids
    const auto c = fault_request(3, vocab), d = fault_request(4, vocab);
    dec.submit(c);
    dec.submit(d);
    for (int s = 0; s < 200 && !dec.idle(); ++s) {
        try {
            dec.step();
        } catch (const std::exception&) {
            break;
        }
    }
    const auto res = dec.take_finished();
    std::map<std::uint64_t, const CohortResult*> by_id;
    for (const auto& r : res) by_id[r.id] = &r;
    std::size_t errors = 0;
    for (const auto& id : {1ULL, 2ULL})
        if (by_id.count(id) && !by_id[id]->error.empty()) ++errors;
    check(by_id.count(1) && by_id.count(2), std::string(name) + ": both first requests are reported");
    check(errors == failed, std::string(name) + ": failed request count " + std::to_string(errors));
    for (const auto* q : {&c, &d}) {
        const auto it = by_id.find(q->id);
        check(it != by_id.end() && it->second->error.empty() && it->second->ids == solo(*q, vocab),
              std::string(name) + ": later request " + std::to_string(q->id) + " decodes its solo ids");
    }
    check(be.releases == 4, std::string(name) + ": every admitted lane released (" + std::to_string(be.releases) + ")");
    (void)both;
}

void test_backend_faults() {
    fault_scenario("fault bind_lane", [](FaultBackend& be) { be.bind = true; }, 1, false);
    fault_scenario("fault restore", [](FaultBackend& be) { be.restore_throws = true; }, 1, false);
    fault_scenario("fault capture", [](FaultBackend& be) { be.capture_throws = true; }, 0, false);
    fault_scenario("fault verify", [](FaultBackend& be) { be.verify_throws = true; }, 1, true);
    fault_scenario("fault commit", [](FaultBackend& be) { be.commit_throws = true; }, 1, true);
    // A contract violation stays the error that leaves the decoder even when a release fails during its cleanup.
    {
        FaultBackend be(4, 32, 23);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.max_draft = 0;
        CohortDecoder dec(be, cfg);
        be.verify_contract = true;
        be.release_throws = true;
        dec.submit(fault_request(1, 23));
        std::string caught = "none";
        for (int s = 0; s < 200 && !dec.idle() && caught == "none"; ++s) {
            try {
                dec.step();
            } catch (const std::logic_error& e) {
                caught = std::string("logic_error: ") + e.what();
            } catch (const std::exception& e) {
                caught = std::string("other: ") + e.what();
            }
        }
        check(caught == "logic_error: injected verify contract violation",
              "fault verify contract + release failure: the contract error is rethrown (" + caught + ")");
        check(dec.live() == 0, "fault verify contract + release failure: the lane is retired");
    }
}

// Round arms (CohortConfig::round_arms): a backend whose draft rows cost more than the tokens they add (the C8 verify
// priced far above its plain step) moves the regime to "off"; one whose draft rows are nearly free keeps "drafts".
// Either way every request's ids equal its solo run, and the switch off keeps the drafted schedule.
void test_round_arms() {
    struct Priced : FakeBackend {
        Priced(double fixed, double per_row) : FakeBackend(4, 32, 23), fixed_(fixed), per_row_(per_row) {}
        void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) override {
            FakeBackend::verify(groups, tokens, top);
            // a drafted round pays a flat per-round cost (per-lane drafter chains) on top of its rows
            const bool drafted = tokens.size() > groups.size();
            if (clock) clock->advance_fake_clock(fixed_ + (drafted ? per_row_ * 20.0 : 0.0) + 0.1 * static_cast<double>(tokens.size()));
        }
        CohortDecoder* clock = nullptr;
        double fixed_, per_row_;
    };
    const std::uint32_t vocab = 23;
    for (const bool dear : {true, false}) {
        for (const auto& [enabled, exact] : {std::pair{true, false}, std::pair{false, false}, std::pair{true, true}}) {
            Priced be(10.0, dear ? 12.0 : 0.0);
            CohortConfig cfg;
            cfg.prior = {13.3, 0.113, 0.13, 0.0};
            cfg.round_arms.enabled = enabled;
            cfg.exact_schedule = exact;
            cfg.deterministic_mixed_rounds = false;
            cfg.fit_min_steps = 2U;
            CohortDecoder dec(be, cfg);
            be.clock = &dec;
            dec.set_fake_clock(1e-6);
            std::vector<CohortRequest> reqs;
            for (std::uint32_t i = 0; i < 4; ++i) {
                CohortRequest r;
                r.id = 500 + i;
                for (std::uint32_t k = 0; k < 6; ++k) r.prompt.push_back((i * 3U + k) % vocab);
                r.max_tokens = 200;
                reqs.push_back(r);
            }
            for (const auto& r : reqs) dec.submit(r);
            dec.run();
            const auto res = dec.take_finished();
            const std::string name = std::string("round arms ") + (dear ? "dear" : "cheap") +
                (exact ? " EXACT" : enabled ? "" : " off");
            check(res.size() == reqs.size(), name + ": every request finished");
            for (const auto& r : res)
                check(r.ids == solo(reqs.at(r.id - 500), vocab), name + ": ids == solo for " + std::to_string(r.id));
            const auto off = dec.round_arm_rounds(2), drafts = dec.round_arm_rounds(0);
            const auto cost = dec.cost();
            if (exact) {
                check(off == 0U && drafts == 0U && dec.round_arm_rounds(1) == 0U, name + ": no measured round arm");
                check(cost.fixed_ms == cfg.prior.fixed_ms && cost.row_ms == cfg.prior.row_ms &&
                      cost.lane_ms == cfg.prior.lane_ms, name + ": measured wall time does not replace the prior");
            } else if (!enabled) check(off == 0 && drafts == 0, name + ": no regime chose");
            else if (dear) check(off > 3 * drafts, name + ": the dear regime runs without drafts (" + std::to_string(off) + " off, " + std::to_string(drafts) + " drafts)");
            else check(drafts > 3 * off, name + ": the cheap regime keeps its drafts (" + std::to_string(drafts) + " drafts, " + std::to_string(off) + " off)");
            if (!exact && !dear && !enabled)
                check(cost.row_ms != cfg.prior.row_ms, name + ": fixture measures a fit distinct from the prior");
            std::cout << name << ": rounds drafts " << drafts << " off " << off << " " << dec.round_arms_receipt(4) << std::endl;
        }
    }
}

void test_long_queue_and_credits() {
    struct Entry { unsigned size, id, overtakes = 0; };
    std::deque<Entry> queue;
    for (unsigned i = 0; i < 164U; ++i) queue.push_back({i % 9U, i});
    const auto pick = [&](QueueSelection order, bool eligible_first = true) {
        return select_waiting(queue, order, [](const Entry& e) { return e.size; },
                              [](Entry& e) -> unsigned& { return e.overtakes; }, queue.size(),
                              [eligible_first](const Entry& e) { return e.id != 0U || eligible_first; });
    };
    for (unsigned i = 0; i < kMaxQueueOvertakes; ++i) {
        const auto chosen = pick(QueueSelection::long_first);
        check(queue.at(chosen).id == 8U + 9U * i, "longest ties preserve arrival order");
        queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(chosen));
    }
    check(pick(QueueSelection::long_first, false) == queue.size(), "aged request keeps priority while blocked");
    check(pick(QueueSelection::long_first) == 0U, "aged request takes the next free slot");
    check(pick(QueueSelection::fifo) == 0U, "fifo retains original order");
    check(cohort_lane_bytes(64U, 16U, 200U, 31U) == 831U &&
          cohort_lane_bytes(65U, 16U, 200U, 31U) == 1031U, "page-rounded credits across boundary");
    const auto limit = std::numeric_limits<std::uint64_t>::max();
    check(cohort_lane_bytes(1U, 1U, limit - 1U, 1U) == limit &&
          !cohort_lane_bytes(1U, 1U, limit, 1U), "one-byte capacity overflow refused");
    FakeBackend backend(1U, 1U, 13U);
    CohortConfig cfg;
    cfg.memory_budget = limit;
    cfg.position_bytes = limit;
    CohortDecoder decoder(backend, cfg);
    decoder.submit({17U, {1U, 2U}, 4U, {}});
    const auto results = decoder.take_finished();
    check(results.size() == 1U && !results.front().error.empty(), "impossible reservation refused before admission");
}

class AbortBackend : public FakeBackend {
public:
    AbortBackend() : FakeBackend(2U, 2U, 13U) {}
    bool after_verify = false;
    std::vector<std::uint32_t> keeps = {99U, 99U};  // last kept rows per lane; 99 = never committed / aborted
    [[nodiscard]] bool aborts_verify_lanes() const override { return true; }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        for (const auto& group : groups)
            check(group.generation != 0U && group.position == ctx_[group.lane].size(),
                  "round carries active generation and committed position");
        FakeBackend::verify(groups, tokens, top);
        after_verify = true;
    }
    void commit_or_abort(std::span<const std::uint32_t> keep) override {
        // Per lane (the decoder may verify the two lanes in one round or in two).
        for (std::size_t g = 0; g < window_.size(); ++g) keeps.at(window_[g].first) = keep[g];
        for (std::size_t g = 0; g < window_.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + keep[g]);
        }
        window_.clear();
    }
};

void test_verify_cancellation() {
    AbortBackend backend;
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.max_draft = 0;
    CohortDecoder decoder(backend, cfg);
    CohortRequest first{91U, {1U, 2U}, 1U, {}};
    CohortRequest second{92U, {2U, 3U}, 1U, {}};
    first.cancelled = [&] { return backend.after_verify; };
    decoder.submit(first);
    decoder.submit(second);
    decoder.run();
    check(backend.keeps == std::vector<std::uint32_t>{0U, 1U}, "cancelled verify lane aborts while its peer commits");
    for (const auto& result : decoder.take_finished()) {
        if (result.id == first.id)
            check(result.cancelled && result.ids.empty(), "aborted lane publishes no ids");
        else
            check(result.ids == solo(second, 13U), "peer lane retains solo ids");
    }
}


// mixed_why: a backend whose drafted rounds run a slow route (an eager multi-row pass beside a graph-replayed plain
// round). The draft premium gate must stop buying the draft rows; ids stay solo. Width bands share one regime.
class SlowDraftBackend : public FakeBackend {
public:
    using FakeBackend::FakeBackend;
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        bool drafted = false;
        for (const auto& g : groups) drafted = drafted || g.rows > 1U;
        FakeBackend::verify(groups, tokens, top);
        drafted_rounds += drafted ? 1U : 0U;
        // Same modelled cost as the dear arm in test_round_arms; independent of runner load.
        clock->advance_fake_clock(10.0 + (drafted ? 240.0 : 0.0) + 0.1 * static_cast<double>(tokens.size()));
    }
    CohortDecoder* clock = nullptr;
    std::uint64_t drafted_rounds = 0;
};

void test_draft_premium_gate(bool price_mixed, bool gate = true) {
    const std::uint32_t vocab = 23, lanes = 4;
    SlowDraftBackend be(lanes, 32, vocab);
    CohortConfig cfg;
    check(cfg.draft_premium, "premium: the incumbent gate is on by default");
    cfg.draft_premium = gate;
    cfg.context_draft = true;
    cfg.prior = {13.3, 0.113, 0.13, 0.0};
    cfg.price_mixed_rows = price_mixed;
    cfg.learn_cost = price_mixed;
    // Exercise the row pricing independently of the round selector switching to its off arm.
    cfg.round_arms.min_round_ms = 1000.0;
    CohortDecoder dec(be, cfg);
    be.clock = &dec;
    dec.set_fake_clock(1e-6);
    // Use the recurrent draft workload of the dear-arm fixture, not an arbitrary
    // prompt that may run out of lookup proposals before the premium can be tested.
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < lanes; ++i) {
        CohortRequest r;
        r.id = 300 + i;
        for (std::uint32_t k = 0; k < 6; ++k) r.prompt.push_back((i * 3U + k) % vocab);
        r.max_tokens = 200;
        reqs.push_back(r);
        dec.submit(r);
    }
    dec.run();
    const auto results = dec.take_finished();
    check(results.size() == reqs.size(), "premium: every request finished");
    for (const auto& r : results)
        check(r.error.empty() && r.ids == solo(reqs.at(r.id - 300), vocab), "premium: ids == solo " + std::to_string(r.id));
    if (!gate) {
        // Default: no all-lane strip; every decoding lane keeps its drafts and the ids stay solo (scheduling only).
        check(dec.premium_stripped_rounds() == 0U, "premium off: no round is stripped");
        check(be.drafted_rounds != 0U, "premium off: lanes draft");
        std::cout << "draft premium off: forwards " << be.forwards << " drafted " << be.drafted_rounds << '\n';
        return;
    }
    if (price_mixed)
        check(be.drafted_rounds != 0U, "mixed price: a drafted round was measured");
    else
        check(dec.premium_stripped_rounds() > 0U, "premium: drafted rounds that do not pay are stripped");
    check(be.drafted_rounds < be.forwards / 2U, "premium: most rounds run plain");
    check(!dec.round_arms_receipt(4).empty() && dec.round_arms_receipt(4) == dec.round_arms_receipt(5),
          "bands: 4 and 5 lanes share one populated regime");
    std::cout << "draft premium: forwards " << be.forwards << " drafted " << be.drafted_rounds << " stripped "
              << dec.premium_stripped_rounds() << '\n';
}

// mixed_why: prose lanes whose lookups are barren go cold (observe only); ids stay solo and the copy lanes still draft.
void test_cold_lookup() {
    const auto prose = run_drain(true, 2, 4);
    check(prose.drafted > 0, "cold lookup: copy lanes keep drafting");
}

// The shared lane-speculation regime: widths 1..max_live keep the engine's per-live depth, every wider width drafts 0;
// an empty table (the full cap everywhere) is spelled out; the switch default follows drafts_available.
void test_lane_spec_regime() {
    using strix::serve::cap_draft_by_live;
    using strix::spec::draft_depth_for_lanes;
    check(strix::serve::kLaneSpecRegimeMaxLive == 4U, "regime: measured width 4");
    check(strix::serve::lane_spec_regime_max_live() == 4U, "regime: default without the A/B switch");
    std::vector<std::uint32_t> empty;
    cap_draft_by_live(empty, 4U, 6U);
    check(empty == std::vector<std::uint32_t>{6U, 6U, 6U, 6U, 0U}, "regime: empty table");
    std::vector<std::uint32_t> short_table{7U, 2U};
    cap_draft_by_live(short_table, 4U, 7U);
    check(short_table == std::vector<std::uint32_t>{7U, 2U, 2U, 2U, 0U}, "regime: last entry extends to the regime");
    std::vector<std::uint32_t> wide{7U, 5U, 3U, 3U, 2U, 2U, 1U, 1U};
    cap_draft_by_live(wide, 4U, 7U);
    for (std::uint32_t live = 1U; live <= 64U; ++live) {
        const auto want = live <= 4U ? std::vector<std::uint32_t>{7U, 5U, 3U, 3U}[live - 1U] : 0U;
        check(draft_depth_for_lanes(wide, live, 7U) == want, "regime: depth at live " + std::to_string(live));
    }
    std::vector<std::uint32_t> ends_plain{3U, 0U};
    cap_draft_by_live(ends_plain, 4U, 3U);
    check(draft_depth_for_lanes(ends_plain, 3U, 3U) == 0U && draft_depth_for_lanes(ends_plain, 9U, 3U) == 0U,
          "regime: a table that already ends plain stays plain");
    check(strix::serve::lane_spec_switch("STRIX_TEST_UNSET_LANE_SPEC_SWITCH", true), "regime: default on with drafts");
    check(!strix::serve::lane_spec_switch("STRIX_TEST_UNSET_LANE_SPEC_SWITCH", false), "regime: off without drafts");
    check(strix::serve::lane_spec_by_regime("STRIX_TEST_UNSET_LANE_SPEC_SWITCH"), "regime: unset switch runs the regime");
    strix::serve::CohortConfig config;
    config.max_draft = 7U;
    config.max_draft_by_live = {7U, 3U};
    config.lane_speculation.max_live = 32U;
    strix::serve::apply_lane_spec_regime(config);
    check(config.lane_speculation.max_live == 4U, "regime: lone-lane speculator stops above the regime");
    check(strix::serve::max_draft_for_live(config, 4U) == 3U && strix::serve::max_draft_for_live(config, 5U) == 0U &&
          strix::serve::max_draft_for_live(config, 64U) == 0U, "regime: no drafts above the regime");
    check(strix::serve::lookup_draft_max_live() == 0U, "regime: lookup_draft_max_live defaults to 0 (conservative)");
    check(config.device_draft_max_live == 0U, "regime: default apply_lane_spec_regime leaves device_draft_max_live 0");

    // Opt-in hybrid lookup (STRIX_SERVE_LOOKUP_MAX_LIVE): paid device drafts stay capped at <= regime while
    // free lookup drafts stay open up to lookup_draft_max_live (e.g. C=5..32 for SoT v2).
    {
        struct ScopedLookupEnv {
            const char* name;
            explicit ScopedLookupEnv(const char* n, const char* v) : name(n) { set(v); }
            ~ScopedLookupEnv() { set(nullptr); }
            void set(const char* v) const {
#ifdef _WIN32
                _putenv_s(name, v ? v : "");
#else
                if (v) setenv(name, v, 1);
                else unsetenv(name);
#endif
            }
        };
        const ScopedLookupEnv env("STRIX_SERVE_LOOKUP_MAX_LIVE", "16");
        check(strix::serve::lookup_draft_max_live() == 16U, "regime: STRIX_SERVE_LOOKUP_MAX_LIVE=16 parsed");

        strix::serve::CohortConfig hybrid;
        hybrid.context_draft = true;
        hybrid.max_draft = 7U;
        hybrid.max_draft_by_live = {7U, 3U};
        hybrid.lane_speculation.max_live = 32U;
        strix::serve::apply_lane_spec_regime(hybrid);
        check(hybrid.lane_speculation.max_live == 4U,
              "hybrid lookup: lone-lane speculator remains capped at regime (4)");
        check(hybrid.device_draft_max_live == 4U,
              "hybrid lookup: paid device drafter capped at regime (4)");
        check(strix::serve::max_draft_for_live(hybrid, 4U) == 3U &&
              strix::serve::max_draft_for_live(hybrid, 5U) == 3U &&
              strix::serve::max_draft_for_live(hybrid, 16U) == 3U &&
              strix::serve::max_draft_for_live(hybrid, 17U) == 0U,
              "hybrid lookup: free lookup stays open for C=5..16 and stops at C=17");

        strix::serve::CohortConfig no_ctx;
        no_ctx.context_draft = false;
        no_ctx.max_draft = 7U;
        no_ctx.lane_speculation.max_live = 32U;
        strix::serve::apply_lane_spec_regime(no_ctx);
        check(no_ctx.device_draft_max_live == 0U &&
              strix::serve::max_draft_for_live(no_ctx, 5U) == 0U,
              "hybrid lookup: ignored when context_draft is disabled");
    }
}

namespace {

class OverlapBackend final : public FakeBackend {
public:
    OverlapBackend() : FakeBackend(2U, 2U, 23U) {}

    bool supports_decode_overlap() const override { return true; }
    void with_decode_overlap(DecodeOverlap& overlap, const std::function<void()>& forward) override {
        ++bindings;
        overlap.bind(current_, forward);
        check(overlap.prepared() && current_ == nullptr, "overlap ran once and unbound before returning");
    }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        for (std::size_t k = 0; k < groups.size(); ++k) {
            const auto& group = groups[k];
            check(group.rows == 1U && group.offset == k && group.position == ctx_.at(group.lane).size(),
                  "overlap uses the live slot, position and input offset");
            generation_.at(group.lane) = group.generation;
            position_.at(group.lane) = group.position;
        }
        if (current_) {
            check(!current_->prepared(), "overlap starts with a new continuation");
            current_->prepare_next();
            current_->prepare_next();
        }
        FakeBackend::verify(groups, tokens, top);
        for (std::size_t k = 0; k < groups.size(); ++k) pick_.at(groups[k].lane) = top[k];
    }

    bool samples_on_device() const override { return true; }
    bool samples_in_round() const override { return true; }
    void sample_round(std::span<CohortSample> lanes) override {
        for (auto& sample : lanes) {
            check(sample.sampler && sample.sampler->policy().temperature > 0.0F &&
                  sample.generation == generation_.at(sample.lane) && sample.position == position_.at(sample.lane) + 1U,
                  "overlap keeps the current sampler, slot generation and decision position");
            sample.token = pick_.at(sample.lane);
            ++sampled;
        }
    }

    std::uint64_t bindings = 0, sampled = 0;

private:
    DecodeOverlap* current_ = nullptr;
    std::array<std::uint64_t, 2> generation_{}, position_{};
    std::array<std::uint32_t, 2> pick_{};
};

class WindowOverlapBackend final : public FakeBackend {
public:
    WindowOverlapBackend() : FakeBackend(2U, 8U, 23U) {}
    bool supports_decode_overlap() const override { return true; }
    void with_decode_overlap(DecodeOverlap& overlap, const std::function<void()>& forward) override {
        overlap.bind(current_, forward);
    }
    bool device_drafts() const override { return true; }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probability) override {
        auto sequence = ctx_.at(lane);
        check(!sequence.empty(), "window has a prompt");
        sequence.push_back(pending_.at(lane));
        for (std::uint32_t r = 0; r < room; ++r) {
            const auto greedy = next_id(sequence, 23U);
            const auto id = r < lane + 1U ? greedy : (greedy + 1U) % 23U;
            ids.push_back(id);
            probability.push_back(1.0);
            sequence.push_back(id);
        }
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> picks) override {
        if (current_) current_->prepare_next();
        for (const auto& group : groups) {
            check(group.position == ctx_.at(group.lane).size(), "window reuse keeps the committed frontier");
            window_rows.at(group.lane) = group.rows;
        }
        FakeBackend::verify(groups, tokens, picks);
        for (const auto& group : groups)
            std::ranges::copy(picks.subspan(group.offset, group.rows), staged_.at(group.lane).begin());
    }
    void commit(std::span<const std::uint32_t> keep) override {
        for (std::size_t k = 0; k < keep.size(); ++k) {
            const auto lane = window_.at(k).first;
            pending_.at(lane) = staged_.at(lane).at(keep[k] - 1U);
            if (keep[k] > 1U && keep[k] < window_rows.at(lane)) ++partial;
        }
        FakeBackend::commit(keep);
    }
    void release(std::uint32_t lane) override {
        committed.at(lane) = ctx_.at(lane);
        FakeBackend::release(lane);
    }

    std::array<std::uint32_t, 2> pending_{2U, 8U};
    std::array<std::vector<std::uint32_t>, 2> committed;
    unsigned partial = 0;

private:
    DecodeOverlap* current_ = nullptr;
    std::array<std::uint32_t, 2> window_rows{};
    std::array<std::array<std::uint32_t, 8>, 2> staged_{};
};

void test_window_overlap() {
    WindowOverlapBackend backend;
    CohortConfig config;
    config.max_draft = 3U;
    config.uniform_verify_windows = true;
    config.context_draft = false;
    config.learn_cost = false;
    CohortDecoder decoder(backend, config);
    const std::array<CohortRequest, 2> requests{CohortRequest{1U, {1U, 2U}, 25U, {}},
                                                CohortRequest{2U, {3U, 8U}, 25U, {}}};
    for (const auto& request : requests) decoder.submit(request);
    bool previous_window = false, reused_window = false;
    while (!decoder.idle()) {
        CohortHostStep timing;
        decoder.step(0U, &timing);
        if (previous_window && timing.reused != 0U) reused_window = true;
        previous_window = timing.rows > timing.lanes;
        if (timing.prepared)
            check(timing.verify_start <= timing.first_submit && timing.first_submit <= timing.verify_end,
                  "window receipt timestamps bracket submission");
    }
    const auto results = decoder.take_finished();
    check(results.size() == requests.size() && backend.partial != 0U, "window fixture verified partial prefixes");
    check(reused_window == (host_pipeline_enabled() && strix::env_flag_default_on("STRIX_SERVE_ASYNC_DECODE")),
          "reuse metadata after a partial prefix");
    for (const auto& result : results) {
        const auto lane = static_cast<std::size_t>(result.id - 1U);
        const auto expected = solo(requests.at(lane), 23U);
        auto state = requests.at(lane).prompt;
        state.insert(state.end(), expected.begin(), expected.end() - 1);
        check(result.ids == expected && backend.committed.at(lane) == state, "window overlap keeps IDs and state");
    }
}

void test_decode_overlap() {
    OverlapBackend backend;
    CohortConfig config;
    config.max_draft = 0U;
    config.trace_steps = strix::env_flag_default_off("STRIX_SERVE_STEP_TRACE");
    CohortDecoder decoder(backend, config);
    CohortRequest first;
    first.id = 1U;
    first.prompt = {1U, 2U};
    first.max_tokens = 8U;
    first.stop = {next_id(first.prompt, 23U)};
    CohortRequest sampled;
    sampled.id = 2U;
    sampled.prompt = {4U, 7U};
    sampled.max_tokens = 7U;
    sampled.sampling.temperature = 0.7F;
    CohortRequest last;
    last.id = 3U;
    last.prompt = {3U, 8U};
    last.max_tokens = 8U;
    std::uint32_t published = 0U;
    last.publish = [&](std::span<const std::uint32_t> ids) {
        published += static_cast<std::uint32_t>(ids.size());
        return published < 3U;
    };
    const auto expected_first = solo(first, 23U);
    const auto expected_sampled = solo(sampled, 23U);
    auto expected_last = solo(last, 23U);
    expected_last.resize(3U);
    decoder.submit(first);
    decoder.submit(sampled);
    decoder.submit(last);
    decoder.run();
    std::map<std::uint64_t, CohortResult> results;
    for (auto& result : decoder.take_finished()) results.emplace(result.id, std::move(result));
    check(results.size() == 3U && results[1U].ids == expected_first && results[2U].ids == expected_sampled &&
          results[3U].ids == expected_last && results[3U].cancelled, "overlap keeps IDs through stop, slot reuse and cancel");
    const bool enabled = strix::env_flag_default_on("STRIX_SERVE_ASYNC_DECODE");
    check(backend.sampled == sampled.max_tokens && backend.bindings == (enabled ? backend.forwards : 0U),
          "overlap default and A/B switch use the same forwards and samples");

    unsigned calls = 0;
    auto prepare = [&]() noexcept { ++calls; };
    DecodeOverlap overlap(prepare);
    DecodeOverlap* active = nullptr;
    try {
        overlap.bind(active, [&] {
            active->prepare_next();
            active->prepare_next();
            throw std::runtime_error("late failure");
        });
    } catch (const std::runtime_error&) {
    }
    check(calls == 1U && active == nullptr, "overlap consumes a continuation once and clears the binding on failure");
}

void test_spec_round_receipt() {
    const std::array lanes{strix::spec::RoundLaneReceipt{3U, 17U, 82U, 4U, 3U, 2U, 3U},
                           strix::spec::RoundLaneReceipt{7U, 22U, 51U, 2U, 2U, 0U, 0U}};
    const auto receipt = strix::spec::format_round_receipt({.step = 9U, .route = "resident", .lanes = lanes,
        .passes = 1U, .physical_rows = 8U, .pass_rows = 8U, .draft_ms = 1.0, .verify_ms = 2.0,
        .accept_repair_ms = 0.5, .host_ms = 0.25, .total_ms = 3.75, .device = {}});
    check(receipt.starts_with("strix-spec-round/v1 {\"step\":9,") &&
        receipt.find("\"pass_rows\":8") != std::string::npos && receipt.find("\"accept_repair_ms\":0.500000") != std::string::npos &&
        receipt.find("\"slot\":3,\"generation\":17,\"position\":82,\"offered\":4,\"verified\":3,\"accepted\":2,\"emitted\":3") != std::string::npos &&
        receipt.find("\"slot\":7,\"generation\":22,\"position\":51,\"offered\":2,\"verified\":2,\"accepted\":0,\"emitted\":0") != std::string::npos,
        "spec round receipt preserves both lane frontiers and the verified and accepted drafts");

    // A native C1 round reports its in-graph split; host phases stay null.
    const auto split = strix::spec::round_device_times(6.5, 0.25, 1.75);
    check(split && split->verify_ms == 6.5 && split->accept_repair_ms == 0.25 && split->draft_ms == 1.75,
        "device split maps verify, accept and draft intervals in order");
    check(!strix::spec::round_device_times(std::nullopt, 0.25, 1.75) &&
              !strix::spec::round_device_times(6.5, std::nullopt, 1.75) &&
              !strix::spec::round_device_times(6.5, 0.25, std::nullopt) &&
              !strix::spec::round_device_times(6.5, -0.01, 1.75),
        "an unfinished or reordered mark gives no device split");
    const auto solo = strix::spec::format_round_receipt({.step = 4U, .route = "solo",
        .lanes = std::span(lanes).first(1U), .passes = 1U, .physical_rows = 8U, .pass_rows = 8U,
        .draft_ms = {}, .verify_ms = {}, .accept_repair_ms = {}, .host_ms = {}, .total_ms = 9.0, .device = split});
    check(solo.find("\"route\":\"solo\"") != std::string::npos && solo.find("\"draft_ms\":null") != std::string::npos &&
              solo.find("\"device\":{\"draft_ms\":1.750000,\"verify_ms\":6.500000,\"accept_repair_ms\":0.250000}") !=
                  std::string::npos,
        "solo receipt carries the device split of a native round");
}

}  // namespace

// Lagged speculative commit (CohortConfig::lagged_commit) over a fake resident greedy engine that advances each lane
// on its own "device": a submitted round reads the lane's position and anchor from the device state, which the round
// before it advanced by its device greedy prefix, so a round can be enqueued before the host reads the one before.
// Committed ids must be bitwise those of the synchronous run (and of each request's solo run).
class LaggedResidentFixture : public ProposalDepthFixture {
public:
    LaggedResidentFixture(std::uint32_t lanes, bool lags)
        : ProposalDepthFixture(lanes, 0U), lags_(lags), device_(lanes) {}

    [[nodiscard]] bool lags_resident_greedy() const override { return lags_; }
    // Device-resolved start (CohortBackend::resolves_lag_start): a lagged round starts at committed + device keep of
    // the round before it; the host rows are placeholders, the device resolves them and reports them after collect.
    [[nodiscard]] bool resolves_lag_start() const override { return lags_ && resolves; }
    [[nodiscard]] std::span<const std::uint32_t> resident_round_inputs(const ResidentTicket& ticket) const override {
        if (!resolves) return {};
        return rounds_.at(ticket.slot - first_slot_).inputs;
    }
    bool resolves = false;
    std::uint64_t placeholder_rows = 0U;
    [[nodiscard]] bool plans_by_context_band() const override { return by_band; }
    [[nodiscard]] bool aborts_verify_lanes() const override { return true; }
    [[nodiscard]] std::uint32_t max_window(std::uint32_t) const override { return 4U; }
    bool by_band = false;

    bool reserve_resident_round(std::span<CohortProposal> lanes, std::size_t) override {
        for (auto& lane : lanes) lane.room = std::min(lane.room, 3U);
        return true;
    }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(rounds_.empty(), "lagged commit: a prefill waits for every unread round");
        device_.at(lane).valid = false;
        ProposalDepthFixture::prefill(lane, tokens, first);
    }

    void release(std::uint32_t lane) override {
        // A lane is released (retired, captured) only when no unread round still writes its window.
        for (const auto& round : rounds_)
            check(std::ranges::find(round.lanes, lane) == round.lanes.end(),
                  "lagged commit: a lane is not released while a round of it is in flight");
        device_.at(lane).valid = false;
        ProposalDepthFixture::release(lane);
    }

    void verify_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
        check(rounds_.empty(), "lagged commit: a synchronous round follows the read of every lagged round");
        auto ticket = enqueue(groups, tokens, top, stops, keep, usable, false);
        collect_resident_greedy(ticket);
    }

    ResidentTicket submit_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                          std::span<std::uint32_t> top,
                                          std::span<const std::span<const std::uint32_t>> stops,
                                          std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
        if (!lags_) return CohortBackend::submit_resident_greedy(groups, tokens, top, stops, keep, usable);
        if (!rounds_.empty()) {
            ++lagged_submits;
            if (lagged_submits == fail_submit_at) throw std::runtime_error("injected submit failure");
        }
        return enqueue(groups, tokens, top, stops, keep, usable, true);
    }

    void collect_resident_greedy(ResidentTicket& ticket) override {
        if (ticket.collected) return;
        auto& round = rounds_.at(ticket.slot - first_slot_);
        check(!round.read, "lagged commit: a round is read once");
        round.read = true;
        std::ranges::copy(round.top, round.top_out.begin());
        std::ranges::copy(round.keep, round.keep_out.begin());
        std::ranges::copy(round.usable, round.usable_out.begin());
        ticket.collected = true;
        ticket.waited = !round.landed;
        // Steady state: every lane decodes in the round and none has ended yet.
        if (round.lanes.size() == lanes_ && releases == 0U) {
            ++steady_reads;
            steady_waits += ticket.waited ? 1U : 0U;
        }
    }

    [[nodiscard]] std::span<const std::uint32_t> resident_round_anchors(const ResidentTicket& ticket) const override {
        auto& anchors = rounds_.at(ticket.slot - first_slot_).anchors;
        // Injected device frontier drift: the anchor of the first group no longer names the committed lane.
        if (++anchor_reads == corrupt_anchor_at && !anchors.empty()) anchors[0] += 1U;
        return anchors;
    }

    void commit_or_abort(std::span<const std::uint32_t> accept) override {
        if (rounds_.empty()) {  // a plain (non-resident) verify window: the host frontier moved without the device
            for (const auto& window : window_) device_.at(window.first).valid = false;
            ProposalDepthFixture::commit(accept);
            return;
        }
        check(rounds_.front().read, "lagged commit: the oldest read round is committed");
        auto& round = rounds_.front();
        check(accept.size() == round.lanes.size(), "lagged commit: one keep per group");
        for (std::size_t g = 0; g < accept.size(); ++g) {
            const auto lane = round.lanes[g];
            if (accept[g] == 0U) {
                // A lane that ended in the round before: its window is cancelled and the device frontier rolls back.
                ++aborted_lanes;
                device_.at(lane).valid = false;
                continue;
            }
            check(accept[g] == round.keep[g], "lagged commit: the host commits the device greedy prefix");
            auto& ctx = ctx_.at(lane);
            ctx.insert(ctx.end(), round.windows[g].begin(), round.windows[g].begin() + accept[g]);
            if (zero_ended_keep && rounds_.size() > 1U) {
                // The lane stops in this round: the device drops its queued window and reports keep 0 (anchors stay).
                bool stopped = false;
                for (std::uint32_t r = 0U; r < accept[g]; ++r)
                    stopped = stopped ||
                        std::ranges::find(round.stops[g], round.top[round.offsets[g] + r]) != round.stops[g].end();
                auto& next = rounds_[1];
                for (std::size_t n = 0; stopped && n < next.lanes.size(); ++n)
                    if (next.lanes[n] == lane) {
                        next.keep[n] = 0U;
                        ++zeroed_keeps;
                    }
                if (stopped) continue;
            }
            if (resolves) {
                // Resolved start: the device already advanced by its keep; the next round needs no repair.
                check(accept[g] == round.keep[g], "lagged commit: a resolved round commits its device keep");
                continue;
            }
            if (accept[g] != round.rows[g]) {
                // Partial keep: the device frontier moves to committed + keep, and a queued round is repaired there.
                auto& device = device_.at(lane);
                device.ctx = ctx;
                device.pending = round.top[round.offsets[g] + accept[g] - 1U];
                repair_next(lane, ctx, device.pending);
            }
        }
        rounds_.pop_front();
        ++first_slot_;
    }

    void discard_verify() override {
        ++discards;
        rounds_.clear();
        for (auto& lane : device_) lane.valid = false;
    }

    std::uint64_t lagged_submits = 0U, aborted_lanes = 0U, resident_rounds = 0U, steady_reads = 0U, steady_waits = 0U,
                  repairs = 0U, zeroed_keeps = 0U;
    bool zero_ended_keep = false;
    std::uint64_t fail_submit_at = 0U, corrupt_anchor_at = 0U, discards = 0U;
    mutable std::uint64_t anchor_reads = 0U;
    [[nodiscard]] std::size_t unread() const noexcept { return rounds_.size(); }

private:
    struct DeviceLane {
        std::vector<std::uint32_t> ctx;
        std::uint32_t pending = 0U;
        bool valid = false;
    };
    struct Round {
        std::vector<std::uint32_t> lanes, top, keep, usable, inputs;
        mutable std::vector<std::uint32_t> anchors;
        std::vector<std::vector<std::uint32_t>> windows;
        std::vector<std::vector<std::uint32_t>> stops;
        std::vector<std::uint32_t> offsets, rows;
        std::span<std::uint32_t> top_out, keep_out, usable_out;
        bool landed = false, read = false;
    };
    // One lane's window on the device: the drafter proposes from (ctx, pending), the target scores, the greedy keep.
    struct Pass {
        std::vector<std::uint32_t> window, picks;
        std::uint32_t keep = 0U;
    };
    Pass run_window(const std::vector<std::uint32_t>& base, std::uint32_t pending, std::uint32_t rows,
                    std::span<const std::uint32_t> stop) const {
        Pass p;
        auto ctx = base;
        p.window.push_back(pending);
        ctx.push_back(pending);
        for (std::uint32_t row = 1U; row < rows; ++row) {
            const auto target = next_id(ctx, vocab_);
            // A drafter that misses now and then: rejected rows must not reach the committed prefix.
            const auto id = (ctx.size() % 5U == 3U) ? (target + 1U) % vocab_ : target;
            p.window.push_back(id);
            ctx.push_back(id);
        }
        p.picks.assign(rows, 0U);
        std::vector<std::uint32_t> c = base;
        for (std::uint32_t row = 0U; row < rows; ++row) {
            c.push_back(p.window[row]);
            p.picks[row] = next_id(c, vocab_);
        }
        p.keep = greedy_window_keep(p.window, p.picks, stop);
        return p;
    }
    // CUDA ring contract: a lagged round is staged at its head's full-acceptance frontier. When the head commits a
    // partial keep, the queued round of the lane is repaired on the device: re-run at the committed frontier with the
    // pending id filled from the head's pick at keep - 1 (device-positioned lag), so its outputs, anchors and device
    // advance equal staging it there directly.
    void repair_next(std::uint32_t lane, const std::vector<std::uint32_t>& ctx, std::uint32_t pending) {
        if (rounds_.size() < 2U) return;
        auto& next = rounds_[1];
        for (std::size_t g = 0; g < next.lanes.size(); ++g) {
            if (next.lanes[g] != lane) continue;
            auto p = run_window(ctx, pending, next.rows[g], next.stops[g]);
            next.anchors[2U * g] = static_cast<std::uint32_t>(ctx.size());
            next.anchors[2U * g + 1U] = pending;
            std::ranges::copy(p.picks, next.top.begin() + static_cast<std::ptrdiff_t>(next.offsets[g]));
            next.keep[g] = p.keep;
            auto& device = device_.at(lane);
            device.ctx = ctx;
            device.ctx.insert(device.ctx.end(), p.window.begin(), p.window.begin() + p.keep);
            device.pending = p.picks[p.keep - 1U];
            next.windows[g] = std::move(p.window);
            ++repairs;
        }
    }

    ResidentTicket enqueue(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                           std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                           std::span<std::uint32_t> keep, std::span<std::uint32_t> usable, bool lagged) {
        check(groups.size() == stops.size() && keep.size() == groups.size() && usable.size() == groups.size() &&
              top.size() == tokens.size(), "lagged commit: resident round shapes");
        for (auto& earlier : rounds_) earlier.landed = true;  // the device ran it while the host planned this one
        ++resident_rounds;
        Round round;
        round.top_out = top;
        round.keep_out = keep;
        round.usable_out = usable;
        round.top.assign(tokens.size(), 0U);
        std::size_t offset = 0U;
        for (std::size_t g = 0; g < groups.size(); ++g) {
            const auto& group = groups[g];
            auto& device = device_.at(group.lane);
            if (resolves && device.valid && lagged && !rounds_.empty()) {
                // Behind an unread round: every host row is a placeholder, resolved here from the device state.
                for (std::uint32_t row = 0U; row < group.rows; ++row) {
                    check(tokens[offset + row] == strix::serve::kLagPlaceholderId,
                          "lagged commit: a resolved round carries placeholders");
                    ++placeholder_rows;
                }
            }
            if (!device.valid || !lagged) {
                // A synchronous (or first) round: the host view is current.
                check(group.position == ctx_.at(group.lane).size(), "resident round starts at the committed frontier");
                device.ctx = ctx_.at(group.lane);
                device.pending = tokens[offset];
            }
            round.lanes.push_back(group.lane);
            round.anchors.push_back(static_cast<std::uint32_t>(device.ctx.size()));
            round.anchors.push_back(device.pending);
            auto p = run_window(device.ctx, device.pending, group.rows, stops[g]);
            std::ranges::copy(p.picks, round.top.begin() + static_cast<std::ptrdiff_t>(offset));
            round.keep.push_back(p.keep);
            round.usable.push_back(group.rows);
            round.stops.emplace_back(stops[g].begin(), stops[g].end());
            round.offsets.push_back(static_cast<std::uint32_t>(offset));
            round.rows.push_back(group.rows);
            // Device advance at the full-acceptance frontier (the ring stages the next round there); a partial keep
            // is repaired when this round commits (repair_next).
            device.ctx.insert(device.ctx.end(), p.window.begin(), p.window.end());
            device.pending = p.picks.back();
            device.valid = true;
            if (resolves) {
                // Resolved start: the device advances by its accepted length (rejected rows rolled back on device).
                device.ctx.resize(device.ctx.size() - group.rows + p.keep);
                device.pending = p.picks[p.keep - 1U];
            }
            round.inputs.insert(round.inputs.end(), p.window.begin(), p.window.end());
            round.windows.push_back(std::move(p.window));
            offset += group.rows;
        }
        rounds_.push_back(std::move(round));
        return {first_slot_ + static_cast<unsigned>(rounds_.size() - 1U), false, true};
    }

    bool lags_;
    std::vector<DeviceLane> device_;
    std::deque<Round> rounds_;
    unsigned first_slot_ = 0U;
};

void test_lagged_commit() {
    struct Run {
        std::vector<std::vector<std::uint32_t>> ids;
        std::array<std::uint64_t, 2> reads{};
        std::uint64_t lagged = 0U, aborted = 0U, rounds = 0U, steady_reads = 0U, steady_waits = 0U, repairs = 0U;
        std::uint64_t placeholders = 0U;
    };
    // lanes, requests, max tokens base: requests > lanes admit while others decode (membership flushes); short and
    // stopped requests end inside lagged windows (max-tokens bound, lagged stops); long ones reach the lag bound.
    const auto run = [](bool lagged, std::uint32_t lanes, std::uint32_t count, std::uint32_t max_base, bool stops,
                        bool spread, bool by_band = false, bool resolves = false) {
        LaggedResidentFixture backend(lanes, lagged);
        backend.by_band = by_band;
        backend.resolves = resolves;
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.device_greedy_prefix = true;
        cfg.burst_admission = true;
        cfg.prompt_group.max_members = backend.lanes();
        cfg.dynamic_draft_depth = true;
        cfg.learn_cost = false;
        cfg.accept_prior = 0.9;
        cfg.prior = {32.0, 1.0, 0.0, 0.0};
        cfg.lagged_commit = lagged;
        CohortDecoder decoder(backend, cfg);
        std::vector<CohortRequest> requests;
        for (std::uint32_t i = 0; i < count; ++i) {
            requests.push_back({i, {i % 7U + 1U, i % 3U + 2U}, max_base + (spread ? (i * 37U) % 61U : 0U), {}});
            if (stops && i % 3U == 1U) requests.back().stop.push_back(solo(requests.back(), 97U)[5U + i % 11U]);
            decoder.submit(requests.back());
        }
        decoder.run();
        Run out;
        out.ids.resize(count);
        for (auto& result : decoder.take_finished()) {
            check(result.error.empty(), "lagged commit fixture: no request fails (" + result.error + ")");
            check(result.ids == solo(requests.at(result.id), 97U), "lagged commit fixture: ids == solo run");
            out.ids.at(result.id) = std::move(result.ids);
        }
        out.reads = decoder.lagged_commit_reads();
        out.lagged = backend.lagged_submits;
        out.aborted = backend.aborted_lanes;
        out.rounds = backend.resident_rounds;
        out.steady_reads = backend.steady_reads;
        out.steady_waits = backend.steady_waits;
        out.repairs = backend.repairs;
        out.placeholders = backend.placeholder_rows;
        return out;
    };
    if (!resident_round_inputs_enabled() || !dynamic_draft_depth_enabled()) return;
    struct Case {
        std::uint32_t lanes, count, max_base;
        bool stops, spread;
        const char* name;
    };
    for (const auto c : {Case{8U, 8U, 300U, false, false, "steady C8"},
                         Case{8U, 20U, 20U, true, true, "admit/evict + EOS C8"},
                         Case{2U, 5U, 9U, true, true, "short max-tokens C2"}, Case{4U, 4U, 140U, true, true, "EOS C4"},
                         Case{2U, 6U, 120U, true, true, "admit/evict + EOS C2"}}) {
        const auto sync = run(false, c.lanes, c.count, c.max_base, c.stops, c.spread);
        const auto lag = run(true, c.lanes, c.count, c.max_base, c.stops, c.spread);
        const std::string name = c.name;
        check(sync.ids == lag.ids, "lagged commit " + name + ": committed ids bitwise equal to the synchronous run");
        check(sync.lagged == 0U && lag.lagged != 0U, "lagged commit " + name + ": rounds were enqueued before the read");
        check(lag.reads[0] != 0U && lag.reads[1] <= lag.reads[0], "lagged commit " + name + ": reads are counted");
        std::cout << "lagged commit " << name << ": sync rounds " << sync.rounds << " fence waits " << sync.reads[1]
                  << "/" << sync.reads[0] << "; lag rounds " << lag.rounds << " lagged " << lag.lagged
                  << " fence waits " << lag.reads[1] << "/" << lag.reads[0] << " aborted windows " << lag.aborted
                  << "; steady C" << c.lanes << " fence waits " << lag.steady_waits << "/" << lag.steady_reads
                  << " (sync " << sync.steady_waits << "/" << sync.steady_reads << ") repaired windows "
                  << lag.repairs << "\n";
        // Partial keeps are common (the drafter misses): the ring repairs the next window instead of dropping it.
        check(lag.repairs != 0U, "lagged commit " + name + ": partial keeps repair the lagged window");
        if (name == "steady C8") {
            // Steady state (every lane decoding, none ended): the synchronous run waits on every read; the lagged run
            // only on its first read and once per lag bound (64 rounds).
            check(sync.steady_reads != 0U && sync.steady_waits == sync.steady_reads,
                  "lagged commit off: every steady read waits on its fence");
            check(lag.steady_reads >= 64U && lag.steady_waits * 16U <= lag.steady_reads,
                  "lagged commit steady C8: fence waits ~0 per round");
        }
        if (name == "EOS C4") check(lag.aborted != 0U, "lagged commit " + name + ": a lagged stop cancels its next window");
        // Device-resolved start: N+1 is planned with placeholders before N is read; the device starts it at committed
        // + keep_N, so partial keeps need no repair pass and no sync read; ids stay bitwise those of the sync run.
        const auto res = run(true, c.lanes, c.count, c.max_base, c.stops, c.spread, false, true);
        check(sync.ids == res.ids, "lagged commit resolved " + name + ": ids bitwise equal to the synchronous run");
        check(res.lagged != 0U && res.placeholders != 0U && res.repairs == 0U,
              "lagged commit resolved " + name + ": placeholder rounds lag with no repair pass");
        std::cout << "lagged commit resolved " << name << ": rounds " << res.rounds << " lagged " << res.lagged
                  << " placeholder rows " << res.placeholders << " fence waits " << res.reads[1] << "/" << res.reads[0]
                  << "; steady fence waits " << res.steady_waits << "/" << res.steady_reads << " repaired windows "
                  << res.repairs << '\n';
        if (name == "steady C8")
            check(res.steady_reads >= 64U && res.steady_waits * 16U <= res.steady_reads,
                  "lagged commit resolved steady C8: spec_fence_waits_per_round ~0 with partial keeps");
    }
    // A band-planned backend (plans_by_context_band): the gate reads the committed attention end, so a run that
    // crosses the 512-key and 2,048-key bands reads synchronously at each edge and lags away from it; ids unchanged.
    {
        const auto free = run(true, 4U, 4U, 2200U, false, false, false);
        const auto sync = run(false, 4U, 4U, 2200U, false, false, true);
        const auto lag = run(true, 4U, 4U, 2200U, false, false, true);
        check(sync.ids == lag.ids && lag.ids == free.ids, "lagged commit band edges: ids bitwise sync == lag");
        check(lag.lagged != 0U && lag.reads[1] > free.reads[1],
              "lagged commit band edges: the band edge reads synchronously, the rest lags");
        check(lag.steady_waits * 16U <= lag.steady_reads, "lagged commit band edges: fence waits ~0 away from edges");
        std::cout << "lagged commit band edges C4: fence waits " << lag.reads[1] << "/" << lag.reads[0]
                  << " (unbanded " << free.reads[1] << "/" << free.reads[0] << ")\n";
    }
    // An ended lane whose queued window the device dropped (keep 0) while anchors are reported: the host skips it
    // before the keep and anchor checks; ids stay those of the solo run.
    {
        LaggedResidentFixture backend(4U, true);
        backend.zero_ended_keep = true;
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.device_greedy_prefix = true;
        cfg.prompt_group.max_members = backend.lanes();
        cfg.dynamic_draft_depth = true;
        cfg.learn_cost = false;
        cfg.accept_prior = 0.9;
        cfg.prior = {32.0, 1.0, 0.0, 0.0};
        cfg.lagged_commit = true;
        CohortDecoder decoder(backend, cfg);
        std::vector<CohortRequest> requests;
        for (std::uint32_t i = 0; i < 4U; ++i) {
            requests.push_back({i, {i % 7U + 1U, i % 3U + 2U}, 140U, {}});
            requests.back().stop.push_back(solo(requests.back(), 97U)[5U + i % 11U]);
            decoder.submit(requests.back());
        }
        decoder.run();
        for (auto& result : decoder.take_finished()) {
            check(result.error.empty(), "lagged commit ended keep 0: no request fails (" + result.error + ")");
            check(result.ids == solo(requests.at(result.id), 97U), "lagged commit ended keep 0: ids == solo run");
        }
        check(backend.zeroed_keeps != 0U && backend.anchor_reads != 0U,
              "lagged commit ended keep 0: the device dropped an ended window with anchors present");
    }
    // A submit failure with a round queued, and an anchor mismatch: every unread round is dropped (discard_verify)
    // and its lanes fail; nothing stays queued, no lane is released while in flight (release check above).
    for (const bool anchor : {false, true}) {
        LaggedResidentFixture backend(4U, true);
        if (anchor) backend.corrupt_anchor_at = 6U;
        else backend.fail_submit_at = 5U;
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.device_greedy_prefix = true;
        cfg.prompt_group.max_members = backend.lanes();
        cfg.dynamic_draft_depth = true;
        cfg.learn_cost = false;
        cfg.accept_prior = 0.9;
        cfg.prior = {32.0, 1.0, 0.0, 0.0};
        cfg.lagged_commit = true;
        CohortDecoder decoder(backend, cfg);
        for (std::uint32_t i = 0; i < 4U; ++i) decoder.submit({i, {i + 1U, 2U}, 200U, {}});
        bool threw = false;
        try {
            decoder.run();
        } catch (const std::logic_error&) {
            threw = true;
        }
        const std::string name = anchor ? "anchor mismatch" : "submit failure";
        check(threw == anchor, "lagged commit " + name + ": a broken contract is rethrown, a failure is not");
        check(backend.unread() == 0U && backend.discards != 0U, "lagged commit " + name + ": unread rounds discarded");
        std::size_t failed = 0U;
        for (const auto& result : decoder.take_finished()) failed += result.error.empty() ? 0U : 1U;
        check(failed == 4U, "lagged commit " + name + ": every lane of the dropped rounds fails");
    }
}

void test_lookup_copy_first_skips_device_drafter() {
    class CopyFirstDeviceFixture final : public FakeBackend {
    public:
        CopyFirstDeviceFixture(std::uint32_t lanes, std::uint32_t rows, std::uint32_t vocab)
            : FakeBackend(lanes, rows, vocab), proposed_for_lane(lanes, 0U) {}
        [[nodiscard]] bool device_drafts() const override { return true; }
        [[nodiscard]] bool proposes_in_round() const override { return true; }
        void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
            if (first && !tokens.empty()) is_prose_lane.at(lane) = tokens.front() >= vocab_;
            FakeBackend::prefill(lane, tokens, first);
        }
        void propose_round(std::span<const CohortProposal> lanes) override {
            ++round_calls;
            for (const auto& p : lanes) {
                ++round_lanes;
                ++proposed_for_lane.at(p.lane);
            }
        }
        void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                     std::vector<double>& probability) override {
            ++propose_calls;
            tokens.assign(room, 0U);
            probability.assign(room, 0.5);
            (void)lane;
        }
        std::size_t round_calls = 0U, round_lanes = 0U, propose_calls = 0U;
        std::vector<std::size_t> proposed_for_lane;
        std::vector<bool> is_prose_lane = std::vector<bool>(proposed_for_lane.size(), false);
    };

    constexpr std::uint32_t kVocab = 23U;
    // Build a prompt from the deterministic periodic stream so its tail repeats a unanimous anchor.
    const auto seed_seq = solo({0U, {1U}, 64U, {}}, kVocab);
    std::vector<std::uint32_t> copy_prompt{1U};
    copy_prompt.insert(copy_prompt.end(), seed_seq.begin(), seed_seq.end());
    const CohortRequest copy_req{0U, copy_prompt, 24U, {}};
    const CohortRequest prose_req{1U, {kVocab + 5U, kVocab + 9U, kVocab + 13U}, 24U, {}};

    // 1. Lone copying lane: unanimous lookup copy wins before propose_round / propose, skipping device drafting.
    {
        CopyFirstDeviceFixture backend(1U, 16U, kVocab);
        CohortConfig cfg;
        cfg.context_draft = true;
        cfg.draft.copy_edit = true;
        cfg.draft.copy_anchor = 4U;
        cfg.draft.prior = 0.9;
        cfg.accept_prior = 0.5;
        cfg.learn_cost = false;
        cfg.draft_premium = false;
        cfg.round_arms.enabled = false;
        cfg.prior = {10.0, 0.5, 0.0, 0.0};
        CohortDecoder decoder(backend, cfg);
        decoder.submit(copy_req);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1U && results[0].error.empty() && results[0].ids == solo(copy_req, kVocab),
              "E03 lone copy-first preserves exact target IDs");
        check(backend.round_calls == 0U && backend.propose_calls == 0U,
              "E03 lone copy-first skips device drafter completely");
    }

    // 2. Mixed 2-lane cohort (copying lane + cold prose lane): copying lane is removed from propose_round
    //    while the cold prose lane still gets device drafts.
    {
        CopyFirstDeviceFixture backend(2U, 16U, kVocab);
        CohortConfig cfg;
        cfg.context_draft = true;
        cfg.draft.copy_edit = true;
        cfg.draft.copy_anchor = 4U;
        cfg.draft.prior = 0.9;
        cfg.accept_prior = 0.5;
        cfg.learn_cost = false;
        cfg.draft_premium = false;
        cfg.round_arms.enabled = false;
        cfg.prior = {10.0, 0.5, 0.0, 0.0};
        CohortDecoder decoder(backend, cfg);
        decoder.submit(copy_req);
        decoder.submit(prose_req);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 2U, "E03 mixed cohort completes both lanes");
        for (const auto& r : results) {
            const auto& req = r.id == 0U ? copy_req : prose_req;
            check(r.error.empty() && r.ids == solo(req, kVocab),
                  "E03 mixed cohort preserves exact target IDs for lane " + std::to_string(r.id));
        }
        std::size_t copy_proposals = 0U, prose_proposals = 0U;
        for (std::size_t lane = 0; lane < backend.proposed_for_lane.size(); ++lane) {
            if (backend.is_prose_lane[lane]) prose_proposals += backend.proposed_for_lane[lane];
            else copy_proposals += backend.proposed_for_lane[lane];
        }
        check(copy_proposals == 0U && prose_proposals > 0U,
              "E03 mixed cohort skips device drafting on copying lane while drafting cold prose lane");
    }

    // 3 & 4. Resident-capable 2-lane cohort (resident_drafts_with_lookup = true):
    //   - Unanimous copy-first across all active lanes pre-empts reserve_resident_round completely.
    //   - Partial copy-first (1 copying + 1 prose) rolls back cleanly and keeps resident rounds intact.
    {
        class ResidentCopyFirstFixture final : public FakeBackend {
        public:
            ResidentCopyFirstFixture(std::uint32_t lanes, std::uint32_t rows, std::uint32_t vocab)
                : FakeBackend(lanes, rows, vocab) {}
            [[nodiscard]] bool device_drafts() const override { return true; }
            [[nodiscard]] bool proposes_in_round() const override { return true; }
            [[nodiscard]] std::uint32_t max_batch_verify_rows() const override { return 16U; }
            bool reserve_resident_round(std::span<CohortProposal>, std::size_t) override {
                ++reserve_calls;
                return true;
            }
            void verify_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                        std::span<std::uint32_t> top,
                                        std::span<const std::span<const std::uint32_t>> stops,
                                        std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
                std::vector<std::uint32_t> device(tokens.begin(), tokens.end());
                std::size_t offset = 0;
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    const auto& group = groups[i];
                    auto ctx = ctx_.at(group.lane);
                    ctx.push_back(tokens[offset]);
                    usable[i] = group.rows;
                    for (std::uint32_t row = 1U; row < usable[i]; ++row) {
                        device[offset + row] = next_id(ctx, vocab_);
                        ctx.push_back(device[offset + row]);
                    }
                    offset += group.rows;
                }
                verify(groups, device, top);
                offset = 0;
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    keep[i] = greedy_window_keep(std::span(device).subspan(offset, usable[i]),
                                                 top.subspan(offset, usable[i]), stops[i]);
                    offset += groups[i].rows;
                }
            }
            void propose_round(std::span<const CohortProposal>) override { ++round_calls; }
            void propose(std::uint32_t, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                         std::vector<double>& probability) override {
                ++propose_calls;
                tokens.assign(room, 0U);
                probability.assign(room, 0.5);
            }
            std::size_t reserve_calls = 0U, round_calls = 0U, propose_calls = 0U;
        };

        auto make_cfg = [] {
            CohortConfig cfg;
            cfg.context_draft = true;
            cfg.resident_drafts_with_lookup = true;
            cfg.device_greedy_prefix = true;
            cfg.draft.copy_edit = true;
            cfg.draft.copy_anchor = 4U;
            cfg.draft.prior = 0.9;
            cfg.accept_prior = 0.5;
            cfg.learn_cost = false;
            cfg.draft_premium = false;
            cfg.round_arms.enabled = false;
            cfg.prior = {10.0, 0.5, 0.0, 0.0};
            return cfg;
        };

        // 3. Unanimous copy-first across 2 resident-capable lanes skips reserve_resident_round & device drafter.
        {
            ResidentCopyFirstFixture backend(2U, 16U, kVocab);
            CohortDecoder decoder(backend, make_cfg());
            CohortRequest copy_req2 = copy_req;
            copy_req2.id = 1U;
            decoder.submit(copy_req);
            decoder.submit(copy_req2);
            decoder.run();
            const auto results = decoder.take_finished();
            check(results.size() == 2U, "E03 unanimous resident copy-first completes both lanes");
            for (const auto& r : results)
                check(r.error.empty() && r.ids == solo(copy_req, kVocab),
                      "E03 unanimous resident copy-first preserves exact target IDs");
            check(backend.reserve_calls == 0U && backend.round_calls == 0U && backend.propose_calls == 0U,
                  "E03 unanimous resident copy-first pre-empts reserve_resident_round completely");
        }

        // 4. Partial copy-first (1 copying + 1 cold prose) falls back cleanly to reserve_resident_round.
        {
            ResidentCopyFirstFixture backend(2U, 16U, kVocab);
            CohortDecoder decoder(backend, make_cfg());
            decoder.submit(copy_req);
            decoder.submit(prose_req);
            decoder.run();
            const auto results = decoder.take_finished();
            check(results.size() == 2U, "E03 partial resident copy-first completes both lanes");
            for (const auto& r : results) {
                const auto& req = r.id == 0U ? copy_req : prose_req;
                check(r.error.empty() && r.ids == solo(req, kVocab),
                      "E03 partial resident copy-first preserves exact target IDs");
            }
            check(backend.reserve_calls > 0U,
                  "E03 partial resident copy-first still runs reserve_resident_round when a lane misses copy-first");
        }
    }
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--rolling-prefill-replay") {
        test_recorded_prefill_replay(argv[2]);
        return failures == 0 ? 0 : 1;
    }
    test_spec_round_receipt();
    test_native_cycle_lone_lane();
    test_decode_overlap();
    test_window_overlap();
    test_lane_spec_regime();
    test_lane_thinking_close();
    test_deterministic_mixed_rounds();
    test_proposal_depth();
    test_decode_regime_draft_cap();
    test_resident_width_prices();
    test_resident_round_inputs();
    test_lagged_commit();
    test_sampled_resident_lane();
    test_named_block_lane();
    test_batched_sampled_windows();
    test_wide_nonresident_sampled_windows();
    test_sampled_resident_round();
    test_coupled_window_admission();
    test_draft_premium_gate(false);
    test_draft_premium_gate(true);
    test_draft_premium_gate(false, false);
    test_cold_lookup();
    test_long_queue_and_credits();
    test_verify_cancellation();
    test_backend_faults();
    test_owner_callbacks_and_boundary();
    test_mixed_drain();
    test_cost_fit_steady_cohort();
    run_identity(false, 4, 8, "plain 4 lanes");
    run_identity(true, 4, 8, "draft 4 lanes 8 rows");
    run_identity(true, 8, 32, "draft 8 lanes 32 rows");
    run_identity(true, 16, 8, "draft lanes capped by rows");
    run_identity(true, 1, 16, "draft 1 lane (solo path)");
    test_admission_bytes();
    test_zero_output_refusal();
    test_short_first();
    test_hetero_odd_cohorts();
    test_prefill_drain();
    test_prompt_piece_rows();
    test_priced_piece_property();
    test_priced_grant_geometries();
    test_gap_row_cost_one_pass();
    test_gap_bounded_rows();
    test_group_gap_room(false);
    test_group_gap_room(true);
    test_group_passes();
    test_group_cancel_and_retired_lanes();
    test_native_cancel_and_fence_oom();
    test_burst_one_pass();
    test_group_gap_cold();
    test_gap_forward_price();
    test_bounded_slices_keep_forms();
    test_stepped_units_keep_bits();
    test_step_trace_changes_nothing();
    test_sibling_fork();
    test_sibling_frontier_checkpoint_home();
    test_burst_prefix_auto_non_ds41();
    test_burst_admission();
    test_grouped_burst_before_decode();
    test_whole_burst_admission_long_prompts();
    test_rolling_prefill();
    test_rolling_prefill_deadline();
    test_rolling_prefill_defaults_and_tail();
    test_rolling_prefill_packing();
    test_sliced_integer_prompts_run_solo();
    test_gap_debt();
    test_gap_row_cost_floor();
    test_piece_validation();
    test_chunk_ladder();
    test_round_arms();
    test_lookup_copy_first_skips_device_drafter();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort decode tests passed\n";
    return 0;
}
