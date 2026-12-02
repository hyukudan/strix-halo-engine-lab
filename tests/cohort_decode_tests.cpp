// Host-only tests for the shared multi-request decoder (strix/serve/cohort_decode.hpp) over a fake engine.
// Invariant: every request's ids equal its solo greedy run, whatever joins, leaves, drafts or row plans happen.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/prefill_chunk_fallback.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/spec/draft/draft_depth.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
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
        PricedVerify(std::uint32_t width, double extra_ms) : ProposalDepthFixture(width, 0U), draft_ms(extra_ms) {}

        void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) override {
            ProposalDepthFixture::verify(groups, tokens, top);
            auto& shape = shapes.emplace_back();
            for (const auto& group : groups) shape.emplace_back(group.lane, group.rows);
            const bool drafted = tokens.size() > groups.size();
            if (drafted) {
                // Model a target whose rounding can change a pick in a wider pass.
                top.back() = (top.back() + 1U) % vocab_;
                if (groups.size() == lanes_) ++full_width_mixed_passes;
            }
            decoder->advance_fake_clock(10.0 + (drafted ? draft_ms : 0.0) + 0.1 * static_cast<double>(tokens.size()));
        }

        CohortDecoder* decoder = nullptr;
        double draft_ms;
        std::uint32_t full_width_mixed_passes = 0U;
        std::vector<std::vector<Window>> shapes;
    };

    for (const auto width : {4U, 64U}) {
        const auto run = [width](bool deterministic, double draft_ms) {
            PricedVerify backend(width, draft_ms);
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

    bool device_rows = false, group_prompts = false;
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
    PrefillGroupCapacity prompt_group_capacity() const override { return {}; }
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

void test_group_gap_room() {
    for (const double gap : {46.0, 100.0}) {
        const std::string at = " (target " + std::to_string(gap) + " ms)";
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
        return capacity;
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_.at(lane).end(), tokens.begin(), tokens.end());
        ++solo_prefills;
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane), kVocab); }
    void prefill_group(std::span<const CohortPrompt> members) override {
        std::uint64_t rows = 0;
        for (const auto& m : members) {
            ctx_.at(m.lane).assign(m.tokens.begin(), m.tokens.end());
            rows += m.tokens.size();
        }
        group_members.push_back(members.size());
        group_rows.push_back(rows);
    }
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
    bool track_weights = false;
    bool track_weight_widths = false;
    std::vector<std::uint32_t> weight_turns;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> weight_extents;
    std::vector<std::size_t> group_members;
    std::vector<std::uint64_t> group_rows;

private:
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
            const std::size_t pieces = std::count(be.trace.begin(), be.trace.end(), 'P');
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
        for (const bool enabled : {true, false}) {
            Priced be(10.0, dear ? 12.0 : 0.0);
            CohortConfig cfg;
            cfg.prior = {13.3, 0.113, 0.13, 0.0};
            cfg.round_arms.enabled = enabled;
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
            const std::string name = std::string("round arms ") + (dear ? "dear" : "cheap") + (enabled ? "" : " off");
            check(res.size() == reqs.size(), name + ": every request finished");
            for (const auto& r : res)
                check(r.ids == solo(reqs.at(r.id - 500), vocab), name + ": ids == solo for " + std::to_string(r.id));
            const auto off = dec.round_arm_rounds(2), drafts = dec.round_arm_rounds(0);
            if (!enabled) check(off == 0 && drafts == 0, name + ": no regime chose");
            else if (dear) check(off > 3 * drafts, name + ": the dear regime runs without drafts (" + std::to_string(off) + " off, " + std::to_string(drafts) + " drafts)");
            else check(drafts > 3 * off, name + ": the cheap regime keeps its drafts (" + std::to_string(drafts) + " drafts, " + std::to_string(off) + " off)");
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

void test_draft_premium_gate(bool price_mixed) {
    const std::uint32_t vocab = 23, lanes = 4;
    SlowDraftBackend be(lanes, 32, vocab);
    CohortConfig cfg;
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

}  // namespace

int main() {
    test_decode_overlap();
    test_lane_spec_regime();
    test_deterministic_mixed_rounds();
    test_proposal_depth();
    test_resident_width_prices();
    test_resident_round_inputs();
    test_sampled_resident_lane();
    test_named_block_lane();
    test_batched_sampled_windows();
    test_wide_nonresident_sampled_windows();
    test_sampled_resident_round();
    test_draft_premium_gate(false);
    test_draft_premium_gate(true);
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
    test_prompt_piece_rows();
    test_priced_piece_property();
    test_priced_grant_geometries();
    test_gap_row_cost_one_pass();
    test_gap_bounded_rows();
    test_group_gap_room();
    test_group_passes();
    test_group_gap_cold();
    test_gap_forward_price();
    test_bounded_slices_keep_forms();
    test_step_trace_changes_nothing();
    test_burst_admission();
    test_gap_debt();
    test_gap_row_cost_floor();
    test_piece_validation();
    test_chunk_ladder();
    test_round_arms();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort decode tests passed\n";
    return 0;
}
