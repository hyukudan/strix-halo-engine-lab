// Host-only tests of lone-lane speculation in the shared multi-request decoder (CohortConfig::lane_speculation,
// strix/serve/lane_speculation.hpp) over a fake engine, a fake model drafter and a virtual clock (advanced only by
// verify and draft calls, so the speculator's walls are a function of its decisions).
//   1. One lane: the emitted ids and every speculator decision (draft calls, verify rows, commits) equal the command
//      line's spec::execute_block_token_continuation over an equivalent fake VerifyTarget, same drafter and clock.
//   2. A second request admitted mid-run: hand-over at a step boundary, both requests' ids equal their solo runs, the
//      model drafter restarts on the resume.
//   3. Live back to 1 with lane_speculation_ready false: lookup-only afterwards (the drafter is never started again).
//   4. One of two requests finishes: the survivor starts speculating; ids equal solo.
//   5. Cancellation while speculating: the request ends cancelled at a step boundary, no window left open, the lane
//      released.
#include "strix/serial_request.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/lane_speculation.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/spec/arm_selector.hpp"
#include "strix/spec/block_setup.hpp"
#include "strix/spec/greedy_continuation.hpp"
#include "strix/spec/lane/block_batch.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

using namespace strix::serve;
namespace spec = strix::spec;

namespace {

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

constexpr std::uint32_t kVocab = 23;
constexpr std::uint32_t kRows = 8;  // the speculator's widest window in every test

// The target: a short cycle (lookup proposals hit) with a position-dependent break (they also miss).
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const std::uint32_t bump = ctx.size() % 13U == 0U ? 1U : 0U;
    return (a * 7U + 3U + bump) % kVocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(ctx);
        out.push_back(t);
        ctx.push_back(t);
        if (std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end()) break;
    }
    return out;
}

using Log = std::vector<std::string>;

// A drafter's accuracy and price: wrong where the context length % miss_mod == miss_at; draft wall base + per x k ms.
struct ChainProfile {
    std::uint32_t miss_mod = 9, miss_at = 4;
    double base = 0.6, per = 0.3;
};
// A deep drafter (a second arm): rarer misses, a dearer forward.
constexpr ChainProfile kDeepChain{31U, 7U, 1.4, 0.05};

// A model drafter: the target's continuation of its stream (committed tokens + anchor), wrong at some positions.
class FakeChain final : public spec::ChainDrafter {
public:
    FakeChain(std::vector<std::uint32_t> stream, double* clock, Log* log, std::uint64_t* drafts, ChainProfile p = {})
        : stream_(std::move(stream)), clock_(clock), log_(log), drafts_(drafts), p_(p) {}
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        std::vector<std::uint32_t> c = stream_;
        c.insert(c.end(), prefix.begin(), prefix.end());
        out.clear();
        for (std::uint32_t d = 0; d < k; ++d) {
            const std::uint32_t truth = next_id(c);
            const std::uint32_t t = c.size() % p_.miss_mod == p_.miss_at ? (truth + 1U) % kVocab : truth;
            out.push_back(t);
            c.push_back(t);
        }
        *clock_ += p_.base + p_.per * static_cast<double>(k);
        if (drafts_) ++*drafts_;
        if (log_) log_->push_back("D" + std::to_string(prefix.size()) + "," + std::to_string(k));
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        stream_.insert(stream_.end(), emitted.begin(), emitted.end());
    }
private:
    std::vector<std::uint32_t> stream_;
    double* clock_;
    Log* log_;
    std::uint64_t* drafts_;
    ChainProfile p_;
};

// The engine's speculator data: the virtual clock, the hybrid switch, verify seeds.
struct Tuning {
    double* clock = nullptr;
    bool hybrid = false;
    void tune(spec::BlockConfig& c) const {
        double* const now = clock;
        c.clock_ms = [now] { return *now; };
        c.hybrid = hybrid;
    }
    static void seed(spec::BlockDrafter& d) {
        for (std::uint32_t r = 1; r <= kRows; ++r) d.seed_verify_ms(r, 2.0 + 0.25 * static_cast<double>(r));
    }
};

double verify_cost(std::uint32_t rows) { return 2.0 + 0.25 * static_cast<double>(rows); }

class SpecBackend final : public CohortBackend {
public:
    SpecBackend(std::uint32_t lanes, bool chain_on, bool hybrid)
        : ready(lanes, true), chain_starts(lanes, 0), released(lanes, 0), drafts(lanes, 0),
          lanes_(lanes), ctx_(lanes), offers_(lanes), chains_(lanes),
          arm_chains_(lanes), chain_on_(chain_on), tuning_{&clock, hybrid} {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return physical_rows; }
    PrefillGroupCapacity prompt_group_capacity() const override {
        if (mixed_rows == 0U) return CohortBackend::prompt_group_capacity();
        return {.members = lanes_, .rows = 512U, .burst_rows = 512U};
    }
    void prefill_group(std::span<const CohortPrompt> members) override {
        for (const auto& member : members) prefill(member.lane, member.tokens, member.first);
    }
    std::uint32_t rows_per_round() const override { return split_rows == 0U ? physical_rows : split_rows; }
    std::uint32_t max_batch_verify_rows() const override { return mixed_rows; }
    std::uint32_t max_round_verify_rows() const override { return split_rows == 0U ? mixed_rows : split_rows; }
    void draft_chains(std::span<const CohortChainDraft> jobs) override {
        batch_sizes.push_back(jobs.size());
        CohortBackend::draft_chains(jobs);
    }
    bool device_drafts() const override { return native_drafts; }
    bool proposes_in_round() const override { return native_drafts; }
    bool resident_draft_available(bool sampled) const override { return native_single && !sampled; }
    strix::exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t lane, std::uint32_t anchor,
        std::uint64_t position, std::uint32_t room, std::span<const std::uint32_t> stops,
        strix::TokenSampler*) override {
        check(ctx_.at(lane).size() == position, "resident pass starts at the committed frontier");
        const auto proposals = room - 1U;
        std::array<std::uint32_t, kRows> tokens{}, top{};
        tokens.front() = anchor;
        auto shadow = ctx_.at(lane);
        for (std::uint32_t i = 0; i < proposals; ++i) {
            shadow.push_back(tokens[i]);
            const auto fix = shadow.size() % 9U == 4U ? 1U : 0U;
            tokens[i + 1U] = (next_id(shadow) + fix) % kVocab;
        }
        const auto staged = std::span(tokens).first(room);
        const auto decisions = std::span(top).first(room);
        return spec::settle_resident_draft([&] {
            const CohortGroup group{lane, room};
            verify(std::span(&group, 1U), staged, decisions);
            return static_cast<std::uint32_t>(spec::greedy_verified_rows(staged.subspan(1), decisions, room, stops));
        }, [&](std::uint32_t keep) {
            commit(std::span(&keep, 1U));
            strix::exec::ResidentDraftVerifyOutput output{};
            output.status = strix::exec::ResidentDraftVerifyStatus::committed;
            output.proposed = proposals;
            output.accepted = static_cast<std::uint32_t>(spec::greedy_matching_prefix(
                staged.subspan(1), decisions.first(keep), stops));
            output.keep = keep;
            output.stop = std::ranges::find(stops, decisions[keep - 1U]) != stops.end();
            output.frontier = static_cast<std::uint32_t>(position + keep);
            std::ranges::copy(decisions.first(keep), output.ids);
            ++resident_passes;
            return output;
        }, [&] { window_.clear(); });
    }
    void propose_round(std::span<const CohortProposal> lanes) override {
        if (measured_decoder) measured_decoder->advance_fake_clock(draft_round_ms);
        std::vector<std::uint32_t> lane_ids;
        auto& rooms = native_rooms.emplace_back();
        for (const auto& lane : lanes) {
            lane_ids.push_back(lane.lane);
            rooms.push_back(lane.room);
            auto context = ctx_.at(lane.lane);
            context.push_back(lane.pending);
            auto& offered = offers_[lane.lane];
            offered.clear();
            for (std::uint32_t i = 0; i < lane.room; ++i) {
                offered.push_back((next_id(context) + static_cast<unsigned>(reject_native_drafts)) % kVocab);
                context.push_back(offered.back());
            }
        }
        native_rounds.push_back(std::move(lane_ids));
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& confidence) override {
        const auto offered = std::span(offers_.at(lane));
        const auto rows = std::min<std::size_t>(room, offered.size());
        ids.assign(offered.begin(), offered.begin() + static_cast<std::ptrdiff_t>(rows));
        confidence.assign(rows, 1.0);
    }
    std::uint32_t max_positions() const override { return 4096; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        const double start = clock;
        check(window_.empty(), "verify with an open window");
        if (mixed_rows != 0U) {
            check(tokens.size() <= rows_per_round(), "verify fits the logical budget");
            if (split_rows != 0U)
                for (const auto& group : groups)
                    check(group.rows <= physical_rows, "a split verify keeps each window whole");
            auto& recorded = group_rows.emplace_back();
            for (const auto& group : groups) recorded.push_back(group.rows);
        }
        if (fail_next_verify) {
            fail_next_verify = false;
            throw std::runtime_error("injected verify failure");
        }
        std::size_t base = 0;
        for (const auto& g : groups) {
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            clock += verify_cost(g.rows);
            base += g.rows;
        }
        if (tokens.size() > groups.size()) clock += draft_verify_premium;
        if (measured_decoder) measured_decoder->advance_fake_clock(clock - start);
        if (groups.size() > 1U) ++shared_rounds;
        if (log && groups.size() == 1U) log->push_back("V" + std::to_string(groups[0].rows));
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        if (mixed_rows != 0U) batch_keeps.emplace_back(accept.begin(), accept.end());
        for (std::size_t g = 0; g < window_.size() && g < accept.size(); ++g) {
            check(accept[g] >= 1 && accept[g] <= window_[g].second.size(), "keep out of range");
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(),
                     window_[g].second.begin() + static_cast<std::ptrdiff_t>(accept[g]));
        }
        if (log && window_.size() == 1U) log->push_back("C" + std::to_string(accept[0]));
        window_.clear();
    }
    bool verify_greedy_prefixes(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                std::span<std::uint32_t> keep) override {
        verify(groups, tokens, top);
        ++prefix_calls;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& g = groups[i];
            keep[i] = greedy_window_keep(tokens.subspan(g.offset, g.rows), top.subspan(g.offset, g.rows), stops[i]);
        }
        return true;
    }
    void release(std::uint32_t lane) override {
        check(window_.empty(), "release with an open window");
        if (mixed_rows != 0U) retired_contexts.push_back(ctx_.at(lane));
        ctx_.at(lane).clear();
        ++released.at(lane);
        chains_.at(lane).reset();
        for (auto& arm : arm_chains_.at(lane)) arm.reset();
    }
    spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        check(ctx_.at(lane).size() == position, "the drafter starts at the lane's committed positions");
        ++chain_starts.at(lane);
        if (!chain_on_) return nullptr;
        std::vector<std::uint32_t> stream = ctx_[lane];
        stream.push_back(anchor);
        chains_[lane] = std::make_unique<FakeChain>(std::move(stream), &clock, log, &drafts[lane]);
        return chains_[lane].get();
    }
    // arms_on: two drafters under the shared selector (the near chain = arm 0, the deep chain wins ties).
    std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (!arms_on) return {};
        check(ctx_.at(lane).size() == position, "the arms start at the lane's committed positions");
        ++chain_starts.at(lane);
        std::vector<std::uint32_t> stream = ctx_[lane];
        stream.push_back(anchor);
        auto& arms = arm_chains_.at(lane);
        arms[0] = std::make_unique<FakeChain>(stream, &clock, log, &drafts[lane]);
        arms[1] = std::make_unique<FakeChain>(std::move(stream), &clock, log, &drafts[lane], kDeepChain);
        return {{arms[0].get(), "near", 0.0, false},
                {.chain = arms[1].get(), .name = "deep", .wins_ties = true,
                 .available = [this, lane](std::uint64_t, std::uint32_t) {
                     return !skip_deep_on_second_lane || lane != 1U;
                 }}};
    }
    void tune_lane_speculation(spec::BlockConfig& config) const override {
        tuning_.tune(config);
        if (mixed_rows != 0U) {
            config.copy = false;
            config.fixed_costs = true;
            config.chain_seed_step_ms = config.chain_seed_flush_ms = 0.01;
        }
    }
    void seed_lane_speculation(spec::BlockDrafter& drafter) const override {
        if (mixed_rows == 0U) {
            Tuning::seed(drafter);
            return;
        }
        for (std::uint32_t r = 1U; r <= kRows; ++r)
            drafter.seed_verify_ms(r, 100.0 + 0.01 * static_cast<double>(r));
        std::array<double, kRows> survival;
        survival.fill(0.995);
        drafter.seed_chain_survival(survival, 1024.0);
    }
    bool lane_speculation_ready(std::uint32_t lane) const override { return ready.at(lane); }

    std::uint32_t physical_rows = 16, mixed_rows = 0;
    std::uint32_t split_rows = 0U;
    bool native_drafts = false, native_single = false;
    unsigned resident_passes = 0;
    std::vector<std::vector<std::uint32_t>> native_rounds, native_rooms;
    std::vector<std::size_t> batch_sizes;
    std::vector<std::vector<std::uint32_t>> group_rows, batch_keeps, retired_contexts;
    bool fail_next_verify = false;
    double draft_verify_premium = 0.0;
    double draft_round_ms = 0.0;
    bool reject_native_drafts = false;
    unsigned prefix_calls = 0U;
    CohortDecoder* measured_decoder = nullptr;
    double clock = 0.0;
    Log* log = nullptr;
    std::vector<bool> ready;
    std::vector<std::uint32_t> chain_starts, released;
    std::vector<std::uint64_t> drafts;  // model drafts per lane (all its drafters)
    std::uint64_t shared_rounds = 0;
    bool arms_on = false;
    bool skip_deep_on_second_lane = false;

private:
    std::uint32_t lanes_;
    std::vector<std::vector<std::uint32_t>> ctx_, offers_;
    std::vector<std::unique_ptr<FakeChain>> chains_;
    std::vector<std::array<std::unique_ptr<FakeChain>, 2>> arm_chains_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
    bool chain_on_;
    Tuning tuning_;
};

// The command line's target: committed context + one open window.
class RefTarget final : public spec::VerifyTarget {
public:
    RefTarget(std::vector<std::uint32_t> ctx, double* clock, Log* log) : ctx_(std::move(ctx)), clock_(clock), log_(log) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        window_.assign(tokens.begin(), tokens.end());
        greedy.clear();
        std::vector<std::uint32_t> c = ctx_;
        for (const auto t : tokens) {
            c.push_back(t);
            greedy.push_back(next_id(c));
        }
        *clock_ += verify_cost(static_cast<std::uint32_t>(tokens.size()));
        log_->push_back("V" + std::to_string(tokens.size()));
    }
    void commit(std::uint32_t k) override {
        ctx_.insert(ctx_.end(), window_.begin(), window_.begin() + static_cast<std::ptrdiff_t>(k));
        window_.clear();
        log_->push_back("C" + std::to_string(k));
    }

private:
    std::vector<std::uint32_t> ctx_, window_;
    double* clock_;
    Log* log_;
};

struct Run {
    std::vector<std::uint32_t> ids;
    Log log;
};

// spec::execute_block_token_continuation as the command line runs it (auto, learned prices): the prompt but its last
// token is committed, the last token is the pending one (its first output is that token, dropped here).
Run reference(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, std::uint32_t eos, bool chain_on,
              bool hybrid) {
    Run run;
    double clock = 0.0;
    const std::vector<std::uint32_t> committed(prompt.begin(), prompt.end() - 1);
    RefTarget target(committed, &clock, &run.log);
    std::unique_ptr<FakeChain> chain;
    if (chain_on) chain = std::make_unique<FakeChain>(prompt, &clock, &run.log, nullptr);
    const Tuning tuning{&clock, hybrid};
    spec::BlockSetup setup;
    setup.max_rows = kRows;
    setup.tune = [&](spec::BlockConfig& c) { tuning.tune(c); };
    setup.chain = [&](spec::BlockConfig&) -> spec::ChainDrafter* { return chain.get(); };
    setup.seed = [](spec::BlockDrafter& d) { Tuning::seed(d); };
    std::optional<spec::BlockDrafter> drafter;
    (void)spec::make_block_drafter(drafter, setup);
    const strix::SerialTokenContinuationRequest req{prompt.back(), committed.size(), kVocab, 4096,
                                                    std::uint64_t{max_tokens} + 1U, eos};
    const auto result = spec::execute_block_token_continuation(req, committed, *drafter, target, kRows);
    run.ids.assign(result.generated_tokens.begin() + 1, result.generated_tokens.end());
    return run;
}

// The command line's continuation with both drafters under the shared selector (serial_generation_cli.cpp: one
// BlockDrafter per arm from the same setup, ArmSelector default policy on the drafters' clock, add(name, gate, ties)).
Run reference_arms(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, std::uint32_t eos,
                   std::size_t* switches = nullptr, std::uint64_t* deep_passes = nullptr) {
    Run run;
    double clock = 0.0;
    const std::vector<std::uint32_t> committed(prompt.begin(), prompt.end() - 1);
    RefTarget target(committed, &clock, &run.log);
    FakeChain near_chain(prompt, &clock, &run.log, nullptr), deep_chain(prompt, &clock, &run.log, nullptr, kDeepChain);
    const Tuning tuning{&clock, false};
    spec::ArmSelectorConfig policy;
    policy.clock_ms = [&clock] { return clock; };
    spec::ArmSelector selector(policy);
    std::array<std::optional<spec::BlockDrafter>, 2> built;
    const std::array<spec::ChainArm, 2> arms{{{&near_chain, "near", 0.0, false}, {&deep_chain, "deep", 0.0, true}}};
    for (std::size_t a = 0; a < arms.size(); ++a) {
        spec::BlockSetup setup;
        setup.max_rows = kRows;
        setup.tune = [&](spec::BlockConfig& c) { tuning.tune(c); };
        setup.chain = [chain = arms[a].chain](spec::BlockConfig&) -> spec::ChainDrafter* { return chain; };
        setup.seed = [](spec::BlockDrafter& d) { Tuning::seed(d); };
        (void)selector.add(spec::make_block_drafter(built[a], setup), arms[a].name, arms[a].probe_min_tokens, {},
                           arms[a].wins_ties);
    }
    const strix::SerialTokenContinuationRequest req{prompt.back(), committed.size(), kVocab, 4096,
                                                    std::uint64_t{max_tokens} + 1U, eos};
    const auto result = spec::execute_block_token_continuation(req, committed, selector, target, kRows);
    run.ids.assign(result.generated_tokens.begin() + 1, result.generated_tokens.end());
    if (switches) *switches = selector.switches();
    if (deep_passes) *deep_passes = selector.stats(1).passes;
    return run;
}

CohortConfig spec_config() {
    CohortConfig c;
    c.lane_speculation.enabled = true;
    c.lane_speculation.max_rows = kRows;
    return c;
}

CohortRequest request(std::uint64_t id, std::vector<std::uint32_t> prompt, std::uint32_t max_tokens,
                      std::vector<std::uint32_t> stop = {}) {
    CohortRequest r;
    r.id = id;
    r.prompt = std::move(prompt);
    r.max_tokens = max_tokens;
    r.stop = std::move(stop);
    return r;
}

std::map<std::uint64_t, CohortResult> collect(CohortDecoder& dec, std::map<std::uint64_t, CohortResult> into = {}) {
    for (auto& r : dec.take_finished()) into[r.id] = std::move(r);
    return into;
}

const std::vector<std::uint32_t> kPromptA = {1, 4, 9, 16, 2, 8, 5};
const std::vector<std::uint32_t> kPromptB = {3, 3, 7, 11, 6};

// 1. One lane == the command line's block continuation: ids, draft calls, verify rows and commits in order.
void test_one_lane(bool chain_on, bool hybrid, std::uint32_t max_tokens, std::uint32_t eos) {
    const std::string name = std::string("one lane") + (chain_on ? " chain" : " lookup") + (hybrid ? " hybrid" : "") +
                             " eos " + std::to_string(eos);
    const Run ref = reference(kPromptA, max_tokens, eos, chain_on, hybrid);
    SpecBackend be(1, chain_on, hybrid);
    Run got;
    be.log = &got.log;
    CohortDecoder dec(be, spec_config());
    const auto r = request(1, kPromptA, max_tokens, {eos});
    dec.submit(r);
    dec.run();
    auto res = collect(dec);
    got.ids = res[1].ids;
    check(res[1].error.empty(), name + ": no error");
    check(got.ids == ref.ids, name + ": ids == the block continuation");
    check(got.ids == solo(r), name + ": ids == solo");
    check(got.log == ref.log, name + ": every draft, verify and commit == the block continuation");
    check(dec.lane_speculation_steps() == res[1].steps && res[1].steps > 0, name + ": every decode step speculated");
    check(be.shared_rounds == 0, name + ": no cohort round");
    check(res[1].accepted > 0, name + ": drafts were accepted");
    const auto drafts = std::count_if(got.log.begin(), got.log.end(), [](const std::string& e) { return e[0] == 'D'; });
    check(chain_on ? drafts > 0 : drafts == 0, name + ": the model drafter drafted only when attached");
    check(be.released[0] == 1, name + ": lane released once");
}

// 1b. Two drafters (CohortBackend::lane_chain_arms) == the command line's continuation under the shared selector: ids,
// every draft / verify / commit in order, the same arm passes; the receipt names the arms.
void test_one_lane_arms(std::uint32_t max_tokens, std::uint32_t eos, bool probes_deep) {
    const std::string name = "one lane, two arms, eos " + std::to_string(eos);
    std::size_t ref_switches = 0;
    std::uint64_t ref_deep = 0;
    const Run ref = reference_arms(kPromptA, max_tokens, eos, &ref_switches, &ref_deep);
    SpecBackend be(1, true, false);
    be.arms_on = true;
    Run got;
    be.log = &got.log;
    CohortDecoder dec(be, spec_config());
    const auto r = request(1, kPromptA, max_tokens, {eos});
    dec.submit(r);
    dec.run();
    auto res = collect(dec);
    got.ids = res[1].ids;
    check(res[1].error.empty(), name + ": no error");
    check(got.ids == ref.ids, name + ": ids == the selector continuation");
    check(got.ids == solo(r), name + ": ids == solo");
    check(got.log == ref.log, name + ": every draft, verify and commit == the selector continuation");
    // A long request reaches the selector's first probe (8 passes): the second arm runs (the test exercises it).
    if (probes_deep) check(ref_deep > 0, name + ": the reference ran the second arm");
    check(be.chain_starts[0] == 1, name + ": the arms started once");
    const auto& receipt = res[1].lane_speculation;
    check(receipt.find("\"arms\":2") != std::string::npos, name + ": the receipt counts two arms");
    check(receipt.find("\"switches\":" + std::to_string(ref_switches)) != std::string::npos,
          name + ": the lane switched arms as the command line did");
    check(receipt.find("strix-speculation-selector/v1 arms 2 | near passes ") != std::string::npos &&
              receipt.find(" | deep passes " + std::to_string(ref_deep) + " ") != std::string::npos,
          name + ": the receipt carries the selector line (deep arm passes == the command line's)");
}

void test_cohort_arms_per_lane() {
    SpecBackend be(2, true, false);
    be.arms_on = true;
    be.skip_deep_on_second_lane = true;
    auto config = spec_config();
    config.lane_speculation.max_live = 2;
    CohortDecoder dec(be, config);
    const auto a = request(1, kPromptA, 160);
    const auto b = request(2, kPromptB, 160);
    dec.submit(a);
    dec.submit(b);
    dec.run();
    const auto results = collect(dec);
    const auto& first = results.at(1);
    const auto& second = results.at(2);
    check(first.ids == solo(a) && second.ids == solo(b), "cohort arms: both lanes equal their solo targets");
    check(be.chain_starts[0] == 1 && be.chain_starts[1] == 1, "cohort arms: own drafters per lane");
    const bool first_eligible = first.lane_speculation.find("\"lane\":0,") != std::string::npos;
    const auto& eligible = first_eligible ? first.lane_speculation : second.lane_speculation;
    const auto& ineligible = first_eligible ? second.lane_speculation : first.lane_speculation;
    check(eligible.find(" | deep passes ") != std::string::npos &&
              eligible.find(" | deep passes 0 ") == std::string::npos &&
              ineligible.find(" | deep passes 0 ") != std::string::npos,
          "cohort arms: only the eligible lane probes the second arm");
}

// 2. A second request admitted mid-run: the speculating lane takes the round at a step boundary and resumes alone.
void test_admit_mid_run(bool ready_on_resume, bool arms = false) {
    const std::string name = std::string(ready_on_resume ? "admit mid-run" : "admit mid-run, not ready") +
                             (arms ? ", two arms" : "");
    SpecBackend be(2, true, true);
    be.arms_on = arms;
    CohortDecoder dec(be, spec_config());
    auto a = request(1, kPromptA, 140);
    const auto b = request(2, kPromptB, 24);
    std::size_t a_ids = 0;
    a.publish = [&](std::span<const std::uint32_t> ids) {
        a_ids += ids.size();
        return true;
    };
    dec.submit(a);
    while (a_ids < 30 && !dec.idle()) dec.step();
    const std::uint64_t spec_before = dec.lane_speculation_steps();
    check(spec_before > 0, name + ": the lone lane speculated");
    check(be.chain_starts[0] == 1, name + ": the model drafter started once");
    if (!ready_on_resume) be.ready[0] = false;
    dec.submit(b);
    std::uint64_t drafts_at_b_end = 0;
    bool b_done = false;
    std::map<std::uint64_t, CohortResult> res;
    while (!dec.idle()) {
        dec.step();
        res = collect(dec, std::move(res));
        if (!b_done && res.count(2) != 0) {
            b_done = true;
            drafts_at_b_end = be.drafts[0];
        }
    }
    check(res[1].error.empty() && res[2].error.empty(), name + ": no error");
    check(res[1].ids == solo(a), name + ": request 1 ids == solo");
    check(res[2].ids == solo(b), name + ": request 2 ids == solo");
    check(be.shared_rounds > 0, name + ": the two lanes shared cohort rounds");
    check(dec.lane_speculation_suspends() == 1, name + ": one hand-over to the round");
    check(dec.lane_speculation_resumes() == 1, name + ": one resume after the second request ended");
    check(dec.lane_speculation_steps() > spec_before, name + ": the lane speculated again after the resume");
    if (ready_on_resume) {
        check(be.chain_starts[0] == 2, name + ": the model drafter restarted on the resume");
        check(dec.lane_speculation_lookup_only() == 0, name + ": no lookup-only lane");
    } else {
        check(be.chain_starts[0] == 1, name + ": the model drafter never started again");
        check(be.drafts[0] == drafts_at_b_end, name + ": no model draft after the resume");
        check(dec.lane_speculation_lookup_only() == 1, name + ": the lane counted lookup-only");
    }
    check(be.released[0] == 1 && be.released[1] == 1, name + ": both lanes released once");
}

// 4. Two requests from the start (round only); the survivor speculates once it is alone.
void test_survivor_speculates() {
    const std::string name = "survivor";
    SpecBackend be(2, true, false);
    CohortDecoder dec(be, spec_config());
    const auto a = request(1, kPromptA, 18);
    const auto b = request(2, kPromptB, 90);
    dec.submit(a);
    dec.submit(b);
    std::map<std::uint64_t, CohortResult> res;
    while (!dec.idle()) {
        dec.step();
        res = collect(dec, std::move(res));
    }
    check(res[1].ids == solo(a) && res[2].ids == solo(b), name + ": ids == solo");
    check(be.shared_rounds > 0, name + ": the round served both lanes first");
    check(dec.lane_speculation_steps() > 0, name + ": the survivor speculated");
    check(dec.lane_speculation_suspends() == 0 && dec.lane_speculation_resumes() == 0, name + ": no hand-back");
    check(be.chain_starts[0] + be.chain_starts[1] == 1, name + ": only the survivor's drafter started");
    check(res[2].steps > dec.lane_speculation_steps(), name + ": the survivor also ran cohort rounds");
}

void test_cohort_lane_arms() {
    SpecBackend be(2, true, true);
    be.arms_on = true;
    auto config = spec_config();
    config.lane_speculation.max_live = 2;
    config.lane_speculation.max_draft_by_live = {kRows - 1, 2};
    CohortDecoder dec(be, config);
    const auto a = request(1, kPromptA, 120, {22, kVocab - 1});
    const auto b = request(2, kPromptB, 120);
    dec.submit(a);
    dec.submit(b);
    dec.run();
    const auto res = collect(dec);
    for (const auto& req : {a, b}) {
        const auto& got = res.at(req.id);
        check(got.error.empty() && got.ids == solo(req), "cohort arms: ids and terminal selection == solo");
        check(!got.lane_speculation.empty() && got.accepted > 0, "cohort arms: each lane verified drafts");
    }
    check(dec.lane_speculation_steps() == res.at(1).steps + res.at(2).steps,
          "cohort arms: both decoding lanes used the shared speculator");
}

// 4c. select_by_live: per live count the decoder measures round against lanes; ids stay the solo targets.
void test_select_by_live() {
    SpecBackend be(2, true, true);
    auto config = spec_config();
    config.lane_speculation.max_live = 2;
    config.lane_speculation.select_by_live = true;
    config.lane_speculation.selector.first_probe = 2;
    config.lane_speculation.selector.probe_every = 4;
    config.lane_speculation.selector.probe_loss = 1e9;  // probe on schedule (the test backend's wall is noise)
    CohortDecoder dec(be, config);
    const auto a = request(1, kPromptA, 160);
    const auto b = request(2, kPromptB, 160);
    dec.submit(a);
    dec.submit(b);
    dec.run();
    const auto res = collect(dec);
    check(res.at(1).error.empty() && res.at(2).error.empty(), "select by live: no error");
    check(res.at(1).ids == solo(a) && res.at(2).ids == solo(b), "select by live: both lanes equal their solo targets");
    check(dec.lane_select_steps(0) > 0 && dec.lane_select_steps(1) > 0, "select by live: both arms ran at two live lanes");
    check(be.shared_rounds > 0 && dec.lane_speculation_steps() > 0, "select by live: rounds and speculator steps ran");
    check(dec.lane_select_receipt(2).find("arms 2") != std::string::npos, "select by live: the two-lane regime receipt");
    check(dec.lane_select_receipt(1).empty(), "select by live: a lone lane always speculates (no regime)");
}

// 4d. EXACT schedule: the same engine data with exact_schedule runs no clock-priced arm (round/lanes by measured ms,
// adaptive or priced draft depth); every step takes the fixed arm, so the schedule cannot follow the wall clock.
void test_select_by_live_exact() {
    SpecBackend be(2, true, true);
    auto config = spec_config();
    config.lane_speculation.max_live = 2;
    config.lane_speculation.select_by_live = true;
    config.lane_speculation.selector.first_probe = 2;
    config.lane_speculation.selector.probe_every = 4;
    config.lane_speculation.selector.probe_loss = 1e9;
    config.adaptive_draft_depth = true;
    config.price_mixed_rows = true;
    config.exact_schedule = true;
    CohortDecoder dec(be, config);
    const auto a = request(1, kPromptA, 160);
    const auto b = request(2, kPromptB, 160);
    dec.submit(a);
    dec.submit(b);
    dec.run();
    const auto res = collect(dec);
    check(res.at(1).error.empty() && res.at(2).error.empty(), "exact schedule: no error");
    check(res.at(1).ids == solo(a) && res.at(2).ids == solo(b), "exact schedule: both lanes equal their solo targets");
    check(dec.lane_select_steps(0) == 0 && dec.lane_select_steps(1) == 0, "exact schedule: no measured arm ran");
    check(dec.lane_select_receipt(2).empty(), "exact schedule: no measured regime receipt");
    check(dec.lane_speculation_steps() > 0, "exact schedule: the fixed lanes arm speculated");
}

// 5. Cancellation while speculating (the cancelled flag, and a publish refusal): ends at a step boundary.
void test_cancel(bool by_publish) {
    const std::string name = by_publish ? "cancel by publish" : "cancel";
    SpecBackend be(1, true, true);
    CohortDecoder dec(be, spec_config());
    auto a = request(1, kPromptA, 200);
    std::size_t seen = 0;
    bool cancel = false;
    a.publish = [&](std::span<const std::uint32_t> ids) {
        seen += ids.size();
        if (seen >= 25) cancel = true;
        return !(by_publish && cancel);
    };
    a.cancelled = [&] { return cancel; };
    dec.submit(a);
    dec.run();
    auto res = collect(dec);
    const auto& r = res[1];
    check(r.cancelled && r.finish == "cancelled", name + ": the request ended cancelled");
    check(dec.lane_speculation_steps() > 0, name + ": it was speculating");
    check(r.ids.size() >= 25 && r.ids.size() < 200, name + ": it ended early");
    const auto full = solo(a);
    check(std::equal(r.ids.begin(), r.ids.end(), full.begin()), name + ": ids are a prefix of the solo run");
    check(be.released[0] == 1, name + ": the lane was released (with no open window)");
}

// Defaults: lane speculation off keeps the round (no speculator hook is asked).
void test_default_off() {
    SpecBackend be(1, true, true);
    CohortDecoder dec(be, CohortConfig{});
    const auto a = request(1, kPromptA, 40);
    dec.submit(a);
    dec.run();
    auto res = collect(dec);
    check(res[1].ids == solo(a), "off: ids == solo");
    check(dec.lane_speculation_steps() == 0 && be.chain_starts[0] == 0, "off: no speculator");
}

// Grouped targets prepare each lane, verify the concatenated rows once, then
// feed each lane its own target selections. Capacity of one row exercises the
// fallback used when the cohort fills the physical target step.
void test_grouped_linear_arms() {
    class Block final : public spec::ChainDrafter {
    public:
        explicit Block(double& now) : clock(now) {}
        void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override {
            ++calls;
            for (std::uint32_t j = 0; j < k; ++j) {
                const bool reject = (anchor + j) % 11 == 0;
                out.push_back(anchor + j + (reject ? 2U : 1U));
            }
            clock += 0.1;
        }
        void accept(std::span<const std::uint32_t>) override {}
        double& clock;
        std::uint32_t anchor = 0, calls = 0;
    };
    double clock = 0;
    Block first(clock);
    LaneSpeculator::Linear::Config cfg{8, true, 256, "block", 7, [&] { return clock; }};
    LaneSpeculator::Linear a(cfg, &first), b(cfg, nullptr);
    constexpr std::uint32_t stop[] = {111};
    const std::uint32_t prompt_a[] = {7, 8, 9}, prompt_b[] = {1000, 1001, 1002};
    a.start(prompt_a, 10);
    b.start(prompt_b, 1003);
    std::vector<std::uint32_t> all_a{10}, all_b{1003};
    std::uint32_t proposed = 0, accepted = 0;
    while (all_a.back() != stop[0]) {
        first.anchor = all_a.back();
        const bool tight = all_a.size() >= 40 && all_a.size() < 43;
        const auto ra = a.prepare({100U, tight ? 1U : 7U, all_a.size() + 2, 0, {}, 2}, true);
        const auto rb = b.prepare({1U, 1U, all_b.size() + 2, 0, {}, 2}, false);
        check(ra.size() + rb.size() <= 8, "linear arms stay within the grouped row budget");
        check(!tight || ra.size() == 1, "linear lane makes no draft at one-row capacity");
        std::vector<std::uint32_t> scores(ra.begin(), ra.end());
        scores.insert(scores.end(), rb.begin(), rb.end());
        for (auto& id : scores) ++id;  // target greedy is input + 1 for every row
        clock += 5.0;
        std::vector<std::uint32_t> emitted;
        const auto record = a.finish(std::span(scores).first(ra.size()), stop, 5.0, emitted);
        all_a.insert(all_a.end(), emitted.begin(), emitted.end());
        proposed += record.proposed;
        accepted += record.accepted;
        (void)b.finish(std::span(scores).last(rb.size()), {}, 5.0, emitted);
        all_b.insert(all_b.end(), emitted.begin(), emitted.end());
    }
    check(first.calls != 0 && a.selector().stats(0).passes > 0 && a.selector().stats(1).passes > 0 &&
              a.selector().switches() > 0, "linear arms probe and promote the block arm");
    check(accepted > 0 && accepted < proposed, "linear arms keep only the verified prefix");
    check(all_a.size() == 102 && all_a.back() == stop[0], "linear verification stops at the selected stop id");
    for (std::size_t j = 0; j < all_a.size(); ++j) check(all_a[j] == 10 + j, "linear lane A greedy token identity");
    for (std::size_t j = 0; j < all_b.size(); ++j) check(all_b[j] == 1003 + j, "linear lane B greedy token identity");
    check(b.selector().size() == 1, "absent block assets leave the lookup arm");
}

CohortConfig batch_config(std::uint32_t rows) {
    auto config = spec_config();
    config.lane_speculation.batch_verify = true;
    config.burst_admission = true;
    config.lane_speculation.max_live = 8;
    config.lane_speculation.max_rows = rows;
    config.max_draft = rows - 1U;
    config.max_draft_by_live = {rows - 1U};
    config.prior.fixed_ms = 100.0;
    config.prior.row_ms = 0.01;
    config.learn_cost = false;
    return config;
}

// These fixtures exercise explicit wide speculation above the serving default.
class ScopedLaneLimit {
public:
    explicit ScopedLaneLimit(unsigned lanes) {
        if (const char* value = std::getenv(name)) saved_ = value;
        const auto limit = std::to_string(lanes);
        check(set(limit.c_str()) == 0, "set fixture lane limit");
    }
    ~ScopedLaneLimit() { (void)set(saved_ ? saved_->c_str() : nullptr); }
    ScopedLaneLimit(const ScopedLaneLimit&) = delete;
    ScopedLaneLimit& operator=(const ScopedLaneLimit&) = delete;

private:
    static constexpr const char* name = "STRIX_SERVE_LANE_SPEC_MAX_LIVE";
    static int set(const char* value) {
#ifdef _WIN32
        return _putenv_s(name, value ? value : "");
#else
        return value ? setenv(name, value, 1) : unsetenv(name);
#endif
    }
    std::optional<std::string> saved_;
};

void test_joint_round(std::uint32_t rows, std::uint32_t lanes = 8U, bool split = false) {
    const ScopedLaneLimit limit(lanes);
    SpecBackend engine(lanes, true, false);
    engine.physical_rows = split ? 8U : 39U;
    engine.mixed_rows = split ? engine.physical_rows : 64U;
    if (split) engine.split_rows = lanes * rows;
    auto config = batch_config(rows);
    config.lane_speculation.max_live = lanes;
    config.device_greedy_prefix = true;
    CohortDecoder decoder(engine, config);
    using Ids = std::vector<std::uint32_t>;
    std::map<std::uint64_t, Ids> expected;
    std::vector<Ids> expected_contexts;
    std::uint64_t eos_request = 0;
    for (std::uint32_t i = 0; i < lanes; ++i) {
        CohortRequest request;
        request.id = i + 1U;
        request.max_tokens = 32;
        request.prompt.assign(10U + i % 2U, i);
        if (i + 1U == lanes) {
            // Pick a stop that is first encountered after the initial window.
            // The other slots keep decoding and eventually finish by length.
            for (std::size_t j = 6U; j < 20U; ++j) {
                const auto ids = solo(request);
                if (std::find(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(j), ids[j]) !=
                    ids.begin() + static_cast<std::ptrdiff_t>(j)) continue;
                request.stop = {ids[j]};
                eos_request = request.id;
                break;
            }
        }
        SpecBackend isolated(1, true, false);
        isolated.physical_rows = 39;
        isolated.mixed_rows = 64;
        CohortDecoder alone(isolated, config);
        alone.submit(request);
        alone.run();
        auto results = alone.take_finished();
        check(results.size() == 1U && results.front().ids == solo(request), "solo model draft matches target");
        if (!results.empty() && !results.front().ids.empty()) {
            auto committed = request.prompt;
            const auto& ids = results.front().ids;
            committed.insert(committed.end(), ids.begin(), ids.end() - 1);
            expected_contexts.push_back(std::move(committed));
            expected[request.id] = std::move(results.front().ids);
        }
        decoder.submit(std::move(request));
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(eos_request != 0U && results.size() == lanes, "all lanes complete, including the EOS case");
    check(engine.prefix_calls != 0U, "mixed greedy round consumes its batched prefix reply");
    std::ranges::sort(engine.retired_contexts);
    std::ranges::sort(expected_contexts);
    check(engine.retired_contexts == expected_contexts, "only the accepted context prefix is committed");
    for (const auto& result : results) {
        check(result.error.empty() && expected.contains(result.id) && result.ids == expected.at(result.id),
              "joint IDs equal solo for this lane");
        check(result.finish == (result.id == eos_request ? "stop" : "length"), "per-lane finish reason");
        check(!result.lane_speculation.empty(), "joint lane records the settled speculator steps");
    }
    check(!engine.batch_sizes.empty() && engine.batch_sizes.front() == lanes, "first model offer includes every lane");
    check(!engine.group_rows.empty(), "joint target invoked");
    if (engine.group_rows.empty()) return;
    const auto& first = engine.group_rows.front();
    if (split) {
        std::uint32_t total = 0U;
        for (const auto width : first) total += width;
        check(first.size() == lanes && total > lanes && total <= engine.split_rows,
              "all C64 lanes enter one logical verify with draft rows");
        check(std::ranges::count_if(first, [](auto width) { return width > 1U; }) > engine.physical_rows,
              "the split round verifies drafts from more lanes than one physical pass can hold");
    } else if (rows == 4U) {
        check(first == Ids(8U, 4U), "cap 39 fits one joint 8 x 4-row target window");
        check(!engine.batch_keeps.empty() &&
              std::ranges::any_of(engine.batch_keeps.front(), [](auto kept) { return kept > 1U && kept < 4U; }),
              "joint target keeps a partially accepted prefix");
    } else {
        std::uint32_t total = 0;
        for (const auto width : first) total += width;
        check(first.size() == 8U && total > 32U && total <= 39U, "joint planner clips 40 offered rows to the physical cap");
    }
}

void test_native_tail() {
    SpecBackend engine(2U, false, false);
    engine.native_drafts = true;
    engine.ready[1] = false;  // slot 1 can propose in a native round only
    engine.mixed_rows = 8U;
    CohortDecoder decoder(engine, batch_config(4U));
    const auto a = request(1U, {3U, 1U}, 3U);
    const auto b = request(2U, {7U, 5U}, 26U);
    decoder.submit(a);
    decoder.submit(b);
    decoder.run();
    const auto result = decoder.take_finished();
    check(result.size() == 2U, "native tail completes both requests");
    for (const auto& done : result)
        check(done.error.empty() && done.ids == solo(done.id == a.id ? a : b), "native tail matches serial IDs");
    check(std::ranges::any_of(engine.native_rounds, [](const auto& lanes) {
        return lanes.size() == 1U && lanes.front() == 1U;
    }), "the surviving nonzero slot continues using its native drafter");
}

void test_native_budget(unsigned width, bool packed, MixedVerifyPass pass = MixedVerifyPass::single,
                        bool anchors_only = false) {
    const ScopedLaneLimit limit(width);
    constexpr unsigned physical_rows = 16U;
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = physical_rows;
    engine.mixed_rows = physical_rows;
    engine.split_rows = packed ? physical_rows : anchors_only ? width : width * 8U;
    auto config = batch_config(8U);
    config.lane_speculation.max_live = width;
    config.lane_speculation.verify_pass = pass;
    config.lane_speculation.select_by_live = true;
    if (pass == MixedVerifyPass::prefer_single) {
        config.max_draft_by_live = {7U, 2U};
        config.lane_speculation.max_draft_by_live = config.max_draft_by_live;
    }
    if (packed) {
        config.lane_speculation = {};
        config.price_mixed_rows = true;
    }
    CohortDecoder decoder(engine, config);
    std::map<std::uint64_t, std::vector<std::uint32_t>> expected;
    for (unsigned i = 0U; i < width; ++i) {
        const auto lane_request = request(i + 1U, {3U, i, 1U}, 24U);
        expected.emplace(lane_request.id, solo(lane_request));
        decoder.submit(lane_request);
    }
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == width, "physical draft budget lets every lane finish");
    for (const auto& done : results)
        check(done.error.empty() && done.ids == expected.at(done.id), "physical draft budget preserves solo IDs");
    check(!engine.group_rows.empty(), "physical draft budget runs the target");
    if (engine.group_rows.empty()) return;
    const auto& first = engine.group_rows.front();
    const auto first_rows = std::accumulate(first.begin(), first.end(), 0U);
    const bool split = pass == MixedVerifyPass::prefer_single && width >= physical_rows && !anchors_only;
    const auto limit_rows = split ? engine.split_rows : std::max(width, physical_rows);
    const auto label = " at width " + std::to_string(width);
    check(first.size() == width && first_rows <= limit_rows, "first target round fits the admitted budget" + label);
    if (split) {
        check(first_rows > width && !engine.native_rooms.empty() &&
                  engine.native_rooms.front().size() == width &&
                  std::ranges::all_of(engine.native_rooms.front(), [](auto room) { return room <= 2U; }),
              "a full physical pass verifies per-lane model drafts within the depth cap");
        check(std::ranges::all_of(results, [](const auto& result) { return result.accepted != 0U; }),
              "each lane of the split round commits accepted drafts");
    } else if (width >= physical_rows || anchors_only) {
        check(first == std::vector<std::uint32_t>(width, 1U) && engine.native_rooms.empty(),
              "a full target runs its anchors and skips the drafter" + label);
    } else {
        check(!engine.native_rooms.empty() && engine.native_rooms.front() == std::vector<std::uint32_t>(width, 1U),
              "the drafter receives one offer per lane before verification");
    }
    if (!packed)
        check(decoder.round_arms_receipt(width).empty(), "a batched lane probe has no inner round selector");
}

void test_resident_single_lane(LaneCostPolicy policy = LaneCostPolicy::legacy) {
    SpecBackend engine(1, true, false);
    auto config = spec_config();
    config.lane_speculation.cost_policy = policy;
    CohortDecoder decoder(engine, config);
    const auto req = request(1U, {1U, 2U, 3U, 4U}, 32U, {22U});
    decoder.submit(req);
    decoder.run();
    const auto prior = decoder.take_finished();
    engine.native_single = true;
    decoder.submit(req);
    decoder.run();
    const auto resident = decoder.take_finished();
    check(prior.size() == 1U && resident.size() == 1U && engine.released.front() == 2U,
          "both C1 routes complete on the same reusable slot");
    if (prior.size() == 1U && resident.size() == 1U) {
        check(prior.front().error.empty() && resident.front().error.empty() &&
              resident.front().ids == prior.front().ids && resident.front().ids == solo(req),
              "resident C1 publishes the same IDs as the lane speculator and solo");
        check(engine.resident_passes > 0U && resident.front().drafted > 0U && resident.front().accepted > 0U,
              "C1 hit the shared decoder's resident hook and accepted proposals");
    }
}

void test_adaptive_depth(unsigned width, unsigned physical, bool wins, bool served_block = false) {
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = physical;
    engine.split_rows = width * 2U;
    engine.draft_verify_premium = wins ? 0.0 : 1000.0;
    auto config = batch_config(4U);
    if (served_block) {
        config.lane_speculation.max_live = width;
        config.lane_speculation.select_by_live = true;
        config.lane_speculation.plain_incumbent = true;
    } else config.lane_speculation = {};
    config.adaptive_draft_depth = true;
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;
    for (unsigned i = 0U; i < width; ++i) decoder.submit(request(i + 1U, {3U, i, 1U}, 128U));
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == width && engine.group_rows.size() > 8U, "adaptive round serves every anchor");
    if (engine.group_rows.size() <= 8U) return;
    const std::vector<std::uint32_t> anchors(width, 1U), drafted(width, 2U);
    const bool adaptive = width >= spec::kAdaptiveDraftMinLanes;
    check(engine.group_rows.front() == anchors &&
          std::ranges::find(engine.group_rows, drafted) != engine.group_rows.end(),
          "served selection prices plain and native draft rounds");
    if (adaptive) {
        check(engine.group_rows[1] == drafted, "adaptive selection probes a full K=1 round after measuring plain");
        check(engine.group_rows[8] == (wins ? drafted : anchors),
              "adaptive selection keeps the profitable depth at C" + std::to_string(width));
    } else {
        check(decoder.lane_select_steps(0) > 0U && decoder.lane_select_steps(1) > 0U,
              "the small-width selector probes native drafts against its own plain incumbent");
        const auto receipt = decoder.lane_select_receipt(width);
        check(receipt.find(wins ? "active lanes" : "active round") != std::string::npos,
              "the small-width selector keeps the profitable arm: " + receipt);
    }
    check(!engine.native_rooms.empty() && engine.native_rooms.front() == anchors,
          "the first batch requests the measured K before running the drafter");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(request(result.id, {3U,
              static_cast<std::uint32_t>(result.id - 1U), 1U}, 128U)), "adaptive output matches plain decode");
}

void test_lane_cost_gate(unsigned width, unsigned physical, unsigned expected_depth, unsigned expected_probes,
                         double draft_ms, bool reject = false, LaneCostPolicy policy = LaneCostPolicy::measured,
                         bool exact_schedule = false) {
    // Declining the batch must leave the ordinary decode width intact, even
    // with an explicit admission override and more logical than physical rows.
    const ScopedLaneLimit limit(width);
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = physical;
    engine.split_rows = std::max(width * 4U, physical);
    engine.draft_round_ms = draft_ms;
    engine.reject_native_drafts = reject;
    auto config = batch_config(4U);
    config.lane_speculation.max_live = width;
    config.lane_speculation.cost_policy = policy;
    config.lane_speculation.select_by_live = true;
    config.context_draft = true;
    config.adaptive_draft_depth = true;
    config.exact_schedule = exact_schedule;
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;

    for (unsigned i = 0U; i < width; ++i) decoder.submit(request(i + 1U, {3U, i, 1U}, 128U));
    decoder.run();
    const auto results = decoder.take_finished();
    const std::string label = "cost gate at C" + std::to_string(width);
    check(results.size() == width && engine.group_rows.size() > 8U, label + ": all lanes finish");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(request(result.id, {3U,
              static_cast<std::uint32_t>(result.id - 1U), 1U}, 128U)), label + ": IDs equal plain");
    if (engine.group_rows.size() <= 8U) return;
    const auto anchors = std::vector<std::uint32_t>(width, 1U);
    check(engine.group_rows.front() == anchors, label + ": price plain first");
    check(engine.group_rows[8] == std::vector<std::uint32_t>(width, expected_depth + 1U),
          label + ": keep the profitable depth or return to plain");
    if (expected_depth == 0U)
        check(engine.native_rounds.size() == expected_probes, label + ": no speculative re-probe");
    else
        check(!engine.native_rooms.empty() && engine.native_rooms.front() == anchors,
              label + ": start with a single draft layer");
    for (const auto& rows : engine.group_rows)
        check(rows.size() == width && std::accumulate(rows.begin(), rows.end(), 0U) <= std::max(width, physical),
              label + ": target keeps all anchors and candidates fit one pass");
}

void test_ragged_tap_batches() {
    check(mixed_verify_tap_rows(4095U, 4U, 4096U) == 1U &&
              mixed_verify_tap_rows(4096U, 4U, 4096U) == 0U &&
              mixed_verify_tap_rows(0U, 8U, 0U) == 0U &&
              mixed_verify_tap_rows(100U, 8U, 4096U) == 8U,
          "mixed verification retains only rows with a tap destination");
    const std::array ranges{spec::LaneTapRange{11U, 15U}, spec::LaneTapRange{2U, 2U},
                            spec::LaneTapRange{27U, 36U}, spec::LaneTapRange{101U, 102U}};
    std::vector<std::array<unsigned, 4>> packed;
    std::vector<unsigned> widths;
    spec::for_each_tap_batch(ranges, 6U, [&](auto slices, unsigned rows) {
        widths.push_back(rows);
        for (const auto& slice : slices)
            packed.push_back({static_cast<unsigned>(slice.lane), slice.first, slice.rows, slice.offset});
    });
    check(widths == std::vector<unsigned>{6U, 6U, 2U}, "ragged context batches fill physical rows");
    check(packed == std::vector<std::array<unsigned, 4>>{{0U, 11U, 4U, 0U}, {2U, 27U, 2U, 4U},
        {2U, 29U, 6U, 0U}, {2U, 35U, 1U, 0U}, {3U, 101U, 1U, 1U}},
        "tap batches preserve the lane, absolute position and packed offset");
}

void test_joint_failure() {
    SpecBackend engine(2, true, false);
    engine.physical_rows = engine.mixed_rows = 12;
    CohortDecoder decoder(engine, batch_config(4U));
    const auto a = request(1U, {1U, 2U, 3U}, 12U);
    const auto b = request(2U, {3U, 2U, 1U}, 12U);
    engine.fail_next_verify = true;
    decoder.submit(a);
    decoder.submit(b);
    decoder.run();
    const auto failed = decoder.take_finished();
    check(failed.size() == 2U && engine.group_rows.size() == 1U, "failed joint verify is submitted once");
    for (const auto& result : failed)
        check(result.error.find("injected verify failure") != std::string::npos && result.ids.empty(),
              "joint verify failure publishes no IDs");
    check(engine.released == std::vector<std::uint32_t>({1U, 1U}), "joint failure releases both slots");
    decoder.submit(a);
    decoder.submit(b);
    decoder.run();
    const auto recovered = decoder.take_finished();
    check(recovered.size() == 2U, "both replacement requests complete");
    for (const auto& result : recovered)
        check(result.error.empty() && result.ids == solo(result.id == a.id ? a : b), "slots are reusable after joint failure");
}

}  // namespace

int main() {
    check(!cheap_mixed_verify(strix::profile::Name::standard), "EXACT keeps incumbent mixed verification");
    test_one_lane(true, false, 120, 11);
    test_one_lane(true, true, 120, 11);
    test_one_lane(false, false, 120, 11);
    test_one_lane(true, true, 90, 22);  // the stop id (also the command line's EOS) is reached
    test_one_lane_arms(160, 11, true);
    test_cohort_arms_per_lane();
    test_one_lane_arms(90, 22, false);  // the stop id ends the request before the first probe
    test_admit_mid_run(true);
    test_admit_mid_run(false);
    test_admit_mid_run(true, true);
    test_admit_mid_run(false, true);
    test_survivor_speculates();
    test_cohort_lane_arms();
    test_select_by_live();
    test_select_by_live_exact();
    test_cancel(false);
    test_cancel(true);
    test_default_off();
    test_grouped_linear_arms();
    test_joint_round(4U);
    test_joint_round(5U);
    test_joint_round(8U, 64U, true);
    test_ragged_tap_batches();
    test_native_tail();
    test_resident_single_lane();
    test_resident_single_lane(LaneCostPolicy::exact);
    test_resident_single_lane(LaneCostPolicy::off);
    test_native_budget(8U, false);
    test_native_budget(16U, false);
    test_native_budget(8U, true);
    test_native_budget(8U, false, MixedVerifyPass::prefer_single);
    test_native_budget(32U, false, MixedVerifyPass::prefer_single);
    test_native_budget(64U, false, MixedVerifyPass::prefer_single);
    test_native_budget(32U, false);
    test_native_budget(64U, false, MixedVerifyPass::prefer_single, true);
    test_adaptive_depth(8U, 16U, true);
    test_adaptive_depth(64U, 16U, false);
    test_adaptive_depth(2U, 16U, true, true);
    test_adaptive_depth(2U, 16U, false, true);
    test_adaptive_depth(8U, 16U, true, true);
    test_adaptive_depth(32U, 32U, false, true);
    test_adaptive_depth(64U, 64U, true, true);
    test_lane_cost_gate(2U, 8U, 3U, 0U, 1.0);
    test_lane_cost_gate(32U, 64U, 1U, 0U, 1.0);
    test_lane_cost_gate(64U, 16U, 0U, 0U, 1.0);
    test_lane_cost_gate(64U, 128U, 0U, 1U, 1000.0);
    test_lane_cost_gate(32U, 64U, 0U, 1U, 1.0, true);
    test_lane_cost_gate(32U, 64U, 0U, 0U, 1.0, false, LaneCostPolicy::measured, true);
    test_lane_cost_gate(32U, 64U, 0U, 0U, 1.0, false, LaneCostPolicy::off);
    test_joint_failure();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort lane speculation: PASS\n";
    return 0;
}
