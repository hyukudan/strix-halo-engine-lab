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
#include "strix/spec/arm_selector.hpp"
#include "strix/spec/block_setup.hpp"
#include "strix/spec/greedy_continuation.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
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
        : ready(lanes, true), chain_starts(lanes, 0), released(lanes, 0), drafts(lanes, 0), lanes_(lanes), ctx_(lanes), chains_(lanes),
          arm_chains_(lanes), chain_on_(chain_on), tuning_{&clock, hybrid} {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return 16; }
    std::uint32_t max_positions() const override { return 4096; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "verify with an open window");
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
        if (groups.size() > 1U) ++shared_rounds;
        if (log && groups.size() == 1U) log->push_back("V" + std::to_string(groups[0].rows));
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size() && g < accept.size(); ++g) {
            check(accept[g] >= 1 && accept[g] <= window_[g].second.size(), "keep out of range");
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(),
                     window_[g].second.begin() + static_cast<std::ptrdiff_t>(accept[g]));
        }
        if (log && window_.size() == 1U) log->push_back("C" + std::to_string(accept[0]));
        window_.clear();
    }
    void release(std::uint32_t lane) override {
        check(window_.empty(), "release with an open window");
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
    void tune_lane_speculation(spec::BlockConfig& config) const override { tuning_.tune(config); }
    void seed_lane_speculation(spec::BlockDrafter& drafter) const override { Tuning::seed(drafter); }
    bool lane_speculation_ready(std::uint32_t lane) const override { return ready.at(lane); }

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
    std::vector<std::vector<std::uint32_t>> ctx_;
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

}  // namespace

int main() {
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
    test_cancel(false);
    test_cancel(true);
    test_default_off();
    test_grouped_linear_arms();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort lane speculation: PASS\n";
    return 0;
}
