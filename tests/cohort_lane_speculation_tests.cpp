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
#include "strix/device_allocation_error.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serial_request.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/speculation_grant.hpp"
#include "strix/session/staged_commit_counters.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/block_setup.hpp"
#include "strix/spec/verify/greedy_continuation.hpp"
#include "strix/spec/lane/block_batch.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/spec/round_frontier.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/spec/verify/resident_escape.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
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

class SpecBackend : public CohortBackend {
public:
    SpecBackend(std::uint32_t lanes, bool chain_on, bool hybrid)
        : ready(lanes, true), chain_starts(lanes, 0), released(lanes, 0), drafts(lanes, 0),
          lanes_(lanes), ctx_(lanes), offers_(lanes), chains_(lanes),
          arm_chains_(lanes), chain_on_(chain_on), tuning_{&clock, hybrid} {}
    std::uint32_t lanes() const override { return lanes_; }
    bool lazy_resident_lanes() const override { return lazy_residency; }
    std::uint32_t grow_lanes(std::span<const std::uint32_t> free, std::uint32_t queued) override {
        grow_waves.push_back(static_cast<std::uint32_t>(std::min<std::size_t>(queued, free.size())));
        grow_calls.emplace_back(free.size(), queued);
        if (grow_throws) throw std::runtime_error("test wave capture failed");
        return 0U;
    }
    void prepare_lane(std::uint32_t lane) override {
        if (lane >= backed_limit) {
            if (prepare_runtime) throw std::runtime_error("test lane " + std::to_string(lane) + " capture failed");
            throw ResidentKvCapacityError("test lane " + std::to_string(lane) + " does not fit");
        }
        prepared.push_back(lane);
    }
    bool grow_throws = false;       // the growth wave fails with a non-capacity runtime error
    bool prepare_runtime = false;   // refused lanes fail with a non-capacity runtime error
    std::uint32_t settle_startup_lanes() override {
        ++settles;
        return lanes_ - 1U;
    }
    std::uint32_t release_idle_lanes(std::chrono::steady_clock::time_point) override {
        ++idle_releases;
        idle_due.reset();
        return 3U;
    }
    std::optional<std::chrono::steady_clock::time_point> next_idle_release() const override { return idle_due; }
    void report_lane_memory(const char* phase) override { memory_phases.emplace_back(phase); }
    std::optional<std::chrono::steady_clock::time_point> idle_due;
    unsigned idle_releases = 0U;
    std::vector<std::string> memory_phases;
    std::vector<std::pair<std::size_t, std::uint32_t>> grow_calls;  // (free lanes offered, queued)
    bool lazy_residency = false;
    std::uint32_t backed_limit = UINT32_MAX;  // lanes at or above it never fit (lazy preparation refuses them)
    unsigned settles = 0U;
    unsigned fail_verifies = 0U;        // the next N verifies throw a device allocation refusal (out of memory)
    bool fail_verify_runtime = false;   // the next verify throws a generic runtime error (not a memory refusal)
    bool fail_verify_logic = false;     // the next verify throws a contract error (std::logic_error)
    unsigned background_settles = 0U;   // settle_background_lanes calls
    std::uint32_t settle_background_lanes() override {
        ++background_settles;
        return 0U;
    }
    std::vector<std::uint32_t> grow_waves, prepared;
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
    CohortVerifyWork verify_work() const override {
        if (!report_physical_rows || group_rows.empty()) return {};
        const auto rows = std::accumulate(group_rows.back().begin(), group_rows.back().end(), 0U);
        const auto bucket = padded_verify_width(rows, mixed_rows);
        return {.physical_rows = bucket, .passes = 1U, .max_pass_rows = bucket};
    }
    std::uint32_t limit_verify_rows(std::uint32_t live, std::uint32_t offered) const override {
        return live_tiles.verify_rows(live, offered);
    }
    void draft_chains(std::span<const CohortChainDraft> jobs) override {
        batch_sizes.push_back(jobs.size());
        CohortBackend::draft_chains(jobs);
    }
    bool device_drafts() const override { return native_drafts; }
    bool proposes_in_round() const override { return native_drafts && managed_proposals; }
    void admit_round_draft_lane(std::uint32_t lane) override { draft_admissions.push_back(lane); }
    bool round_draft_ready(std::uint32_t lane, std::uint64_t position) const override {
        return ctx_.at(lane).size() == position && std::ranges::find(draft_admissions, lane) != draft_admissions.end();
    }
    bool resident_draft_available(bool sampled) const override { return native_single && !sampled; }
    strix::exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t lane, std::uint32_t anchor,
        std::uint64_t position, std::uint32_t room, std::span<const std::uint32_t> stops,
        strix::TokenSampler*) override {
        ++resident_attempts;
        if (decline_resident) return {};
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
            resident_proposed += output.proposed;
            return output;
        }, [&] { window_.clear(); });
    }
    void propose_round(std::span<const CohortProposal> lanes) override {
        if (startup_draft_delay.count() != 0 && !measured_decoder) std::this_thread::sleep_for(startup_draft_delay);
        if (measured_decoder) measured_decoder->advance_fake_clock(draft_round_ms + proposal_ms);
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
                const bool reject = reject_native_drafts || native_miss_lane == lane.lane;
                offered.push_back((next_id(context) + static_cast<unsigned>(reject)) % kVocab);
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
        if (startup_plain_delay.count() != 0 && !measured_decoder && tokens.size() == groups.size())
            std::this_thread::sleep_for(startup_plain_delay);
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
        if (fail_verifies != 0U) {
            --fail_verifies;
            throw strix::DeviceAllocationError("injected verify failure: out of memory", 2);
        }
        if (std::exchange(fail_verify_runtime, false)) throw std::runtime_error("injected verify runtime failure");
        if (std::exchange(fail_verify_logic, false)) throw std::logic_error("injected verify contract failure");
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
    // The lane's stream is told before every chain start and resume: its committed ids, then the anchor.
    void lane_observe_stream(std::uint32_t lane, std::span<const std::uint32_t> stream) override {
        if (observed_.size() <= lane) observed_.resize(lane + 1U);
        observed_[lane].assign(stream.begin(), stream.end());
        ++stream_reports;
    }
    [[nodiscard]] bool stream_told(std::uint32_t lane, std::uint32_t anchor) const {
        if (lane >= observed_.size()) return false;
        std::vector<std::uint32_t> want = ctx_.at(lane);
        want.push_back(anchor);
        return observed_[lane] == want;
    }
    spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        check(ctx_.at(lane).size() == position, "the drafter starts at the lane's committed positions");
        check(stream_told(lane, anchor), "the drafter starts after the lane's stream was told");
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
        check(stream_told(lane, anchor), "the arms start after the lane's stream was told");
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
    LiveCohortTiles live_tiles;
    std::uint32_t split_rows = 0U;
    bool native_drafts = false, native_single = false, managed_proposals = true;
    bool report_physical_rows = false;
    unsigned resident_passes = 0, resident_attempts = 0;
    std::uint64_t resident_proposed = 0;
    bool decline_resident = false;
    std::vector<std::uint32_t> draft_admissions;
    std::vector<std::vector<std::uint32_t>> native_rounds, native_rooms;
    std::vector<std::size_t> batch_sizes;
    std::vector<std::vector<std::uint32_t>> group_rows, batch_keeps, retired_contexts;
    bool fail_next_verify = false;
    double draft_verify_premium = 0.0;
    double draft_round_ms = 0.0;
    std::chrono::milliseconds startup_draft_delay{};
    std::chrono::milliseconds startup_plain_delay{};
    bool reject_native_drafts = false;
    double proposal_ms = 0.0;
    std::optional<std::uint32_t> native_miss_lane;
    unsigned prefix_calls = 0U;
    CohortDecoder* measured_decoder = nullptr;
    double clock = 0.0;
    Log* log = nullptr;
    std::vector<bool> ready;
    std::vector<std::uint32_t> chain_starts, released;
    std::uint64_t stream_reports = 0;   // lane_observe_stream calls
    std::vector<std::vector<std::uint32_t>> observed_;  // per lane: the last stream told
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

void test_image_prefix_speculates() {
    struct ImageBackend final : SpecBackend {
        using SpecBackend::SpecBackend;
        std::shared_ptr<const strix::session::EmbedTable> table;
        bool supports_embed_rows() const override { return true; }
        void bind_lane_embeds(std::uint32_t, std::shared_ptr<const strix::session::EmbedTable> value) override {
            table = std::move(value);
        }
        void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
            const auto run = strix::session::resolve_embed_run(tokens, table, {1U});
            SpecBackend::prefill(lane, run.tokens, first);
        }
    };
    strix::session::EmbedInterner interner;
    strix::session::EmbedRows rows;
    rows.digest[0] = 23U;
    rows.rows = rows.width = 1U;
    rows.real_token_id = kPromptA[1];
    rows.data = {17U};
    const auto lease = interner.intern(std::move(rows));
    for (const bool chain_on : {false, true}) {
        ImageBackend backend(1U, chain_on, false);
        CohortDecoder decoder(backend, spec_config());
        auto image = request(1U, kPromptA, 90U);
        const auto expected = solo(image);
        image.prompt[1] = lease.ids().front();
        image.embeds = std::make_shared<const strix::session::EmbedTable>(std::vector{lease});
        decoder.submit(std::move(image));
        decoder.run();
        const auto results = collect(decoder);
        const auto& result = results.at(1U);
        check(result.error.empty() && result.ids == expected, "image prefix: speculative output equals target-only");
        check(decoder.lane_speculation_steps() > 0U && result.accepted > 0U,
              "image prefix: a retained request table no longer disables decode speculation");
        check(!strix::session::has_embed_ids(result.ids), "image prefix: lookup drafts never emit virtual handles");
    }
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
    check(be.stream_reports == 2, name + ": the lane's stream was told at the start and at the resume");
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

void test_dual_sam_lanes() {
    for (const auto width : {1U, 2U}) {
        for (const auto mode : {spec::SamMode::standalone, spec::SamMode::hybrid}) {
            SpecBackend backend(width, true, true);
            if (width > 1U) backend.mixed_rows = kRows;
            auto cfg = spec_config();
            auto& lane = cfg.lane_speculation;
            lane.dual_sam.mode = mode;
            lane.dual_sam.limits = {1025U, 2049U};
            lane.max_live = width;
            lane.batch_verify = width > 1U;
            CohortDecoder decoder(backend, cfg);
            const auto first = request(1U, kPromptA, 512U);
            const auto other = request(2U, kPromptB, 169U);
            decoder.submit(first);
            if (width > 1U) decoder.submit(other);
            decoder.run();
            const auto results = collect(decoder);
            check(results.at(1).error.empty() && results.at(1).ids == solo(first), "Dual-SAM serial continuation");
            if (width > 1U)
                check(results.at(2).error.empty() && results.at(2).ids == solo(other), "Dual-SAM lane isolation");
            check(results.at(1).accepted > 0U && decoder.lane_speculation_steps() > 0U,
                  "Dual-SAM accepted copies after warmup");
            if (mode == spec::SamMode::standalone) {
                check(backend.chain_starts[0] == 0U && backend.stream_reports == 0U && backend.drafts[0] == 0U,
                      "standalone must leave the model drafter unopened");
            } else {
                check(backend.chain_starts[0] != 0U && backend.drafts[0] != 0U, "hybrid cold start uses the chain");
            }
        }
    }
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

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* saved = std::getenv(name_)) saved_ = saved;
        check(set(value) == 0, "set fixture environment");
    }
    ~ScopedEnv() { (void)set(saved_ ? saved_->c_str() : nullptr); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    int set(const char* value) const {
#ifdef _WIN32
        return _putenv_s(name_, value ? value : "");
#else
        return value ? setenv(name_, value, 1) : unsetenv(name_);
#endif
    }
    const char* name_;
    std::optional<std::string> saved_;
};

// These fixtures exercise explicit wide speculation above the serving default.
class ScopedLaneLimit : private ScopedEnv {
public:
    explicit ScopedLaneLimit(unsigned lanes)
        : ScopedEnv("STRIX_SERVE_LANE_SPEC_MAX_LIVE", std::to_string(lanes).c_str()) {}
};

void test_joint_round(std::uint32_t rows, std::uint32_t lanes = 8U, bool split = false) {
    const ScopedEnv limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", std::to_string(lanes).c_str());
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
    const ScopedEnv limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", std::to_string(width).c_str());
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

void test_live_verify_budget() {
    constexpr unsigned live = 8U;
    const ScopedLaneLimit limit(live);
    const auto run = [](bool enabled) {
        SpecBackend engine(64U, false, false);
        engine.physical_rows = engine.mixed_rows = 64U;
        engine.native_drafts = true;
        engine.live_tiles.enabled = enabled;
        auto config = batch_config(8U);
        config.lane_speculation.max_live = live;
        CohortDecoder decoder(engine, config);
        std::map<std::uint64_t, std::vector<std::uint32_t>> expected;
        for (unsigned lane = 0; lane < live; ++lane) {
            const auto req = request(lane + 1U, {3U, lane, 1U}, 24U);
            expected.emplace(req.id, solo(req));
            decoder.submit(req);
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == live, "the live verify cap keeps every anchor");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == expected.at(result.id), "live verify emits solo IDs");
        if (engine.native_rooms.empty() || engine.group_rows.empty()) return std::pair{0U, 0U};
        const auto& rooms = engine.native_rooms.front();
        const auto& target = engine.group_rows.front();
        check(target.size() == live, "the first dynamic verify round includes every live lane");
        return std::pair{std::accumulate(rooms.begin(), rooms.end(), 0U),
                         std::accumulate(target.begin(), target.end(), 0U)};
    };
    const auto [prior_rooms, prior_rows] = run(false);
    const auto [bounded_rooms, bounded_rows] = run(true);
    check(prior_rooms > live && prior_rows > 16U, "the 64-row reservation can admit a wider C8 verify");
    check(bounded_rooms != 0U && bounded_rooms <= live && bounded_rows > live && bounded_rows <= 16U,
          "the live C8 tile caps proposal and verify rows before execution");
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

void test_singleton_bypasses_lane_cost_gate(LaneCostPolicy policy) {
    constexpr unsigned slots = 8U;
    auto config = batch_config(kRows);
    config.lane_speculation.cost_policy = policy;
    config.exact_schedule = policy == LaneCostPolicy::exact;
    const auto req = request(1U, kPromptA, 120U);
    SpecBackend engine(slots, true, false);
    engine.mixed_rows = engine.physical_rows;
    engine.native_drafts = true;
    CohortDecoder decoder(engine, config);
    decoder.submit(req);
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 1U && results.front().error.empty() && results.front().ids == solo(req) &&
          results.front().drafted != 0U && results.front().accepted != 0U,
          "C1 with a batched drafter verifies model drafts and emits the complete plain ID stream");
    check(engine.chain_starts.front() == 1U && engine.drafts.front() != 0U &&
          engine.native_rounds.empty() && decoder.lane_speculation_lookup_only() == 0U,
          "C1 uses the chain even when batched drafting is provisioned");

    // An ordinary singleton round with only context drafts must also keep
    // that configured source when a wider lane policy is set.
    SpecBackend lookup(slots, false, false);
    config.lane_speculation.enabled = false;
    config.lane_speculation.batch_verify = false;
    CohortDecoder fallback(lookup, config);
    fallback.submit(req);
    fallback.run();
    const auto ordinary = fallback.take_finished();
    check(ordinary.size() == 1U && ordinary.front().error.empty() && ordinary.front().ids == solo(req) &&
          ordinary.front().drafted != 0U && ordinary.front().accepted != 0U,
          "C1 keeps context drafts and the complete plain ID stream on the ordinary route");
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

void test_opt_in_serving_bindings() {
    constexpr auto legacy = "STRIX_QWEN_LANE_SPEC";
    const ScopedEnv legacy_off(legacy, nullptr);
    const ScopedEnv live_limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", nullptr);
    for (const auto* setting : {static_cast<const char*>(nullptr), "0", "1"}) {
        const bool on = setting != nullptr && setting[0] == '1';
        const ScopedEnv lane_spec("STRIX_SERVE_LANE_SPEC", setting);
        const ScopedEnv wide_rows("STRIX_QWEN_HIP_WIDE_ROWS", setting);
        check(bind_lane_spec_opt_in(legacy) == on, "Flash HIP lane pricing is explicit");
        check(!bind_lane_spec_opt_in(legacy, "requires-shared-cohort-route"), "Flash HIP private route stays incumbent");
        check(bind_wide_cohort_rows("STRIX_QWEN_HIP_WIDE_ROWS", 16U, 64U, false) == (on ? 64U : 16U), "dense HIP keeps the off width");
        check(bind_wide_cohort_rows("STRIX_QWEN_HIP_WIDE_ROWS", 32U, 64U, true) == 32U, "dense HIP keeps explicit --packed-rows");
        check(bind_wide_cohort_rows("STRIX_QWEN_HIP_WIDE_ROWS", 16U, 64U, false, "fixed-tensor-pair-width") == 16U,
              "dense HIP tensor pair keeps its native width");
    }
    {
        const ScopedEnv legacy_on(legacy, "1");
        const ScopedEnv common_unset("STRIX_SERVE_LANE_SPEC", nullptr);
        check(bind_lane_spec_opt_in(legacy), "Flash HIP still honors the legacy alias");
        const ScopedEnv common_off("STRIX_SERVE_LANE_SPEC", "0");
        check(!bind_lane_spec_opt_in(legacy), "shared Flash HIP switch wins over the alias");
    }

    struct RunResult {
        std::vector<std::vector<std::uint32_t>> ids, verify_rows;
        bool proposed = false;
    };
    const auto run = [](unsigned width, const char* setting, bool adaptive) {
        const ScopedEnv regime("STRIX_SERVE_LANE_SPEC_REGIME", setting);
        SpecBackend engine(width, false, false);
        engine.native_drafts = true;
        engine.physical_rows = engine.mixed_rows = 64U;
        engine.split_rows = 64U;
        auto config = batch_config(4U);
        config.lane_speculation = {};
        config.adaptive_draft_depth = adaptive;
        const auto initial_depth = config.max_draft;
        bind_lane_spec_regime(config, 16U, "no-resident-mtp");
        check(config.draft_regime_max_live == 0U, "a missing MTP arm cannot change the config");
        bind_lane_spec_regime(config, 16U);
        const bool on = setting != nullptr && setting[0] == '1';
        check(config.draft_regime_max_live == (on ? 16U : 0U) &&
              max_draft_for_live(config, 16U) == initial_depth &&
              max_draft_for_live(config, 17U) == (on ? 0U : initial_depth),
              "dense HIP cap is 16 live requests only on explicit opt-in");
        CohortDecoder decoder(engine, config);
        decoder.set_fake_clock(0.01);
        engine.measured_decoder = &decoder;
        for (unsigned i = 0U; i < width; ++i) decoder.submit(request(i + 1U, {3U, i, 1U}, 24U));
        decoder.run();
        RunResult result;
        result.ids.resize(width);
        for (auto& lane : decoder.take_finished()) {
            check(lane.error.empty(), "dense HIP regime completes each lane");
            result.ids.at(lane.id - 1U) = std::move(lane.ids);
        }
        check(std::ranges::all_of(result.ids, [](const auto& ids) { return ids.size() == 24U; }),
              "every dense HIP request emitted its full limit");
        result.verify_rows = std::move(engine.group_rows);
        result.proposed = !engine.native_rounds.empty();
        return result;
    };
    for (const bool adaptive : {false, true}) {
        const auto baseline = run(32U, nullptr, adaptive);
        const auto off = run(32U, "0", adaptive);
        const auto on = run(32U, "1", adaptive);
        check(baseline.ids == off.ids && baseline.verify_rows == off.verify_rows && baseline.proposed,
              "dense HIP unset and off preserve verify geometry and IDs");
        check(on.ids == off.ids && !on.proposed, "dense HIP C32 refuses draft offers and keeps every ID");
    }
    check(run(16U, "1", true).proposed, "dense HIP still drafts at C16");
}

void test_lane_cost_gate(unsigned width, unsigned physical, unsigned expected_depth, unsigned expected_probes,
                         double draft_ms, bool reject = false, LaneCostPolicy policy = LaneCostPolicy::measured,
                         bool exact_schedule = false) {
    // Declining the batch must leave the ordinary decode width intact, even
    // with an explicit admission override and more logical than physical rows.
    const ScopedEnv limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", std::to_string(width).c_str());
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
    config.qualified_schedules.emplace();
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

void test_qualified_schedule(unsigned width) {
    const ScopedLaneLimit limit(width);
    auto config = batch_config(4U);
    config.lane_speculation.max_live = width;
    config.dynamic_draft_depth = false;
    auto& table = config.qualified_schedules.emplace();
    const auto add = [&](unsigned lanes, double ab, double ba, unsigned depth, std::string id) {
        table.push_back({.lanes = lanes, .verify_rows = lanes * 3U, .physical_rows = lanes * 3U,
                         .ab_gain = ab, .ba_gain = ba, .speculate = depth != 0U, .draft_cap = depth,
                         .id = std::move(id)});
    };
    add(1U, 1.30, 1.30, 0U, "no-singleton-plan");
    add(8U, 1.30, 0.99, 0U, "loses-ba");
    add(32U, 1.50, 1.03, 1U, "weaker-worst-order");
    add(32U, 1.14, 1.10, 0U, "c32-plain");
    add(64U, 1.10, 1.14, 0U, "c64-tied-plain");
    add(64U, 1.14, 1.10, 1U, "c64-one-draft");

    struct ScheduleArm {
        bool exact = false;
        bool table_enabled = true;
        bool empty_table = false;
        bool wrong_budget = false;
        bool reverse = false;
    };
    const auto run = [&](ScheduleArm arm) {
        const ScopedEnv lane("STRIX_SERVE_LANE_SELECT_BY_LIVE", "1");
        const ScopedEnv depth("STRIX_SERVE_ADAPTIVE_DRAFT_DEPTH", "1");
        const ScopedEnv mode("STRIX_SERVE_SCHEDULE_CALIBRATION", arm.exact ? "1" : "0");
        const ScopedEnv table_mode("STRIX_SERVE_QUALIFIED_SCHEDULE", arm.table_enabled ? "1" : "0");
        SpecBackend engine(width, false, false);
        engine.native_drafts = true;
        engine.native_single = width == 1U;
        engine.physical_rows = engine.mixed_rows = width * 3U + (arm.wrong_budget ? 2U : 0U);
        engine.proposal_ms = arm.reverse ? 10000.0 : 0.0;
        auto bound = config;
        bound.exact_schedule = arm.exact;
        bound.deterministic_mixed_rounds = arm.reverse;
        bound.price_mixed_rows = true;
        if (arm.empty_table) bound.qualified_schedules->clear();
        if (arm.reverse) std::ranges::reverse(*bound.qualified_schedules);
        CohortDecoder decoder(engine, bound);
        decoder.set_fake_clock(arm.reverse ? 9.0 : 0.01);
        engine.measured_decoder = &decoder;
        for (unsigned i = 0; i < width; ++i) decoder.submit(request(i + 1U, {3U, i, 1U}, 24U));
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == width && !engine.group_rows.empty(), "qualified schedule serves every lane");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(request(result.id, {3U,
                  static_cast<std::uint32_t>(result.id - 1U), 1U}, 24U)), "qualified schedule commits solo IDs");
        check(decoder.lane_select_steps(0) == 0 && decoder.lane_select_steps(1) == 0 &&
              decoder.lane_select_receipt(width).empty(), "qualified and fixed schedules never start a live probe");
        for (auto kind : {0U, 1U, 2U})
            check(decoder.round_arm_rounds(kind) == 0U, "qualified and fixed schedules never select a measured round arm");
        if (width == 1U) {
            check(engine.resident_passes > 0U, "fixed C1 keeps the resident drafter");
        } else if (arm.exact || !arm.table_enabled || arm.empty_table || arm.wrong_budget || width != 64U) {
            const auto label = !arm.table_enabled ? "table-off" : arm.empty_table ? "no-qualified-receipt" : "schedule";
            const std::vector<std::uint32_t> anchors(width, 1U);
            check(engine.native_rooms.empty() && std::ranges::all_of(engine.group_rows,
                  [&](const auto& groups) { return groups == anchors; }),
                  std::string(label) + " keeps the plain cohort route at C" + std::to_string(width));
        }
        return std::pair{std::move(engine.group_rows), std::move(engine.retired_contexts)};
    };
    const auto fixed = run({.table_enabled = false});
    check(fixed == run({.empty_table = true}), "an empty table uses the same fixed route at C" + std::to_string(width));
    check(fixed == run({.exact = true}), "EXACT ignores the table and all selector overrides at C" + std::to_string(width));
    const auto guarded = run({});
    check(guarded == run({.reverse = true}), "table order and live timings cannot change a qualified choice");
    if (width == 64U) {
        check(!guarded.first.empty() && guarded.first.front() == std::vector<std::uint32_t>(width, 2U) &&
              guarded.first != fixed.first, "pick the qualified per-width plan at C" + std::to_string(width));
        check(guarded.second == fixed.second, "a qualified geometry still commits identical context");
    } else {
        check(guarded == fixed, "the chosen route keeps fixed passes and state at C" + std::to_string(width));
    }
    check(run({.wrong_budget = true}) == run({.table_enabled = false, .wrong_budget = true}),
          "a changed budget uses the fixed schedule");
}

void test_cached_depth_and_paid_proposal() {
    spec::RoundDepth depth(1U, 1U);
    check(depth.choose_cached(true).depth == 0U, "depth calibration starts with anchors");
    depth.observe(0U, 0.0, 10.0);
    check(depth.choose_cached(true).depth == 1U, "depth calibration tries the feasible candidate");
    depth.observe(1U, 1.0, 25.0);
    for (unsigned round = 0; round < 80U; ++round) {
        const auto choice = depth.choose_cached(true);
        check(choice.depth == 0U && !choice.probe, "settled calibration does not repeat a losing probe");
        depth.observe(choice.depth, 0.0, 10.0);
    }

    constexpr unsigned width = 8U;
    const ScopedLaneLimit limit(width);
    const ScopedEnv mode("STRIX_SERVE_SCHEDULE_CALIBRATION", "1");
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = width * 2U;
    engine.proposal_ms = 10000.0;
    auto config = batch_config(2U);
    config.qualified_schedules.emplace();
    config.price_mixed_rows = true;
    config.dynamic_draft_depth = false;
    config.round_arms.enabled = false;
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;
    for (unsigned i = 0; i < width; ++i) decoder.submit(request(i + 1U, {3U, i, 1U}, 16U));
    decoder.run();
    check(!engine.native_rooms.empty() && !engine.group_rows.empty() &&
          engine.group_rows.front() == std::vector<std::uint32_t>(width, 2U),
          "verify prices do not charge the already-paid proposal to the drafted arm alone");
}

void test_measured_round_prices() {
    using Price = spec::MeasuredRoundDepth;
    constexpr Price::Shape shallow{1U, 8U, 8U}, deep{4U, 8U, 32U}, other_shape{1U, 7U, 7U};
    constexpr std::array candidates{Price::Candidate{shallow, 15.0}, Price::Candidate{deep, 22.5}};
    Price c8;
    check(c8.choose(8U, candidates, true).shape.depth == 0U, "no draft probe before measuring same-width plain");
    c8.observe({}, 140.3, 8.0);
    check(c8.choose(8U, candidates, true).probe, "a cold shape can enter only as a probe");
    c8.observe(deep, 450.8, 22.5);
    check(c8.choose(8U, candidates, false).shape.depth == 0U,
          "22.5 committed at 450.8 ms loses to 8 at 140.3 ms despite greater accepted tokens");
    c8.observe(shallow, 190.0, 15.0);
    const auto winner = c8.choose(8U, candidates, false);
    check(winner.shape == shallow && winner.gain > 1.0 && winner.expected == 15.0,
          "a measured shallower depth that improves ms per committed token wins");
    constexpr std::array weak{Price::Candidate{shallow, 9.0}, Price::Candidate{other_shape, 15.0}};
    check(c8.choose(8U, weak, false).shape.depth == 0U,
          "neither a lower expected prefix nor an unmeasured shape inherits admission");
    Price c64;
    constexpr Price::Shape wide{2U, 64U, 128U};
    constexpr std::array wide_candidate{Price::Candidate{wide, 101.0}};
    c64.observe({}, 12.3 * 64.0, 64.0);
    c64.observe(wide, 20.1 * 101.0, 101.0);
    check(c64.choose(64U, wide_candidate, false).shape.depth == 0U,
          "20.1 ms per committed token loses to the 12.3 ms wide plain reference");
    Price tie;
    tie.observe({}, 16.0, 8.0);
    tie.observe(shallow, 30.0, 15.0);
    check(tie.choose(8U, candidates, false).shape.depth == 0U, "equal token cost keeps the plain route");

    // Startup quotes uniform depths only. A full-width shape between them, or one trimmed by lane acceptance, takes
    // the cheapest covering quote (no shallower, no fewer rows); a partial-width shape and an uncovered one do not.
    Price startup;
    constexpr Price::Shape d2{2U, 8U, 16U}, d4{4U, 8U, 32U}, d7{7U, 8U, 56U};
    startup.observe({}, 23.0, 8.0);
    startup.observe(d2, 45.4, 24.0);
    startup.observe(d4, 48.4, 40.0);
    startup.observe(d7, 54.3, 64.0);
    constexpr Price::Shape d3{3U, 8U, 24U}, trimmed{7U, 8U, 30U}, partial{3U, 7U, 21U}, deeper{8U, 8U, 64U};
    const std::array trimmed_offer{Price::Candidate{d2, 17.0}, Price::Candidate{trimmed, 30.0}};
    const auto covered = startup.choose(8U, trimmed_offer, false);
    check(covered.shape == trimmed && !covered.probe && covered.ms == 54.3,
          "a trimmed full-width depth-7 prefix is priced at the depth-7 quote and beats the measured depth 2");
    const std::array between{Price::Candidate{d3, 26.0}};
    check(startup.choose(8U, between, false).ms == 48.4, "depth 3 takes the cheaper covering depth-4 quote");
    const std::array partial_offer{Price::Candidate{partial, 26.0}}, deeper_offer{Price::Candidate{deeper, 40.0}};
    check(startup.choose(8U, partial_offer, false).shape.depth == 0U &&
              startup.choose(8U, deeper_offer, false).shape.depth == 0U,
          "a partial-width or deeper-than-quoted shape still needs its own quote");
    startup.observe(trimmed, 70.0, 20.0);
    check(startup.choose(8U, trimmed_offer, false).shape == d2,
          "the trimmed shape's own quote replaces the covering price once it has run");

    Price wide_price;
    constexpr Price::Shape first_layer{1U, 64U, 64U};
    constexpr std::array too_few_commits{Price::Candidate{wide, 112.64}};
    wide_price.observe({}, 5.42 * 64.0, 64.0);
    wide_price.observe(first_layer, 665.9, 88.8, 276.6);
    const auto price_limited = wide_price.choose(64U, too_few_commits, true);
    check(price_limited.shape.depth == 0U && price_limited.probe_price_limited,
          "skip a deeper full-width probe whose expected commits cannot repay the measured starting price");
    constexpr std::array enough_commits{Price::Candidate{wide, 128.0}};
    check(wide_price.choose(64U, enough_commits, true).probe,
          "an affordable unmeasured geometry remains eligible after backoff");

    spec::MeasuredRoundWidth wide_verdict;
    auto& short_context = wide_verdict.contexts[0U];
    short_context.observe({}, 250.0, 64.0);
    const auto slow_probe = short_context.choose(64U, enough_commits, wide_verdict.probe_ready());
    wide_verdict.observe(short_context, 64U, slow_probe, 665.9, 88.8, 250.0, true);
    check(!short_context.has_draft_prices(), "a target graph capture leaves the cycle unpriced");
    auto& long_context = wide_verdict.contexts[1U];
    long_context.observe({}, 400.0, 64.0);
    for (unsigned i = 0; i < 256U; ++i) wide_verdict.probes.advance();
    check(!wide_verdict.probe_ready() && !long_context.choose(64U, enough_commits, wide_verdict.probe_ready()).probe,
          "draft phase equal to the plain wall closes new probes even in another context band");

    spec::RoundProbeBackoff probes;
    const auto check_spacing = [&](unsigned spacing, const std::string& label) {
        for (unsigned i = 1U; i < spacing; ++i) probes.advance();
        const bool early = probes.ready();
        probes.advance();
        check(!early && probes.ready(), label);
    };
    check(probes.ready(), "first managed probe may start after the plain reference");
    probes.start();
    check_spacing(8U, "discarded capture samples pace retry without recording a loss");
    probes.lost();
    check_spacing(16U, "first observed loss backs off at this width");
    probes.lost();
    check_spacing(32U, "second observed loss doubles the delay");
    probes.lost();
    check_spacing(64U, "third observed loss doubles the delay");
    probes.won();
    check_spacing(8U, "a winning probe restores the normal spacing");

    strix::exec::GraphCaptureWatch watch;
    {
        strix::exec::GraphCaptureWatch nested;
        const strix::exec::GraphRecording recording;
        check(nested.captured(), "calibration sees even an uninstalled graph capture without route receipts");
    }
    check(watch.captured(), "nested capture observation reaches the outer calibration");
}

void test_round_proposer(unsigned width, bool exact, bool expensive = false, bool adaptive = false) {
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = 16U;
    engine.split_rows = width * 3U;
    engine.native_miss_lane = 0U;
    engine.draft_round_ms = 1.0;
    engine.draft_verify_premium = expensive ? 100.0 : 0.0;
    auto config = batch_config(4U);
    config.lane_speculation.max_live = 1U;
    config.lane_speculation.verify_pass = MixedVerifyPass::prefer_single;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;
    config.exact_schedule = exact;
    config.trace_steps = width == 8U && !exact && !adaptive;
    if (adaptive)
        config.lane_speculation.adaptive_draft = spec::resolve_adaptive_draft("auto", !exact, 8, 24, {7U, 1U});
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;

    constexpr unsigned max_tokens = 96U;
    for (unsigned lane = 0U; lane < width; ++lane)
        decoder.submit(request(lane + 1U, {3U, lane % kVocab, 1U}, max_tokens));
    if (!exact) {
        for (unsigned step = 0U; step < 8U && engine.native_rounds.empty(); ++step) decoder.step();
        check(engine.chain_starts == std::vector<std::uint32_t>(width, 0U),
              "the first cohort draft runs before any singleton chains");
    }
    decoder.run();
    const auto results = decoder.take_finished();
    const auto label = "round proposer C" + std::to_string(width);
    check(results.size() == width, label + ": every request completed");
    for (const auto& result : results) {
        const auto lane = static_cast<unsigned>(result.id - 1U);
        check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane % kVocab, 1U}, max_tokens)),
              label + ": target-greedy output after lane-local rejection");
    }
    if (exact) {
        check(engine.draft_admissions.empty() && engine.native_rounds.empty(), label + ": EXACT runs plain");
        return;
    }
    std::vector<std::uint32_t> slots(width);
    std::iota(slots.begin(), slots.end(), 0U);
    check(engine.draft_admissions == slots, label + ": every draft slot bound once at admission");
    check(!engine.native_rounds.empty() && engine.native_rounds.front() == slots &&
          engine.native_rooms.front() == std::vector<std::uint32_t>(width, 1U),
          label + ": one proposal round covers all slots at depth one");
    check(engine.native_rounds.size() < engine.shared_rounds && engine.batch_keeps.size() > 1U &&
          engine.batch_keeps[1].front() == 1U && engine.batch_keeps[1].back() == 2U,
          label + ": plain probe and independent prefix commits");
    if (adaptive) {
        check(std::ranges::all_of(engine.native_rooms, [](const auto& rooms) {
                  return std::ranges::all_of(rooms, [](auto room) { return room <= 1U; });
              }), label + ": adaptive policy caps every proposal grant");
        return;
    }
    if (expensive) {
        check(engine.native_rounds.size() <= 4U, label + ": losing probes are bounded over 96 tokens");
        check(engine.group_rows.size() >= 16U &&
              std::ranges::all_of(std::span(engine.group_rows).subspan(2U, 14U), [](const auto& rows) {
                  return std::ranges::all_of(rows, [](auto rows_in_lane) { return rows_in_lane == 1U; });
              }), label + ": failed probe yields plain rounds during backoff");
    } else {
        check(std::ranges::any_of(engine.native_rounds, [&](const auto& lanes) {
                  return lanes.size() == width - 1U && !lanes.empty() && lanes.front() == 1U;
              }), label + ": the rejecting lane stops drafting while its peers still propose");
    }
}

void test_round_proposer_persistent_width_limit() {
    constexpr unsigned width = 64U;
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = 16U;
    engine.split_rows = width * 3U;
    engine.draft_round_ms = 276.6;
    auto config = batch_config(4U);
    config.lane_speculation.verify_pass = MixedVerifyPass::prefer_single;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;

    const auto run_requests = [&](unsigned lanes) {
        CohortDecoder decoder(engine, config);
        decoder.set_fake_clock(0.01);
        engine.measured_decoder = &decoder;
        std::vector<std::uint32_t> prompt{3U, 1U, 3U};
        for (unsigned lane = 0U; lane < lanes; ++lane) {
            prompt.front() = lane % kVocab;
            decoder.submit(request(lane + 1U, prompt, 96U));
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == lanes, "all requests finish after the width verdict");
        for (const auto& result : results) {
            prompt.front() = static_cast<std::uint32_t>(result.id - 1U) % kVocab;
            check(result.error.empty() && result.ids == solo(request(result.id, prompt, 96U)),
                  "persistent width policy preserves all greedy IDs");
        }
        engine.measured_decoder = nullptr;
    };

    run_requests(width);
    check(engine.native_rounds.size() == 1U, "a draft phase slower than a plain round retires C64 probes");
    run_requests(width);
    check(engine.native_rounds.size() == 1U, "a new decoder reuses the C64 verdict");
    engine.draft_round_ms = 1.0;
    run_requests(8U);
    check(std::ranges::any_of(std::span(engine.native_rounds).subspan(1U),
              [](const auto& lanes) { return lanes.size() == 8U; }),
          "a different execution width can still win on the same backend");
}

void test_round_work_quotes() {
    using Price = spec::MeasuredRoundDepth;
    constexpr Price::Shape first{1U, 8U, 8U};
    const std::array candidates{Price::Candidate{first, 14.4, 1U}};
    static_assert(round_verify_pass_bound(8U, first, 16U) == 1U);
    static_assert(round_verify_pass_bound(64U, {1U, 64U, 64U}, 16U) == 8U);
    static_assert(round_verify_pass_bound(8U, {2U, 7U, 13U}, 8U) == 4U);
    const CycleCost prior;
    spec::RoundWorkHistory history, reversed;
    const auto choose = [&](const spec::RoundWorkHistory& observations, bool retry = false) {
        return choose_round_work(observations, prior, 8U, 1U, candidates, retry);
    };
    check(choose(history).shape == first, "cold width can use a profitable work prior immediately");
    history.observe(first, 1U, 1U);
    history.observe(first, 3U, 1U);
    reversed.observe(first, 3U, 1U);
    reversed.observe(first, 1U, 1U);
    check(choose(history).shape == first, "a busy period uses the same published quote throughout");
    history.publish();
    reversed.publish();
    check(history.quote(first).accepted == reversed.quote(first).accepted &&
              history.quote(first).rounds == reversed.quote(first).rounds,
          "committed prefixes are accumulated independently of observation order");
    check(choose(history).shape.depth == 0U && choose(reversed).shape.depth == 0U,
          "the next busy period reads the carried evidence of poor acceptance");
    check(choose(history, true).probe, "a structurally viable but rejected shape can retry");
    history.observe(first, 8U, 2U);
    history.publish();
    check(history.quote(first).verify_passes == 2U && !choose(history, true).probe,
          "additional physical forwards carry across idle boundaries and constrain retries");
}

void test_wide_verify_prices() {
    constexpr auto plan = WideVerifyPlan::resolve(strix::profile::Name::fast, true, 1024U, true);
    static_assert(plan.rows == 512U && plan.bucket(129U) == 256U && plan.bucket(511U) == 512U &&
                  plan.bucket(513U) == 0U && plan.reserve(64U, 64U, 8U) == 512U &&
                  plan.lane_bucket(1U) == 0U && plan.lane_bucket(3U) == 32U &&
                  plan.lane_bucket(64U) == 512U && plan.lane_bucket(63U) == 512U && plan.lane_bucket(40U) == 512U);
    static_assert(WideVerifyPlan::resolve(strix::profile::Name::standard, true, 1024U, true).rows == 0U);
    static_assert(WideVerifyPlan::resolve(strix::profile::Name::turbo, true, 300U, true).rows == 256U);
    constexpr WideVerifyPlan taps{512U, 1024U};
    static_assert(taps.draft_room(1016U) == 7U && taps.draft_room(1021U) == 2U &&
                  taps.draft_room(1023U) == 0U && taps.draft_room(1024U) == 0U);
    using Price = spec::MeasuredRoundDepth;
    constexpr Price::Shape draft{7U, 64U, 448U};
    constexpr std::array samples{RoundWorkQuote{7U, 512U, 1U, 35.0}};
    const MeasuredRoundWorkBand prices{52.0, samples};
    constexpr std::array match{Price::Candidate{draft, 260.0, 1U, plan.bucket(512U)}};
    constexpr std::array over_budget{Price::Candidate{draft, 260.0, 2U, plan.bucket(512U)}};
    check(choose_round_work({}, {}, 64U, 1U, match, false, 0.0, &prices).shape == draft,
          "wide depth uses the quote for its physical bucket");
    check(choose_round_work({}, {}, 64U, 1U, over_budget, false, 0.0, &prices).shape.depth == 0U,
          "wide depth cannot spend a quote for a different number of forwards");
}

// A K round is priced steady plus the foreground surcharge actually
// incurred (foreground lanes / width / amortising rounds), and a declined K
// is retried with backoff instead of latching plain.
void test_wide_split_price() {
    using Price = spec::MeasuredRoundDepth;
    constexpr RoundWorkQuote quote{7U, 512U, 1U, 30.0, 60.0};
    check(round_work_quote_ms(quote, 0.0) == 30.0 && round_work_quote_ms(quote, 0.5) == 45.0 &&
          round_work_quote_ms(quote, 2.0) == 60.0 && round_work_quote_ms(quote, -1.0) == 30.0,
          "steady price plus the clamped share of the foreground surcharge");
    check(round_work_quote_ms(RoundWorkQuote{7U, 512U, 1U, 30.0, 0.0}, 1.0) == 30.0 &&
          round_work_quote_ms(RoundWorkQuote{7U, 512U, 1U, 30.0, 20.0}, 1.0) == 30.0,
          "an unmeasured or cheaper foreground round adds nothing");
    check(foreground_amortising_rounds(256.0, 4.0) == 16.0 && foreground_amortising_rounds(8.0, 4.0) == 2.0 &&
          foreground_amortising_rounds(2.0, 4.0) == 1.0 && foreground_amortising_rounds(0.0, 4.0) == 1.0 &&
          foreground_amortising_rounds(64.0, 0.0) == 1.0, "foreground amortises over 1..16 rounds");
    // 64 lanes, plain 52 ms, 260 expected tokens: K pays iff cost < 52 * 260 / 64 = 211.25 ms.
    constexpr Price::Shape draft{7U, 64U, 448U};
    constexpr std::array candidates{Price::Candidate{draft, 260.0, 1U, 512U}};
    const std::array quotes{RoundWorkQuote{7U, 512U, 1U, 35.0, 300.0}};
    const MeasuredRoundWorkBand steady{52.0, quotes, 0.0};
    const MeasuredRoundWorkBand all_foreground{52.0, quotes, 1.0};
    const MeasuredRoundWorkBand amortised{52.0, quotes, 1.0 / 16.0};
    check(choose_round_work({}, {}, 64U, 1U, candidates, false, 0.0, &steady).shape == draft,
          "steady K wins at its steady price");
    check(choose_round_work({}, {}, 64U, 1U, candidates, false, 0.0, &all_foreground).shape.depth == 0U,
          "charging the whole foreground entry on one round declines K (the whole-entry bias)");
    check(choose_round_work({}, {}, 64U, 1U, candidates, false, 0.0, &amortised).shape == draft,
          "the foreground entry spread over the repaying rounds keeps K");
    WideLivePrice live;
    check(!live.priced_plain() && !live.priced_steady(), "no served price before two samples");
    live.observe(false, 50.0);
    live.observe(false, 54.0);
    live.observe(true, 40.0);
    live.observe(true, std::numeric_limits<double>::quiet_NaN());
    check(live.priced_plain() && live.plain_ms == 52.0 && !live.priced_steady() && live.steady_ms == 40.0,
          "served prices average finite samples");
    for (unsigned i = 0U; i < 6U; ++i) live.observe(true, 20.0);
    check(live.priced_steady() && live.steady_ms > 20.0 && live.steady_ms < 23.0, "served steady price tracks recent rounds");
    unsigned probes = 0U, first = 0U, second = 0U;
    for (unsigned round = 1U; round <= 200U; ++round) {
        if (!live.probe_due()) continue;
        if (++probes == 1U) first = round;
        else if (probes == 3U) second = round;
    }
    check(first == 8U && second == 25U && probes >= 2U * 4U, "declined K probes two rounds, backoff 8, 16, ... 64, never latched");
    live.won();
    unsigned after_win = 0U;
    while (!live.probe_due()) ++after_win;
    check(after_win == 7U, "a won round resets the backoff");

    // Served plain after K is not a price; K winning still re-measures plain.
    WideLivePrice served;
    served.observe_round(true, 30.0, true);
    served.observe_round(false, 90.0, true);
    served.observe_round(false, 50.0, true);
    served.observe_round(false, 52.0, false);
    served.observe_round(true, 31.0, true);
    check(served.plain_samples == 1U && served.plain_ms == 50.0 && served.steady_samples == 2U && !served.priced(),
          "the plain round after K (successor tail) and unclean rounds are not prices");
    served.observe_round(false, 70.0, true);
    served.observe_round(false, 54.0, true);
    check(served.priced() && served.plain_ms == 52.0, "both sides served = priced");
    unsigned refresh_at = 0U, refreshes = 0U;
    for (unsigned round = 1U; round <= 2U * WideLivePrice::default_refresh_period + 2U; ++round) {
        const bool plain = served.plain_refresh_due();
        if (plain && ++refreshes == 1U) refresh_at = round;
        served.observe_round(!plain, plain ? 48.0 : 30.0, true);
    }
    check(refresh_at == WideLivePrice::default_refresh_period && refreshes == 4U,
          "K winning refreshes plain by two plain rounds per period");
    check(served.plain_samples == 4U, "only the second refresh round is a plain price");
}

void test_resident_wide_round() {
    constexpr unsigned width = 64U;
    const ScopedLaneLimit limit(width);
    const ScopedEnv startup("STRIX_SERVE_ROUND_STARTUP_CALIBRATION", "1");
    struct ResidentBackend final : SpecBackend {
        explicit ResidentBackend(unsigned lanes) : SpecBackend(lanes, false, false) {
            physical_rows = mixed_rows = max_rows();
            native_drafts = true;
            startup_plain_delay = std::chrono::milliseconds(8);
        }
        static constexpr unsigned max_rows() { return WideVerifyPlan::max_rows; }
        WideVerifyPlan wide_verify_plan() const override { return narrow_only ? WideVerifyPlan{} : WideVerifyPlan{max_rows()}; }
        bool narrow_only = false;  // forced narrow: no wide verify plan
        bool prefers_device_greedy_prefix() const override { return true; }
        std::uint32_t max_window(std::uint32_t lane) const override {
            return lane == short_slot ? 1U : SpecBackend::max_window(lane);
        }
        std::optional<unsigned> short_slot;
        bool frontier_miss = false;
        unsigned active_drafted_rounds = 0U, sampled_wide_rounds = 0U, reused_proposals = 0U;
        // Slots whose request carries a selection policy, and the drafted wide rounds one of them rode as an anchor.
        std::set<std::uint32_t> selection_slots;
        unsigned selection_anchor_rounds = 0U;
        bool bind_selection(std::uint32_t lane, std::uint64_t, const std::shared_ptr<strix::MtpSelectionTransaction>&,
                            std::span<const std::uint32_t>) override {
            selection_slots.insert(lane);
            return false;  // the decoder keeps the selection (no in-pass policy)
        }
        void release(std::uint32_t lane) override {
            selection_slots.erase(lane);
            SpecBackend::release(lane);
        }
        unsigned full_context_refreshes = 0U, incremental_context_refreshes = 0U, max_lease_full_refreshes = 0U;
        std::array<std::uint64_t, width> lease_generation{};
        std::array<unsigned, width> lease_full_refreshes{};
        std::array<spec::RoundFrontier, width> successors{};
        std::array<spec::ResidentTapFrontier, width> contexts{};
        std::uint32_t max_scored_verify_rows() const override { return max_rows(); }
        bool supports_final_logits() const override { return true; }
        std::span<const float> read_final_logits(std::uint32_t lane) override {
            return one_hot[lane];
        }
        std::array<std::array<float, kVocab>, width> one_hot{};

        bool reserve_resident_round(std::span<CohortProposal> lanes, std::size_t) override {
            reserved.assign(lanes.begin(), lanes.end());
            if (measured_decoder) {
                unsigned foreground = 0U;
                for (const auto& lane : lanes) {
                    auto& context = contexts[lane.lane];
                    const auto position = static_cast<unsigned>(lane.position);
                    context.bind(lane.generation, position, true);
                    const spec::RoundFrontier grant{lane.generation, position, lane.pending, lane.room, true};
                    const auto take = spec::take_wide_round_draft(grant, successors[lane.lane], lane.lane, foreground);
                    if (lease_generation[lane.lane] != lane.generation) {
                        lease_generation[lane.lane] = lane.generation;
                        lease_full_refreshes[lane.lane] = 0U;
                    }
                    if (take.use_prepared) ++reused_proposals;
                    else {
                        ++foreground;
                        if (context.position() == 0U) {
                            ++full_context_refreshes;
                            max_lease_full_refreshes = std::max(max_lease_full_refreshes,
                                                                ++lease_full_refreshes[lane.lane]);
                        } else if (context.position() != position) ++incremental_context_refreshes;
                        context.publish(position);
                    }
                }
            }
            return true;
        }
        void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) override {
            work = {.physical_rows = static_cast<unsigned>(tokens.size()), .passes = 1U};
            SpecBackend::verify(groups, tokens, top);
            for (const auto& member : groups) {
                auto& scores = one_hot[member.lane];
                scores.fill(-100.0F);
                scores[top[member.offset + member.rows - 1U]] = 100.0F;
            }
        }
        void verify_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
            std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
            std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
            propose_round(reserved);
            std::vector<std::uint32_t> ids(tokens.begin(), tokens.end()), draft, depths;
            std::vector<double> confidence;
            std::size_t offer = 0U;
            for (std::size_t i = 0U; i < groups.size(); ++i) {
                const auto& group = groups[i];
                depths.push_back(group.rows - 1U);
                if (group.rows > 1U) {
                    check(offer < reserved.size() && reserved[offer].lane == group.lane &&
                        reserved[offer].room == group.rows - 1U, "trimmed resident grant follows slot order");
                    ++offer;
                    propose(group.lane, group.rows - 1U, draft, confidence);
                    std::ranges::copy(draft, ids.begin() + group.offset + 1U);
                }
                usable[i] = group.rows;
            }
            check(offer == reserved.size(), "one-row lanes need no resident proposal");
            (void)verify_greedy_prefixes(groups, ids, top, stops, keep);
            if (measured_decoder) {
                std::size_t offer_index = 0U;
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    const auto& group = groups[i];
                    successors[group.lane] = {};
                    if (group.rows == 1U) continue;
                    const auto& proposal = reserved[offer_index++];
                    const auto position = static_cast<unsigned>(proposal.position);
                    const auto anchor = top[group.offset + keep[i] - 1U];
                    const auto stopped = std::ranges::find(stops[i], anchor) != stops[i].end();
                    const spec::RoundDraftSeed seed{{nullptr, position, 0U, position, proposal.pending},
                        {proposal.generation, position, proposal.pending, proposal.room, true},
                        max_positions(), group.offset, group.rows, static_cast<unsigned>(i), group.lane};
                    const auto successor = spec::advance_round_draft(seed, keep[i], anchor, stopped, kVocab).frontier;
                    successors[group.lane] = successor;
                    if (successor.ready) contexts[group.lane].publish(successor.position);
                }
            }
            const auto bucket = wide_verify_plan().lane_bucket(static_cast<unsigned>(groups.size()));
            const auto slot = static_cast<std::size_t>(std::countr_zero(bucket));
            const bool capture = !std::exchange(installed[slot], true);
            work = {.physical_rows = bucket, .passes = 1U, .captures = unsigned{capture},
                    .replays = unsigned{!capture}, .round_readbacks = 1U, .round_frontier_miss = frontier_miss};
            if (measured_decoder) {
                ++active_drafted_rounds;
                if (std::ranges::any_of(groups, &CohortGroup::reads_scores)) {
                    ++sampled_wide_rounds;
                    check(std::ranges::all_of(groups, [](const auto& group) {
                        return !group.reads_scores || group.rows == 1U;
                    }) && !reserved.empty(), "sampled anchors share the drafted greedy target");
                }
                const auto selects = [&](const CohortGroup& group) {
                    return selection_slots.contains(group.lane) || group.output == CohortOutput::scores;
                };
                if (std::ranges::any_of(groups, selects)) {
                    ++selection_anchor_rounds;
                    check(std::ranges::all_of(groups, [&](const auto& group) { return !selects(group) || group.rows == 1U; }) &&
                          std::ranges::any_of(groups, [](const auto& group) { return group.rows > 1U; }) && !reserved.empty() &&
                          std::ranges::none_of(reserved, [&](const auto& grant) { return selection_slots.contains(grant.lane); }),
                          "a selection anchor holds one row and no proposal beside drafted greedy lanes");
                }
            }
            max_bucket = std::max(max_bucket, bucket);
            if (bucket == max_rows()) wide_calls.push_back({std::move(depths), capture});
        }
        CohortVerifyWork verify_work() const override { return work; }
        std::array<bool, std::bit_width(WideVerifyPlan::max_rows)> installed{};
        std::vector<std::pair<std::vector<std::uint32_t>, bool>> wide_calls;
        std::vector<CohortProposal> reserved;
        unsigned max_bucket = 0U;
        CohortVerifyWork work;
    } engine(width);
    auto config = batch_config(8U);
    config.round_calibration_vocabulary = kVocab;
    config.lane_speculation.max_live = width;
    config.lane_speculation.round_proposer = true;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.context_draft = false;
    config.accept_prior = 0.9;
    CohortDecoder decoder(engine, config);
    decoder.calibrate_startup();
    check(engine.wide_calls.size() > 1U && decoder.idle(), "startup captures and prices M512");
    check(std::ranges::count(engine.installed, true) == 6, "startup captures all six ladder buckets");
    engine.wide_calls.clear();
    engine.native_miss_lane = width - 2U;
    engine.measured_decoder = &decoder;
    decoder.set_fake_clock(1.0);
    for (unsigned live : {64U, 63U, 40U}) {
        engine.wide_calls.clear();
        engine.short_slot = live - 1U;
        for (unsigned i = 0U; i < live; ++i) {
            const unsigned lane = live == 63U ? live - 1U - i : i;
            decoder.submit(request(lane + 1U, {3U, lane % kVocab, 1U}, 25U));
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == live, "ragged M512 fixture completed all requests");
        for (const auto& result : results) {
            const auto lane = static_cast<unsigned>(result.id - 1U);
            check(result.error.empty() &&
                result.ids == solo(request(result.id, {3U, lane % kVocab, 1U}, 25U)),
                "M512 and M1 emit the entire same greedy stream");
        }
        check(std::ranges::any_of(engine.wide_calls, [&](const auto& call) {
            return call.first.size() == live && !call.second &&
                std::ranges::find(call.first, 0U) != call.first.end() &&
                std::ranges::find(call.first, 7U) != call.first.end();
        }), "same M512 capture replays trimmed last-token lanes at C" + std::to_string(live));
    }

    engine.wide_calls.clear();
    engine.short_slot.reset();
    for (unsigned lane = 0U; lane <= width; ++lane)
        decoder.submit(request(lane + 1U, {3U, lane % kVocab, 1U}, lane == width ? 2U : 25U));
    for (unsigned i = 0U; i < 16U && engine.wide_calls.empty(); ++i) decoder.step();
    check(!engine.wide_calls.empty() && engine.wide_calls.front().first.size() == width &&
          decoder.live() == width, "queued requests do not suppress a priced decode-only M512 round");
    decoder.run();
    const auto queued = collect(decoder);
    check(queued.size() == width + 1U, "queued request finishes after reuse");
    const auto last = request(width + 1U, {3U, width % kVocab, 1U}, 2U);
    check(queued.contains(last.id) && queued.at(last.id).ids == solo(last), "last-token request matches its M1 stream");

    const auto directory = std::filesystem::temp_directory_path() / ("strix-wide-round-cache-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const ScopedEnv cache_dir("STRIX_COST_TABLE_DIR", directory.string().c_str());
    const ScopedEnv cache_enabled("STRIX_COST_TABLE", "1");
    auto calibration = std::make_shared<LaneDepthCalibration>();
    calibration->vocabulary = kVocab;
    calibration->key.engine = "wide-round-test";
    calibration->key.device = "fake-device-0";
    calibration->key.model = "fake-target-and-drafter";
    config.wide_verify_calibration = calibration;
    ResidentBackend cold(width);
    CohortDecoder cold_decoder(cold, config, /*defer_startup_calibration=*/true);
    {
        const ScopedEnv budget("STRIX_SERVE_ROUND_WORK_CALIBRATION_MS", "1");
        cold_decoder.calibrate_startup();
    }
    check(std::ranges::count(cold.installed, true) == 6, "price deadline never stops ladder capture");
    check(!std::filesystem::exists(directory) || std::filesystem::is_empty(directory),
          "expired price ladder is not persisted");
    const auto cold_calls = cold.wide_calls.size();
    cold_decoder.submit(request(701U, {3U, 2U, 1U}, 12U));
    cold_decoder.run();
    cold_decoder.calibrate_startup();
    check(cold.wide_calls.size() == cold_calls && cold_decoder.idle(),
          "a partial ladder never resumes at the next idle boundary");
    check(!std::filesystem::exists(directory) || std::filesystem::is_empty(directory),
          "running requests cannot persist more startup quotes");

    ResidentBackend priced(width);
    CohortDecoder priced_decoder(priced, config);
    check(std::filesystem::exists(directory) && !std::filesystem::is_empty(directory),
          "a fresh owner persists complete width and context ladders");
    ResidentBackend cached(width);
    CohortDecoder cached_decoder(cached, config);
    cached_decoder.calibrate_startup();
    check(std::ranges::count(cached.installed, true) == 6 && cached.wide_calls.size() == 2U,
          "complete cache warms the short ladder and skips quote and long-prompt trials");

    cached.measured_decoder = &cached_decoder;
    cached.wide_calls.clear();
    cached_decoder.set_fake_clock(13.0);
    // Wide rounds run between prompt turns, so a lane decodes while later prompts still prefill (eight members per
    // pass): the generation is long enough that all 64 lanes are live together and an M512 round prices from the quote.
    for (unsigned index = 0U; index < width; ++index) {
        auto job = request(720U + index, {3U, index % kVocab, 1U}, 1024U);
        job.prompt.resize(1024U, 1U);
        cached_decoder.submit(std::move(job));
    }
    cached_decoder.run();
    const auto cached_finished = cached_decoder.take_finished().size();
    check(cached_finished == width, "long-context work finishes after cache reload (finished " +
          std::to_string(cached_finished) + ")");
    check(!cached.wide_calls.empty(), "long-context work uses its startup quote after cache reload (wide calls " +
          std::to_string(cached.wide_calls.size()) + ")");

    ResidentBackend exact(width);
    auto exact_config = config;
    exact_config.exact_schedule = true;
    CohortDecoder exact_decoder(exact, exact_config);
    for (unsigned index = 0U; index < 8U; ++index)
        exact_decoder.submit(request(800U + index, {3U, index % kVocab, 1U}, 18U));
    exact_decoder.run();
    const auto exact_results = collect(exact_decoder);
    check(exact_results.size() == 8U && std::ranges::count(exact.installed, true) == 0, "EXACT never constructs a wide round");
    for (unsigned index = 0U; index < 8U; ++index) {
        const auto job = request(800U + index, {3U, index % kVocab, 1U}, 18U);
        check(exact_results.contains(job.id) && exact_results.at(job.id).ids == solo(job),
              "EXACT preserves the complete M1 output");
    }

    ResidentBackend churn(8U);
    ScopedLaneLimit small_limit(8U);
    auto churn_config = config;
    churn_config.lane_speculation.max_live = 8U;
    CohortDecoder churn_decoder(churn, churn_config);
    churn.measured_decoder = &churn_decoder;
    churn_decoder.set_fake_clock(1.0);
    const auto churn_request = [](unsigned index) {
        auto job = request(800U + index, {3U, index % kVocab, 1U}, 16U + index % 20U);
        job.prompt.resize(3U + index % 5U, 1U);
        if (index % 8U == 7U) {
            job.sampling.temperature = 0.8F;
            job.sampling.top_k = 1U;
        }
        return job;
    };
    for (unsigned index = 0U; index < width; ++index)
        churn_decoder.submit(churn_request(index));
    churn_decoder.run();
    const auto results = collect(churn_decoder);
    check(results.size() == width && churn.active_drafted_rounds > 8U, "C8 churn keeps using the wide target");
    check(churn.sampled_wide_rounds > 0U, "C8 runs a sampled anchor alongside drafted greedy lanes");
    const auto churn_counters = " (reused " + std::to_string(churn.reused_proposals) + ", incremental " +
        std::to_string(churn.incremental_context_refreshes) + ", full " + std::to_string(churn.full_context_refreshes) +
        ", max full per lease " + std::to_string(churn.max_lease_full_refreshes) + ", drafted rounds " +
        std::to_string(churn.active_drafted_rounds) + ")";
    // A lane keeps its projected context for the whole lease: after the lease's one full projection, every later
    // round reuses the retained proposal or refreshes incrementally (only when plain turns ran in between; the round
    // policy may keep the lane in wide rounds through prompt turns, so the incremental count may be zero).
    check(churn.reused_proposals > 0U, "C8 churn reuses retained proposals" + churn_counters);
    check(churn.max_lease_full_refreshes <= 1U && churn.full_context_refreshes <= width,
          "C8 churn refreshes at most one full context per lease" + churn_counters);
    for (unsigned index = 0U; index < width; ++index) {
        const auto job = churn_request(index);
        check(results.contains(job.id) && results.at(job.id).error.empty() && results.at(job.id).ids == solo(job),
              "C8 churn preserves full IDs, including the sampled anchor neighbours");
    }

    // One selection lane (a forced token, as a constraint, penalty or thinking-budget closure decides it) among seven
    // greedy lanes: it rides the wide round as a one-row anchor and the seven keep their drafted wide target. With the
    // anchor off, the same lane sends every round it is part of to the narrow plan. Both arms emit each request's solo
    // stream under its policy.
    struct ForcedToken final : strix::MtpSelectionTransaction {
        ForcedToken(std::size_t index, std::uint32_t id) : at(index), token(id) {}
        void reset() override { branch = committed; }
        void discard() noexcept override { branch = committed; }
        std::uint32_t select(std::span<const float> row) override {
            return decide(static_cast<std::uint32_t>(std::ranges::max_element(row) - row.begin()));
        }
        std::optional<std::uint32_t> select_known(std::uint32_t greedy, std::uint32_t) override { return decide(greedy); }
        std::unique_ptr<strix::MtpSelectionReceipt> seal() override {
            struct Receipt final : strix::MtpSelectionReceipt {
                Receipt(ForcedToken& transaction, std::size_t end) : owner(transaction), to(end) {}
                void publish() override { owner.committed = to; }
                std::size_t size() const noexcept override { return to - owner.committed; }
                ForcedToken& owner;
                std::size_t to;
            };
            return std::make_unique<Receipt>(*this, branch);
        }
        std::uint32_t decide(std::uint32_t greedy) { return branch++ == at ? token : greedy; }
        std::size_t at, committed = 0U, branch = 0U;
        std::uint32_t token;
    };
    constexpr std::size_t forced_at = 5U;
    constexpr unsigned selection_index = 0U;
    const auto anchor_plain = [](unsigned index) {
        return request(860U + index, {3U, (index + 2U) % kVocab, 1U}, index == selection_index ? 72U : 48U);
    };
    for (const bool reads_logits : {false, true}) {
        const auto forced_token = (solo(anchor_plain(selection_index))[forced_at] + 1U) % kVocab;
        std::vector<std::uint32_t> forced_stream;
        {
            const auto job = anchor_plain(selection_index);
            auto context = job.prompt;
            while (forced_stream.size() < job.max_tokens) {
                const auto id = forced_stream.size() == forced_at ? forced_token : next_id(context);
                forced_stream.push_back(id);
                context.push_back(id);
            }
        }
        std::array<unsigned, 2U> anchor_rounds{}, drafted_rounds{};
        for (const bool anchors : {false, true}) {
            ResidentBackend backend(8U);
            auto anchor_config = churn_config;
            anchor_config.wide_selection_anchors = anchors;
            CohortDecoder anchor_decoder(backend, anchor_config);
            backend.measured_decoder = &anchor_decoder;
            anchor_decoder.set_fake_clock(1.0);
            std::shared_ptr<ForcedToken> policy;
            for (unsigned index = 0U; index < 8U; ++index) {
                auto job = anchor_plain(index);
                if (index == selection_index) {
                    job.selection = policy = std::make_shared<ForcedToken>(forced_at, forced_token);
                    job.selection_reads_logits = reads_logits;
                }
                anchor_decoder.submit(std::move(job));
            }
            anchor_decoder.run();
            const auto finished = collect(anchor_decoder);
            const std::string arm = std::string(reads_logits ? "logit-reading" : "greedy-window") + " selection, anchor " +
                (anchors ? "on" : "off");
            for (unsigned index = 0U; index < 8U; ++index) {
                const auto job = anchor_plain(index);
                const auto& expected = index == selection_index ? forced_stream : solo(job);
                check(finished.contains(job.id) && finished.at(job.id).error.empty() && finished.at(job.id).ids == expected,
                      arm + ": request " + std::to_string(index) + " emits its solo stream under its policy");
            }
            check(policy->committed == forced_stream.size(), arm + ": every selected row is published once");
            anchor_rounds[anchors] = backend.selection_anchor_rounds;
            drafted_rounds[anchors] = backend.active_drafted_rounds;
        }
        const auto counts = " (anchor rounds " + std::to_string(anchor_rounds[1]) + ", drafted rounds on " +
            std::to_string(drafted_rounds[1]) + ", off " + std::to_string(drafted_rounds[0]) + ")";
        check(anchor_rounds[0] == 0U && anchor_rounds[1] != 0U,
              "a selection lane joins drafted wide rounds only as an admitted anchor" + counts);
        check(drafted_rounds[1] > drafted_rounds[0],
              "greedy lanes keep the drafted wide target beside a selection lane" + counts);
    }

    // Wide route arbiter (rf_refaudit review P2): forced narrow (no wide plan), forced wide (arbiter off) and the
    // arbiter (route by wall clock, both routes taken) emit the same ids; without bound mixed arithmetic it refuses.
    const auto route_request = [](unsigned index) { return request(900U + index, {3U, index % kVocab, 1U}, 40U); };
    const auto run_routes = [&](ResidentBackend& backend, CohortConfig route_config, bool narrow_only) {
        backend.narrow_only = narrow_only;
        auto decoder_ptr = std::make_unique<CohortDecoder>(backend, route_config);
        backend.measured_decoder = decoder_ptr.get();
        decoder_ptr->set_fake_clock(1.0);
        for (unsigned index = 0U; index < 24U; ++index) decoder_ptr->submit(route_request(index));
        decoder_ptr->run();
        return std::pair{collect(*decoder_ptr), std::move(decoder_ptr)};
    };
    auto route_config = churn_config;
    route_config.wide_route_arbiter = false;
    ResidentBackend narrow_backend(8U), wide_backend(8U), arbiter_backend(8U), refused_backend(8U);
    const auto narrow_run = run_routes(narrow_backend, route_config, true);
    const auto wide_run = run_routes(wide_backend, route_config, false);
    auto arbiter_config = route_config;
    arbiter_config.deterministic_mixed_rounds = true;  // the engine binds width-independent mixed arithmetic
    arbiter_config.wide_route_arbiter = true;
    const auto arbiter_run = run_routes(arbiter_backend, arbiter_config, false);
    auto refused_config = route_config;
    refused_config.wide_route_arbiter = true;
    const auto refused_run = run_routes(refused_backend, refused_config, false);
    // Any wide bucket counts (24 short requests on 8 lanes reach M64, not the M512 that wide_calls records).
    check(narrow_backend.max_bucket == 0U && wide_backend.max_bucket != 0U, "forced routes are narrow / wide (max bucket narrow " +
          std::to_string(narrow_backend.max_bucket) + ", wide " + std::to_string(wide_backend.max_bucket) + ", drafted " +
          std::to_string(wide_backend.active_drafted_rounds) + ")");
    check(arbiter_run.second->wide_route_arbiter(), "arbiter engages on bound mixed arithmetic");
    const auto samples = arbiter_run.second->wide_route_samples();
    check(samples[0] != 0U && samples[1] != 0U, "arbiter measured both routes (narrow " + std::to_string(samples[0]) +
          ", wide " + std::to_string(samples[1]) + ")");
    check(!refused_run.second->wide_route_arbiter() && refused_run.second->wide_route_samples()[1] == 0U,
          "arbiter refused without bound mixed arithmetic");
    for (unsigned index = 0U; index < 24U; ++index) {
        const auto job = route_request(index);
        const auto same = [&](const auto& finished) {
            return finished.contains(job.id) && finished.at(job.id).error.empty() && finished.at(job.id).ids == solo(job);
        };
        check(same(narrow_run.first) && same(wide_run.first) && same(arbiter_run.first) && same(refused_run.first),
              "forced narrow, forced wide, arbiter and refused arbiter emit the same ids");
    }
    std::filesystem::remove_all(directory);

}

void test_calibrated_verify_quotes() {
    using Price = spec::MeasuredRoundDepth;
    const CycleCost prior{35.0, 0.0};
    constexpr Price::Shape first{1U, 8U, 8U}, second{2U, 8U, 16U};
    const std::array candidates{Price::Candidate{first, 14.4, 1U}, Price::Candidate{second, 19.52, 1U}};
    spec::RoundWorkHistory history;
    const auto choose = [&](double verify_row_ms) {
        return choose_round_work(history, prior, 8U, 1U, candidates, false, verify_row_ms);
    };
    check(choose(0.0).shape == second, "unpriced verify buys the deepest prefix");
    check(choose(2.5).shape == first, "a positive verify row price buys the profitable shallow prefix");
    check(choose(3.6).shape.depth == 0U, "plain wins when verify costs more than its committed prefix");
    history.observe(first, 7U, 1U, 32U);
    history.observe(second, 12U, 1U, 32U);
    check(choose(2.5).shape == first, "new physical rows are held until the busy period drains");
    history.publish();
    check(history.quote(first).verify_rows == 32U && choose(2.5).shape.depth == 0U,
          "published physical padding is charged against both draft depths");
}

void test_recorded_round_work_prices() {
    using Price = spec::MeasuredRoundDepth;
    constexpr std::uint32_t width = 8U, capacity = 32U;
    constexpr Price::Shape first{1U, width, width}, second{2U, width, 2U * width};
    constexpr std::array candidates{Price::Candidate{first, 14.2, 1U}, Price::Candidate{second, 20.4, 1U}};
    auto physical = candidates;
    for (auto& candidate : physical)
        candidate.verify_rows = round_verify_physical_rows(width, candidate.shape, capacity, candidate.verify_passes);
    check(physical[0].verify_rows == 16U && physical[1].verify_rows == 32U,
          "C8 K2 prices its 32-row bucket before the first offer");
    static_assert(round_verify_physical_rows(12U, {2U, 12U, 24U}, 32U, 2U) == 40U);
    static_assert(round_verify_physical_rows(8U, {2U, 7U, 13U}, 8U, 4U) == 32U);
    constexpr CycleCost legacy;
    spec::RoundWorkHistory history;
    const auto old = choose_round_work(history, legacy, width, 1U, candidates, false);
    check(old.shape == second && old.ms == 228.0, "C8 replay buys K2 at the legacy 228 ms price");
    const auto bucket_only = choose_round_work(history, legacy, width, 1U, physical, false);
    check(bucket_only.shape == first && bucket_only.ms == 168.0, "padding alone leaves the losing K1 offer");
    for (const double real : {378.0, 420.0}) {
        const std::array quotes{RoundWorkQuote{1U, 16U, 1U, 215.0}, RoundWorkQuote{2U, 32U, 1U, real}};
        const MeasuredRoundWorkBand prices{116.0, quotes};
        const auto choice = choose_round_work(history, legacy, width, 1U, physical, false, 0.0, &prices);
        check(choice.shape.depth == 0U && choice.ms == 116.0, "recorded HIP cycle prices choose plain");
        const MeasuredRoundWorkBand faster{116.0, std::span(quotes).last(1U)};
        const std::array perfect{Price::Candidate{second, 24.0, 1U, 32U}};
        check(choose_round_work(history, legacy, width, 1U, perfect, false, 0.0, &faster).shape.depth == 0U,
              "K2 loses at the recorded cost even if all draft rows commit");
    }
    const std::array fast_quotes{RoundWorkQuote{1U, 16U, 1U, 130.0}, RoundWorkQuote{2U, 24U, 1U, 140.0}};
    const MeasuredRoundWorkBand fast{116.0, fast_quotes};
    check(choose_round_work(history, legacy, width, 1U, physical, false, 0.0, &fast).shape == first,
          "a measured profitable depth wins and a logical-only quote cannot buy the padded shape");
    history.observe(first, 8U, 1U, 32U);
    history.publish();
    check(choose_round_work(history, legacy, width, 1U, physical, false, 0.0, &fast).shape.depth == 0U,
          "a larger observed physical bucket invalidates a cheaper startup quote");
}

void test_calibrated_cohort_depth() {
    constexpr char setting[] = "STRIX_SERVE_ROUND_WORK_COST";
    constexpr char bands[] = "8,8,35,0,1.1,0,0:16,16,42,0,3.8,0,0";
    const auto exercise = [&](unsigned width, bool managed, bool exact, const char* cost, double wall, bool reverse,
                              const char* deterministic = "1", bool startup_work = false) {
        ScopedLaneLimit limit(width);
        ScopedEnv calibration(setting, cost);
        ScopedEnv mixed_rounds("STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS", deterministic);
        SpecBackend engine(width, false, false);
        engine.native_drafts = true;
        engine.managed_proposals = managed;
        engine.physical_rows = engine.mixed_rows = 128U;
        engine.draft_round_ms = wall;
        engine.draft_verify_premium = wall;
        auto config = batch_config(8U);
        config.lane_speculation.max_live = width;
        config.lane_speculation.round_proposer = managed;
        config.lane_speculation.cost_policy = managed ? LaneCostPolicy::measured : LaneCostPolicy::legacy;
        config.deterministic_mixed_rounds = !exact;
        config.calibrated_round_work = startup_work;
        config.exact_schedule = exact;
        CohortDecoder decoder(engine, config);
        decoder.set_fake_clock(wall);
        engine.measured_decoder = &decoder;
        for (unsigned i = 0U; i < width; ++i) {
            const auto lane = reverse ? width - 1U - i : i;
            decoder.submit(request(lane + 1U, {3U, lane % kVocab, 1U}, 24U));
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == width, "calibrated batch completes");
        for (const auto& result : results) {
            const auto lane = static_cast<std::uint32_t>(result.id - 1U);
            check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane % kVocab, 1U}, 24U)),
                  "calibrated depth preserves fake target token identity");
        }
        return std::pair{std::move(engine.native_rooms), std::move(engine.group_rows)};
    };
    for (const bool managed : {false, true}) {
        const auto cheap = exercise(8U, managed, false, bands, 0.01, false);
        check(!cheap.first.empty() && cheap.first.front() == std::vector<std::uint32_t>(8U, 3U),
              "C8 prices K3 before launching the drafter on both round paths");
        check(!cheap.second.empty() && cheap.second.front() == std::vector<std::uint32_t>(8U, 4U),
              "the priced C8 prefix is the one verified");
        check(cheap == exercise(8U, managed, false, bands, 97.0, true),
              "the same C8 grants survive opposite clock costs and request order");
        const auto c8_expensive = exercise(8U, managed, false, "8,8,35,0,60,0,0", 0.01, false);
        check(c8_expensive.first.empty() && !c8_expensive.second.empty() &&
              c8_expensive.second.front() == std::vector<std::uint32_t>(8U, 1U),
              "C8 proposes zero rows when the price loses to plain");
        const auto expensive = exercise(16U, managed, false, bands, 0.01, false);
        check(expensive.first.empty() && !expensive.second.empty() &&
              expensive.second.front() == std::vector<std::uint32_t>(16U, 1U),
              "C16 rejects an unprofitable verify before proposing any rows");
    }
    check(exercise(8U, false, true, bands, 0.01, false) == exercise(8U, false, true, "0", 0.01, false),
          "an exact request batch has identical grants and verify geometry with or without the calibration");
    check(exercise(32U, false, false, bands, 0.01, false) == exercise(32U, false, false, "0", 0.01, false),
          "an uncalibrated C32 workload keeps the incumbent route when it stays at C32");
    for (const auto width : {8U, 16U, 32U, 64U})
        check(exercise(width, true, true, bands, 0.01, false, "0") ==
                  exercise(width, true, true, bands, 0.01, false, "1"),
              "the deterministic mixed override has no effect on EXACT");
    check(!exercise(16U, false, false, bands, 0.01, false, "0").first.empty(),
          "the off switch restores measured policy instead of the deterministic band");
    {
        const ScopedEnv work_prices("STRIX_SERVE_ROUND_WORK_PRICING", nullptr);
        for (const auto width : {2U, 4U, 8U, 16U, 32U, 64U}) {
            const auto missing = exercise(width, true, false, "0", 0.01, false, "1", true);
            check(missing.first.empty() && !missing.second.empty() &&
                  missing.second.front() == std::vector<std::uint32_t>(width, 1U),
                  "unpriced deterministic cohorts of every supported width begin plain");
        }
        check(exercise(8U, true, false, "0", 0.01, false, "1", true) ==
              exercise(8U, true, false, "0", 97.0, true, "1", true),
              "missing startup prices decline identically despite jitter and order");
        check(exercise(8U, true, true, bands, 0.01, false, "1", true) ==
              exercise(8U, true, true, bands, 0.01, false), "EXACT bypasses the startup work policy");
    }
    {
        const ScopedEnv work_prices("STRIX_SERVE_ROUND_WORK_PRICING", "0");
        const auto old = exercise(8U, true, false, "0", 0.01, false);
        check(!old.first.empty() && old == exercise(8U, true, false, "0", 0.01, false, "1", true),
              "the work pricing off switch restores the pre-existing grants and verify geometry");
    }
    for (const char* invalid : {"8,8,35,0,0,0,0", "8,8,35,0,1,0,0:", "8,8,nan,0,1,0,0",
                                "8,9,35,0,1,0,0:9,10,35,0,1,0,0"}) {
        bool rejected = false;
        try {
            (void)exercise(8U, false, false, invalid, 0.01, false);
        } catch (const std::invalid_argument& ex) {
            rejected = std::string_view(ex.what()).starts_with(setting);
        }
        check(rejected, "reject an invalid calibration at load");
    }
}

void test_startup_round_prices() {
    const ScopedEnv deterministic("STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS", nullptr);
    const ScopedEnv prompt("STRIX_SERVE_ROUND_CALIBRATION_CONTEXT", "32");
    const auto exercise = [&](std::uint32_t capacity, bool managed, bool draft_wins, const char* pricing) {
        const ScopedLaneLimit limit(capacity);
        const ScopedEnv calibration("STRIX_SERVE_ROUND_STARTUP_CALIBRATION", pricing);
        SpecBackend engine(capacity, false, false);
        engine.native_drafts = true;
        engine.managed_proposals = managed;
        engine.physical_rows = engine.mixed_rows = 2U * capacity;
        if (draft_wins) engine.startup_plain_delay = std::chrono::milliseconds(15);
        else engine.startup_draft_delay = std::chrono::milliseconds(15);
        auto config = batch_config(2U);
        config.deterministic_mixed_rounds = true;
        config.round_calibration_vocabulary = kVocab;
        config.lane_speculation.max_live = capacity;
        config.lane_speculation.round_proposer = managed;
        config.lane_speculation.cost_policy = managed ? LaneCostPolicy::measured : LaneCostPolicy::legacy;
        CohortDecoder decoder(engine, config);
        check(decoder.steps() == 0U && decoder.take_finished().empty() && decoder.idle(),
              "startup requests use real lanes and retire outside the service counters");
        if (std::string_view(pricing) == "plain") {
            check(engine.group_rows.empty() && engine.native_rooms.empty(), "plain control does no startup runs");
        } else {
            check(std::ranges::any_of(engine.native_rooms, [=](const auto& rooms) { return rooms.size() == capacity; }) &&
                      std::ranges::find(engine.group_rows, std::vector<std::uint32_t>(capacity, 1U)) != engine.group_rows.end(),
                  "startup runs both the plain and native drafted target at the admitted width");
        }
        engine.measured_decoder = &decoder;
        decoder.set_fake_clock(0.001);
        for (const auto width : {capacity, 3U}) {
            engine.native_rooms.clear();
            engine.draft_admissions.clear();
            for (std::uint32_t lane = 0U; lane < width; ++lane)
                decoder.submit(request(lane + 1U, {3U, lane, 1U}, 12U));
            decoder.run();
            const auto results = decoder.take_finished();
            check(results.size() == width, "startup-priced requests finish");
            if (width == capacity && draft_wins)
                check(!engine.native_rooms.empty() && engine.native_rooms.front() == std::vector<std::uint32_t>(capacity, 1U),
                      "startup buys the measured profitable K1 at the same width");
            else
                check(engine.native_rooms.empty() && engine.draft_admissions.empty(),
                      "unprofitable and unpriced widths stay plain and skip draft work");
            for (const auto& result : results) {
                const auto lane = static_cast<std::uint32_t>(result.id - 1U);
                check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane, 1U}, 12U)),
                      "startup and plain fallback preserve every greedy output ID");
            }
        }
    };
    exercise(8U, false, false, "1");
    exercise(8U, true, true, "1");
    exercise(32U, true, false, "1");
    exercise(64U, false, false, "1");
    exercise(64U, true, false, "plain");
}

void test_startup_work_price_cache() {
    const auto directory = std::filesystem::temp_directory_path() / ("strix-round-work-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const ScopedEnv cache_dir("STRIX_COST_TABLE_DIR", directory.string().c_str());
    const ScopedEnv cache_enabled("STRIX_COST_TABLE", "1");
    const ScopedEnv work_prices("STRIX_SERVE_ROUND_WORK_PRICING", nullptr);
    const ScopedEnv override_prices("STRIX_SERVE_ROUND_WORK_COST", nullptr);
    const ScopedEnv deterministic("STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS", nullptr);
    const ScopedEnv scalar("STRIX_SERVE_CHAIN_STARTUP_CALIBRATION", "0");
    const ScopedEnv prompt("STRIX_SERVE_ROUND_CALIBRATION_CONTEXT", "32");
    const ScopedEnv budget("STRIX_SERVE_ROUND_WORK_CALIBRATION_MS", "5000");
    constexpr std::uint32_t capacity = 8U;
    const ScopedLaneLimit limit(capacity);
    auto config = batch_config(2U);
    config.deterministic_mixed_rounds = true;
    config.calibrated_round_work = true;
    config.lane_speculation.max_live = capacity;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;
    auto calibration = std::make_shared<LaneDepthCalibration>();
    calibration->vocabulary = kVocab;
    calibration->key.engine = "round-work-test";
    calibration->key.device = "fake-device-0";
    calibration->key.model = "fake-target-and-drafter";
    config.lane_speculation.startup_depth_calibration = calibration;
    const auto exercise = [&](bool warm_cache, std::uint32_t width, double clock, bool reverse,
                              bool long_context = false) {
        const auto input = [&](std::uint64_t id) {
            auto req = request(id, {3U, static_cast<std::uint32_t>(id - 1U), 1U}, 12U);
            if (long_context) req.prompt.resize(2048U, 1U);
            return req;
        };
        SpecBackend engine(capacity, false, false);
        engine.native_drafts = true;
        engine.physical_rows = engine.mixed_rows = 2U * capacity;
        engine.report_physical_rows = true;
        // Change the startup timing policy across starts. A cache hit must
        // skip the device trial and keep the first published prices.
        if (warm_cache) engine.startup_draft_delay = std::chrono::milliseconds(15);
        else engine.startup_plain_delay = std::chrono::milliseconds(15);
        CohortDecoder decoder(engine, config);
        check(engine.group_rows.empty(), "work calibration waits for the startup owner");
        decoder.calibrate_startup();
        const auto trials = engine.group_rows.size();
        decoder.calibrate_startup();
        check((trials == 0U) == warm_cache && engine.group_rows.size() == trials && decoder.steps() == 0U &&
              decoder.idle() && decoder.take_finished().empty(),
              "the cold trial retires its requests and the warm cache skips device work");
        engine.native_rooms.clear();
        engine.group_rows.clear();
        engine.measured_decoder = &decoder;
        decoder.set_fake_clock(clock);
        for (std::uint32_t i = 0U; i < width; ++i) {
            const auto lane = reverse ? width - 1U - i : i;
            decoder.submit(input(lane + 1U));
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == width, "startup work prices admit the whole real cohort");
        for (const auto& result : results) {
            check(result.error.empty() && result.ids == solo(input(result.id)),
                  "deterministically priced rounds preserve all target IDs");
        }
        if (long_context) {
            check(engine.native_rooms.empty(), "startup quotes cannot buy drafts in an unpriced context band");
        } else {
            check(!engine.native_rooms.empty() && engine.native_rooms.front() == std::vector<std::uint32_t>(width, 1U),
                  "the frozen table still buys profitable K1 at the measured width and inside its band");
        }
        return std::pair{std::move(engine.native_rooms), std::move(engine.group_rows)};
    };
    const auto cold = exercise(false, capacity, 0.001, false);
    check(cold == exercise(true, capacity, 97.0, true), "cache reuse reproduces real-round grants and verify geometry");
    (void)exercise(true, 6U, 0.001, false);
    (void)exercise(true, capacity, 0.001, false, true);
    calibration->key.device = "fake-device-1";
    (void)exercise(false, capacity, 0.001, false);
    std::filesystem::remove_all(directory);
    {
        // No frozen table: the lever declines and nothing is timed (no clock-chosen verify depth at serve).
        const ScopedEnv no_table("STRIX_COST_TABLE", "0");
        auto& declines = strix::profile::process_declines();
        declines.clear();
        SpecBackend engine(capacity, false, false);
        engine.native_drafts = true;
        engine.physical_rows = engine.mixed_rows = 2U * capacity;
        engine.report_physical_rows = true;
        CohortDecoder decoder(engine, config);
        decoder.calibrate_startup();
        const auto rows = declines.snapshot();
        check(engine.group_rows.empty() && std::ranges::any_of(rows, [](const auto& row) {
                  return row.lever == "STRIX_SERVE_ROUND_WORK_PRICING" && row.reason == "no-frozen-cost-table";
              }), "work pricing without a frozen cost table declines instead of timing startup trials");
        declines.clear();
    }
}

void test_lazy_startup_work_prices() {
    const ScopedEnv deterministic("STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS", nullptr);
    // Deterministic work pricing needs a frozen cost table (else it declines, no-frozen-cost-table): each arm
    // calibrates into its own empty table directory, so both measure the cold ladder.
    const ScopedEnv cache("STRIX_COST_TABLE", "1");
    const ScopedEnv work_prices("STRIX_SERVE_ROUND_WORK_PRICING", "1");
    const ScopedEnv override_prices("STRIX_SERVE_ROUND_WORK_COST", nullptr);
    const ScopedEnv scalar("STRIX_SERVE_CHAIN_STARTUP_CALIBRATION", "0");
    const ScopedEnv prompt("STRIX_SERVE_ROUND_CALIBRATION_CONTEXT", "32");
    constexpr std::uint32_t capacity = 64U;
    const ScopedLaneLimit limit(capacity);
    auto config = batch_config(2U);
    config.deterministic_mixed_rounds = true;
    config.calibrated_round_work = true;
    config.lane_speculation.max_live = capacity;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;
    auto calibration = std::make_shared<LaneDepthCalibration>();
    calibration->vocabulary = kVocab;
    calibration->key.engine = "lazy-work-test";
    calibration->key.device = "fake-device-0";
    calibration->key.model = "fake-target-and-drafter";
    config.lane_speculation.startup_depth_calibration = std::move(calibration);

    // Lazy and eager lanes calibrate the same width ladder on a cold cache (same tables, so the same depth choices
    // and ids); only the lazy backend is asked to return the calibrated lanes, once.
    const auto probed_widths = [&](bool lazy) {
        const auto directory = std::filesystem::temp_directory_path() / ("strix-lazy-work-test-" +
            std::to_string(lazy ? 1 : 0) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const ScopedEnv cache_dir("STRIX_COST_TABLE_DIR", directory.string().c_str());
        struct Cleanup {
            std::filesystem::path path;
            ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
        } cleanup{directory};
        SpecBackend engine(capacity, false, false);
        engine.lazy_residency = lazy;
        engine.native_drafts = true;
        engine.physical_rows = engine.mixed_rows = 2U * capacity;
        engine.report_physical_rows = true;
        CohortDecoder decoder(engine, config);
        decoder.calibrate_startup();
        std::set<std::size_t> widths;
        for (const auto& groups : engine.group_rows) widths.insert(groups.size());
        check(engine.settles == (lazy ? 1U : 0U), "only lazy lanes are returned after the calibration");
        if (lazy) {
            check(!engine.grow_waves.empty() && std::ranges::max(engine.grow_waves) == capacity,
                "the widest calibration width grows as one wave");
            // Growth follows the priced ladder: the first wave backs width 2 only (not every admitted lane), and
            // the calibration's own waves (offered exactly their width) ascend 2, 4, ..., capacity.
            check(!engine.grow_calls.empty() && engine.grow_calls.front() == std::pair<std::size_t, std::uint32_t>{2U, 2U},
                "the calibration backs the first priced width only");
            std::vector<std::uint32_t> ladder;
            for (const auto& [offered, queued] : engine.grow_calls)
                if (offered == queued && offered < capacity && (ladder.empty() || ladder.back() != queued))
                    ladder.push_back(queued);
            check(!ladder.empty() && std::ranges::is_sorted(ladder) && std::ranges::adjacent_find(ladder) == ladder.end() &&
                ladder.front() == 2U, "calibration growth ascends with the priced width");
            check(engine.memory_phases.size() >= 2U && engine.memory_phases[0] == "ready" &&
                engine.memory_phases[1] == "startup-calibrated", "lazy memory receipts at ready and after startup");
            for (const auto width : {1U, 2U}) {
                engine.group_rows.clear();
                for (auto lane = 0U; lane < width; ++lane)
                    decoder.submit(request(lane + 1U, {3U, lane, 1U}, 12U));
                decoder.run();
                const auto results = decoder.take_finished();
                check(results.size() == width, "lazy service after calibration finishes every request");
                for (const auto& result : results) {
                    const auto lane = static_cast<std::uint32_t>(result.id - 1U);
                    check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane, 1U}, 12U)),
                        "lazy calibrated pricing preserves target IDs");
                }
            }
        }
        return widths;
    };
    const auto lazy = probed_widths(true);
    check(!lazy.empty() && *lazy.rbegin() == capacity, "cold lazy startup prices the widest width");
    check(lazy == probed_widths(false), "cold lazy startup probes the eager width ladder");
}

void test_lazy_idle_release() {
    // Idle release is asked for only on lazy lanes, only once the backend's hold has expired, and never during the
    // startup calibration; a release batch prints the idle-release memory receipt.
    const auto config = batch_config(4U);
    SpecBackend eager(4U, false, false);
    eager.idle_due = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    CohortDecoder eager_decoder(eager, config);
    check(eager_decoder.release_idle_lanes() == 0U && eager.idle_releases == 0U &&
        !eager_decoder.idle_release_due(), "eager lanes are never released idle");
    SpecBackend lazy(4U, false, false);
    lazy.lazy_residency = true;
    CohortDecoder decoder(lazy, config);
    check(decoder.release_idle_lanes() == 0U && lazy.idle_releases == 0U, "nothing held: nothing released");
    lazy.idle_due = std::chrono::steady_clock::now() + std::chrono::hours(1);
    check(decoder.release_idle_lanes() == 0U && lazy.idle_releases == 0U && decoder.idle_release_due(),
        "a hold that has not expired keeps its lanes (and bounds the idle wait)");
    lazy.idle_due = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
    check(decoder.release_idle_lanes() == 3U && lazy.idle_releases == 1U && !decoder.idle_release_due(),
        "an expired hold returns its lanes once");
    check(!lazy.memory_phases.empty() && lazy.memory_phases.back() == "idle-release", "idle-release memory receipt");
    lazy.idle_due = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
    decoder.submit(request(1U, {3U, 1U, 1U}, 12U));
    decoder.run();
    const auto results = decoder.take_finished();
    check(lazy.idle_releases == 2U && results.size() == 1U && results.front().error.empty() &&
        results.front().ids == solo(request(1U, {3U, 1U, 1U}, 12U)), "a step returns due lanes; ids unchanged");
}

void test_lazy_lane_prepare_failure() {
    // A lane that does not fit is refused before its request leaves the queue: running requests never fail for it.
    const auto config = batch_config(4U);
    SpecBackend engine(4U, false, false);
    engine.lazy_residency = true;
    engine.backed_limit = 2U;
    CohortDecoder decoder(engine, config);
    for (std::uint64_t id = 1U; id <= 4U; ++id)
        decoder.submit(request(id, {3U, static_cast<std::uint32_t>(id), 1U}, 12U));
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 4U && decoder.lazy_lane_declines() != 0U, "refused lanes requeue their request");
    for (const auto& result : results)
        check(result.error.empty() && result.lane < 2U &&
                  result.ids == solo(request(result.id, {3U, static_cast<std::uint32_t>(result.id), 1U}, 12U)),
              "requeued requests run on a backed lane with their solo IDs");
    check(!engine.grow_waves.empty() && engine.grow_waves.front() == 4U, "the first wave covers the queue");
    check(std::ranges::all_of(engine.prepared, [](auto lane) { return lane < 2U; }), "only backed lanes publish");

    // Nothing runs to free memory: only the refused request fails.
    SpecBackend none(4U, false, false);
    none.lazy_residency = true;
    none.backed_limit = 0U;
    CohortDecoder idle(none, config);
    idle.submit(request(1U, {3U, 1U, 1U}, 12U));
    idle.run();
    const auto refused = idle.take_finished();
    check(refused.size() == 1U && refused.front().error.find("does not fit") != std::string::npos &&
              idle.idle(), "an idle server fails the refused request alone");

    // Any runtime error of the growth wave or of one lane's preparation (capture, graph, directory copy) is that
    // admission's alone: live lanes keep running, the refused requests requeue, nothing escapes step().
    SpecBackend failing(4U, false, false);
    failing.lazy_residency = true;
    failing.backed_limit = 2U;
    failing.grow_throws = true;
    failing.prepare_runtime = true;
    CohortDecoder live(failing, config);
    for (std::uint64_t id = 1U; id <= 4U; ++id)
        live.submit(request(id, {3U, static_cast<std::uint32_t>(id), 1U}, 12U));
    bool escaped = false;
    try {
        live.run();
    } catch (const std::exception&) {
        escaped = true;
    }
    check(!escaped, "growth/preparation runtime errors never escape the step with live lanes");
    const auto survived = live.take_finished();
    check(survived.size() == 4U && live.lazy_lane_declines() != 0U, "runtime-refused lanes requeue their request");
    for (const auto& result : survived)
        check(result.error.empty() && result.lane < 2U &&
                  result.ids == solo(request(result.id, {3U, static_cast<std::uint32_t>(result.id), 1U}, 12U)),
              "requeued requests keep their solo IDs after a runtime refusal");

    SpecBackend failing_idle(4U, false, false);
    failing_idle.lazy_residency = true;
    failing_idle.backed_limit = 0U;
    failing_idle.prepare_runtime = true;
    CohortDecoder alone(failing_idle, config);
    alone.submit(request(1U, {3U, 1U, 1U}, 12U));
    alone.run();
    const auto failed = alone.take_finished();
    check(failed.size() == 1U && failed.front().error.find("capture failed") != std::string::npos && alone.idle(),
          "an idle server fails the runtime-refused request alone");
}

void test_round_proposer_deterministic(unsigned width) {
    auto config = batch_config(4U);
    config.lane_speculation.verify_pass = MixedVerifyPass::prefer_single;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;
    config.deterministic_mixed_rounds = true;
    const auto setup = [&](SpecBackend& engine, double premium) {
        engine.native_drafts = true;
        engine.physical_rows = engine.mixed_rows = 16U;
        engine.split_rows = width * 3U;
        engine.draft_round_ms = 1.0;
        engine.draft_verify_premium = premium;
    };
    const auto label = "deterministic round C" + std::to_string(width);
    const auto batch = [&](SpecBackend& engine, double clock_ms, bool reverse, unsigned count) {
        const auto first = engine.group_rows.size();
        CohortDecoder decoder(engine, config);
        decoder.set_fake_clock(clock_ms);
        engine.measured_decoder = &decoder;
        for (unsigned i = 0U; i < count; ++i) {
            const auto lane = reverse ? count - 1U - i : i;
            decoder.submit(request(lane + 1U, {3U, lane % kVocab, 1U}, 96U));
        }
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == count, label + ": every request completed");
        for (const auto& result : results) {
            const auto lane = static_cast<unsigned>(result.id - 1U);
            check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane % kVocab, 1U}, 96U)),
                  label + ": target-greedy IDs in either request order");
        }
        engine.measured_decoder = nullptr;
        return std::vector<std::vector<std::uint32_t>>(
            engine.group_rows.begin() + static_cast<std::ptrdiff_t>(first), engine.group_rows.end());
    };
    SpecBackend wins(width, false, false), loses(width, false, false), reordered(width, false, false);
    setup(wins, 0.0);
    setup(loses, 100.0);
    setup(reordered, 0.0);
    batch(wins, 0.01, false, 1U);
    check(wins.draft_admissions.empty(), label + ": singleton never binds a managed draft context");
    const auto wins_cold = batch(wins, 0.01, false, width);
    const auto loses_cold = batch(loses, 0.37, false, width);
    const auto reversed_cold = batch(reordered, 0.37, true, width);
    check(wins_cold == reversed_cold, label + ": reversing arrival order preserves uniform verify geometry");
    check(wins_cold == loses_cold, label + ": first busy period ignores measured wall costs");
    const auto drafted = std::ranges::count_if(wins_cold, [](const auto& rows) {
        return std::ranges::any_of(rows, [](auto rows_in_lane) { return rows_in_lane > 1U; });
    });
    if (width == 8U) {
        check(drafted > 16 && !wins_cold.empty() && wins_cold.front() == std::vector<std::uint32_t>(width, 2U),
              label + ": the cold request batch drafts from its first decode round");
        check(wins.draft_admissions.size() == width, label + ": each participating slot is bound once");
    } else {
        check(drafted == 0 && wins.draft_admissions.empty(),
              label + ": additional full passes rule out the wide probe before any draft work");
    }
    const auto wins_warm = batch(wins, 0.37, false, width);
    const auto loses_warm = batch(loses, 0.01, false, width);
    batch(reordered, 0.01, false, width);
    check(wins_warm == loses_warm, label + ": prior-period wall costs cannot affect later geometry");
    if (width == 8U)
        check(!wins_warm.empty() && wins_warm.front() == std::vector<std::uint32_t>(width, 2U),
              label + ": a warm burst also drafts from its first decode round");
}

// admission_first: STRIX_SERVE_SCHEDULED_SPECULATION without the deterministic
// rounds (measured pricing); grouped: the prompts also share group prefill passes.
void test_round_proposer_admission(unsigned width, bool overflow, bool admission_first = false, bool grouped = false) {
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = 128U;
    engine.split_rows = width * 3U;
    engine.draft_round_ms = 57.0;  // traced extra cycle wall while prefill was waiting
    auto config = batch_config(4U);
    config.burst_admission = false;
    config.prompt_group.mode = grouped ? PrefillGroupPolicy::Mode::automatic : PrefillGroupPolicy::Mode::off;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;
    config.deterministic_mixed_rounds = !admission_first;
    config.admission_first_drafts = admission_first;
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;

    const auto requests = width + static_cast<unsigned>(overflow);
    unsigned prefilled = 0U;
    for (unsigned i = 0U; i < requests; ++i) {
        auto r = request(i + 1U, {3U, i % kVocab, 1U}, 128U);
        r.prefilled = [&](std::uint64_t rows) {
            if (rows == 2U) ++prefilled;  // the last prompt token is the fixture's pending anchor
        };
        decoder.submit(std::move(r));
    }

    const auto label = std::string(admission_first ? "admission-first" : "managed") + (grouped ? " grouped" : "") +
        " admission C" + std::to_string(width);
    bool wide_ramp = false, plain_ramp = true;
    for (unsigned step = 0U; prefilled < requests && !decoder.idle() && step < 512U; ++step) {
        const auto verifies = engine.group_rows.size();
        decoder.step();
        if (prefilled == requests) break;
        plain_ramp &= engine.draft_admissions.empty() && engine.native_rounds.empty();
        if (engine.group_rows.size() > verifies) {
            const auto& groups = engine.group_rows.back();
            wide_ramp |= groups.size() >= 9U;
            plain_ramp &= std::ranges::all_of(groups, [](auto rows) { return rows == 1U; });
        }
    }
    check((wide_ramp || grouped) && prefilled == requests, label + ": interleaved wide decode and prefill");
    if (grouped) check(decoder.prompt_groups() != 0U, label + ": prompts admitted by group passes");
    check(plain_ramp, label + ": only anchors, without draft reservations or proposals, during admission");

    const auto drafts_before_queue = engine.native_rounds.size();
    const auto verifies_before_queue = engine.group_rows.size();
    decoder.step(1U);
    check(engine.group_rows.size() > verifies_before_queue, label + ": decode continues beside an external waiter");
    check(engine.native_rounds.size() == drafts_before_queue, label + ": external queue holds the drafts");
    decoder.run();
    // The overflow prompt decodes last and alone; measured pricing declines
    // that round with the switch off too, so only the held rounds are checked.
    if (!admission_first || !overflow)
        check(engine.native_rounds.size() > drafts_before_queue, label + ": drafts resume after admission");

    const auto results = decoder.take_finished();
    check(results.size() == requests, label + ": all requests completed");
    for (const auto& result : results) {
        const auto lane = static_cast<unsigned>(result.id - 1U);
        check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane % kVocab, 1U}, 128U)),
              label + ": full target IDs agree with plain");
    }
}

void test_resolved_resident_singleton() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / ("strix-resident-singleton-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto block = root / "dflash2";
    fs::create_directories(block);
    std::ofstream(root / "model.safetensors").put('x');
    std::ofstream(block / "config.json") << "{}";
    std::ofstream(block / "model.safetensors").put('x');
    const ScopedEnv route("STRIX_SERVE_BLOCK_ROUTE", nullptr);
    const ScopedEnv proposer("STRIX_SERVE_ROUND_PROPOSER", "1");
    const ScopedEnv costs("STRIX_SERVE_LANE_COST_GATE", "1");
    const ScopedEnv mixed("STRIX_SERVE_MIXED_ROUNDS", "1");
    const auto exercise = [&](bool named, bool drain, bool admit_resident, bool decline_resident) {
        const auto drafter = spec::resolve_drafter_dir(
            {.file = named ? block.string() : std::string{}, .speculating = true},
            root / "model.safetensors", "dflash2");
        check(drafter.path == block.string() &&
              drafter.source == (named ? spec::DrafterSource::explicit_file : spec::DrafterSource::beside_model),
              "installed DFlash binds with and without --dflash");
        SpecBackend engine(8U, true, false);
        engine.native_drafts = true;
        engine.native_single = admit_resident;
        engine.decline_resident = decline_resident;
        engine.physical_rows = engine.mixed_rows = 32U;
        const auto route_policy = spec::resolve_block_route(drafter, true, true);
        const auto policy = admit_served_lane_policy(
            resolve_served_lane_policy(false, drafter, route_policy, engine.lanes(), false, false, false),
            engine, true, admit_resident);
        check(policy.served_block == admit_resident && policy.model_only == admit_resident &&
              policy.cost_policy == LaneCostPolicy::measured && policy.round_proposer && policy.max_live == engine.lanes(),
              "resident admission releases a declined model-only policy and keeps measured batching");
        auto config = batch_config(kRows);
        config.lane_speculation.model_only = policy.model_only;
        config.lane_speculation.cost_policy = policy.cost_policy;
        config.lane_speculation.round_proposer = policy.round_proposer;
        config.lane_speculation.max_live = policy.max_live;
        config.deterministic_mixed_rounds = true;
        config.qualified_schedules.emplace();
        CohortDecoder decoder(engine, config);
        const auto long_request = request(1U, {3U, 1U, 2U}, 48U);
        decoder.submit(long_request);
        unsigned resident_before_drain = 0U;
        std::uint64_t proposed_before_drain = 0U;
        if (drain) {
            for (std::uint32_t lane = 1U; lane < 8U; ++lane)
                decoder.submit(request(lane + 1U, {3U, 1U, 2U}, 8U));
            decoder.step();
            check(decoder.live() == 8U, "eight requests are live before drain");
            for (unsigned step = 0U; decoder.live() > 1U && step < 48U; ++step) decoder.step();
            check(decoder.live() == 1U && engine.shared_rounds > 0U, "the long request survives C8");
            resident_before_drain = engine.resident_passes;
            proposed_before_drain = engine.resident_proposed;
        }
        decoder.run();
        const auto results = decoder.take_finished();
        const auto survivor = std::ranges::find(results, long_request.id, &CohortResult::id);
        check(survivor != results.end() && survivor->error.empty() && survivor->ids == solo(long_request),
              "resident or fallback preserves all target ids");
        if (survivor == results.end()) return std::array<std::uint64_t, 5>{};
        if (admit_resident && !decline_resident) {
            check(engine.resident_passes > resident_before_drain && engine.chain_starts.front() == 0U,
                  "the ready singleton uses resident verification at live 1");
        } else {
            check(engine.resident_attempts > 0U || !admit_resident, "the fixture reaches the runtime refusal");
            check(engine.resident_passes == 0U && engine.chain_starts.front() > 0U,
                  "resident refusal leaves scalar model drafting available");
        }
        check(survivor->drafted > 0U && survivor->accepted > 0U, "the singleton actually drafted and accepted");
        return std::array<std::uint64_t, 5>{survivor->steps, survivor->drafted, survivor->accepted,
            engine.resident_passes - resident_before_drain, engine.resident_proposed - proposed_before_drain};
    };
    for (const bool drain : {false, true}) {
        const auto discovered = exercise(false, drain, true, false);
        check(discovered == exercise(true, drain, true, false),
              "named and discovered match steps and proposal counts at live 1");
        std::cout << "resident-singleton drain=" << drain << " steps=" << discovered[0] << " proposed=" << discovered[1]
                  << " accepted=" << discovered[2] << " resident_passes=" << discovered[3]
                  << " resident_proposed_at_live1=" << discovered[4] << '\n';
    }
    const auto declined = exercise(false, false, false, false);
    check(declined == exercise(true, false, true, true),
          "startup admission refusal and runtime refusal reach the same scalar fallback");
    std::cout << "resident-decline steps=" << declined[0] << " proposed=" << declined[1]
              << " accepted=" << declined[2] << '\n';
    fs::remove_all(root);
}

void test_resident_escape_policy() {
    using spec::ResidentEscape;
    ResidentEscape weak;
    std::uint64_t pos = 0U;
    // Warm-up: resident 2 tokens / 27 ms; the first decision explores the chain.
    bool escaped = false;
    for (std::uint32_t k = 0U; k < ResidentEscape::kWarmSteps && !escaped; ++k, pos += 2U)
        escaped = weak.observe_resident(pos, 2U, 27.0);
    check(escaped && !weak.allows(pos) && weak.allows(pos + ResidentEscape::kFirstWindow),
          "an unpriced chain gets one exploration window");
    for (std::uint32_t k = 0U; k < ResidentEscape::kWarmSteps; ++k) weak.observe_chain(1U, 7.5);
    pos += ResidentEscape::kFirstWindow;
    escaped = false;
    for (std::uint32_t k = 0U; k < ResidentEscape::kWarmSteps && !escaped; ++k, pos += 2U)
        escaped = weak.observe_resident(pos, 2U, 27.0);
    check(escaped && weak.escapes() == 1U && !weak.allows(pos - 3U + ResidentEscape::kFirstWindow) &&
              weak.allows(pos - 2U + ResidentEscape::kFirstWindow),
          "a losing resident rate returns the lane to the chain for a priced window");
    ResidentEscape strong;
    pos = 0U;
    for (std::uint32_t k = 0U; k < ResidentEscape::kWarmSteps; ++k, pos += 6U) (void)strong.observe_resident(pos, 6U, 27.0);
    pos += ResidentEscape::kFirstWindow;
    for (std::uint32_t k = 0U; k < ResidentEscape::kWarmSteps; ++k) strong.observe_chain(1U, 7.5);
    for (std::uint32_t k = 0U; k < 64U; ++k, pos += 6U)
        check(!strong.observe_resident(pos, 6U, 27.0) && strong.allows(pos), "a winning resident rate keeps the lane");
    ResidentEscape refused;
    refused.refused(10U);
    check(!refused.allows(10U) && refused.allows(10U + ResidentEscape::kFirstWindow) && refused.refusals() == 1U,
          "a runtime refusal backs off instead of retrying every step");
    for (std::uint32_t k = 0U; k < 40U; ++k) refused.refused(100U);
    check(!refused.allows(100U + ResidentEscape::kMaxWindow - 1U) && refused.allows(100U + ResidentEscape::kMaxWindow),
          "the back-off window is capped");
    check(!refused.observe_resident(0U, 0U, 1.0) && !refused.observe_resident(0U, 1U, 0.0),
          "empty or untimed cycles are not prices");
}

void test_resident_runtime_refusal_backoff() {
    const spec::ResolvedDrafter named{"dflash2", spec::DrafterSource::explicit_file, {}};
    const ScopedEnv route("STRIX_SERVE_BLOCK_ROUTE", nullptr);
    const ScopedEnv proposer("STRIX_SERVE_ROUND_PROPOSER", "1");
    const ScopedEnv costs("STRIX_SERVE_LANE_COST_GATE", "1");
    const ScopedEnv mixed("STRIX_SERVE_MIXED_ROUNDS", "1");
    const auto run = [&](const char* escape) {
        const ScopedEnv esc("STRIX_SERVE_RESIDENT_ESCAPE", escape);
        SpecBackend engine(8U, true, false);
        engine.native_drafts = true;
        engine.native_single = true;
        engine.decline_resident = true;
        engine.physical_rows = engine.mixed_rows = 32U;
        const auto policy = admit_served_lane_policy(
            resolve_served_lane_policy(false, named, spec::resolve_block_route(named, true, true), engine.lanes(), false,
                                       false, false),
            engine, true, true);
        check(policy.model_only, "FAST resident route at C1");
        auto config = batch_config(kRows);
        config.lane_speculation.model_only = policy.model_only;
        config.lane_speculation.cost_policy = policy.cost_policy;
        config.lane_speculation.round_proposer = policy.round_proposer;
        config.lane_speculation.max_live = policy.max_live;
        config.deterministic_mixed_rounds = true;
        config.qualified_schedules.emplace();
        CohortDecoder decoder(engine, config);
        const auto req = request(1U, {3U, 1U, 2U}, 96U);
        decoder.submit(req);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1U && results.front().error.empty() && results.front().ids == solo(req),
              "the refused resident lane keeps the target ids");
        check(engine.chain_starts.front() > 0U, "a runtime refusal reaches the chain fallback");
        return engine.resident_attempts;
    };
    const auto every_step = run("0");
    const auto backed_off = run("1");
    std::cout << "resident-refusal attempts off=" << every_step << " escape=" << backed_off << '\n';
    check(backed_off > 0U && backed_off < every_step, "the escape backs off repeated runtime refusals");
}

void test_round_proposer_survivor() {
    SpecBackend engine(2U, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = 2U;
    engine.ready[1] = false;
    auto config = batch_config(2U);
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.round_proposer = true;
    config.deterministic_mixed_rounds = true;
    CohortDecoder decoder(engine, config);
    const auto short_request = request(1U, {3U, 1U, 2U}, 1U);
    const auto survivor = request(2U, {5U, 1U, 2U}, 24U);
    decoder.submit(short_request);
    decoder.submit(survivor);
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 2U, "the survivor and short request both finish");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(result.id == 1U ? short_request : survivor),
              "the surviving nonzero slot keeps the target's IDs");
    check(engine.draft_admissions == std::vector<std::uint32_t>{1U} && !engine.native_rounds.empty(),
          "the surviving slot binds its draft context on the first affordable grant");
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

void test_failure_requeue() {
    // Lazy lanes (a background allocator beside the forwards): a pass that fails before its requests emitted any id
    // requeues them (bounded) instead of answering an error; the retry settles the background allocation first and
    // every request completes with its solo IDs.
    const auto a = request(1U, {1U, 2U, 3U}, 12U);
    const auto b = request(2U, {3U, 2U, 1U}, 12U);
    {
        SpecBackend engine(2, true, false);
        engine.physical_rows = engine.mixed_rows = 12;
        engine.lazy_residency = true;
        CohortDecoder decoder(engine, batch_config(4U));
        check(decoder.failure_requeue_limit() == 2U, "lazy lanes requeue failed passes by default (limit 2)");
        engine.fail_verifies = 1U;
        decoder.submit(a);
        decoder.submit(b);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 2U && decoder.failure_requeues() == 2U, "both failed lanes were requeued once");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(result.id == 1U ? a : b),
                  "a requeued request completes with its solo IDs");
        check(engine.background_settles != 0U, "the retry settles the background allocation first");
        check(decoder.idle(), "nothing stays queued after the retry");
    }
    {
        // The limit bounds the retries: a pass that keeps failing ends with the error (a real fault is reported).
        SpecBackend engine(2, true, false);
        engine.physical_rows = engine.mixed_rows = 12;
        engine.lazy_residency = true;
        auto config = batch_config(4U);
        config.failure_requeue_limit = 1U;
        CohortDecoder decoder(engine, config);
        engine.fail_verifies = 2U;
        decoder.submit(a);
        decoder.submit(b);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 2U && decoder.failure_requeues() == 2U, "one retry per request, then the error");
        for (const auto& result : results)
            check(result.error.find("injected verify failure") != std::string::npos && result.ids.empty(),
                  "an exhausted retry answers the pass error");
        check(decoder.idle(), "an exhausted retry leaves nothing queued");
    }
    {
        // Eager lanes keep the previous behaviour by default; an explicit limit applies to them too.
        SpecBackend eager(2, true, false);
        eager.physical_rows = eager.mixed_rows = 12;
        CohortDecoder off(eager, batch_config(4U));
        check(off.failure_requeue_limit() == 0U, "eager lanes do not requeue by default");
        SpecBackend opted(2, true, false);
        opted.physical_rows = opted.mixed_rows = 12;
        auto config = batch_config(4U);
        config.failure_requeue_limit = 2U;
        CohortDecoder on(opted, config);
        opted.fail_verifies = 1U;
        on.submit(a);
        on.submit(b);
        on.run();
        const auto results = on.take_finished();
        check(results.size() == 2U && on.failure_requeues() == 2U && opted.background_settles == 0U,
              "an explicit limit requeues eager lanes (no background allocator to settle)");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(result.id == 1U ? a : b),
                  "an eager requeued request completes with its solo IDs");
    }
    {
        // Only a memory refusal is retried: a generic runtime failure answers the client at once (no requeue, nothing
        // left queued), with the lazy default limit.
        SpecBackend engine(2, true, false);
        engine.physical_rows = engine.mixed_rows = 12;
        engine.lazy_residency = true;
        CohortDecoder decoder(engine, batch_config(4U));
        engine.fail_verify_runtime = true;
        decoder.submit(a);
        decoder.submit(b);
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 2U && decoder.failure_requeues() == 0U, "a non-memory runtime failure is not requeued");
        for (const auto& result : results)
            check(result.error.find("injected verify runtime failure") != std::string::npos && result.ids.empty(),
                  "a non-memory runtime failure answers the client with its error");
        check(decoder.idle(), "a non-retryable failure leaves nothing queued");
    }
    {
        // A contract error stays fatal: its lanes end with the error (never requeued into a dying decoder's queue).
        SpecBackend engine(2, true, false);
        engine.physical_rows = engine.mixed_rows = 12;
        engine.lazy_residency = true;
        CohortDecoder decoder(engine, batch_config(4U));
        engine.fail_verify_logic = true;
        decoder.submit(a);
        decoder.submit(b);
        bool thrown = false;
        try {
            decoder.run();
        } catch (const std::logic_error&) {
            thrown = true;
        }
        check(thrown && decoder.failure_requeues() == 0U, "a contract error is rethrown and never requeued");
        const auto results = decoder.take_finished();
        check(results.size() == 2U, "both lanes of the failed pass end (none waits in the queue)");
        for (const auto& result : results)
            check(result.error.find("injected verify contract failure") != std::string::npos,
                  "a contract error reaches the client");
    }
    check(retryable_failure(strix::DeviceAllocationError("x", 2)) && retryable_failure(ResidentKvCapacityError("x")) &&
              !retryable_failure(std::runtime_error("x")) && !retryable_failure(std::logic_error("x")),
          "retryable_failure: memory refusals only");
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

// The served speculation floor and its helpers (speculation_grant.hpp).
void test_speculation_floor_resolver() {
    for (const unsigned width : {2U, 4U, 8U, 16U, 32U, 64U}) {
        check(speculation_floor({.width = width, .cap = 7U}) == kSpeculationFloorDepth,
              "floor: FAST/TURBO drafts at every width, C" + std::to_string(width));
        check(speculation_floor({.width = width, .cap = 1U}) == 1U, "floor: depth within the structural cap");
    }
    check(speculation_floor({.width = 1U, .cap = 7U}) == 0U, "floor: the singleton keeps its own chain policy");
    check(speculation_floor({.width = 8U, .cap = 0U}) == 0U, "floor: a structural refusal stays plain");
    check(speculation_floor({.exact_schedule = true, .width = 8U, .cap = 7U}) == 0U, "floor: EXACT keeps its schedule");
    check(speculation_floor({.enabled = false, .width = 8U, .cap = 7U}) == 0U, "floor: switch 0 restores the price");
    check(speculation_floor({.startup_trial = true, .width = 8U, .cap = 7U}) == 0U,
          "floor: a startup trial runs the depth it prices");
    // One statistic for every arm: the best warm round, plain and drafted alike.
    check(keeps_round_price(1.0, 2.0) && !keeps_round_price(3.0, 2.0) && !keeps_round_price(2.0, 2.0),
          "startup prices keep the best round on every arm");
    struct Group { std::uint32_t rows; };
    const std::array<Group, 5> groups{{{3U}, {3U}, {1U}, {3U}, {2U}}};
    const std::array<std::uint32_t, 5> keep{1U, 3U, 1U, 0U, 1U};
    check(partial_commit_lanes(keep, groups) == 2U, "partial commits: 0 < keep < rows only");
    {
        const ScopedEnv unset_plan("STRIX_SERVE_FIXED_COHORT_PLAN", nullptr);
        const ScopedEnv unset_floor("STRIX_SERVE_SPEC_FLOOR", nullptr);
        check(!fixed_cohort_plan_requested() && !fixed_cohort_plan_requested(false) && fixed_cohort_plan_requested(true),
              "defaults: the fixed cohort plan follows the engine binding");
        const ScopedEnv off_plan("STRIX_SERVE_FIXED_COHORT_PLAN", "0");
        check(!fixed_cohort_plan_requested(true), "the switch overrides the engine binding");
        check(speculation_floor_enabled(true, false) && !speculation_floor_enabled(false, false),
              "defaults: the floor follows the engine binding (Inkling binds it, the others do not)");
        check(!speculation_floor_enabled(true, true), "defaults: EXACT never floors");
    }
    {
        const ScopedEnv on("STRIX_SERVE_SPEC_FLOOR", "1");
        check(speculation_floor_enabled(false, false) && !speculation_floor_enabled(false, true),
              "switch 1: any engine opts in, EXACT still never floors");
    }
    {
        const ScopedEnv off("STRIX_SERVE_SPEC_FLOOR", "0");
        check(!speculation_floor_enabled(true, false), "switch 0: the binding engine keeps its price");
    }
    // A probe is never floored; only a plain decision is.
    check(floors_depth_choice(0U, false, 1U), "floor: a plain decision drafts at the floor");
    check(!floors_depth_choice(0U, true, 1U), "floor: the plain probe runs plain (arm 0 measured)");
    check(!floors_depth_choice(2U, false, 1U) && !floors_depth_choice(0U, false, 0U),
          "floor: a drafted choice or a refused floor is left alone");
}

// With the probe kept, the plain arm is measured and a cheaper deeper depth is chosen. Costs per round:
// plain 10 ms (1 token/lane), d1 12 ms (+0.5 accepted), d2 12.5 ms (+1.2), d4 30 ms (+1.5): d2 has the best tok/ms.
void test_speculation_floor_keeps_probe() {
    spec::RoundDepth policy(4U, 4U);
    const auto cost = [](std::uint32_t depth) {
        switch (depth) {
            case 0U: return std::pair{10.0, 0.0};
            case 1U: return std::pair{12.0, 0.5};
            case 2U: return std::pair{12.5, 1.2};
            default: return std::pair{30.0, 1.5};
        }
    };
    std::map<std::uint32_t, unsigned> ran;
    for (unsigned r = 0U; r < 200U; ++r) {
        auto choice = policy.choose(true);
        if (floors_depth_choice(choice.depth, choice.probe, kSpeculationFloorDepth)) choice = {kSpeculationFloorDepth};
        ++ran[choice.depth];
        const auto [ms, accepted] = cost(choice.depth);
        policy.observe(choice.depth, accepted, ms);
    }
    check(ran[0U] >= 1U, "floor keeps probe: the plain arm is measured");
    check(ran[2U] > 150U, "floor keeps probe: the cheaper deeper depth wins (" + std::to_string(ran[2U]) + "/200)");
    // Every arm loses to plain: the floor drafts at depth 1 between the bounded plain probes.
    spec::RoundDepth losing(4U, 4U);
    std::map<std::uint32_t, unsigned> floored;
    for (unsigned r = 0U; r < 200U; ++r) {
        auto choice = losing.choose(true);
        if (floors_depth_choice(choice.depth, choice.probe, kSpeculationFloorDepth)) choice = {kSpeculationFloorDepth};
        ++floored[choice.depth];
        losing.observe(choice.depth, 0.0, choice.depth == 0U ? 10.0 : 20.0 + choice.depth);
    }
    check(floored[1U] > 150U && floored[0U] >= 1U && floored[0U] < 20U,
          "floor keeps probe: a losing policy is floored at d1 with bounded plain probes");
}

// The floor's live exit (SpeculationFloorGuard).
void test_speculation_floor_guard() {
    using Decision = SpeculationFloorGuard::Decision;
    // Startup: the plain price of the width is measured first.
    SpeculationFloorGuard guard;
    check(guard.decide() == Decision::plain_probe, "guard: first round measures plain");
    guard.observe_plain(10.0, 8.0);
    check(guard.decide() == Decision::plain_probe, "guard: two plain samples before flooring");
    guard.observe_plain(10.0, 8.0);
    check(guard.decide() == Decision::floor, "guard: then the floor drafts");
    // Win: drafted rounds commit more tokens per ms (12 ms for 12 tokens vs 10 ms for 8): never suspended.
    for (unsigned r = 0U; r < 300U; ++r) {
        const auto decision = guard.decide();
        if (decision == Decision::floor) check(!guard.observe_floor(12.0, 12.0), "guard: a winning floor stays");
        else guard.observe_plain(10.0, 8.0);
    }
    check(!guard.suspended() && guard.suspensions() == 0U, "guard: no suspension while the floor wins");
    check(guard.probe_rounds() >= 2U + 300U / (SpeculationFloorGuard::kPlainProbeRounds + 1U) &&
          guard.probe_rounds() <= 2U + 300U / SpeculationFloorGuard::kPlainProbeRounds + 1U,
          "guard: plain re-probe bounded to one per kPlainProbeRounds floored rounds");
    // Loss: drafted rounds cost 20 ms for 9 tokens (2.2 ms/token vs 1.25): suspend after kMinFloorSamples, back off.
    SpeculationFloorGuard losing;
    unsigned floored = 0U, suspended = 0U, plain = 0U;
    std::vector<std::uint32_t> suspension_rounds;
    for (unsigned r = 0U; r < 4000U; ++r) {
        switch (losing.decide()) {
            case Decision::floor:
                ++floored;
                if (losing.observe_floor(20.0, 9.0)) suspension_rounds.push_back(r);
                break;
            case Decision::plain_probe: ++plain; losing.observe_plain(10.0, 8.0); break;
            case Decision::suspended: ++suspended; losing.observe_plain(10.0, 8.0); break;
        }
    }
    check(plain > 0U && suspended > 0U && floored + plain + suspended == 4000U,
          "guard: a loss exercises both plain probes and suspension");
    check(!suspension_rounds.empty() &&
          suspension_rounds.front() < 2U + SpeculationFloorGuard::kMinFloorSamples + SpeculationFloorGuard::kLossStreak,
          "guard: a losing width suspends after kMinFloorSamples floored rounds and kLossStreak losing evaluations");
    check(suspension_rounds.size() >= 2U, "guard: a suspended width re-probes the floor and suspends again");
    check(floored * 10U < 4000U, "guard: a losing width spends < 10 % of its rounds floored (" +
          std::to_string(floored) + ")");
    bool backoff = true;
    for (std::size_t i = 2U; i < suspension_rounds.size(); ++i)
        backoff = backoff && suspension_rounds[i] - suspension_rounds[i - 1U] >= suspension_rounds[i - 1U] - suspension_rounds[i - 2U];
    check(backoff, "guard: suspensions back off");
    check(suspension_rounds.size() >= 4000U / (SpeculationFloorGuard::kMaxSuspendRounds + 2U * SpeculationFloorGuard::kMinFloorSamples),
          "guard: the backoff is bounded (re-probes keep coming)");
    // Recovery: the traffic changes and the floor wins again after a suspension.
    for (unsigned r = 0U; r < 4000U; ++r) {
        const auto decision = losing.decide();
        if (decision == Decision::floor) losing.observe_floor(12.0, 12.0);
        else losing.observe_plain(10.0, 8.0);
    }
    check(!losing.suspended(), "guard: a width that wins again keeps the floor");
    check(std::string(floor_decision_reason(Decision::suspended)) == "floor-suspended" &&
          std::string(floor_decision_reason(Decision::plain_probe)) == "floor-plain-probe",
          "guard: reasons for the round histogram");
}

// A probe only where it can be sampled; a plain round after a drafted one is not a sample; one slow round
// near parity does not suspend; a new (width, band) key inherits the nearest priced key.
void test_speculation_floor_guard_traffic() {
    using Decision = SpeculationFloorGuard::Decision;
    // Prefill in every round: no round can be sampled, so the guard never asks for plain (it used to forever). The
    // exit is bounded: kBlindFloorRounds floored rounds in a row, then a kSuspendRounds pause without a strike.
    SpeculationFloorGuard busy;
    unsigned probes = 0U;
    for (unsigned r = 0U; r < 1000U; ++r) probes += busy.decide(false) == Decision::plain_probe ? 1U : 0U;
    check(probes == 0U && busy.blind_pauses() == 1U &&
          busy.floored_rounds() == 1000U - SpeculationFloorGuard::kSuspendRounds &&
          busy.suspended_rounds() == SpeculationFloorGuard::kSuspendRounds && busy.suspensions() == 0U,
          "guard: unsampled traffic floors, never plain, with a bounded blind pause");
    // Past kPlainProbeRounds the probe waits for the first samplable round, then the floor resumes.
    check(busy.decide(true) == Decision::plain_probe, "guard: first samplable round probes");
    busy.observe_plain(10.0, 8.0, /*after_draft=*/true);
    check(busy.plain_samples() == 0U && busy.dropped_plain() == 1U, "guard: a plain round after a draft is not a sample");
    check(busy.decide(true) == Decision::plain_probe, "guard: the probe stays due after a dropped sample");
    busy.observe_plain(10.0, 8.0);
    check(busy.decide(true) == Decision::plain_probe, "guard: two clean plain samples before flooring");
    busy.observe_plain(10.0, 8.0);
    check(busy.decide(false) == Decision::floor && busy.decide(true) == Decision::floor, "guard: then the floor drafts");
    // Hysteresis: floor at parity (1.25 ms/token) with one slow round (1.6x) does not suspend.
    SpeculationFloorGuard parity;
    for (unsigned r = 0U; r < 200U; ++r) {
        const auto decision = parity.decide(true);
        if (decision == Decision::floor) {
            const double ms = r == 100U ? 16.0 : 10.0;
            check(!parity.observe_floor(ms, 8.0), "guard: one slow round near parity does not suspend");
        } else {
            parity.observe_plain(10.0, 8.0);
        }
    }
    check(parity.suspensions() == 0U && !parity.suspended(), "guard: parity keeps the floor");
    // Inheritance (permission only): C64 priced at band 1; C63 and C9 (visited briefly) draft at once; another band
    // inherits too; with no priced key at all the first samplable round probes.
    std::map<SpeculationFloorKey, SpeculationFloorGuard> guards;
    check(speculation_floor_guard(guards, {.width = 64U, .band = 1U}).decide(true) == Decision::plain_probe,
          "guard map: the first key probes plain");
    auto& c64 = speculation_floor_guard(guards, {.width = 64U, .band = 1U});
    c64.observe_plain(10.0, 8.0);
    c64.observe_plain(10.0, 8.0);
    auto& c63 = speculation_floor_guard(guards, {.width = 63U, .band = 1U});
    check(c63.inherited() && c63.decide(true) == Decision::floor, "guard map: a new width drafts at once (inherited)");
    check(c63.plain_samples() == 0U && c63.floor_samples() == 0U && c63.plain_ms_per_token() == 0.0,
          "guard map: no rate and no sample count is inherited");
    unsigned first_probe = 1U;
    while (c63.decide(true) == Decision::floor && first_probe < 100U) ++first_probe;
    check(first_probe <= SpeculationFloorGuard::kProvisionalProbeRounds,
          "guard map: an inherited key asks its own first plain probe within kProvisionalProbeRounds");
    check(speculation_floor_guard(guards, {.width = 9U, .band = 1U}).decide(true) == Decision::floor,
          "guard map: a briefly visited width drafts at once");
    check(speculation_floor_guard(guards, {.width = 64U, .band = 3U}).decide(true) == Decision::floor,
          "guard map: a new context band inherits");
    // A suspended neighbour hands its suspension over: a losing regime does not re-learn per width.
    std::map<SpeculationFloorKey, SpeculationFloorGuard> losing;
    auto& lose = speculation_floor_guard(losing, {.width = 8U, .band = 0U});
    for (unsigned r = 0U; r < 100U && !lose.suspended(); ++r) {
        if (lose.decide(true) == Decision::floor) lose.observe_floor(20.0, 9.0);
        else lose.observe_plain(10.0, 8.0);
    }
    check(lose.suspended() &&
          speculation_floor_guard(losing, {.width = 7U, .band = 0U}).decide(true) == Decision::suspended,
          "guard map: a new width inherits a running suspension");
    // A suspension is not handed over between widths more than 2x apart, and a suspended neighbour gives no
    // permission: the far key probes plain first.
    auto& far = speculation_floor_guard(losing, {.width = 32U, .band = 0U});
    check(far.inherited() && !far.permitted() && !far.suspended() && far.decide(true) == Decision::plain_probe,
          "guard map: no suspension across widths more than 2x apart");
    // Nearest: same band first, then nearest width. The band-2 neighbour (C30) is suspended, the nearer width (C4,
    // band 0) is not: C5 at band 2 takes C30 (no permission, and 30 > 2 x 5 so no suspension either).
    std::map<SpeculationFloorKey, SpeculationFloorGuard> by_band;
    auto& narrow = speculation_floor_guard(by_band, {.width = 4U, .band = 0U});
    narrow.observe_plain(1.0, 1.0);
    narrow.observe_plain(1.0, 1.0);
    auto& wide = speculation_floor_guard(by_band, {.width = 30U, .band = 2U});
    for (unsigned r = 0U; r < 100U && !wide.suspended(); ++r) {
        if (wide.decide(true) == Decision::floor) wide.observe_floor(4.0, 1.0);
        else wide.observe_plain(2.0, 1.0);
    }
    auto& c5 = speculation_floor_guard(by_band, {.width = 5U, .band = 2U});
    check(wide.suspended() && c5.inherited() && !c5.permitted() && !c5.suspended(),
          "guard map: the same band wins over a nearer width");
}

// Ms per committed token depends on the width (plain 26.9 + 0.51 ms per row and round: C64 ~0.93,
// C8 ~3.9, C2 ~14 ms/token), so a verdict judged against a neighbour's rates is wrong. Realistic rates per width.
void test_speculation_floor_guard_widths() {
    using Decision = SpeculationFloorGuard::Decision;
    const auto plain_round = [](double w) { return 26.9 + 0.51 * w; };  // ms per plain round, w tokens committed
    // Drives one key for `rounds` decisions; floored rounds take `floor_rate` ms per committed token.
    const auto drive = [&](SpeculationFloorGuard& guard, double w, double floor_rate, unsigned rounds) {
        for (unsigned r = 0U; r < rounds; ++r) {
            const auto decision = guard.decide(true);
            if (decision == Decision::floor) guard.observe_floor(floor_rate * 2.0 * w, 2.0 * w);
            else if (decision == Decision::plain_probe) guard.observe_plain(plain_round(w), w);
        }
    };
    // C64 -> C8 winning: C64 priced (plain 0.93, floor at parity 0.92); C8 floors at 2.5 ms/token against its own
    // plain 3.9: must never suspend (with C64's rates it suspended after 3 rounds).
    std::map<SpeculationFloorKey, SpeculationFloorGuard> down;
    auto& c64 = speculation_floor_guard(down, {.width = 64U, .band = 0U});
    drive(c64, 64.0, 0.92, 200U);
    check(c64.plain_samples() >= 2U && c64.suspensions() == 0U, "widths: C64 priced at parity");
    auto& c8 = speculation_floor_guard(down, {.width = 8U, .band = 0U});
    check(c8.inherited() && c8.permitted(), "widths: C8 inherits permission from C64");
    drive(c8, 8.0, 2.5, 300U);
    check(c8.suspensions() == 0U && !c8.suspended() && c8.plain_samples() >= 2U &&
          c8.floored_rounds() > 250U, "widths: C64 -> C8 winning floor is never suspended");
    // C2 -> C64 losing (admission ramp): C2 priced winning (plain 14, floor 10); C64 floors at 1.2 ms/token against
    // its own plain 0.93 (+29 %): must suspend, judged on own samples within a short cell.
    std::map<SpeculationFloorKey, SpeculationFloorGuard> up;
    auto& c2 = speculation_floor_guard(up, {.width = 2U, .band = 0U});
    drive(c2, 2.0, 10.0, 200U);
    check(c2.plain_samples() >= 2U && c2.suspensions() == 0U, "widths: C2 priced winning");
    auto& wide64 = speculation_floor_guard(up, {.width = 64U, .band = 0U});
    check(wide64.inherited() && wide64.permitted(), "widths: C64 inherits permission from C2");
    unsigned rounds = 0U;
    while (!wide64.suspended() && rounds < 100U) {
        drive(wide64, 64.0, 1.2, 1U);
        ++rounds;
    }
    // own plain x2 (probe within 8 floored rounds each) + 8 floor samples + a 3-round losing streak.
    check(wide64.suspended() && rounds <= 2U * (SpeculationFloorGuard::kProvisionalProbeRounds + 1U) +
                                          SpeculationFloorGuard::kMinFloorSamples + SpeculationFloorGuard::kLossStreak,
          "widths: C2 -> C64 losing floor suspends on own samples, within ~30 rounds");
}

// The served commit counters split full, taped and replayed prefixes.
void test_staged_commit_counters() {
    strix::session::StagedCommitCounters counters;
    counters.count(3U, 3U, false);
    counters.count(1U, 3U, true);
    counters.count(2U, 3U, false);
    counters.count(0U, 3U, false);
    counters.add_replay(std::chrono::microseconds(1500));
    check(counters.full == 1U && counters.taped == 1U && counters.replayed == 1U && counters.rejected == 1U &&
          counters.replay_ns == 1500000U, "commit counters: full / taped / replayed / rejected and replay wall");
    counters.count_resident_tape(2U, 3U);
    counters.count_resident_tape(3U, 3U);
    check(counters.resident_taped == 2U && counters.taped == 2U && counters.full == 2U,
          "commit counters: resident tape publications are counted (taped prefix / full)");
}

// A drafted round whose measured price loses to plain (draft_ms 1000 per round) still drafts under the floor, for a
// named-route policy (legacy, engine table engaged) and for the discovered-route policy (measured) alike; the ids
// stay those of plain decode. STRIX_SERVE_FIXED_COHORT_PLAN=1 restores one row per lane for the named route; with
// engine_binding the switch is unset and the engine's CohortConfig::fixed_cohort_plan decides (Inkling CUDA binds it).
void test_speculation_floor_rounds(unsigned width, LaneCostPolicy policy, bool fixed_plan, bool engine_binding = false) {
    const ScopedEnv limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", std::to_string(width).c_str());
    const ScopedEnv floor("STRIX_SERVE_SPEC_FLOOR", "1");
    const ScopedEnv plan("STRIX_SERVE_FIXED_COHORT_PLAN", engine_binding ? nullptr : fixed_plan ? "1" : "0");
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = width * 4U;
    engine.split_rows = width * 4U;
    engine.draft_round_ms = 1000.0;
    auto config = batch_config(4U);
    config.lane_speculation.max_live = width;
    config.lane_speculation.cost_policy = policy;
    config.lane_speculation.select_by_live = true;
    config.context_draft = true;
    config.adaptive_draft_depth = true;
    config.qualified_schedules.emplace();  // the named engine binding's empty table
    config.fixed_cohort_plan = engine_binding && fixed_plan;
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;
    for (unsigned i = 0U; i < width; ++i) decoder.submit(request(i + 1U, {3U, i, 1U}, 128U));
    decoder.run();
    const auto results = decoder.take_finished();
    const std::string label = std::string("speculation floor ") + (policy == LaneCostPolicy::legacy ? "named" : "discovered") +
        (fixed_plan ? " fixed-plan" : "") + (engine_binding ? " engine" : "") + " C" + std::to_string(width);
    check(results.size() == width, label + ": all lanes finish");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(request(result.id, {3U,
              static_cast<std::uint32_t>(result.id - 1U), 1U}, 128U)), label + ": IDs equal plain");
    std::size_t drafted = 0U;
    for (const auto& rows : engine.group_rows)
        drafted += std::ranges::any_of(rows, [](std::uint32_t r) { return r > 1U; }) ? 1U : 0U;
    std::size_t max_members = 0U;
    for (const auto& rows : engine.group_rows) max_members = std::max(max_members, rows.size());
    if (fixed_plan && policy == LaneCostPolicy::legacy)
        check(drafted == 0U, label + ": the opt-in fixed plan keeps one row per lane");
    else
        check(drafted != 0U && drafted * 2U < engine.group_rows.size(), label +
              ": the floor drafts, then its live guard suspends a losing width (" +
              std::to_string(drafted) + "/" + std::to_string(engine.group_rows.size()) + ", max members " +
              std::to_string(max_members) + ")");
}

// Queued arrivals (more requests than lanes) and ragged lengths still draft under the floor at a
// cheap draft, and the ids equal plain decode. The engine binds the floor through CohortConfig (no switch set).
void test_speculation_floor_queue_ragged(unsigned width, bool queued, bool ragged) {
    const ScopedEnv limit("STRIX_SERVE_LANE_SPEC_MAX_LIVE", std::to_string(width).c_str());
    const ScopedEnv floor("STRIX_SERVE_SPEC_FLOOR", nullptr);
    const ScopedEnv plan("STRIX_SERVE_FIXED_COHORT_PLAN", "0");
    SpecBackend engine(width, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = width * 4U;
    engine.split_rows = width * 4U;
    auto config = batch_config(4U);
    config.lane_speculation.max_live = width;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.select_by_live = true;
    config.context_draft = true;
    config.adaptive_draft_depth = true;
    config.speculation_floor = true;
    CohortDecoder decoder(engine, config);
    decoder.set_fake_clock(0.01);
    engine.measured_decoder = &decoder;
    const unsigned requests = queued ? width * 2U : width;
    const auto make = [&](unsigned i) {
        return request(i + 1U, {3U, i, 1U}, ragged ? 32U + 24U * (i % 5U) : 96U);
    };
    for (unsigned i = 0U; i < requests; ++i) decoder.submit(make(i));
    decoder.run();
    const auto results = decoder.take_finished();
    const std::string label = std::string("speculation floor") + (queued ? " queued" : "") + (ragged ? " ragged" : "") +
        " C" + std::to_string(width);
    check(results.size() == requests, label + ": all requests finish");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(make(static_cast<unsigned>(result.id - 1U))),
              label + ": IDs equal plain");
    std::size_t drafted = 0U;
    for (const auto& rows : engine.group_rows)
        drafted += std::ranges::any_of(rows, [](std::uint32_t r) { return r > 1U; }) ? 1U : 0U;
    check(drafted != 0U, label + ": rounds draft (" + std::to_string(drafted) + "/" +
          std::to_string(engine.group_rows.size()) + ")");
}

// A startup-priced cohort (vocabulary set) whose startup price says plain at the admitted width; queued
// arrivals (prefill rounds) and ragged lengths give rounds without a quote. Without the floor they all stay plain;
// with the floor those no-quote rounds draft, and the ids equal plain decode.
void test_speculation_floor_startup_unquoted(unsigned capacity, bool ragged) {
    const ScopedEnv deterministic("STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS", nullptr);
    const ScopedEnv prompt("STRIX_SERVE_ROUND_CALIBRATION_CONTEXT", "32");
    const ScopedEnv calibration("STRIX_SERVE_ROUND_STARTUP_CALIBRATION", "1");
    const ScopedEnv floor("STRIX_SERVE_SPEC_FLOOR", nullptr);
    const ScopedEnv plan("STRIX_SERVE_FIXED_COHORT_PLAN", "0");
    const auto make = [&](unsigned i) {
        return request(i + 1U, {3U, i, 1U}, ragged ? 8U + 6U * (i % 5U) : 24U);
    };
    std::size_t drafted_by_arm[2] = {0U, 0U};
    for (const bool with_floor : {false, true}) {
        const ScopedLaneLimit limit(capacity);
        SpecBackend engine(capacity, false, false);
        engine.native_drafts = true;
        engine.physical_rows = engine.mixed_rows = 2U * capacity;
        engine.startup_draft_delay = std::chrono::milliseconds(15);  // the startup price says plain
        auto config = batch_config(2U);
        config.deterministic_mixed_rounds = true;
        config.round_calibration_vocabulary = kVocab;
        config.lane_speculation.max_live = capacity;
        config.lane_speculation.cost_policy = LaneCostPolicy::legacy;
        config.speculation_floor = with_floor;
        CohortDecoder decoder(engine, config);
        engine.measured_decoder = &decoder;
        decoder.set_fake_clock(0.001);
        engine.native_rooms.clear();
        engine.group_rows.clear();
        const unsigned requests = capacity * 3U;  // queued: an admission (prefill) in most rounds
        for (unsigned i = 0U; i < requests; ++i) decoder.submit(make(i));
        decoder.run();
        const auto results = decoder.take_finished();
        const std::string label = std::string("speculation floor startup-unquoted") + (ragged ? " ragged" : "") +
            (with_floor ? " floor" : " control") + " C" + std::to_string(capacity);
        check(results.size() == requests, label + ": all requests finish");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(make(static_cast<unsigned>(result.id - 1U))),
                  label + ": IDs equal plain");
        std::size_t drafted = 0U;
        for (const auto& rooms : engine.native_rooms)
            drafted += std::ranges::any_of(rooms, [](std::uint32_t room) { return room != 0U; }) ? 1U : 0U;
        for (const auto& rows : engine.group_rows)
            drafted += std::ranges::any_of(rows, [](std::uint32_t r) { return r > 1U; }) ? 1U : 0U;
        drafted_by_arm[with_floor ? 1 : 0] = drafted;
    }
    const std::string label = std::string("speculation floor startup-unquoted") + (ragged ? " ragged" : "") + " C" +
        std::to_string(capacity);
    check(drafted_by_arm[0] == 0U, label + ": without the floor the plain startup price keeps every round plain (" +
          std::to_string(drafted_by_arm[0]) + ")");
    check(drafted_by_arm[1] != 0U, label + ": with the floor the no-quote rounds draft (" +
          std::to_string(drafted_by_arm[1]) + ")");
}

}  // namespace

// A cold first start must finish the scalar startup table: 4.69-4.78 s measured on a gfx1151 node (2026-12-03)
// fell back under the old 5 s default. Keep at least 4x headroom.
static_assert(strix::serve::kChainCalibrationBudgetMs >= 4U * 4780U);

// The acceptance estimator and the verify path read one table (STRIX_SPEC_ADAPTIVE_TABLE). Negative first: a model
// table {7,2} beside a served round table {7,7} caps the estimator at depth 2 on eight live lanes while verify admits
// 7 (24 logical rows padded to 32 on the 8-row ladder). The declared default keeps that incumbent cap and only
// reports the difference; "verify" plans with the admitted table.
void test_adaptive_table_policy() {
    namespace sp = strix::spec;
    const sp::DraftAcceptance fresh;  // prior rate 0.8 = full width
    {
        auto declared = sp::resolve_adaptive_draft("auto", true, 8, 49152, {7U, 2U});
        check(declared.table_receipt() ==
                  "strix-adaptive-table/v1 source=declared declared=7,2 verify=unbound effective=7,2 "
                  "differs_from_live=none", "an unbound table reports unbound");
        declared.bind_verify_table({7U, 7U}, 7U);
        check(declared.depth(7U, 8U, fresh) == 2U, "declared: C8 estimator capped at the model's 2 under verify 7");
        check(declared.depth(7U, 1U, fresh) == 7U, "declared: C1 keeps 7");
        check(declared.tables_differ_from_live() == 2U && declared.table_receipt() ==
                  "strix-adaptive-table/v1 source=declared declared=7,2 verify=7,7 effective=7,2 differs_from_live=2",
              "declared: the receipt names the mismatch from two live lanes");
        auto verify = sp::resolve_adaptive_draft("auto", true, 8, 49152, {7U, 2U}, "verify");
        verify.bind_verify_table({7U, 7U}, 7U);
        for (const unsigned live : {1U, 8U, 64U})
            check(verify.depth(7U, live, fresh) == 7U, "verify: C" + std::to_string(live) + " plans with verify's 7");
        check(verify.table_receipt() ==
                  "strix-adaptive-table/v1 source=verify declared=7,2 verify=7,7 effective=7,7 differs_from_live=2",
              "verify: the effective table is the admitted one");
    }
    {
        // Partial tables and verify limits: an empty verify table is its cap everywhere; entries past the cap are
        // clamped; the block geometry (block_rows - 1) caps a wider table; room caps the result.
        auto policy = sp::resolve_adaptive_draft("auto", true, 8, 49152, {7U}, "verify");
        policy.bind_verify_table({}, 5U);
        check(policy.verify_by_live == std::vector<std::uint32_t>({5U}) && policy.depth(7U, 64U, fresh) == 5U,
              "empty verify table = its cap at every width");
        policy.bind_verify_table({12U, 9U, 3U}, 10U);
        check(policy.verify_by_live == std::vector<std::uint32_t>({10U, 9U, 3U}), "verify entries clamp to the cap");
        check(policy.depth(20U, 1U, fresh) == 7U, "block geometry caps a wider verify table");
        check(policy.depth(20U, 2U, fresh) == 7U && policy.depth(20U, 8U, fresh) == 3U &&
                  policy.depth(20U, 64U, fresh) == 3U, "the last entry covers every wider width");
        check(policy.depth(2U, 8U, fresh) == 2U && policy.depth(0U, 8U, fresh) == 0U, "room caps the depth");
        check(policy.tables_differ_from_live() == 3U, "declared {7} vs verify {10,9,3} differ from C3");
    }
    {
        // A regime-capped verify table (cap_draft_by_live: widths past the regime draft nothing) is a fallback at
        // C64 under verify, priced in rows; the declared source keeps drafting there.
        std::vector<std::uint32_t> regime{7U, 7U};
        strix::serve::cap_draft_by_live(regime, 4U, 7U);
        auto verify = sp::resolve_adaptive_draft("auto", true, 8, 49152, {7U, 2U}, "verify");
        verify.bind_verify_table(regime, 7U);
        sp::AdaptiveDraftLedger ledger;
        check(verify.depth(7U, 64U, fresh, &ledger) == 0U && ledger.fallbacks == 1U && ledger.fallback_rows == 7U,
              "verify: C64 past the regime falls back to plain and records the declined rows");
        auto declared = sp::resolve_adaptive_draft("auto", true, 8, 49152, {7U, 2U});
        declared.bind_verify_table(regime, 7U);
        check(declared.depth(7U, 64U, fresh) == 2U, "declared: C64 keeps the model's cap");
    }
    {
        // The probe price: at poor acceptance the estimator holds one proposal below a wider cap.
        auto policy = sp::resolve_adaptive_draft("auto", true, 8, 49152, {7U, 7U});
        sp::DraftAcceptance poor;
        for (int i = 0; i < 32; ++i) poor.observe(7U, 0U);
        sp::AdaptiveDraftLedger ledger;
        check(policy.verify_rows(8U, 8U, poor, &ledger) == 2U, "poor acceptance verifies anchor + one probe");
        check(policy.depth(1U, 8U, poor, &ledger) == 1U, "a room of one is not a probe");
        check(ledger.rounds == 2U && ledger.probes == 1U && ledger.trimmed == 1U && ledger.trimmed_rows == 6U,
              "the ledger counts the probe and the trimmed rows");
        check(ledger.line() == "strix-adaptive-ledger/v1 rounds=2 trimmed=1 trimmed_rows=6 probes=1 probe_rows=1 "
                               "fallbacks=0 fallback_rows=0", "ledger line");
    }
    {
        // Overrides: empty and declared are the incumbent; an unknown value is an error on every tier; EXACT and
        // off run no policy, so binding is inert and the receipt says off.
        check(sp::resolve_adaptive_table_source("") == sp::AdaptiveTableSource::declared &&
                  sp::resolve_adaptive_table_source("declared") == sp::AdaptiveTableSource::declared &&
                  sp::resolve_adaptive_table_source("verify") == sp::AdaptiveTableSource::verify,
              "table source values");
        for (const bool fast : {true, false}) {
            bool threw = false;
            try { (void)sp::resolve_adaptive_draft("auto", fast, 8, 49152, {7U, 2U}, "served"); }
            catch (const std::invalid_argument&) { threw = true; }
            check(threw, "an unknown table source is an error");
        }
        auto exact = sp::resolve_adaptive_draft("auto", false, 8, 49152, {7U, 2U}, "verify");
        exact.bind_verify_table({7U, 7U}, 7U);
        check(!exact.enabled() && !exact.verify_bound && exact.depth(7U, 8U, fresh) == 7U &&
                  exact.table_receipt() == "strix-adaptive-table/v1 effective=off", "EXACT: no policy, binding inert");
        auto off = sp::resolve_adaptive_draft("off", true, 8, 49152, {7U, 2U}, "verify");
        off.bind_verify_table({7U, 7U}, 7U);
        check(!off.enabled() && off.depth(7U, 8U, fresh) == 7U, "off: binding inert");
    }
}

// The decoder binds the table its own verify path admits: the round table when lanes verify in rounds, the lane
// speculator's table otherwise; the declared default keeps the incumbent cap. Widths 1, 8 and 64 finish with the
// target-greedy IDs under both sources.
void test_adaptive_table_decoder() {
    {
        auto config = batch_config(4U);
        config.max_draft_by_live = {3U, 3U};
        config.lane_speculation.max_draft_by_live = {2U};
        config.lane_speculation.adaptive_draft = spec::resolve_adaptive_draft("auto", true, 8, 49152, {3U, 1U});
        auto lanes_only = config;
        lanes_only.lane_speculation.batch_verify = false;
        bind_adaptive_verify_table(config);
        bind_adaptive_verify_table(lanes_only);
        check(config.lane_speculation.adaptive_draft.verify_by_live == std::vector<std::uint32_t>({3U, 3U}),
              "rounds bind the round table");
        check(lanes_only.lane_speculation.adaptive_draft.verify_by_live == std::vector<std::uint32_t>({2U}),
              "lanes bind the lane table");
        check(config.lane_speculation.adaptive_draft.max_by_live == std::vector<std::uint32_t>({3U, 1U}),
              "the declared default keeps the model's cap");
    }
    for (const unsigned width : {1U, 8U, 64U}) {
        std::vector<std::vector<std::uint32_t>> ids[2];
        for (const int verify_source : {0, 1}) {
            SpecBackend engine(width, false, false);
            engine.native_drafts = true;
            engine.physical_rows = engine.mixed_rows = 16U;
            engine.split_rows = width * 3U;
            auto config = batch_config(4U);
            config.lane_speculation.verify_pass = MixedVerifyPass::prefer_single;
            config.lane_speculation.cost_policy = LaneCostPolicy::measured;
            config.lane_speculation.round_proposer = true;
            config.lane_speculation.adaptive_draft = spec::resolve_adaptive_draft(
                "auto", true, 8, 49152, {3U, 1U}, verify_source != 0 ? "verify" : "declared");
            CohortDecoder decoder(engine, config);
            decoder.set_fake_clock(0.01);
            engine.measured_decoder = &decoder;
            const auto label = std::string("adaptive table ") + (verify_source != 0 ? "verify" : "declared") + " C" +
                std::to_string(width);
            const auto& bound = decoder.adaptive_draft_policy();
            check(bound.verify_bound && bound.verify_by_live == std::vector<std::uint32_t>({3U}),
                  label + ": the decoder binds its round table");
            check(bound.max_by_live == (verify_source != 0 ? std::vector<std::uint32_t>({3U})
                                                           : std::vector<std::uint32_t>({3U, 1U})),
                  label + ": effective table by source");
            for (unsigned lane = 0U; lane < width; ++lane)
                decoder.submit(request(lane + 1U, {3U, lane % kVocab, 1U}, 48U));
            decoder.run();
            auto results = decoder.take_finished();
            check(results.size() == width, label + ": every request completed");
            std::ranges::sort(results, {}, [](const auto& result) { return result.id; });
            for (const auto& result : results) {
                const auto lane = static_cast<unsigned>(result.id - 1U);
                check(result.error.empty() && result.ids == solo(request(result.id, {3U, lane % kVocab, 1U}, 48U)),
                      label + ": target-greedy output");
                ids[verify_source].push_back(result.ids);
            }
            const auto& ledger = decoder.adaptive_draft_ledger();
            check(ledger.trimmed_rows <= ledger.rounds * 3U && ledger.probes <= ledger.rounds,
                  label + ": ledger bounded by its rounds");
            engine.measured_decoder = nullptr;
        }
        check(ids[0] == ids[1], "adaptive table C" + std::to_string(width) + ": same IDs under both sources");
    }
}

void test_adaptive_draft_rounds() {
    const ScopedEnv floor_off("STRIX_SERVE_SPEC_FLOOR", "0");
    const ScopedEnv fixed_plan("STRIX_SERVE_FIXED_COHORT_PLAN", "1");
    test_round_proposer(8U, false, false, true);
    test_round_proposer(8U, true, false, true);

    const ScopedLaneLimit limit(8U);
    const ScopedEnv calibration("STRIX_SERVE_ROUND_STARTUP_CALIBRATION", "1");
    const ScopedEnv prompt("STRIX_SERVE_ROUND_CALIBRATION_CONTEXT", "32");
    SpecBackend engine(8U, false, false);
    engine.native_drafts = true;
    engine.physical_rows = engine.mixed_rows = 16U;
    auto config = batch_config(2U);
    config.deterministic_mixed_rounds = true;
    config.round_calibration_vocabulary = kVocab;
    config.lane_speculation.max_live = 8U;
    config.lane_speculation.round_proposer = true;
    config.lane_speculation.cost_policy = LaneCostPolicy::measured;
    config.lane_speculation.adaptive_draft = spec::resolve_adaptive_draft("auto", true, 8, 49152, {7U, 0U});
    CohortDecoder decoder(engine, config);
    check(std::ranges::any_of(engine.native_rooms, [](const auto& rooms) {
              return rooms.size() == 8U && std::ranges::all_of(rooms, [](auto room) { return room == 1U; });
          }), "C8 calibration measures its requested K1 even when live adaptive depth is zero");
}

void test_chain_forwards_price_verify_and_defer_draft() {
    struct SpyChain final : spec::ChainDrafter {
        bool defer = false;
        unsigned defer_calls = 0;
        unsigned price_calls = 0;
        unsigned draft_calls = 0;
        std::uint64_t last_context = 0;
        double last_draft_ms = 0.0;

        bool defer_draft() noexcept override {
            ++defer_calls;
            return defer;
        }
        void price_verify(const spec::Arbiter&, std::uint64_t context, strix::spec::ChainPrice price) override {
            ++price_calls;
            last_context = context;
            last_draft_ms = price.draft_ms;
        }
        void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override {
            ++draft_calls;
            out.assign(k, 1U);
        }
        void accept(std::span<const std::uint32_t>) override {}
    };

    class SpyBackend final : public SpecBackend {
    public:
        SpyChain spy;
        SpyBackend() : SpecBackend(1U, true, false) {}
        spec::ChainDrafter* lane_chain_drafter(std::uint32_t, std::uint32_t, std::uint64_t) override { return &spy; }
        std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t, std::uint32_t, std::uint64_t) override { return {}; }
        void tune_lane_speculation(spec::BlockConfig& c) const override {
            SpecBackend::tune_lane_speculation(c);
            c.copy = false;
            c.chain_max_k = 3U;
            c.chain_seed_flush_ms = 1.25;
        }
    };

    SpyBackend backend;
    const std::vector<std::uint32_t> prompt{1U, 2U, 3U, 4U, 5U};
    backend.prefill(0U, prompt, true);
    const auto first = next_id(prompt);
    std::vector<std::uint32_t> stream = prompt;
    stream.push_back(first);

    CohortConfig::LaneSpeculation cfg;
    cfg.enabled = true;
    cfg.max_rows = kRows;
    LaneSpeculator spec(backend, 0U, cfg, kRows);
    spec.start(first, stream);

    // 1. When defer_draft() is false, LaneSpeculator::Chain forwards both defer_draft() and price_verify().
    std::vector<std::uint32_t> emitted;
    const auto active = spec.step(emitted, {.remaining = 16U, .max_rows = kRows, .context = prompt.size()});
    check(backend.spy.defer_calls >= 1U && backend.spy.price_calls == 1U && backend.spy.draft_calls == 1U,
          "LaneSpeculator::Chain forwards defer_draft() and price_verify() to inner ChainDrafter");
    check(backend.spy.last_context == prompt.size() && backend.spy.last_draft_ms > 0.0 && active.proposed > 0U,
          "LaneSpeculator::Chain preserves context and draft_ms in price_verify()");

    // 2. When defer_draft() returns true, BlockDrafter skips drafting and emits a serial pass.
    backend.spy.defer = true;
    const auto prev_drafts = backend.spy.draft_calls;
    const auto prev_prices = backend.spy.price_calls;
    const auto deferred = spec.step(emitted, {.remaining = 16U, .max_rows = kRows, .context = prompt.size() + active.emitted});
    check(deferred.proposed == 0U && backend.spy.draft_calls == prev_drafts && backend.spy.price_calls == prev_prices,
          "LaneSpeculator::Chain forwards defer_draft()==true to skip drafting");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--adaptive-draft") {
        test_adaptive_draft_rounds();
        return failures != 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--adaptive-table") {
        test_adaptive_table_policy();
        test_adaptive_table_decoder();
        return failures != 0;
    }
    test_chain_forwards_price_verify_and_defer_draft();
    test_dual_sam_lanes();
    test_speculation_floor_resolver();
    test_speculation_floor_keeps_probe();
    test_speculation_floor_guard();
    test_speculation_floor_guard_traffic();
    test_speculation_floor_guard_widths();
    test_staged_commit_counters();
    for (const unsigned capacity : {8U, 32U})
        for (const bool ragged : {false, true}) test_speculation_floor_startup_unquoted(capacity, ragged);
    for (const unsigned width : {4U, 8U})
        for (const bool queued : {false, true})
            for (const bool ragged : {false, true}) test_speculation_floor_queue_ragged(width, queued, ragged);
    for (const unsigned width : {2U, 8U, 32U})
        for (const auto policy : {LaneCostPolicy::legacy, LaneCostPolicy::measured})
            test_speculation_floor_rounds(width, policy, false);
    test_speculation_floor_rounds(8U, LaneCostPolicy::legacy, true);
    // Engine binding with the switch unset: the CUDA binding (fixed plan) keeps one row per lane at C8/C32, the HIP
    // binding (no plan) drafts at the floor.
    for (const unsigned width : {8U, 32U}) {
        test_speculation_floor_rounds(width, LaneCostPolicy::legacy, true, true);
        test_speculation_floor_rounds(width, LaneCostPolicy::legacy, false, true);
    }
    // The fixtures below price the incumbent policies themselves: they run with the price free to choose plain and
    // with the engine's fixed plan honoured, i.e. the two rollback switches of the new defaults.
    const ScopedEnv floor_off("STRIX_SERVE_SPEC_FLOOR", "0");
    const ScopedEnv fixed_plan("STRIX_SERVE_FIXED_COHORT_PLAN", "1");
    check(!cheap_mixed_verify(strix::profile::Name::standard), "EXACT keeps incumbent mixed verification");
    // The fused history repair is data movement only: every tier, default on from two configured lanes, off at one,
    // implied by the cheap candidate.
    for (const auto tier : {strix::profile::Name::standard, strix::profile::Name::fast, strix::profile::Name::turbo}) {
        check(!fused_history_repair(tier), "fused history repair is off at one configured lane");
        check(!fused_history_repair(tier, 1U), "fused history repair is off at one configured lane");
        for (const unsigned lanes : {2U, 8U, 64U}) {
            const auto repair = resolve_fused_history_repair(tier, lanes);
            check(repair.on && std::string_view(repair.origin) == "default",
                  "fused history repair defaults on from two configured lanes");
        }
        {
            const ScopedEnv on("STRIX_SERVE_FUSED_HISTORY_REPAIR", "1");
            check(fused_history_repair(tier) && fused_history_repair(tier, 64U),
                  "fused history repair binds in every tier");
            check(std::string_view(resolve_fused_history_repair(tier, 1U).origin) == "explicit", "explicit origin");
        }
        {
            const ScopedEnv off("STRIX_SERVE_FUSED_HISTORY_REPAIR", "0");
            check(!fused_history_repair(tier, 64U), "explicit 0 turns the lane default off");
        }
        {
            const ScopedEnv malformed("STRIX_SERVE_FUSED_HISTORY_REPAIR", "yes");
            check(!fused_history_repair(tier) && !fused_history_repair(tier, 8U),
                  "fused history repair takes the exact flag only");
        }
        const ScopedEnv cheap("STRIX_SERVE_CHEAP_MIXED_VERIFY", "1");
        check(fused_history_repair(tier) == cheap_mixed_verify(tier), "the cheap candidate implies the fused repair");
    }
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
    test_image_prefix_speculates();
    test_grouped_linear_arms();
    test_joint_round(4U);
    test_joint_round(5U);
    test_joint_round(8U, 64U, true);
    test_ragged_tap_batches();
    test_native_tail();
    test_resident_single_lane();
    test_resident_single_lane(LaneCostPolicy::exact);
    test_resident_single_lane(LaneCostPolicy::off);
    for (const auto policy : {LaneCostPolicy::exact, LaneCostPolicy::unqualified, LaneCostPolicy::off,
                              LaneCostPolicy::measured})
        test_singleton_bypasses_lane_cost_gate(policy);
    test_native_budget(8U, false);
    test_native_budget(16U, false);
    test_native_budget(8U, true);
    test_native_budget(8U, false, MixedVerifyPass::prefer_single);
    test_native_budget(32U, false, MixedVerifyPass::prefer_single);
    test_native_budget(64U, false, MixedVerifyPass::prefer_single);
    test_native_budget(32U, false);
    test_native_budget(64U, false, MixedVerifyPass::prefer_single, true);
    test_live_verify_budget();
    test_opt_in_serving_bindings();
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
    for (const auto width : {1U, 2U, 8U, 32U, 64U}) test_qualified_schedule(width);
    test_cached_depth_and_paid_proposal();
    test_lane_cost_gate(32U, 64U, 0U, 0U, 1.0, false, LaneCostPolicy::unqualified);
    test_measured_round_prices();
    test_round_proposer(8U, false);
    test_round_proposer(8U, false, true);
    test_adaptive_draft_rounds();
    test_round_proposer(64U, false);
    test_round_proposer(64U, true);
    test_round_proposer_persistent_width_limit();
    test_round_work_quotes();
    test_calibrated_verify_quotes();
    test_wide_verify_prices();
    test_wide_split_price();
    test_resident_wide_round();
    test_recorded_round_work_prices();
    test_calibrated_cohort_depth();
    test_startup_round_prices();
    test_startup_work_price_cache();
    test_lazy_startup_work_prices();
    test_lazy_lane_prepare_failure();
    test_lazy_idle_release();
    test_round_proposer_deterministic(8U);
    test_round_proposer_deterministic(64U);
    test_round_proposer_admission(32U, false);
    test_round_proposer_admission(64U, true);
    test_round_proposer_admission(32U, false, true);
    test_round_proposer_admission(64U, true, true);
    test_round_proposer_admission(32U, false, true, true);
    test_round_proposer_admission(32U, false, false, true);
    test_round_proposer_survivor();
    test_resolved_resident_singleton();
    test_resident_escape_policy();
    test_resident_runtime_refusal_backoff();
    test_joint_failure();
    test_failure_requeue();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort lane speculation: PASS\n";
    return 0;
}
