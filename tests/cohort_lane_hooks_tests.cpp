// Host-only tests for the optional CohortBackend hooks of the shared multi-request decoder
// (strix/serve/cohort_decode.hpp): device drafts, retained prefixes (restore / capture), grouped prompts and the
// per-lane selection transaction. Invariant: every request's ids equal its solo run (with the selection policy applied
// row by row), whatever the hooks propose, restore or group; the backend's committed context is the request's.
#include "strix/device/gate.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/constraint_selection.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/spec/verify/mtp_selection_transaction.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
// POSIX test controls, backed by the MSVC process environment on host builds.
#ifdef _WIN32
inline int setenv(const char* name, const char* value, int) { return _putenv_s(name, value); }  // callers overwrite
inline int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif

using namespace strix::serve;

namespace {

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

constexpr std::uint32_t kVocab = 29;

std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const std::uint32_t parity = static_cast<std::uint32_t>(ctx.size() % 2U);  // position enters: a wrong commit shows
    return (a * 7U + 3U + parity * (a % 3U)) % kVocab;
}

// The solo run, with an optional forced output (index -> token) applied as a selection policy would.
std::vector<std::uint32_t> solo(const CohortRequest& r, const std::map<std::size_t, std::uint32_t>& forced = {}) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        std::uint32_t t = next_id(ctx);
        if (const auto it = forced.find(out.size()); it != forced.end()) t = it->second;
        out.push_back(t);
        ctx.push_back(t);
        if (std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end()) break;
    }
    return out;
}

class HookBackend final : public CohortBackend {
public:
    HookBackend(std::uint32_t lanes, std::uint32_t rows)
        : lanes_(lanes), rows_(rows), ctx_(lanes), decoded_(lanes, false), logits_(kVocab) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_batch_verify_rows() const override { return batch_rows; }
    std::uint32_t max_positions() const override {
        if (reject_shape) throw std::invalid_argument("calibration geometry refused");
        return 4096;
    }
    std::vector<strix::spec::ChainArm> lane_chain_arms(std::uint32_t, std::uint32_t, std::uint64_t) override {
        if (reject_chain_arms) throw std::invalid_argument("calibration drafter configuration refused");
        return chain_arms;
    }
    std::vector<strix::spec::ChainArm> chain_arms;
    double* verify_clock = nullptr;
    std::span<const double> verify_prices{};
    std::array<unsigned, 2> cold_verify_visits{};
    double prefill_wall = 0.0;
    bool capture_cold_verify = false;
    std::function<double(std::size_t, double)> verify_price_sample;
    unsigned retired_lanes = 0U, discarded_windows = 0U;
    bool reject_shape = false;
    bool reject_verify = false;
    bool reject_chain_arms = false;
    bool supports_decode_overlap() const override { return record_advance; }
    void with_decode_overlap(DecodeOverlap& overlap, const std::function<void()>& forward) override {
        check(!overlap.advances_greedy() || !compact_active_, "decode advance needs incumbent weights");
        advance.push_back(overlap.advances_greedy());
        forward();
        overlap.prepare_next();
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        if (verify_clock) *verify_clock += prefill_wall;
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
        decoded_.at(lane) = false;
        prompt_rows += tokens.size();
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "verify with an open window");
        if (verify_clock) {
            auto ms = tokens.size() <= verify_prices.size() ? verify_prices[tokens.size() - 1U]
                : 33.8 + 7.5 * static_cast<double>(tokens.size() - 1U);
            if (verify_price_sample) ms = verify_price_sample(tokens.size(), ms);
            if (capture_cold_verify && tokens.size() <= cold_verify_visits.size()) {
                const auto visit = cold_verify_visits[tokens.size() - 1U]++;
                if (visit == 0U) {
                    const strix::exec::GraphRecording capture;
                    ms = 0.25;
                } else if (visit <= 2U) {
                    ms = tokens.size() == 1U ? 32.0 : 46.0;
                }
            }
            *verify_clock += ms;
        }
        verify_shapes.emplace_back();
        std::size_t base = 0;
        for (const auto& g : groups) {
            verify_shapes.back().push_back(g.rows);
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            final_[g.lane] = top[base + g.rows - 1U];
            if (const auto it = selections_.find(g.lane); it != selections_.end()) select_in_pass(*it->second, g, tokens, top, base);
            base += g.rows;
        }
        ++forwards;
        if (reject_verify) throw std::logic_error("calibration verify failed after opening a window");
    }
    void discard_verify() override {
        if (window_.empty()) throw std::logic_error("there is no verify to discard");
        window_.clear();
        ++discarded_windows;
    }
    bool supports_final_logits() const override { return true; }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        std::fill(logits_.begin(), logits_.end(), 0.0F);
        logits_.at(final_.at(lane)) = 1.0F;
        ++logit_reads;
        return logits_;
    }
    // In-pass selection (in_pass): the backend runs the lane's selection inside its verify, as the HIP cohort backend
    // does through the window verifier (walk_mtp_selection over the drafts, the request's stop ids as the window's
    // terminal ids): reset, expect the drafts, select row by row on the row's scores, a draft row only after the draft
    // before it was selected, never a row after a selected stop id; a refusal decides no row. Sealed and published
    // after the commit.
    bool bind_selection(std::uint32_t lane, std::uint64_t, const std::shared_ptr<strix::MtpSelectionTransaction>& s,
                        std::span<const std::uint32_t> stop) override {
        if (!in_pass) return false;
        check(!decoded_.at(lane) && s != nullptr, "bind_selection at admission, with the selection");
        selections_[lane] = s;
        stops_[lane].assign(stop.begin(), stop.end());
        ++bound_selections;
        return true;
    }
    PassSelection pass_selection(std::uint32_t lane) override { return passes_.at(lane); }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size(); ++g) {
            if (const auto it = selections_.find(window_[g].first); it != selections_.end()) {
                const auto lane = window_[g].first;
                const auto& pass = passes_.at(lane);
                check(accept[g] == std::max<std::uint32_t>(1U, pass.rows), "a pass-selected lane keeps its decided rows");
                // The HIP engine's finish (HipMtpGreedyRuntime::finish_cycle): a window whose selection failed keeps
                // the lane's old pending row; otherwise the pending row predicts the last kept id. The HIP cohort
                // backend's publish requires the pending row to predict the kept selection's last id.
                if (pass.rows != 0U) {
                    const auto last = selected_.at(lane).back();
                    const auto pending = pass.refusal.empty() ? last : window_[g].second.front();
                    if (pending != last)
                        throw std::logic_error("cohort backend: the published pending row differs from the kept selection");
                }
                auto& c = ctx_.at(lane);
                c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + pass.rows);
                decoded_.at(lane) = true;
                if (auto receipt = it->second->seal()) receipt->publish();  // after the rows are committed
                continue;
            }
            check(accept[g] >= 1 && accept[g] <= window_[g].second.size(), "keep out of range");
            partial_commits += accept[g] < window_[g].second.size() ? 1U : 0U;
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
            decoded_.at(window_[g].first) = true;
        }
        window_.clear();
    }
    void release(std::uint32_t lane) override {
        ++retired_lanes;
        ctx_.at(lane).clear();
        decoded_.at(lane) = false;
        selections_.erase(lane);
        stops_.erase(lane);
        selected_.erase(lane);
        passes_.erase(lane);
    }
    void select_in_pass(strix::MtpSelectionTransaction& s, const CohortGroup& g, std::span<const std::uint32_t> tokens,
                        std::span<std::uint32_t> top, std::size_t base) {
        auto& pass = passes_[g.lane];
        pass = {};
        const auto drafts = tokens.subspan(base + 1U, g.rows - 1U);
        s.reset();
        s.expect(drafts);
        std::vector<std::uint32_t> c = ctx_.at(g.lane);
        std::vector<float> scores(kVocab);
        // ignore_stop: the window's terminal ids before the fix (the HIP cohort request's eos was empty).
        const auto& stop = ignore_stop ? std::vector<std::uint32_t>{} : stops_[g.lane];
        const auto plan = strix::walk_mtp_selection(drafts, g.rows, g.rows, stop, [&](std::size_t row) {
            c.push_back(tokens[base + row]);
            std::fill(scores.begin(), scores.end(), 0.0F);
            scores.at(next_id(c)) = 1.0F;
            return s.select(scores);
        });
        std::copy(plan.selected_ids.begin(), plan.selected_ids.end(), top.begin() + static_cast<std::ptrdiff_t>(base));
        pass.rows = static_cast<std::uint32_t>(plan.decided_rows);
        if (plan.selection_failure) pass.refusal = *plan.selection_failure;
        if (plan.stop == strix::MtpSelectionStop::eos && plan.decided_rows < g.rows) ++stops_inside_window;
        selected_[g.lane] = plan.selected_ids;
        if (pass.rows == 0U) s.discard();
    }

    // Device drafts: the true continuation of the lane's committed context, with row `wrong` corrupted.
    bool device_drafts() const override { return drafts_on; }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        tokens.clear();
        probability.clear();
        ++proposals;
        if (!decoded_.at(lane)) return;  // like a device drafter: no proposal before the lane's first verify
        // the pending token is the last verified output: the target's choice after the committed context
        std::vector<std::uint32_t> c = ctx_.at(lane);
        c.push_back(next_id(c));
        for (std::uint32_t r = 0; r < std::min(room, 4U); ++r) {
            const std::uint32_t truth = next_id(c);
            tokens.push_back(r == wrong ? (truth + 1U) % kVocab : truth);
            probability.push_back(0.9);
            c.push_back(truth);
        }
    }

    const char* request_weight_route(std::uint32_t, std::uint64_t positions) override {
        if (!track_weight_routes) return nullptr;
        request_extents.push_back(positions);
        return positions >= 916U && positions <= 2141U ? "compact" : "incumbent";
    }

    bool live_decode_weight_routes() const override { return live_weights; }
    bool incumbent_decode_weight_route() const override { return !compact_active_; }
    bool supports_decode_independent_prompt_kv() const override { return stable_prompt_kv; }
    const char* request_weight_route_scoped(std::uint32_t lane, const CohortPrefillScope& scope) override {
        if (!live_weights) return CohortBackend::request_weight_route_scoped(lane, scope);
        check(scope.final, "live weight routes are selected at decode");
        compact_active_ = compact_singleton && scope.live_lanes == 1U;
        return compact_active_ ? "compact" : "incumbent";
    }

    std::uint64_t restore(std::uint32_t lane, std::span<const std::uint32_t> prompt) override {
        if (cache_budget != 0U) return 0U;
        if (track_weight_routes) check(request_extents.size() == ++restores, "route selected before prefix restore");
        std::size_t best = 0;
        const std::vector<std::uint32_t>* from = nullptr;
        for (const auto& kept : retained) {
            std::size_t n = 0;
            while (n < kept.size() && n + 1U < prompt.size() && kept[n] == prompt[n]) ++n;
            if (n > best) best = n, from = &kept;
        }
        if (from == nullptr) return 0;
        ctx_.at(lane).assign(from->begin(), from->begin() + static_cast<std::ptrdiff_t>(best));
        decoded_.at(lane) = false;
        return best;
    }
    void capture(std::uint32_t lane, std::span<const std::uint32_t> committed) override {
        if (cache_budget != 0U) return;
        const auto& c = ctx_.at(lane);
        check(committed.size() <= c.size() && std::equal(committed.begin(), committed.end(), c.begin()),
              "captured tokens are the lane's committed context");
        retained.emplace_back(committed.begin(), committed.end());
    }

    struct PagedSnapshot final : CohortPrefixImage {
        explicit PagedSnapshot(const std::vector<std::uint32_t>& ids) : tokens(ids) {}
        std::vector<std::uint32_t> tokens;
    };
    unsigned paged_kv_block_rows() const override { return cache_budget == 0U ? 0U : 16U; }
    bool decode_rows_reusable() const override { return decode_rows; }
    std::uint64_t lane_restore_alignment() const override { return restore_rows; }
    std::uint64_t paged_prefix_budget() const override { return cache_budget; }
    std::uint64_t lane_prefix_bytes(std::uint32_t lane, std::uint64_t rows) override {
        return ctx_.at(lane).size() == rows ? rows * sizeof(std::uint32_t) : 0U;
    }
    std::unique_ptr<const CohortPrefixImage> capture_lane_prefix(std::uint32_t lane, std::uint64_t rows) override {
        check(ctx_.at(lane).size() == rows, "paged capture after the complete prefix commits");
        ++prefix_captures;
        return std::make_unique<PagedSnapshot>(ctx_.at(lane));
    }
    bool restore_lane_prefix(std::uint32_t lane, std::uint64_t rows, const CohortPrefixImage& image) override {
        const auto& saved = dynamic_cast<const PagedSnapshot&>(image);
        check(saved.tokens.size() == rows, "paged restore uses the published frontier");
        if (reject_prefix_restore) return false;
        restored_lanes.push_back(lane);
        ctx_.at(lane) = saved.tokens;
        return true;
    }

    PrefillGroupCapacity prompt_group_capacity() const override {
        PrefillGroupCapacity capacity;
        capacity.members = group_members;
        return capacity;
    }
    void prefill_group(std::span<const CohortPrompt> members) override {
        check(members.size() >= 2, "a group pass has company");
        group_sizes.push_back(members.size());
        for (const auto& m : members) {
            check(m.first, "group members start their prompt");
            ctx_.at(m.lane).clear();
            decoded_.at(m.lane) = false;
            ctx_[m.lane].insert(ctx_[m.lane].end(), m.tokens.begin(), m.tokens.end());
            prompt_rows += m.tokens.size();
        }
    }

    std::uint64_t cache_budget = 0U;
    bool decode_rows = false;  // decode-written rows certified equal to prefill-written rows
    std::uint64_t restore_rows = 1U;
    unsigned prefix_captures = 0U;
    bool reject_prefix_restore = false;
    bool live_weights = false, stable_prompt_kv = false;
    bool compact_singleton = true;
    std::vector<std::uint32_t> restored_lanes;
    bool drafts_on = false, track_weight_routes = false, in_pass = false;
    bool record_advance = false;
    std::vector<bool> advance;
    unsigned bound_selections = 0;
    bool ignore_stop = false;          // the in-pass walk without the request's stop ids (the pre-fix HIP window)
    unsigned stops_inside_window = 0;  // windows whose selection ended on a stop id before their last row
    std::map<std::uint32_t, std::shared_ptr<strix::MtpSelectionTransaction>> selections_;
    std::map<std::uint32_t, std::vector<std::uint32_t>> stops_, selected_;
    std::map<std::uint32_t, PassSelection> passes_;
    std::size_t restores = 0;
    std::vector<std::uint64_t> request_extents;
    std::uint32_t batch_rows = 0;
    std::uint32_t wrong = 2;
    std::uint64_t group_members = 1;
    std::vector<std::vector<std::uint32_t>> retained;
    std::vector<std::size_t> group_sizes;
    std::vector<std::vector<std::uint32_t>> verify_shapes;
    std::size_t partial_commits = 0;
    std::uint64_t forwards = 0, prompt_rows = 0, proposals = 0, logit_reads = 0;

private:
    std::uint32_t lanes_, rows_;
    bool compact_active_ = false;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<bool> decoded_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
    std::map<std::uint32_t, std::uint32_t> final_;
    std::vector<float> logits_;
};

class CalibratedChain final : public strix::spec::ChainDrafter {
public:
    explicit CalibratedChain(std::span<const std::uint32_t> stream, double* clock = nullptr, double wall = 0.0,
                             std::uint32_t hits = std::numeric_limits<std::uint32_t>::max())
        : clock_(clock), wall_(wall), hits_(hits) {
        // GCC 15 -Wnonnull: an empty span ranges a null pointer into memcpy; copy only when non-empty.
        if (!stream.empty()) stream_.assign(stream.begin(), stream.end());
    }

    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        check(prefix.empty(), "calibrated draft is priced from the anchor");
        if (clock_) *clock_ += k != 0U && k <= prices.size() ? prices[k - 1U] : wall_;
        if (offers) offers->emplace_back(stream_.size(), k);
        auto candidate = stream_;
        for (std::uint32_t i = 0; i < k; ++i) {
            out.push_back((next_id(candidate) + static_cast<unsigned>(i >= hits_)) % kVocab);
            candidate.push_back(out.back());
        }
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        stream_.insert(stream_.end(), emitted.begin(), emitted.end());
    }

    std::span<const double> prices;
    std::vector<std::pair<std::size_t, std::uint32_t>>* offers = nullptr;

private:
    std::vector<std::uint32_t> stream_;
    double* clock_;
    double wall_;
    std::uint32_t hits_;
};

void test_chain_startup_calibration() {
    constexpr std::array verify{26.3, 37.3, 45.7, 54.0, 62.9, 69.5, 77.4, 109.2};
    constexpr std::array<std::uint32_t, 4> prompt{1U, 5U, 3U, 2U};
    constexpr std::array model_prior{0.12, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
    double clock = 0.0;
    HookBackend backend(1U, 8U);
    backend.verify_clock = &clock;
    backend.verify_prices = verify;
    backend.capture_cold_verify = true;
    backend.prefill_wall = 2500.0;
    // A recapture and one outlier on the warm two-row samples (used by the independent startup below,
    // after the cold-capture visits of the first calibration are spent); the median keeps the published price.
    unsigned row_two_visits = 0U;
    const auto warm_row_two = [&](double outlier) {
        row_two_visits = 0U;
        backend.verify_price_sample = [&, outlier](std::size_t rows, double price) {
            if (rows != 2U) return price;
            switch (++row_two_visits) {
            case 2U: {
                strix::exec::GraphRecording capture;
                return 125.0;
            }
            case 1U:
            case 3U:
            case 4U: return 60.0;
            case 6U: return outlier;
            default: return price;
            }
        };
    };
    CalibratedChain synthetic({}, &clock, 9.2, 0U);
    backend.chain_arms = {{&synthetic, "model"}, {nullptr, "lookup"}};
    backend.chain_arms.front().position_prior = model_prior;
    CohortConfig config;
    config.prompt_slice = 64U;
    config.lane_speculation.enabled = true;
    config.lane_speculation.arm_selector.clock_ms = [&] { return clock; };
    config.lane_speculation.startup_depth_calibration =
        lane_depth_calibration(65536U, "host-fixture", strix::device::Visible{}, {}, "test");

    auto explicit_table = config;
    std::istringstream input("strix-lane-depth-cost/v1\nverify 1 11.0\n");
    explicit_table.lane_speculation.depth_costs = read_lane_depth_costs(input);
    CohortDecoder table_decoder(backend, explicit_table);
    auto exact = config;
    exact.exact_schedule = true;
    CohortDecoder exact_decoder(backend, exact);
    check(backend.verify_shapes.empty() && backend.retired_lanes == 0U, "explicit table and EXACT bypass startup work");

    auto failure_config = config.lane_speculation;
    {
        HookBackend failing(1U, 8U);
        failing.verify_clock = &clock;
        failing.verify_prices = verify;
        failing.reject_shape = true;
        calibrate_lane_depth(failing, failure_config, 8U, 64U);
        check(!failure_config.startup_depth_costs && failing.retired_lanes == 0U,
              "an error before the trial falls back without retiring a nonexistent slot");
        failing.reject_shape = false;
        failing.reject_chain_arms = true;
        calibrate_lane_depth(failing, failure_config, 8U, 64U);
        check(!failure_config.startup_depth_costs && failing.retired_lanes == 1U &&
              failing.discarded_windows == 0U, "invalid draft configuration falls back without discarding a closed window");
        failing.reject_chain_arms = false;
        failing.reject_verify = true;
        calibrate_lane_depth(failing, failure_config, 8U, 64U);
        check(!failure_config.startup_depth_costs && failing.retired_lanes == 2U &&
              failing.discarded_windows == 1U, "an interrupted verify is discarded before retiring the startup lane");
    }

    auto& lane_config = config.lane_speculation;
    const auto start = clock;
    calibrate_lane_depth(backend, lane_config, 8U, 64U);
    check(lane_config.startup_depth_costs != nullptr && backend.retired_lanes == 1U,
          "measured verify and draft curves are published after retiring the startup lane");
    check(clock - start > 5000.0 && clock - start < 8000.0,
          "the default budget admits the full calibration beyond the old deadline");
    for (std::uint32_t rows = 1U; rows <= 8U; ++rows)
        check(std::ranges::count(backend.verify_shapes, std::vector<std::uint32_t>{rows}) >= 5,
              "every physical verify width is sampled");
    if (!lane_config.startup_depth_costs) return;

    CalibratedChain model(prompt, &clock, 90.0, 0U);
    backend.chain_arms.front().chain = &model;
    backend.prefill(0U, std::span(prompt).first(3U), true);
    LaneSpeculator lane(backend, 0U, lane_config, 8U, nullptr, true);
    lane.start(prompt.back(), prompt);
    const auto* selector = lane.selector();
    check(selector && selector->size() == 3U && selector->stats(selector->base()).name == "plain",
          "plain has its own arm and statistics");
    if (!selector) return;
    check(selector->drafter(0U).chain_cost_ms(7U) == 9.0 &&
          selector->drafter(0U).arbiter().seeded_verify_ms(1U, 0U) == 26.0 &&
          selector->drafter(0U).arbiter().seeded_verify_ms(2U, 0U) == 38.0 &&
          selector->drafter(0U).arbiter().seeded_verify_ms(8U, 0U) == 110.0 &&
          selector->drafter(0U).arbiter().survival(strix::spec::Source::model, 0U, 1U) == model_prior.front(),
          "discard capture and cold replays before pricing widths 1/2 or learning request acceptance");
    strix::spec::StepParams params;
    params.context = 3U;
    params.remaining = params.max_rows = 8U;
    std::vector<std::uint32_t> ids;
    const auto step = lane.step(ids, params);
    check(step.rows == 1U && step.proposed == 0U && selector->stats(selector->base()).passes == 1U,
          "K0 wins over an unprofitable proposal");
    CohortRequest plain;
    plain.prompt.assign(prompt.begin(), prompt.end());
    plain.max_tokens = 1U;
    check(ids == solo(plain), "startup work does not change the first served target ID");

    backend.release(0U);
    const auto releases = backend.retired_lanes;
    auto other_cold = lane_config;
    other_cold.startup_depth_costs.reset();
    backend.chain_arms.front().chain = &synthetic;
    warm_row_two(0.1);
    calibrate_lane_depth(backend, other_cold, 8U, 64U);
    backend.verify_price_sample = {};
    check(backend.retired_lanes == releases + 1U && other_cold.startup_depth_costs,
          "an independent startup publishes after retiring its synthetic lane");
    if (!other_cold.startup_depth_costs) return;

    CohortDecoder fresh(backend, config);
    check(backend.retired_lanes == releases + 2U, "the serving constructor runs and retires the trial before admission");

    constexpr std::array strong_prior{0.95, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8};
    plain.max_tokens = 24U;
    const auto replay = [&](const CohortConfig::LaneSpeculation& prices) {
        CalibratedChain correct(prompt);
        backend.chain_arms.front().chain = &correct;
        backend.chain_arms.front().position_prior = strong_prior;
        backend.prefill(0U, std::span(prompt).first(3U), true);
        LaneSpeculator drafted(backend, 0U, prices, 8U, nullptr, true);
        drafted.start(prompt.back(), prompt);
        std::array<double, 8> curve{};
        for (std::uint32_t rows = 1U; rows <= 8U; ++rows)
            curve[rows - 1U] = drafted.drafter().arbiter().seeded_verify_ms(rows, 0U);
        ids.clear();
        std::uint32_t accepted = 0U;
        std::vector<std::array<std::uint32_t, 3>> trace;
        while (ids.size() < plain.max_tokens) {
            params.context = 3U + ids.size();
            params.remaining = static_cast<std::uint32_t>(plain.max_tokens - ids.size());
            const auto pass = drafted.step(ids, params);
            accepted += pass.accepted;
            trace.push_back({pass.rows, pass.proposed, pass.accepted});
        }
        check(accepted > 0U && ids == solo(plain),
              "changing the preferred greedy arm preserves the complete target continuation");
        backend.release(0U);
        return std::pair{curve, trace};
    };
    check(replay(lane_config) == replay(other_cold), "cold outliers preserve the table and request trace");
}

// The cost-table directory of the test process ("" clears it).
void set_cost_table_dir(const char* value) {
#ifdef _WIN32
    _putenv_s("STRIX_COST_TABLE_DIR", value);
#else
    if (*value) setenv("STRIX_COST_TABLE_DIR", value, 1);
    else unsetenv("STRIX_COST_TABLE_DIR");
#endif
}

// A stall during the startup verify stage (widths 7 and 8 far above width 6, width 7 above width 8) contradicts the
// verify curve: the stage is measured again and each width keeps its cheaper median. Only a curve that no longer
// contradicts itself goes to the cost-table cache, which every later start with the same key reuses.
void test_chain_startup_verify_stall() {
    constexpr std::array verify{26.3, 37.3, 45.7, 54.0, 62.9, 69.5, 77.4, 109.2};
    const auto directory = std::filesystem::temp_directory_path() / ("strix-verify-stall-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    set_cost_table_dir(directory.string().c_str());
    strix::device::Visible device;
    device.pci = "0000:c5:00.0";
    device.arch = "host";
    const auto run = [&](std::string_view model, unsigned stalled_visits) {
        double clock = 0.0;
        HookBackend backend(1U, 8U);
        backend.verify_clock = &clock;
        backend.verify_prices = verify;
        std::array<unsigned, 8> visits{};
        backend.verify_price_sample = [&](std::size_t rows, double price) {
            if (rows < 7U || ++visits[rows - 1U] > stalled_visits) return price;
            return rows == 7U ? 290.0 : 178.0;
        };
        CalibratedChain synthetic({}, &clock, 9.2, 0U);
        backend.chain_arms = {{&synthetic, "model"}, {nullptr, "lookup"}};
        CohortConfig config;
        config.lane_speculation.enabled = true;
        config.lane_speculation.arm_selector.clock_ms = [&] { return clock; };
        config.lane_speculation.startup_depth_calibration =
            lane_depth_calibration(65536U, "stall-fixture", device, {}, model);
        calibrate_lane_depth(backend, config.lane_speculation, 8U, 64U);
        return config.lane_speculation.startup_depth_costs;
    };
    // The verify price of one width in the stored cost table (0 when no table holds it).
    const auto stored_verify = [&](std::size_t rows) {
        if (!std::filesystem::exists(directory)) return 0.0;
        const auto key = "entry v." + std::to_string(rows) + " ";
        for (const auto& file : std::filesystem::recursive_directory_iterator(directory)) {
            if (!file.is_regular_file() || file.path().extension() == ".lock") continue;
            std::ifstream in(file.path());
            for (std::string line; std::getline(in, line);)
                if (line.starts_with(key)) return std::stod(line.substr(key.size()));
        }
        return 0.0;
    };

    // The stall covers every visit of the first stage only: the second stage restores widths 7 and 8.
    const auto recovered = run("stall-once", 5U);
    check(recovered != nullptr && stored_verify(6U) == 70.0 && stored_verify(7U) == 78.0 && stored_verify(8U) == 110.0,
          "a stalled verify stage is measured again, keeps the cheaper medians and is stored");
    std::filesystem::remove_all(directory);

    // A stall that outlasts both stages leaves the contradiction: this process prices with it, the cache never sees it.
    const auto stalled = run("stall-always", 1000U);
    check(stalled != nullptr, "a persistent contradiction is still this process's measured curve");
    check(stored_verify(1U) == 0.0 && stored_verify(8U) == 0.0,
          "a contradicting verify curve is not stored in the cost-table cache");
    std::filesystem::remove_all(directory);
    set_cost_table_dir("");
}

void test_chain_cold_start_and_request_evidence() {
    constexpr std::array verify{26.3, 37.3, 45.8, 54.1, 62.9, 69.6, 77.5, 109.2};
    constexpr std::array sidecar_ms{4.8516, 5.5161, 6.5297, 6.8705};
    // Fit uniform priors at four drafts to the 27.8 ms/token model share and
    // the forced sidecar's throughput. The receipt aggregates prefix outcomes.
    constexpr std::array hchat_flash{0.663, 0.663, 0.663, 0.663, 0.663, 0.663, 0.663};
    constexpr std::array hchat_sidecar{0.595, 0.595, 0.595, 0.595};
    constexpr std::array productive_flash{0.95, 0.90, 0.90, 0.90, 0.80, 0.80, 0.80};
    using Offers = std::vector<std::pair<std::size_t, std::uint32_t>>;
    struct Trace {
        std::vector<std::vector<std::uint32_t>> widths;
        Offers flash, sidecar;
        bool operator==(const Trace&) const = default;
    };
    std::vector<Trace> cold_traces;
    // Both sides of the jitter seen at DFlash2 depth 3 before coarser bins.
    for (const auto depth3_ms : {10.26, 11.24}) {
        const std::array flash_ms{9.4202, 9.4202, depth3_ms, 9.0685, 8.4678, 8.5884, 9.4285};
        double clock = 0.0;
        CalibratedChain startup_flash({}, &clock), startup_sidecar({}, &clock);
        startup_flash.prices = flash_ms;
        startup_sidecar.prices = sidecar_ms;
        HookBackend backend(1U, 8U);
        backend.verify_clock = &clock;
        backend.verify_prices = verify;
        backend.chain_arms = {{.chain = &startup_flash, .name = "flash", .copy = false},
                              {.chain = &startup_sidecar, .name = "sidecar", .copy = false}};
        backend.chain_arms[1].tune = [](strix::spec::BlockConfig& config) { config.chain_max_k = 4U; };
        CohortConfig config;
        config.context_draft = false;
        config.lane_speculation.enabled = true;
        auto& lane_config = config.lane_speculation;
        lane_config.arm_selector.clock_ms = [&] { return clock; };
        lane_config.startup_depth_calibration =
            lane_depth_calibration(65536U, "host-fixture", strix::device::Visible{}, {}, "cold");
        // A cap below the fixture's prompt cost expires without publishing a partial table.
        if (cold_traces.empty()) {
            backend.prefill_wall = strix::serve::kChainCalibrationBudgetMs + 100.0;  // past the default budget
            calibrate_lane_depth(backend, lane_config, 8U, 64U);
            check(!lane_config.startup_depth_costs && backend.verify_shapes.empty() && backend.retired_lanes == 1U,
                  "expired budget retires the synthetic lane without buying a verify");
            backend.prefill_wall = 0.0;
        }
        calibrate_lane_depth(backend, lane_config, 8U, 64U);
        check(lane_config.startup_depth_costs != nullptr, "each cold start produces a complete table");
        if (!lane_config.startup_depth_costs) return;
        lane_config.startup_depth_calibration.reset();
        CohortDecoder decoder(backend, config);
        const std::vector<std::uint32_t> prompt{1U, 5U, 3U, 2U};
        std::vector<Trace> request_traces;
        for (const bool productive : {false, true, false, true}) {
            Trace trace;
            CalibratedChain flash(prompt, &clock, 9.0, productive ? 4U : 0U), sidecar(prompt, &clock, 6.0, 0U);
            flash.offers = &trace.flash;
            sidecar.offers = &trace.sidecar;
            backend.chain_arms.front().chain = &flash;
            backend.chain_arms.front().position_prior = productive ? productive_flash : hchat_flash;
            backend.chain_arms[1].chain = &sidecar;
            backend.chain_arms[1].position_prior = hchat_sidecar;
            if (request_traces.empty()) {
                LaneSpeculator lane(backend, 0U, lane_config, 8U, nullptr, true);
                lane.start(prompt.back(), prompt);
                const auto* selector = lane.selector();
                check(selector && selector->drafter(0U).chain_cost_ms(3U) == 11.0,
                      "both sides of the depth-three jitter have the same draft price");
            }
            backend.verify_shapes.clear();
            CohortRequest request{1U + request_traces.size(), prompt, 96U, {}};
            decoder.submit(request);
            decoder.run();
            auto result = decoder.take_finished();
            check(result.size() == 1U && result.front().ids == solo(request), "scalar route preserves greedy IDs");
            if (result.size() != 1U) return;
            check(request_traces.empty() ? result.front().restored == 0U : result.front().restored == prompt.size() - 1U,
                  "repeated requests exercise the retained prefix without keeping selector evidence");
            check(result.front().lane_speculation.find("\"evidence\":\"request\"") != std::string::npos,
                  "calibrated lane reports the request evidence scope");
            if (productive) {
                check(!trace.flash.empty() && result.front().accepted > 0U, "profitable model still drafts");
            } else {
                check(!backend.verify_shapes.empty() && backend.verify_shapes.front() == std::vector<std::uint32_t>{1U} &&
                      result.front().lane_speculation.find(" | active plain") != std::string::npos,
                      "hchat's modeled prefix loses to the warm plain row");
            }
            trace.widths = backend.verify_shapes;
            request_traces.push_back(std::move(trace));
        }
        check(request_traces[0] == request_traces[2] && request_traces[1] == request_traces[3],
              "a reused lane keeps the request trace after a different request learns");
        if (cold_traces.empty()) cold_traces = std::move(request_traces);
        else check(cold_traces == request_traces, "independent cold tables choose the same arms and widths");
    }
}

void test_calibrated_lane_depth() {
    // Same-program per-row verify means from measured resident MoE schedules.
    // The following conditional probabilities and draft cost growth are fixture inputs.
    constexpr std::array verify{
        std::array{26.24, 36.55, 45.18, 54.01, 60.98, 69.85, 75.74, 102.38},
        std::array{30.83, 41.45, 47.71, 54.10, 57.13, 63.38, 65.70, 64.29}
    };
    constexpr std::array acceptance{
        std::array{0.94, 0.88, 0.79, 0.60, 0.45, 0.28, 0.18},
        std::array{0.92, 0.88, 0.80, 0.63, 0.66, 0.63, 0.57}
    };
    constexpr std::array draft{0.0, 6.6, 6.9, 7.3, 7.7, 8.7, 9.7, 10.7};
    constexpr std::array<std::uint32_t, 3> prompt{1U, 5U, 3U};
    for (std::size_t program = 0; program < verify.size(); ++program) {
        for (const bool growing : {false, true}) {
            std::stringstream table("strix-lane-depth-cost/v1\n", std::ios::in | std::ios::out | std::ios::ate);
            for (std::size_t r = 0; r < verify[program].size(); ++r)
                table << "verify " << r + 1U << ' ' << verify[program][r] << '\n';
            const auto draft_ms = [&](std::size_t k) { return growing || k == 0U ? draft[k] : draft[1]; };
            for (std::size_t k = 1U; k < draft.size(); ++k)
                table << "draft flash " << k << ' ' << draft_ms(k) << ' ' << acceptance[program][k - 1U] << '\n';
            for (std::size_t k = 1U; k < draft.size(); ++k)
                table << "draft sidecar " << k << ' ' << draft_ms(k) << " 0.05\n";

            CohortConfig::LaneSpeculation config;
            config.depth_costs = read_lane_depth_costs(table);
            for (std::uint32_t room = 1U; room <= draft.size(); ++room) {
                std::size_t best = 0;
                double best_ms_per_token = verify[program][0], emitted = 1.0;
                for (std::size_t k = 1U; k < room; ++k) {
                    double reach = 1.0;
                    for (std::size_t j = 0; j < k; ++j) reach *= acceptance[program][j];
                    emitted += reach;
                    const auto ms_per_token = (verify[program][k] + draft_ms(k)) / emitted;
                    if (ms_per_token < best_ms_per_token) {
                        best = k;
                        best_ms_per_token = ms_per_token;
                    }
                }
                if (room == draft.size() && growing)
                    check(best == (program == 0U ? 3U : 4U), "fixture optimum with marginal draft cost");
                if (room == draft.size() && program == 1U && !growing)
                    check(best == 7U, "omitting draft growth overbuys the grouped tail");

                HookBackend backend(1U, 8U);
                CalibratedChain flash(prompt), sidecar(prompt);
                backend.chain_arms = {{&flash, "flash"}, {&sidecar, "sidecar"}};
                backend.prefill(0U, std::span(prompt).first(2), true);
                LaneSpeculator lane(backend, 0U, config, 8U);
                lane.start(prompt.back(), prompt);
                const auto* selector = lane.selector();
                check(selector != nullptr, "calibration binds named drafters");
                if (!selector) return;
                check(selector->drafter(1U).arbiter().survival(strix::spec::Source::model, 0U, 1U) == 0.05,
                      "prior stored per drafter");
                check(selector->drafter(0U).arbiter().verify_ms(8U) == verify[program].back(),
                      "measured verify widths keep their individual prices");

                std::vector<std::uint32_t> ids;
                strix::spec::StepParams params;
                params.remaining = params.max_rows = room;
                params.context = 2U;
                const auto record = lane.step(ids, params);
                check(record.proposed == best && record.rows == best + 1U, "C1 chooses the exhaustive cost minimum");
                check(record.accepted == best, "fake target accepts the priced legal prefix");
                const auto modeled_ms = verify[program][best] + draft_ms(best);
                check(std::abs(selector->rate(0U) * modeled_ms - static_cast<double>(ids.size())) < 1e-10,
                      "the selector charges its declared cycle cost");
            }
        }
    }

    for (const auto* invalid : {
             "verify 2 3\n", "verify 1 3 extra\n", "verify 1 3\ndraft flash 1 2 1.1\n",
             "verify 1 3\ndraft flash 2 2 0.5\n", "verify 1 -3\n"}) {
        std::istringstream input(std::string("strix-lane-depth-cost/v1\n") + invalid);
        bool rejected = false;
        try {
            (void)read_lane_depth_costs(input);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "invalid calibration is rejected");
    }
}

void test_work_priced_lane_arms() {
    constexpr std::array<std::uint32_t, 3> prompt{1U, 5U, 3U};
    constexpr std::array sidecar_prior{0.78, 0.60, 0.48, 0.31, 0.20, 0.13, 0.10};
    constexpr std::array flash_prior{0.85, 0.80, 0.76, 0.65, 0.45, 0.30, 0.20};
    using Pass = std::array<std::uint32_t, 4>;
    const auto run = [&](double sidecar_ms, double flash_ms, bool steady) {
        double clock = 0.0;
        CohortConfig config;
        config.lane_speculation.arm_selector.clock_ms = [&] { return clock; };
        config.lane_speculation.arm_selector.price_follower_wall = true;
        if (steady) config.lane_speculation.arm_selector.steady_probe_tokens = 32U;
        bind_lane_depth_costs(config.lane_speculation, true, &config.prior);
        HookBackend backend(1U, 8U);
        backend.verify_clock = &clock;
        CalibratedChain sidecar(prompt, &clock, sidecar_ms, 1U), flash(prompt, &clock, flash_ms, 3U);
        backend.chain_arms = {{&sidecar, "dspark"}, {&flash, "dflash2"}};
        backend.chain_arms[0].position_prior = sidecar_prior;
        backend.chain_arms[1].position_prior = flash_prior;
        backend.prefill(0U, std::span(prompt).first(2), true);
        LaneSpeculator lane(backend, 0U, config.lane_speculation, 8U);
        lane.start(prompt.back(), prompt);
        const auto* selector = lane.selector();
        std::vector<Pass> passes;
        if (!selector) {
            check(false, "C1 work pricing binds the auto selector");
            return passes;
        }
        const auto start_prior = selector->drafter(1U).arbiter().survival(strix::spec::Source::model, 0U, 1U);
        check(start_prior == (steady ? flash_prior[0] : 0.5), "the lane binds priors only to the steady policy");
        std::vector<std::uint32_t> ids;
        while (ids.size() < 128U) {
            const auto flash_before = selector->stats(1U).passes;
            strix::spec::StepParams params;
            params.context = prompt.size() - 1U + ids.size();
            params.remaining = 128U - static_cast<std::uint32_t>(ids.size());
            params.max_rows = std::min(params.remaining, 8U);
            const auto record = lane.step(ids, params);
            if (record.emitted == 0U) {
                check(false, "C1 work pricing makes progress");
                break;
            }
            passes.push_back({selector->stats(1U).passes != flash_before, record.rows, record.proposed, record.accepted});
        }
        check(selector->switches() > 0U && selector->stats(1U).tokens > selector->stats(0U).tokens,
              "C1 favors the arm with more committed tokens");
        if (!steady) check(selector->active() == 1U, "the legacy policy keeps the winning arm");
        if (steady && !passes.empty()) {
            check(passes.front()[0] == 1U && passes.front()[2] >= 3U, "C1 starts at the profitable prior depth");
            check(selector->stats(0U).probe_passes != 0U, "C1 revisits a losing candidate by committed tokens");
            check(selector->drafter(1U).arbiter().survival(strix::spec::Source::model, 0U, 1U) > start_prior,
                  "C1 refines its drafter's prior from verified tokens");
        }
        CohortRequest plain;
        plain.prompt.assign(prompt.begin(), prompt.end());
        plain.max_tokens = 128U;
        check(ids == solo(plain), "C1 work pricing preserves the plain target IDs");
        return passes;
    };
    for (const bool steady : {false, true})
        check(run(12.0, 42.0, steady) == run(42.0, 12.0, steady),
              "C1 arm, depth and acceptance sequence ignores reversed walls");
}

CohortRequest request(std::uint64_t id, std::uint32_t len, std::uint32_t max_tokens, std::uint32_t seed) {
    CohortRequest r;
    r.id = id;
    for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((seed * 13U + k * 5U) % kVocab);
    r.max_tokens = max_tokens;
    return r;
}

std::map<std::uint64_t, CohortResult> run_all(CohortDecoder& dec) {
    dec.run();
    std::map<std::uint64_t, CohortResult> out;
    for (auto& r : dec.take_finished()) out[r.id] = std::move(r);
    return out;
}

void test_chain_plain_floor_serving() {
    const bool floor = strix::envcfg::flag("STRIX_SERVE_CHAIN_PLAIN_FLOOR", false, strix::EnvFlagMatch::exact);
    constexpr std::array<double, 8> prices{25.0, 34.0, 42.0, 50.0, 64.0, 72.0, 80.0, 109.0};
    constexpr std::array<double, 7> prior{0.95, 0.9, 0.9, 0.8, 0.7, 0.6, 0.5};
    const auto input = request(901U, 12U, 32U, 9U);
    for (const bool timeout : {false, true}) {
        double clock = 0.0;
        HookBackend backend(1U, 8U);
        CalibratedChain synthetic({}, &clock, 7.0);
        CalibratedChain wrong(input.prompt, nullptr, 0.0, 0U);
        backend.verify_clock = &clock;
        backend.verify_prices = prices;
        if (timeout) backend.verify_price_sample = [](std::size_t, double) { return 9000.0; };
        backend.chain_arms = {{&synthetic, "model"}};
        backend.chain_arms.front().position_prior = prior;
        CohortConfig config;
        config.context_draft = false;
        config.lane_speculation.enabled = true;
        config.lane_speculation.arm_selector.clock_ms = [&] { return clock; };
        config.lane_speculation.startup_depth_calibration =
            lane_depth_calibration(65536U, "host-fixture", strix::device::Visible{}, {}, "test");
        CohortDecoder decoder(backend, config);
        backend.verify_price_sample = {};
        backend.verify_shapes.clear();
        backend.chain_arms.front().chain = &wrong;
        decoder.submit(input);
        const auto result = run_all(decoder).at(input.id);
        check(result.error.empty() && result.ids == solo(input), "the handoff preserves target IDs");
        if (floor) {
            check(decoder.lane_speculation_steps() == (timeout ? 0U : 1U),
                  "ordinary decode follows the crossing offer or calibration timeout");
            check(std::ranges::count_if(backend.verify_shapes, [](const auto& groups) {
                return groups.size() == 1U && groups.front() > 1U;
            }) == (timeout ? 0 : 1), "only the first losing verify can spend above plain");
        } else {
            check(decoder.lane_speculation_steps() > 1U, "off keeps the previous scalar route");
        }
    }
}

// The cohort's scalar route asks the lane drafters' plain_floor_holds(position): a closed floor
// hands the lane to ordinary decode only until the recheck span has passed, then speculation reopens.
void test_chain_plain_floor_recheck_serving() {
    const char* saved = ::strix::levers::raw("STRIX_SERVE_CHAIN_PLAIN_FLOOR");
    const std::string restore = saved ? saved : "";
    ::setenv("STRIX_SERVE_CHAIN_PLAIN_FLOOR", "1", 1);
    constexpr std::array<double, 8> prices{25.0, 34.0, 42.0, 50.0, 64.0, 72.0, 80.0, 109.0};
    constexpr std::array<double, 7> prior{0.95, 0.9, 0.9, 0.8, 0.7, 0.6, 0.5};
    const auto input = request(902U, 12U, 32U, 9U);
    const auto run = [&](std::uint32_t recheck) {
        double clock = 0.0;
        HookBackend backend(1U, 8U);
        CalibratedChain synthetic({}, &clock, 7.0);
        CalibratedChain wrong(input.prompt, nullptr, 0.0, 0U);
        backend.verify_clock = &clock;
        backend.verify_prices = prices;
        backend.chain_arms = {{&synthetic, "model"}};
        backend.chain_arms.front().position_prior = prior;
        CohortConfig config;
        config.context_draft = false;
        config.lane_speculation.enabled = true;
        config.lane_speculation.arm_selector.clock_ms = [&] { return clock; };
        config.lane_speculation.arm_selector.steady_plain_floor_allowance_tokens = 0.0;
        config.lane_speculation.arm_selector.steady_plain_floor_recheck_tokens = recheck;
        config.lane_speculation.startup_depth_calibration =
            lane_depth_calibration(65536U, "host-fixture", strix::device::Visible{}, {}, "test");
        CohortDecoder decoder(backend, config);
        backend.verify_price_sample = {};
        backend.chain_arms.front().chain = &wrong;
        decoder.submit(input);
        const auto result = run_all(decoder).at(input.id);
        check(result.error.empty() && result.ids == solo(input), "recheck: the handoff preserves target IDs");
        return decoder.lane_speculation_steps();
    };
    const auto strict = run(0U);
    const auto rechecked = run(4U);
    check(strict == 1U, "recheck 0: a closed floor keeps the lane on ordinary decode");
    check(rechecked > strict, "recheck: the cohort reopens speculation after the recheck span");
    if (saved) ::setenv("STRIX_SERVE_CHAIN_PLAIN_FLOOR", restore.c_str(), 1);
    else ::unsetenv("STRIX_SERVE_CHAIN_PLAIN_FLOOR");
}

// A finished reply (prompt ++ reply) is kept by the paged home only under the shared contract: certified decode rows
// and a frontier on a page and on the backend's restore alignment. The follow-up restores past its own prompt
// checkpoint and its IDs equal the cold run.
void test_paged_decode_end(bool decode_rows, std::uint64_t restore_rows) {
    if (!strix::envcfg::flag("STRIX_SERVE_PAGED_PREFIX", true, strix::EnvFlagMatch::exact)) return;
    HookBackend backend(4, 64);
    backend.cache_budget = 4096U;
    backend.decode_rows = decode_rows;
    backend.restore_rows = restore_rows;
    CohortConfig config;
    config.prompt_slice = 32U;
    config.context_draft = false;
    CohortDecoder decoder(backend, config);
    // 20 prompt rows + 29 ids: the lane retires holding 48 committed rows (the last id is not a row).
    auto producer = request(501U, 20U, 29U, 3U);
    decoder.submit(producer);
    auto result = run_all(decoder);
    const auto reply = result.at(producer.id).ids;
    check(reply == solo(producer) && reply.size() == 29U, "decode end: producer runs to length");
    const auto captures = backend.prefix_captures;
    const bool kept = decode_rows && 48U % restore_rows == 0U;
    check(captures == (kept ? 1U : 0U), "decode end: kept only under certified rows and alignment, got " +
                                            std::to_string(captures));

    auto follow = producer;
    follow.id = 502U;
    follow.prompt.insert(follow.prompt.end(), reply.begin(), reply.end());
    for (std::uint32_t k = 0U; k < 5U; ++k) follow.prompt.push_back((k * 11U + 2U) % kVocab);
    follow.max_tokens = 6U;
    decoder.submit(follow);
    result = run_all(decoder);
    // 54 prompt tokens: the prompt checkpoint is 32 rows, the kept decode end is 48.
    check(result.at(follow.id).restored == (kept ? 48U : 0U) && result.at(follow.id).ids == solo(follow),
          "decode end: follow-up restores the reply end and keeps the cold IDs, restored " +
              std::to_string(result.at(follow.id).restored));

    auto changed = follow;
    changed.id = 503U;
    changed.prompt[40] = (changed.prompt[40] + 1U) % kVocab;
    decoder.submit(changed);
    result = run_all(decoder);
    check(result.at(changed.id).restored < 41U && result.at(changed.id).ids == solo(changed),
          "decode end: a changed reply token misses the kept end");

    auto opted_out = producer;
    opted_out.id = 504U;
    opted_out.prompt[0] = (opted_out.prompt[0] + 1U) % kVocab;
    opted_out.retain_resident_reply = false;
    const auto before = backend.prefix_captures;
    decoder.submit(opted_out);
    (void)run_all(decoder);
    check(backend.prefix_captures == before, "decode end: a job that opts out of reply retention is not kept");
}

void test_paged_prefix(bool live_weights, bool stable_prompt_kv) {
    const bool enabled = (!live_weights || stable_prompt_kv) &&
        strix::envcfg::flag("STRIX_SERVE_PAGED_PREFIX", true, strix::EnvFlagMatch::exact);
    HookBackend backend(4, 64);
    backend.cache_budget = 4096U;
    backend.live_weights = live_weights;
    backend.stable_prompt_kv = stable_prompt_kv;
    CohortConfig config;
    config.prompt_slice = 16U;
    config.context_draft = false;
    CohortDecoder decoder(backend, config);
    auto producer = request(401U, 39U, 12U, 1U);
    auto follower = request(402U, 41U, 12U, 1U);
    follower.prompt[17] = (follower.prompt[17] + 1U) % kVocab;
    decoder.submit(producer);
    decoder.submit(follower);
    auto result = run_all(decoder);
    check(result.at(producer.id).ids == solo(producer) && result.at(follower.id).ids == solo(follower),
          "paged burst: target IDs equal each cold run");
    check(result.at(producer.id).restored == 0U && result.at(follower.id).restored == (enabled ? 16U : 0U),
          "paged burst: follower reuses only the common committed slice");
    check(!enabled || backend.restored_lanes == std::vector<std::uint32_t>{1U},
          "paged burst: the consumer uses a different physical lane");

    auto warm = producer;
    warm.id = 403U;
    warm.retain = false;
    decoder.submit(warm);
    result = run_all(decoder);
    check(result.at(warm.id).restored == (enabled ? 32U : 0U) && result.at(warm.id).ids == solo(warm),
          "paged warm: longest prefix after producer release and no-store reads");
    if (live_weights) {
        const auto* route = result.at(warm.id).weight_route;
        check(route && std::string_view(route) == "compact",
              "paged warm: a prefix made in a cohort can feed the singleton decode route");
    }
    warm.id = 404U;
    warm.reuse = false;
    decoder.submit(warm);
    result = run_all(decoder);
    check(result.at(warm.id).restored == 0U && result.at(warm.id).ids == solo(warm), "paged no-read starts cold");
    warm.id = 405U;
    warm.reuse = true;
    backend.reject_prefix_restore = true;
    decoder.submit(warm);
    result = run_all(decoder);
    check(result.at(warm.id).restored == 0U && result.at(warm.id).ids == solo(warm),
          "paged refused restore starts cold");

    HookBackend tight(2, 64);
    tight.cache_budget = 352U; // one 16-row entry including its metadata
    tight.live_weights = live_weights;
    tight.stable_prompt_kv = stable_prompt_kv;
    CohortDecoder tight_decoder(tight, config);
    auto old = request(406U, 27U, 4U, 4U);
    auto recent = request(407U, 27U, 4U, 5U);
    tight_decoder.submit(old);
    tight_decoder.submit(recent);
    (void)run_all(tight_decoder);
    recent.id = 408U;
    recent.retain = false;
    old.id = 409U;
    old.retain = false;
    tight_decoder.submit(recent);
    tight_decoder.submit(old);
    result = run_all(tight_decoder);
    check(result.at(old.id).restored == 0U && result.at(recent.id).restored == (enabled ? 16U : 0U),
          "paged budget: a newer prefix evicts the old image");
}


void test_decode_advance_admission() {
    HookBackend backend(2, 16);
    backend.record_advance = true;
    CohortConfig config;
    config.context_draft = false;
    CohortDecoder decoder(backend, config);
    const auto request_a = request(96, 3, 10, 4);
    decoder.submit(request_a);
    while (backend.forwards == 0U) decoder.step(1U);
    check(std::ranges::none_of(backend.advance, [](bool advance) { return advance; }),
          "decode advance: defer to an externally queued request");
    const auto completed = run_all(decoder);
    check(completed.at(96).ids == solo(request_a), "decode advance: greedy IDs");
    const bool expect_advance = decode_advance_enabled() && strix::env_flag_default_on("STRIX_SERVE_ASYNC_DECODE");
    check(std::ranges::any_of(backend.advance, [](bool advance) { return advance; }) == expect_advance,
          "decode advance: arm an eligible greedy step");
    check(backend.advance.empty() || !backend.advance.back(), "decode advance: stop at the token limit");

    backend.advance.clear();
    auto sampled = request(97, 3, 6, 8);
    sampled.sampling.temperature = 0.4F;
    decoder.submit(sampled);
    const auto selected = run_all(decoder);
    check(selected.at(97).ids.size() == sampled.max_tokens && backend.logit_reads != 0U,
          "decode advance: host sampling still reads its rows");
    check(std::ranges::none_of(backend.advance, [](bool advance) { return advance; }),
          "decode advance: keep host sampling on its normal completion");
}

void test_decode_advance_live_weights(std::uint32_t width, bool compact_tail) {
    HookBackend backend(width, width);
    backend.record_advance = true;
    backend.live_weights = true;
    backend.compact_singleton = compact_tail;
    backend.group_members = width;
    CohortConfig config;
    config.context_draft = false;
    config.prompt_slice = 4U * width;
    config.prompt_group.max_members = width;
    CohortDecoder decoder(backend, config);
    std::vector<CohortRequest> requests;
    for (std::uint32_t lane = 0; lane < width; ++lane) {
        const auto tokens = lane + 1U == width ? 10U : 6U;
        requests.push_back(request(98U + lane, 3U, tokens, lane));
        decoder.submit(requests.back());
    }
    const auto result = run_all(decoder);
    const bool expect_advance = decode_advance_enabled() && strix::env_flag_default_on("STRIX_SERVE_ASYNC_DECODE");
    check(!expect_advance || backend.verify_shapes.size() == backend.advance.size(),
          "live weights: one advance decision per verify");
    bool advanced_wide = false, advanced_tail = false;
    for (std::size_t step = 0; step < backend.advance.size(); ++step) {
        if (!backend.advance[step]) continue;
        const auto lanes = backend.verify_shapes[step].size();
        check(lanes == width || lanes == 1U, "live weights: fixture reaches full width or the singleton tail");
        if (lanes == 1U) advanced_tail = true;
        else advanced_wide = true;
    }
    check(advanced_wide == (expect_advance && width > 1U), "live weights: advance through the incumbent cohort");
    check(advanced_tail == (expect_advance && !compact_tail), "live weights: advance only an incumbent singleton");
    for (const auto& req : requests) {
        const auto& outcome = result.at(req.id);
        const auto route = compact_tail && req.id == requests.back().id
            ? (width == 1U ? "compact" : "mixed") : "incumbent";
        check(outcome.ids == solo(req), "live weights: IDs through a width change");
        check(outcome.weight_route && std::string_view(outcome.weight_route) == route,
              "live weights: receipt reflects the selected image");
    }
}

void test_device_drafts(bool context) {
    const std::string name = std::string("device drafts (context ") + (context ? "on" : "off") + ")";
    HookBackend be(4, 32);
    be.drafts_on = true;
    CohortConfig cfg;
    cfg.context_draft = context;
    cfg.prompt_slice = 8;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 6; ++i) reqs.push_back(request(10 + i, 4 + 3 * i, 30 + 5 * i, i));
    for (const auto& r : reqs) dec.submit(r);
    auto res = run_all(dec);
    std::uint64_t accepted = 0, tokens = 0;
    for (const auto& q : reqs) {
        const auto& r = res[q.id];
        check(r.error.empty() && r.ids == solo(q), name + ": ids == solo for " + std::to_string(q.id));
        accepted += r.accepted;
        tokens += r.ids.size();
    }
    check(be.proposals > 0, name + ": the backend was asked for proposals");
    check(accepted > 0 && be.forwards < tokens, name + ": device drafts accepted, fewer forwards than tokens");
}

void test_request_weight_routes() {
    HookBackend be(1, 16);
    be.track_weight_routes = true;
    CohortDecoder dec(be, CohortConfig{});
    for (const auto positions : {915U, 916U, 2141U, 2142U}) {
        auto r = request(positions, positions - 4U, 8U, 3U);
        r.context_tokens = 4U;
        r.retain = false;
        dec.submit(std::move(r));
        const auto result = run_all(dec).at(positions);
        check(result.error.empty() && result.ids.size() == 4U, "request weight route: limit applied");
        const std::string_view expected = positions == 916U || positions == 2141U ? "compact" : "incumbent";
        check(result.weight_extent == positions && result.weight_route != nullptr && result.weight_route == expected,
              "request weight route: receipt uses prompt plus effective generation limit");
    }
    check(be.request_extents == std::vector<std::uint64_t>{915, 916, 2141, 2142},
          "request weight route: resolve once on each reuse of the slot");
}

void test_retained_prefix() {
    HookBackend be(2, 16);
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    CohortDecoder dec(be, cfg);
    const CohortRequest first = request(1, 20, 12, 3);
    dec.submit(first);
    auto a = run_all(dec);
    check(a[1].error.empty() && a[1].ids == solo(first), "prefix: first request == solo");
    check(a[1].restored == 0, "prefix: nothing to restore at first");
    check(be.retained.size() == 1 && be.retained[0].size() > first.prompt.size(), "prefix: the finished request was captured");
    // the follow-up turn: the first conversation, then a new user turn
    CohortRequest second;
    second.id = 2;
    second.prompt = first.prompt;
    second.prompt.insert(second.prompt.end(), a[1].ids.begin(), a[1].ids.end());
    for (std::uint32_t k = 0; k < 5; ++k) second.prompt.push_back((k * 3U + 1U) % kVocab);
    second.max_tokens = 10;
    const auto rows_before = be.prompt_rows;
    std::uint64_t progress = 0;
    second.prefilled = [&](std::uint64_t rows) { progress = rows; };
    dec.submit(second);
    auto b = run_all(dec);
    check(b[2].error.empty() && b[2].ids == solo(second), "prefix: restored request == solo");
    check(b[2].restored == be.retained[0].size(), "prefix: the whole captured context was restored");
    check(be.prompt_rows - rows_before == second.prompt.size() - 1U - b[2].restored, "prefix: only the new rows were prefilled");
    check(progress == second.prompt.size() - 1U, "prefix: progress counts restored rows");
    // a request that does not retain is not captured; one that does not reuse starts cold
    CohortRequest third = second;
    third.id = 3;
    third.reuse = false;
    third.retain = false;
    const auto kept = be.retained.size();
    dec.submit(third);
    auto c = run_all(dec);
    check(c[3].restored == 0 && c[3].ids == solo(third), "prefix: reuse off starts cold, ids == solo");
    check(be.retained.size() == kept, "prefix: retain off is not captured");
}

void test_uniform_verify_windows(std::uint32_t capacity, std::uint32_t width) {
    HookBackend be(8, 64);
    be.drafts_on = true;
    be.batch_rows = capacity;
    be.group_members = 8;
    CohortConfig cfg;
    cfg.context_draft = false;
    // With the environment override, exercise the same shape through the runtime switch.
    cfg.uniform_verify_windows = !strix::envcfg::flag("STRIX_SERVE_UNIFORM_VERIFY_WINDOWS", false);
    cfg.max_draft_by_live = {7, 4};
    cfg.prior = {100.0, 0.01, 0.0, 0.0};
    cfg.learn_cost = false;
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 8; ++i) reqs.push_back(request(80 + i, 5, 20, i));
    for (const auto& r : reqs) dec.submit(r);
    while (!dec.idle()) {
        const auto before = be.forwards;
        dec.step();
        check(be.forwards - before <= 1, "uniform verify: one target pass per round");
    }
    const std::vector<std::uint32_t> expected(8, width);
    check(std::find(be.verify_shapes.begin(), be.verify_shapes.end(), expected) != be.verify_shapes.end(),
          "uniform verify: eight complete windows in one target pass");
    check(be.partial_commits > 0, "uniform verify: rejected suffixes were discarded");
    auto results = run_all(dec);
    for (const auto& r : reqs)
        check(results[r.id].error.empty() && results[r.id].ids == solo(r), "uniform verify: ids equal solo after rollback");
}

void test_grouped_prompts() {
    HookBackend be(8, 64);
    be.group_members = 8;
    CohortConfig cfg;
    cfg.prompt_slice = 32;
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 6; ++i) reqs.push_back(request(20 + i, 5 + i, 12, i + 1U));
    reqs.push_back(request(40, 70, 8, 9));  // long: runs alone, in slices
    for (const auto& r : reqs) dec.submit(r);
    auto res = run_all(dec);
    for (const auto& q : reqs)
        check(res[q.id].error.empty() && res[q.id].ids == solo(q), "groups: ids == solo for " + std::to_string(q.id));
    check(dec.prompt_groups() >= 1 && dec.grouped_prompts() >= 2,
          "groups: short prompts shared a pass (groups " + std::to_string(dec.prompt_groups()) + ", prompts " +
              std::to_string(dec.grouped_prompts()) + ", steps " + std::to_string(dec.steps()) + ")");
    for (const auto s : be.group_sizes) check(s <= 8, "groups: members within the capacity");
    std::uint64_t rows = 0;
    for (const auto& q : reqs) rows += q.prompt.size() - 1U;
    check(be.prompt_rows == rows, "groups: every prompt row ran exactly once");
    // no capacity: no group pass
    HookBackend solo_be(8, 64);
    CohortDecoder solo_dec(solo_be, cfg);
    for (const auto& r : reqs) solo_dec.submit(r);
    auto solo_res = run_all(solo_dec);
    check(solo_dec.prompt_groups() == 0 && solo_be.group_sizes.empty(), "groups: off without backend capacity");
    for (const auto& q : reqs) check(solo_res[q.id].ids == res[q.id].ids, "groups: same ids with and without groups");
}

// A selection policy that forces `token` at output index `at` (a thinking-budget closure), committed by receipt.
class ForceAt final : public strix::MtpSelectionTransaction {
public:
    ForceAt(std::size_t at, std::uint32_t token) : at_(at), token_(token) {}
    void reset() override { branch_ = committed_; }
    void discard() noexcept override { branch_ = committed_; }
    std::uint32_t select(std::span<const float> row) override {
        const auto best = static_cast<std::uint32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        return decide(best);
    }
    std::optional<std::uint32_t> select_known(std::uint32_t token, std::uint32_t) override {
        ++known_calls;
        return decide(token);
    }
    std::unique_ptr<strix::MtpSelectionReceipt> seal() override {
        struct Receipt final : strix::MtpSelectionReceipt {
            ForceAt* owner;
            std::size_t to, n;
            Receipt(ForceAt* o, std::size_t t, std::size_t count) : owner(o), to(t), n(count) {}
            void publish() override { owner->committed_ = to; }
            std::size_t size() const noexcept override { return n; }
        };
        return std::make_unique<Receipt>(this, branch_, branch_ - committed_);
    }
    std::size_t committed_ = 0;
    unsigned known_calls = 0;

private:
    std::uint32_t decide(std::uint32_t greedy) { return branch_++ == at_ ? token_ : greedy; }
    std::size_t at_;
    std::uint32_t token_;
    std::size_t branch_ = 0;
};

void test_selection(bool reads_logits) {
    const std::string name = std::string("selection (") + (reads_logits ? "logits" : "greedy window") + ")";
    HookBackend be(3, 32);
    be.drafts_on = true;
    be.wrong = 9;  // every device draft is right: the forced token must cut the window
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    std::vector<std::map<std::size_t, std::uint32_t>> forced;
    for (std::uint32_t i = 0; i < 3; ++i) {
        auto r = request(50 + i, 6 + i, 16, i + 5U);
        if (i != 1) {
            const std::size_t at = 3 + i;
            const std::uint32_t token = (solo(r)[at] + 1U) % kVocab;  // differs from the greedy choice there
            r.selection = std::make_shared<ForceAt>(at, token);
            r.selection_reads_logits = reads_logits;
            forced.push_back({{at, token}});
        } else {
            forced.push_back({});
        }
        reqs.push_back(r);
    }
    for (const auto& r : reqs) dec.submit(r);
    auto res = run_all(dec);
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const auto& r = res[reqs[i].id];
        check(r.error.empty(), name + ": no error for " + std::to_string(reqs[i].id));
        check(r.ids == solo(reqs[i], forced[i]), name + ": ids == solo under the policy for " + std::to_string(reqs[i].id));
        if (reqs[i].selection) {
            const auto* f = static_cast<const ForceAt*>(reqs[i].selection.get());
            check(f->committed_ >= r.ids.size(), name + ": receipts published every emitted row");
        }
    }
    if (reads_logits) check(be.logit_reads > 0, name + ": the policy read final logits");
    // a sampled request with a selection is refused; a policy that cannot decide from argmax ends with its error
    CohortRequest bad = request(60, 5, 4, 1);
    bad.selection = std::make_shared<ForceAt>(0, 1);
    bad.sampling.temperature = 0.7F;
    dec.submit(bad);
    auto refused = run_all(dec);
    check(!refused[60].error.empty() && refused[60].ids.empty(), name + ": sampled selection refused");
}

// The same policies run by the backend inside its forwards (CohortBackend::bind_selection): equal ids, every emitted
// row published, the decoder never selects itself; a refusal ends only its own request with the policy's text.
void test_selection_in_pass();

class Refuses final : public strix::MtpSelectionTransaction {
public:
    void reset() override {}
    void discard() noexcept override { ++discards; }
    std::uint32_t select(std::span<const float>) override { throw strix::MtpSelectionError("needs a full mask"); }
    std::optional<std::uint32_t> select_known(std::uint32_t, std::uint32_t) override { return std::nullopt; }
    std::unique_ptr<strix::MtpSelectionReceipt> seal() override { return nullptr; }
    int discards = 0;
};

void test_selection_in_pass() {
    const std::string name = "selection (in pass)";
    HookBackend be(3, 32);
    be.drafts_on = true;
    be.wrong = 9;
    be.in_pass = true;
    CohortDecoder dec(be, CohortConfig{});
    std::vector<CohortRequest> reqs;
    std::vector<std::map<std::size_t, std::uint32_t>> forced;
    for (std::uint32_t i = 0; i < 3; ++i) {
        auto r = request(80 + i, 6 + i, 16, i + 5U);
        if (i != 1) {
            const std::size_t at = 3 + i;
            const std::uint32_t token = (solo(r)[at] + 1U) % kVocab;
            r.selection = std::make_shared<ForceAt>(at, token);
            forced.push_back({{at, token}});
        } else {
            forced.push_back({});
        }
        reqs.push_back(r);
    }
    for (const auto& r : reqs) dec.submit(r);
    auto res = run_all(dec);
    check(be.bound_selections == 2U, name + ": one bind per selection request");
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const auto& r = res[reqs[i].id];
        check(r.error.empty(), name + ": no error for " + std::to_string(reqs[i].id));
        check(r.ids == solo(reqs[i], forced[i]), name + ": ids == solo under the policy for " + std::to_string(reqs[i].id));
        if (reqs[i].selection) {
            const auto* f = static_cast<const ForceAt*>(reqs[i].selection.get());
            check(f->committed_ >= r.ids.size(), name + ": receipts published every emitted row");
            check(f->known_calls == 0U, name + ": the decoder did not select");
        }
    }
    std::uint64_t kept = 0;
    for (const auto& [id, r] : res) kept += r.accepted;
    check(kept > 0U, name + ": drafted rows kept under the in-pass policy");
    CohortRequest plain = request(90, 6, 10, 2), bad = request(91, 6, 10, 4);
    bad.selection = std::make_shared<Refuses>();
    dec.submit(plain);
    dec.submit(bad);
    auto refused = run_all(dec);
    check(refused[90].error.empty() && refused[90].ids == solo(plain), name + ": refusal leaves the other lane");
    check(refused[91].error.find("needs a full mask") != std::string::npos, name + ": the refusal's text ends the request");
}

// thinking-budget-v1 run by the backend inside its forwards (the HIP cohort route), on the real ConstraintSelection, four
// lanes at once. A lane's drafts are the model's own continuation, so a window can select EOS before its last row with
// the drafted EOS as the next row's input. Past a selected EOS the policy is terminal and refuses the next row; the
// engine then keeps the lane's old pending row while the decoder keeps the decided rows, and the HIP backend aborts
// with "the published pending row differs from the kept selection". The window's selection therefore stops at the
// request's stop ids (bind_selection), as the single-request route's does: every request's ids equal the one-row
// (no draft) run of the same policy, which never decides past a stop id.
// Control tokens of the budget vocabulary, placed where next_id's chain reaches EOS after the forced closure.
constexpr std::uint32_t kThinkEnd = 27, kEos = 7;

std::shared_ptr<const strix::serve::BpeTokenizer> budget_tokenizer() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    for (std::uint32_t t = 0; t < kVocab; ++t) {
        tokens.push_back(t == kThinkEnd ? "</think>" : t == kEos ? "<eos>" : "t" + std::to_string(t));
        types.push_back(t == kThinkEnd || t == kEos ? 3 : 1);
    }
    return strix::serve::BpeTokenizer::from_parts(tokens, types, {}, "qwen35");
}

struct BudgetRun {
    std::map<std::uint64_t, CohortResult> results;
    std::vector<std::shared_ptr<strix::serve::ConstraintSelection>> selections;
    std::string fatal;
    unsigned stops_inside_window = 0;
};

BudgetRun run_budget(std::span<const std::uint32_t> seeds, bool drafts, bool ignore_stop) {
    strix::serve::ArgmaxConstraintRequests requests(budget_tokenizer());
    HookBackend be(static_cast<std::uint32_t>(seeds.size()), 32);
    be.drafts_on = drafts;
    be.wrong = 9;  // drafts are the model's own continuation (through EOS)
    be.in_pass = true;
    be.ignore_stop = ignore_stop;
    CohortDecoder dec(be, CohortConfig{});
    BudgetRun run;
    for (const auto seed : seeds) {
        auto spec = std::make_shared<strix::serve::ConstraintSpec>();
        spec->eos_ids = {kEos};
        spec->end_thinking_id = kThinkEnd;
        spec->starts_in_reasoning = true;
        spec->thinking = strix::serve::ThinkingPolicy{4, 8, 4, {kThinkEnd, 5}};
        auto selection = requests.make(spec);
        auto r = request(200U + seed, 6, 64, seed);
        r.stop = {kEos};
        r.selection = std::shared_ptr<strix::MtpSelectionTransaction>(selection->window_transaction());
        run.selections.push_back(std::move(selection));
        dec.submit(r);
    }
    try {
        run.results = run_all(dec);
    } catch (const std::logic_error& e) {
        run.fatal = e.what();
    }
    check(be.bound_selections == seeds.size(), "thinking budget (in pass): one bind per request");
    run.stops_inside_window = be.stops_inside_window;
    return run;
}

void test_selection_in_pass_thinking_budget_stop() {
    const std::string name = "thinking budget (in pass)";
    // Requests whose budgeted run (forced closure after 4 reasoning tokens) ends on EOS within its 64 tokens.
    std::vector<std::uint32_t> seeds;
    for (std::uint32_t seed = 0; seed < 64 && seeds.size() < 4; ++seed) {
        const std::uint32_t one[1] = {seed};
        const auto alone = run_budget(one, false, false);
        const auto& r = alone.results.at(200U + seed);
        if (alone.fatal.empty() && r.error.empty() && !r.ids.empty() && r.ids.back() == kEos && r.ids.size() > 8U) seeds.push_back(seed);
    }
    check(seeds.size() == 4U, name + ": four requests that end on EOS after the forced closure");
    if (seeds.size() != 4U) return;
    const auto serial = run_budget(seeds, false, false);
    check(serial.fatal.empty(), name + ": the one-row run completes");
    // Before the fix: the window walks past the selected EOS and the backend's publish invariant fails.
    const auto before = run_budget(seeds, true, true);
    check(before.fatal == "cohort backend: the published pending row differs from the kept selection",
          name + ": without the stop ids the pass reproduces the pending-row mismatch (got '" + before.fatal + "')");
    // The fix: the window's selection stops at the request's stop ids.
    const auto fixed = run_budget(seeds, true, false);
    check(fixed.fatal.empty(), name + ": no pending-row mismatch (got '" + fixed.fatal + "')");
    check(fixed.stops_inside_window > 0U, name + ": a window selected EOS before its last row");
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        const auto id = 200U + seeds[i];
        if (!fixed.results.contains(id) || !serial.results.contains(id)) {
            check(false, name + ": every request finished");
            continue;
        }
        const auto& got = fixed.results.at(id);
        const auto& want = serial.results.at(id);
        check(got.error.empty(), name + ": no error for " + std::to_string(id));
        check(got.ids == want.ids, name + ": ids == the one-row run for " + std::to_string(id));
        check(got.finish == "stop" && got.ids.back() == kEos, name + ": the request ends on its EOS");
        const auto verdict = fixed.selections[i]->verdict(std::string(got.finish), "mtp-host");
        const auto reference = serial.selections[i]->verdict(std::string(want.finish), "mtp-host");
        check(verdict.closure == "forced" && verdict.reasoning_tokens == 4U, name + ": the budget forced the closure");
        check(verdict.forced_ids == reference.forced_ids && verdict.status == reference.status,
              name + ": the published selection state equals the one-row run");
    }
}

void test_steady_lane_lookup_reachable() {
    // P0-2 regression guard:
    // 1. With an unconditional lookup arm alongside a model arm in steady calibrated mode, lookup stays available
    //    during normal decode (even while the model arm is available) and executes when it beats model drafting.
    // 2. If a backend supplies a conditionally gated lookup fallback (available returns false while model is
    //    available), LaneSpeculator must NOT disable c.copy on the model arm (separate_lookup requires !arm.available).
    // Seed the prompt with the target's own deterministic orbit repeated so lookup matches AND verifies as hits.
    std::vector<std::uint32_t> orbit{1U, 5U};
    for (std::size_t i = 0; i < 40U; ++i) orbit.push_back(next_id(orbit));
    // Repeat the orbit prefix so the stream's tail matches an earlier occurrence that continues identically.
    std::vector<std::uint32_t> prompt = orbit;
    prompt.insert(prompt.end(), orbit.begin(), orbit.begin() + 6U);
    // Align parity: orbit has even length (42), so next_id after prompt[0..47] continues orbit[6..]!
    std::stringstream table("strix-lane-depth-cost/v1\n", std::ios::in | std::ios::out | std::ios::ate);
    for (std::uint32_t r = 1U; r <= 8U; ++r) table << "verify " << r << ' ' << (50.0 + 4.0 * double(r - 1U)) << '\n';
    for (std::uint32_t k = 1U; k <= 7U; ++k) table << "draft dfly " << k << " 25.0 0.10\n";
    for (std::uint32_t k = 1U; k <= 7U; ++k) table << "draft lookup " << k << " 0.05 0.90\n";
    const auto costs = read_lane_depth_costs(table);

    const auto warm_lookup_tune = [](strix::spec::BlockConfig& c) {
        c.arbiter.min_lookup_evidence = 1.0;
        c.arbiter.lookup_prior = {9.0, 1.0};
    };

    const auto run_steps = [&](LaneSpeculator& lane, std::uint32_t target_tokens) {
        std::vector<std::uint32_t> ids;
        std::uint64_t lookup_steps = 0, lookup_copied = 0;
        while (ids.size() < target_tokens) {
            strix::spec::StepParams p;
            p.context = prompt.size() - 1U + ids.size();
            p.remaining = target_tokens - static_cast<std::uint32_t>(ids.size());
            p.max_rows = std::min(p.remaining, 8U);
            const auto rec = lane.step(ids, p);
            if (rec.source == strix::spec::Source::lookup && rec.copy > 0U) {
                ++lookup_steps;
                lookup_copied += rec.copy;
            }
        }
        return std::tuple{ids, lookup_steps, lookup_copied};
    };

    CohortRequest req;
    req.prompt.assign(prompt.begin(), prompt.end());
    req.max_tokens = 24U;
    const auto expected_ids = solo(req);

    // Case 1: Unconditional lookup arm (block_lookup_fallback shape) alongside available model arm
    {
        double clock = 0.0;
        HookBackend backend(1U, 8U);
        backend.verify_clock = &clock;
        CalibratedChain dfly(prompt, &clock, 25.0, 0U);
        strix::spec::ChainArm model_arm{&dfly, "dfly"};
        model_arm.available = [](std::uint64_t, std::uint32_t width) { return width >= 2U; };
        model_arm.tune = warm_lookup_tune;
        strix::spec::ChainArm lookup_arm{nullptr, "lookup"};
        lookup_arm.base = true;
        lookup_arm.tune = warm_lookup_tune;
        backend.chain_arms = {model_arm, lookup_arm};
        backend.prefill(0U, std::span(prompt).first(prompt.size() - 1U), true);

        CohortConfig::LaneSpeculation cfg;
        cfg.depth_costs = costs;
        cfg.arm_selector.steady_probe_tokens = 32U;
        cfg.arm_selector.clock_ms = [&] { return clock; };
        LaneSpeculator lane(backend, 0U, cfg, 8U);
        lane.start(prompt.back(), prompt);
        const auto* sel = lane.selector();
        check(sel != nullptr && sel->size() == 2U, "steady lookup: selector binds dfly + lookup arms");
        const auto [ids, lookup_steps, lookup_copied] = run_steps(lane, 24U);
        check(ids == expected_ids, "steady lookup: exact greedy ID parity");
        check(lookup_steps > 0U && lookup_copied > 0U,
              "steady lookup: lookup executes during normal decode when it beats model drafting");
        check(sel != nullptr && sel->stats(1U).passes > 0U, "steady lookup: lookup arm ran");
        backend.release(0U);
    }

    // Case 2: Conditionally gated lookup fallback (!dfly_room) must NOT strip copy from the model arm
    {
        double clock = 0.0;
        HookBackend backend(1U, 8U);
        backend.verify_clock = &clock;
        CalibratedChain dfly(prompt, &clock, 25.0, 0U);
        strix::spec::ChainArm model_arm{&dfly, "dfly"};
        model_arm.available = [](std::uint64_t, std::uint32_t width) { return width >= 2U; };
        model_arm.tune = warm_lookup_tune;
        strix::spec::ChainArm gated_lookup{nullptr, "lookup"};
        gated_lookup.available = [avail = model_arm.available](std::uint64_t p, std::uint32_t w) { return !avail(p, w); };
        gated_lookup.tune = warm_lookup_tune;
        backend.chain_arms = {model_arm, gated_lookup};
        backend.prefill(0U, std::span(prompt).first(prompt.size() - 1U), true);

        CohortConfig::LaneSpeculation cfg;
        cfg.depth_costs = costs;
        cfg.arm_selector.steady_probe_tokens = 32U;
        cfg.arm_selector.clock_ms = [&] { return clock; };
        LaneSpeculator lane(backend, 0U, cfg, 8U);
        lane.start(prompt.back(), prompt);
        const auto* sel = lane.selector();
        check(sel != nullptr && sel->size() == 2U, "gated lookup: selector binds dfly + gated lookup");
        const auto [ids, lookup_steps, lookup_copied] = run_steps(lane, 24U);
        check(ids == expected_ids, "gated lookup: exact greedy ID parity");
        check(lookup_steps > 0U && lookup_copied > 0U,
              "gated lookup: lookup remains reachable via model arm during normal decode");
        backend.release(0U);
    }
}

void test_selection_refusal() {
    HookBackend be(2, 16);
    CohortDecoder dec(be, CohortConfig{});
    CohortRequest plain = request(70, 6, 10, 2), bad = request(71, 6, 10, 4);
    auto policy = std::make_shared<Refuses>();
    bad.selection = policy;
    dec.submit(plain);
    dec.submit(bad);
    auto res = run_all(dec);
    check(res[70].error.empty() && res[70].ids == solo(plain), "refusal: the other lane is unaffected");
    check(res[71].error.find("selection") != std::string::npos && res[71].ids.empty(), "refusal: the request ends with the policy error");
    check(policy->discards >= 1, "refusal: the attempt was discarded");
}

}  // namespace

int main() {
    test_chain_startup_calibration();
    test_chain_startup_verify_stall();
    test_chain_cold_start_and_request_evidence();
    test_chain_plain_floor_serving();
    test_chain_plain_floor_recheck_serving();
    test_calibrated_lane_depth();
    test_work_priced_lane_arms();
    test_steady_lane_lookup_reachable();
    test_decode_advance_admission();
    for (const auto width : {1U, 32U, 64U}) {
        test_decode_advance_live_weights(width, true);
        test_decode_advance_live_weights(width, false);
    }
    test_device_drafts(false);
    test_device_drafts(true);
    test_uniform_verify_windows(64, 5);
    test_uniform_verify_windows(39, 4);
    test_retained_prefix();
    test_paged_prefix(false, false);
    test_paged_decode_end(false, 1U);
    test_paged_decode_end(true, 1U);
    test_paged_decode_end(true, 32U);
    test_paged_prefix(true, false);
    test_paged_prefix(true, true);
    test_request_weight_routes();
    test_grouped_prompts();
    test_selection(false);
    test_selection(true);
    test_selection_refusal();
    test_selection_in_pass();
    test_selection_in_pass_thinking_budget_stop();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort lane hooks: PASS\n";
    return 0;
}
