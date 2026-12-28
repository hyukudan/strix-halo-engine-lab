// Two-rank replication of the shared multi-request decoder (strix/serve/replicated_cohort.hpp), on the host:
// rank 0 runs CohortDecoder over a ReplicatedCohort, rank 1 runs follow_cohort() on its own backend, connected by an
// in-memory transport. Invariants: rank 1 makes exactly rank 0's backend calls (same arguments, same order) and ends
// with the same per-lane state; every request's ids equal its solo run; one control message per forward when commit
// and release are rank-local; a dropped / altered control message stops rank 1 before its backend sees it.
#include "replica_test_transport.hpp"
#include "strix/pair/cohort_layers.hpp"
#include "strix/pair/lockstep.hpp"
#include "strix/serve/packed_layer_stage.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/dist/exchange_transport.hpp"
#include "strix/device_allocation_error.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/deployment.hpp"
#ifdef STRIX_TEST_LANE_HOME
#include "strix/env_flags.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/serve/pair_cohort_service.hpp"
#endif

#ifdef STRIX_TEST_REPLICA_TRANSPORTS
#include "strix/dist/communicator.hpp"
#include "strix/dist/host_copy.hpp"

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace strix::serve;

#ifdef STRIX_TEST_REPLICA_TRANSPORTS
namespace strix::dist {
void enqueue_host_d2h_copy(void* mapped_host, const void* device, std::size_t bytes, hipStream_t) {
    std::memcpy(mapped_host, device, bytes);
}
// The route calibration's load kernel (STRIX_DIST_ROUTE=auto_loaded) has no host form: nothing to read here.
void enqueue_read_test(const void*, void*, std::size_t, int, unsigned, void*, hipStream_t) {}
}
#endif

namespace {
// A one-shot allocation failure on the calling rank only.
thread_local std::size_t fail_allocation_size = 0;
thread_local bool fail_next_allocation = false;
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void free_test_allocation(void* ptr) noexcept { std::free(ptr); }
}

void* operator new(std::size_t size) {
    if (fail_next_allocation || (fail_allocation_size != 0 && size == fail_allocation_size)) {
        fail_next_allocation = false;
        fail_allocation_size = 0;
        throw std::bad_alloc{};
    }
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept { free_test_allocation(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

namespace {
int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) { ++failures; std::cerr << "FAIL: " << label << '\n'; }
}

using strix::test::QueueTransport;
using strix::test::Pair;

// Deterministic "model" of tests/cohort_decode_tests.cpp: the next id depends only on the lane's own context.
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx, std::uint32_t vocab) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const std::uint32_t parity = static_cast<std::uint32_t>(ctx.size() % 2U);
    return (a * 5U + 1U + parity * (a % 2U)) % vocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r, std::uint32_t vocab) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(ctx, vocab);
        out.push_back(t);
        ctx.push_back(t);
        if (std::ranges::find(r.stop, t) != r.stop.end()) break;
    }
    return out;
}

std::string join(std::span<const std::uint32_t> v) {
    std::string s;
    for (const auto x : v) s += std::to_string(x) + ',';
    return s;
}

// A word no prompt holds: placed right after a prompt in memory, a restore that sees it read past the prompt.
constexpr std::uint32_t kSentinel = 0xFFFFFFF0U;

// Records every state-changing call; the ranks must produce the same record.
class FakeBackend final : public CohortBackend {
public:
    FakeBackend(std::uint32_t lanes, std::uint32_t rows, std::uint32_t vocab)
        : lanes_(lanes), rows_(rows), vocab_(vocab), ctx_(lanes) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_positions() const override { return 1U << 20U; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (on_prefill) on_prefill();
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
        log.push_back("P" + std::to_string(lane) + (first ? "f:" : ":") + join(tokens));
        ++prefills;
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (on_verify) on_verify();
        check(window_.empty(), "verify with an open window");
        withheld_.clear();
        std::string rec = "V";
        std::size_t base = 0;
        for (const auto& g : groups) {
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c, vocab_);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            rec += std::to_string(g.lane) + "x" + std::to_string(g.rows) + (g.reads_scores ? "r" : "") + ';';
            if (!g.reads_scores) withheld_.push_back(g.lane);
            base += g.rows;
        }
        log.push_back(rec + join(tokens));
        ++forwards;
    }
    // A score-aware backend: a group verified as unread has no scores to read (a pick-only route).
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        if (std::ranges::find(withheld_, lane) != withheld_.end()) throw std::logic_error("scores withheld");
        log.push_back("L" + std::to_string(lane));
        scores_.assign(4, static_cast<float>(lane));
        return scores_;
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size() && g < accept.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
        }
        window_.clear();
        log.push_back("C" + join(accept));
        ++commits;
    }
    void release(std::uint32_t lane) override {
        ctx_.at(lane).clear();
        log.push_back("R" + std::to_string(lane));
        ++releases;
    }
    bool prefill_emits_first() const override { return whole; }
    std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                       std::span<const std::uint32_t>) const noexcept override {
        if (!positional || !restores || prompt.empty()) return 0;
        const auto& kept = resident[lane];
        const auto match = std::ranges::mismatch(kept, prompt.first(prompt.size() - 1U));
        return static_cast<std::uint64_t>(match.in1 - kept.begin());
    }
    std::uint64_t restore(std::uint32_t lane, std::span<const std::uint32_t> prompt) override {
        check(std::ranges::find(prompt, kSentinel) == prompt.end(), "restore read a word past the prompt");
        std::size_t best = 0;
        for (const auto& kept : restores ? retained : std::vector<std::vector<std::uint32_t>>{}) {
            std::size_t n = 0;
            // a whole-prompt backend (prefill emits the first id) may restore every prompt row, others all but the last
            while (n < kept.size() && n + (whole ? 0U : 1U) < prompt.size() && kept[n] == prompt[n]) ++n;
            best = std::max(best, n);
        }
        if (positional) best = static_cast<std::size_t>(resident_prefix_rows(lane, prompt, {}));
        if (best == 0) return 0;  // nothing restored: no state change (the lane starts with prefill(first = true))
        ctx_.at(lane).assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(best));
        log.push_back("S" + std::to_string(lane) + ":" + std::to_string(best));
        return best;
    }
    void capture(std::uint32_t lane, std::span<const std::uint32_t> committed) override {
        if (positional) resident[lane].assign(committed.begin(), committed.end());
        else retained.emplace_back(committed.begin(), committed.end());
        log.push_back("K" + std::to_string(lane) + ":" + join(committed));
    }
    void prefill_group(std::span<const CohortPrompt> members) override {
        if (on_prefill) on_prefill();
        std::string rec = "G";
        for (const auto& m : members) {
            if (m.first) ctx_.at(m.lane).clear();
            ctx_.at(m.lane).insert(ctx_[m.lane].end(), m.tokens.begin(), m.tokens.end());
            rec += std::to_string(m.lane) + (m.first ? "f:" : ":") + join(m.tokens) + ';';
        }
        log.push_back(rec);
    }
    void bind_lane(std::uint32_t lane, std::uint64_t request_id, std::span<const std::uint32_t> traits) override {
        log.push_back("B" + std::to_string(lane) + ":" + std::to_string(request_id) + ":" + join(traits));
        ++binds;
    }
    void control(std::span<const std::uint32_t> words) override {
        log.push_back("X" + join(words));
        ++controls;
    }
    // Not logged: the binding is rank 0's alone, so the two ranks' call logs stay comparable.
    void bind_sampler(std::uint32_t lane, const std::shared_ptr<strix::TokenSampler>& sampler) override {
        bound_samplers.emplace_back(lane, sampler);
    }
    std::vector<std::pair<std::uint32_t, std::shared_ptr<strix::TokenSampler>>> bound_samplers;
    void bind_score_selection(std::uint32_t lane) override { score_selections.push_back(lane); }
    std::vector<std::uint32_t> score_selections;
    // The prompt length each scoped slice carried (a route chosen by it), then the plain prefill.
    void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                        std::uint64_t prompt_tokens) override {
        scopes.push_back(prompt_tokens);
        prefill(lane, tokens, first);
    }
    // steps: a stepping backend (prompt_steps); each call logs its scope (whole prompt, final, checkpoint) and prefills
    bool prompt_steps() const override { return steps; }
    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const CohortPrefillScope& scope) override {
        if (!steps) {
            CohortBackend::prefill_request(lane, tokens, first, scope);
            return;
        }
        log.push_back("S" + std::to_string(lane) + ":" + std::to_string(scope.prompt_rows) + ":" +
                      std::to_string(scope.positions) + ":" + (scope.final ? "F" : "-") + (scope.checkpoint ? "C" : "-") +
                      ":" + join(scope.prompt));
        prefill(lane, tokens, first);
    }
    bool steps = false;
    std::uint32_t prompt_tail_rows() const override { return tail; }
    PromptPieceRule prompt_piece_rule() const override { return rule; }
    std::uint64_t prompt_call_chunk(std::uint64_t rows) const override { return call_chunk ? std::min(rows, call_chunk) : rows; }
    std::uint32_t max_batch_verify_rows() const override { return batch_rows; }
    std::vector<std::uint64_t> scopes;
    std::uint32_t tail = 0, batch_rows = 0;
    std::uint64_t call_chunk = 0;
    PromptPieceRule rule{};
    std::vector<std::vector<std::uint32_t>> retained;
    bool positional = false;
    std::vector<std::vector<std::uint32_t>> resident;
    std::function<void()> on_verify;
    std::function<void()> on_prefill;
    bool restores = true;  // false: this rank's store cannot restore (a diverging replica)
    bool whole = false;    // prefill_emits_first: restore may return the whole prompt
    const std::vector<std::vector<std::uint32_t>>& state() const { return ctx_; }
    ForwardPromptRows forward_prompt_rows() const override { return forward_limits; }
    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        std::string rec = "M";
        for (const auto& m : prompts) {
            if (m.first) ctx_.at(m.lane).clear();
            ctx_.at(m.lane).insert(ctx_[m.lane].end(), m.tokens.begin(), m.tokens.end());
            if (forward_limits.co_forward_rows != 0U) rec += m.final ? "end/" : "piece/";
            rec += std::to_string(m.lane) + (m.first ? "f:" : ":") + join(m.tokens) + ';';
        }
        log.push_back(rec);
        ++mixed;
        if (!groups.empty()) verify(groups, tokens, top);
    }
    ForwardPromptRows forward_limits{};  // prompt rows inside the decode forward (none by default)
    std::uint64_t mixed = 0;

    // Lane state (shared KV home): a copy of the lane's first `rows` committed ids; live / peak count this rank's shares.
    bool lane_state = false, refuse_lane_restore = false;
    std::uint64_t lane_share_scale = 1;  // this rank's share bytes per row word (an uneven layer cut: ranks differ)
    std::shared_ptr<std::uint64_t> live = std::make_shared<std::uint64_t>(0);
    std::uint64_t peak_live = 0;
    bool lane_state_supported() const override { return lane_state; }
    bool decode_rows_reusable() const override { return lane_state; }
    strix::session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows, LaneStatePurpose purpose) override {
        const auto& c = ctx_.at(lane);
        check(rows <= c.size(), "lane capture within the committed rows");
        auto counter = live;
        ++*counter;
        peak_live = std::max(peak_live, *counter);
        std::shared_ptr<const std::vector<std::uint32_t>> copy(
            new std::vector<std::uint32_t>(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(std::min<std::uint64_t>(rows, c.size()))),
            [counter](const std::vector<std::uint32_t>* p) {
                --*counter;
                delete p;
            });
        log.push_back("Ls" + std::to_string(lane) + ":" + std::to_string(rows) + ":" +
                      std::to_string(static_cast<std::uint32_t>(purpose)));
        return {copy, rows * 4U * lane_share_scale};
    }
    bool restore_lane(std::uint32_t lane, const strix::session::RankState& state, std::uint64_t rows) override {
        if (refuse_lane_restore) return false;  // no state change, nothing logged
        const auto* rows_of = static_cast<const std::vector<std::uint32_t>*>(state.owner.get());
        check(rows_of != nullptr && rows_of->size() >= rows, "lane restore of a captured state");
        ctx_.at(lane).assign(rows_of->begin(), rows_of->begin() + static_cast<std::ptrdiff_t>(rows));
        log.push_back("Lr" + std::to_string(lane) + ":" + std::to_string(rows));
        return true;
    }

    // lane state files: this rank's share as words in the shared file body ("tag" names the rank in the layout key)
    std::string file_tag = "rank";
    bool lane_state_files() const override { return lane_state; }
    void save_lane_state(const strix::session::RankState& state, const std::string& file) override {
        const auto& rows_of = *static_cast<const std::vector<std::uint32_t>*>(state.owner.get());
        std::vector<std::uint8_t> bytes(rows_of.size() * 4U);
        if (!rows_of.empty()) std::memcpy(bytes.data(), rows_of.data(), bytes.size());
        if (fail_lane_save_device_oom) throw strix::DeviceAllocationError("injected device oom on save", 2);
        if (fail_lane_save_bad_alloc) throw std::bad_alloc();
        if (fail_lane_save) throw std::runtime_error("lane state share not written");
        lane_state_file::write(file, "fake-lane-rows-v1 " + file_tag, bytes);
        log.push_back("Lw");
    }
    bool fail_lane_save = false;
    bool fail_lane_save_device_oom = false;
    bool fail_lane_load_device_oom = false;
    bool fail_lane_save_bad_alloc = false;
    bool fail_lane_load_bad_alloc = false;
    strix::session::RankState load_lane_state(const std::string& file) override {
        if (fail_lane_load_device_oom) throw strix::DeviceAllocationError("injected device oom on load", 2);
        if (fail_lane_load_bad_alloc) throw std::bad_alloc();
        const auto bytes = lane_state_file::read(file, "fake-lane-rows-v1 " + file_tag);
        auto rows_of = std::make_shared<std::vector<std::uint32_t>>(bytes.size() / 4U);
        if (!bytes.empty()) std::memcpy(rows_of->data(), bytes.data(), bytes.size());
        log.push_back("Ll");
        return {std::shared_ptr<const std::vector<std::uint32_t>>(std::move(rows_of)), bytes.size() * lane_share_scale};
    }

    std::vector<std::string> log;
    std::uint64_t forwards = 0, prefills = 0, commits = 0, releases = 0, binds = 0, controls = 0;

private:
    std::uint32_t lanes_, rows_, vocab_;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
    std::vector<std::uint32_t> withheld_;  // lanes of the open window verified as unread
    std::vector<float> scores_;
};

std::vector<CohortRequest> requests(std::uint32_t count, std::uint32_t vocab) {
    std::vector<CohortRequest> out;
    for (std::uint32_t i = 0; i < count; ++i) {
        CohortRequest r;
        r.id = 100 + i;
        const std::uint32_t len = 3 + (i * 11U) % 40U;
        for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((i * 13U + k * 5U) % vocab);
        r.max_tokens = 20 + (i * 17U) % 50U;
        if (i % 3 == 2) r.stop = {(i * 7U) % vocab};
        r.retain = false;  // the message counts below are the plain protocol's; run_hooks covers capture / restore
        out.push_back(r);
    }
    return out;
}

strix::dist::ExchangeTransport exchange_adapter(QueueTransport& link) {
    return strix::dist::ExchangeTransport(
        [&link](auto out, auto in) { link.exchange(out, in); }, "test-exchange",
        [&link](const std::string& why) { link.abort(why); });
}

// Runs rank 1 on its own thread; returns its round count (or the error it stopped with).
struct Follower {
    std::thread thread;
    std::uint64_t rounds = 0;
    std::string error;
    bool protocol_error = false;
    void start(CohortBackend& be, strix::dist::Transport& link, ReplicaOptions options) {
        thread = std::thread([this, &be, &link, options] {
            try {
                rounds = follow_cohort(be, link, options);
            } catch (const strix::pair::ProtocolError& e) {
                protocol_error = true;
                error = e.what();
            } catch (const std::exception& e) {
                error = e.what();
            }
        });
    }
};

// The first stage owns the token recurrence, the final stage owns a
// different recurrence and its score row. Neither stage can run a request
// alone. A solo reference below evaluates those recurrences independently.
class LayerSlots {
public:
    LayerSlots(strix::dist::Transport& transport, bool head) : seam_(transport), head_(head) {}
    std::uint32_t vocab() const { return 17; }
    void configure_slots(std::uint32_t count) { state_.resize(count); }
    void reset_slot(std::uint32_t lane) { state_.at(lane) = 0; }
    void release_slot(std::uint32_t lane) { reset_slot(lane); }

    void forward_slots(std::span<const strix::session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> picks) {
        hidden_.resize(ids.size());
        scores_.resize(ids.size() * vocab());
        pending_.clear();
        const auto pass = [&] {
            std::size_t row = 0;
            for (std::size_t g = 0; g < groups.size(); ++g) {
                const auto [lane, rows] = groups[g];
                std::vector<std::uint32_t> frontiers;
                auto value = state_.at(lane);
                for (std::uint32_t i = 0; i < rows; ++i, ++row) {
                    if (head_) {
                        value = (value * 3U + static_cast<std::uint32_t>(hidden_[row])) % vocab();
                        picks[row] = value;
                        for (std::uint32_t token = 0; token < vocab(); ++token)
                            scores_[row * vocab() + token] = token == value ? 4.0F : -1.0F;
                    } else {
                        value = (value + ids[row] + 1U) % vocab();
                        hidden_[row] = static_cast<float>(value);
                    }
                    frontiers.push_back(value);
                }
                if (g < eager) state_[lane] = value;
                else pending_.emplace_back(lane, std::move(frontiers));
            }
        };
        seam_.forward(head_, hidden_, picks, pass, [](float*) {}, [](const float*) {});
        if (eager > 1U) ++prompt_groups;
        if (groups.size() - eager > 1U) ++decode_rounds;
    }
    void read_slot_logits(std::uint32_t row, std::span<float> output) {
        seam_.read_scores(head_, output, [&] {
            std::ranges::copy(std::span(scores_).subspan(std::size_t(row) * vocab(), vocab()), output.begin());
        });
    }
    void commit_slots(std::span<const std::uint32_t> keep) {
        if (keep.size() != pending_.size()) throw std::logic_error("wrong number of commits");
        for (std::size_t g = 0; g < keep.size(); ++g)
            if (keep[g] != 0U) state_[pending_[g].first] = pending_[g].second.at(keep[g] - 1U);
        if (std::ranges::all_of(keep, [](auto n) { return n == 0U; })) ++discards;
        pending_.clear();
    }

    unsigned prompt_groups = 0, decode_rounds = 0, discards = 0;

private:
    strix::pair::layers::CohortLayers seam_;
    bool head_;
    std::vector<std::uint32_t> state_;
    std::vector<float> hidden_, scores_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> pending_;
};

void run_layer_slots() {
    Pair link;
    LayerSlots stage0(link.t0, false), stage1(link.t1, true);
    PackedSlotCohort backend0(stage0, 16U, 32U, 64U), backend1(stage1, 16U, 32U, 64U);
    ReplicaOptions options;
    options.collective_reads = true;
    Follower follower;
    follower.start(backend1, link.t1, options);
    try {
        ReplicatedCohort pair(backend0, link.t0, options);
        for (const auto width : {1U, 2U, 4U, 8U, 16U}) {
            std::vector<std::array<std::uint32_t, 2>> tokens(width);
            std::vector<CohortPrompt> prompts;
            std::vector<CohortGroup> groups;
            std::vector<std::uint32_t> next(width), picks(width);
            std::vector<std::uint32_t> stage_a(width), stage_b(width);
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                tokens[lane] = {lane, (lane * 2U) % stage0.vocab()};
                prompts.push_back({lane, tokens[lane], true});
                groups.push_back({lane, 1U, true});
            }
            const auto solo_step = [&](std::uint32_t lane, std::uint32_t token) {
                stage_a[lane] = (stage_a[lane] + token + 1U) % stage0.vocab();
                stage_b[lane] = (stage_b[lane] * 3U + stage_a[lane]) % stage0.vocab();
            };
            pair.prefill_group(prompts);
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                for (const auto token : tokens[lane]) solo_step(lane, token);
                next[lane] = stage_b[lane];
                check(pair.prefill_top(lane) == next[lane], "split layer prefill pick equals solo");
            }
            pair.verify(groups, next, picks);
            pair.discard_verify();
            for (unsigned step = 0; step < 5U; ++step) {
                pair.verify(groups, next, picks);
                for (std::uint32_t lane = 0; lane < width; ++lane) {
                    solo_step(lane, next[lane]);
                    check(picks[lane] == stage_b[lane], "split layer decode pick equals solo");
                    const auto scores = pair.read_final_logits(lane);
                    for (std::uint32_t token = 0; token < stage0.vocab(); ++token)
                        check(std::bit_cast<std::uint32_t>(scores[token]) ==
                                  std::bit_cast<std::uint32_t>(token == stage_b[lane] ? 4.0F : -1.0F),
                              "split layer logits are bit-exact");
                }
                pair.commit(std::vector<std::uint32_t>(width, 1U));
                next = picks;
            }
            for (std::uint32_t lane = 0; lane < width; ++lane) pair.release(lane);
        }
        pair.close();
    } catch (...) {
        follower.thread.join();
        throw;
    }
    follower.thread.join();
    check(follower.error.empty(), "split layer follower closed normally");
    check(stage0.prompt_groups == 4U && stage0.prompt_groups == stage1.prompt_groups, "split layer grouped admission");
    check(stage0.decode_rounds == 24U && stage0.decode_rounds == stage1.decode_rounds, "split layer batched decode");
    check(stage0.discards == 5U && stage0.discards == stage1.discards, "failed window rolled back on both stages");
}

// A stage of a layer split under the shared PackedLayerStage: verify rows cross the seam once per pass, a lone prompt
// piece (prompt_units_on) runs in units of kUnit rows whose rows cross the seam per unit. Recurrences as LayerSlots.
class UnitStage {
public:
    static constexpr std::uint32_t kUnit = 3;
    explicit UnitStage(bool windows) : windows_(windows) {}
    std::uint32_t vocab() const { return 17; }
    void configure_slots(std::uint32_t count) { state_.assign(count, 0U); }
    void reset_slot(std::uint32_t lane) { state_.at(lane) = 0; }
    void release_slot(std::uint32_t lane) { reset_slot(lane); }
    void commit_slots(std::span<const std::uint32_t> keep) {
        for (std::size_t g = 0; g < keep.size(); ++g)
            if (keep[g] != 0U) state_[pending_[g].first] = pending_[g].second.at(keep[g] - 1U);
        pending_.clear();
    }
    void set_head(bool head) { head_ = head; }
    std::uint32_t advance(std::uint32_t value, std::uint32_t id, float in) const {
        return head_ ? (value * 3U + static_cast<std::uint32_t>(in)) % vocab() : (value + id + 1U) % vocab();
    }
    void forward_slots(std::span<const strix::session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> picks) {
        ++verify_passes;
        hidden_.resize(ids.size());
        pending_.clear();
        std::size_t row = 0;
        for (std::size_t g = 0; g < groups.size(); ++g) {
            const auto [lane, rows] = groups[g];
            std::vector<std::uint32_t> frontiers;
            auto value = state_.at(lane);
            for (std::uint32_t i = 0; i < rows; ++i, ++row) {
                value = advance(value, ids[row], hidden_[row]);
                if (head_) picks[row] = value;
                else hidden_[row] = static_cast<float>(value);
                frontiers.push_back(value);
            }
            if (g < eager) state_[lane] = value;
            else pending_.emplace_back(lane, std::move(frontiers));
        }
    }
    std::size_t hidden_row_bytes() const { return sizeof(float); }
    void export_hidden(float* out, std::uint32_t rows) { std::copy_n(hidden_.begin(), rows, out); }
    void import_hidden(const float* in, std::uint32_t rows) { hidden_.assign(in, in + rows); }
    void read_slot_logits(std::uint32_t, std::span<float> out) { std::ranges::fill(out, 0.0F); }
    std::size_t packed_slot_state_bytes(std::uint32_t) const { return sizeof(std::uint32_t); }
    void export_packed_slot(std::uint32_t lane, std::uint32_t, std::span<std::byte> image) {
        std::memcpy(image.data(), &state_.at(lane), sizeof(std::uint32_t));
    }
    void import_packed_slot(std::uint32_t lane, std::uint32_t, std::span<const std::byte> image) {
        std::memcpy(&state_.at(lane), image.data(), sizeof(std::uint32_t));
    }
    bool prompt_units_on() const { return windows_; }
    template <class Seam>
    void prompt_units(const strix::session::SlotRows& piece, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> picks, Seam& seam) {
        auto value = state_.at(piece.slot);
        for (std::uint32_t at = 0; at < piece.rows; at += kUnit) {
            const auto rows = std::min(kUnit, piece.rows - at);
            std::vector<float> unit(rows);
            if (head_) seam.receive(std::as_writable_bytes(std::span(unit)));
            for (std::uint32_t i = 0; i < rows; ++i) {
                value = advance(value, ids[at + i], unit[i]);
                unit[i] = static_cast<float>(value);
            }
            if (!head_) seam.send(std::as_bytes(std::span(unit)));
            ++units;
        }
        state_[piece.slot] = value;
        if (head_) picks.back() = value;
    }
    unsigned units = 0, verify_passes = 0;

private:
    bool windows_, head_ = false;
    std::vector<std::uint32_t> state_;
    std::vector<float> hidden_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> pending_;
};

// A lone prompt piece crosses the seam per unit (forward_units) and lands the solo picks; decode keeps the verify seam.
void run_layer_units() {
    Pair link;
    UnitStage stage0(true), stage1(true);
    stage1.set_head(true);
    strix::serve::PackedLayerStage<UnitStage> layer0(stage0, link.t0, false), layer1(stage1, link.t1, true);
    PackedSlotCohort backend0(layer0, 2U, 4U, 64U), backend1(layer1, 2U, 4U, 64U);
    const strix::serve::PackedPromptPasses passes{.rows = 64U, .members = 1U, .ride = false};
    backend0.set_prompt_passes(passes);
    backend1.set_prompt_passes(passes);
    ReplicaOptions options;
    Follower follower;
    follower.start(backend1, link.t1, options);
    std::uint32_t expect_units = 0;
    try {
        ReplicatedCohort pair(backend0, link.t0, options);
        std::uint32_t a[2] = {0, 0}, b[2] = {0, 0};
        const auto solo = [&](std::uint32_t lane, std::uint32_t id) {
            a[lane] = (a[lane] + id + 1U) % 17U;
            b[lane] = (b[lane] * 3U + a[lane]) % 17U;
        };
        const std::vector<std::vector<std::uint32_t>> prompts{{1, 4, 2, 9, 9, 3, 0, 5, 16, 7}, {6, 6, 1, 2, 8, 11, 3}};
        for (std::uint32_t lane = 0; lane < 2U; ++lane) {
            pair.prefill(lane, prompts[lane], true);
            for (const auto id : prompts[lane]) solo(lane, id);
            expect_units += (static_cast<std::uint32_t>(prompts[lane].size()) + UnitStage::kUnit - 1U) / UnitStage::kUnit;
            check(pair.prefill_top(lane) == b[lane], "prompt units: the piece's pick equals the solo recurrence");
        }
        std::vector<std::uint32_t> next{b[0], b[1]}, picks(2);
        const std::vector<CohortGroup> groups{{0U, 1U, true}, {1U, 1U, true}};
        for (unsigned step = 0; step < 4U; ++step) {
            pair.verify(groups, next, picks);
            for (std::uint32_t lane = 0; lane < 2U; ++lane) {
                solo(lane, next[lane]);
                check(picks[lane] == b[lane], "prompt units: decode after the piece equals the solo recurrence");
            }
            pair.commit(std::vector<std::uint32_t>(2U, 1U));
            next = picks;
        }
        pair.close();
    } catch (...) {
        follower.thread.join();
        throw;
    }
    follower.thread.join();
    check(follower.error.empty(), "prompt units: follower closed normally");
    check(stage0.units == expect_units && stage1.units == expect_units, "prompt units: one seam message per unit");
    check(stage0.verify_passes == 4U && stage1.verify_passes == 4U, "prompt units: prompts take no verify pass");
}

void run_identity(bool local_ops, const char* name) {
    const std::uint32_t vocab = 23, lanes = 4, rows = 8;
    Pair link;
    FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;  // long prompts and wide verifies need follow-up frames
    Follower follower;
    follower.start(be1, link.t1, options);
    std::vector<CohortResult> res;
    std::uint64_t rounds = 0;
    const auto reqs = requests(9, vocab);
    {
        ReplicatedCohort rep(be0, link.t0, options);
        CohortConfig cfg;
        cfg.context_draft = true;
        cfg.prompt_slice = 8;
        cfg.prior = {13.3, 0.113, 0.13, 0.0};
        CohortDecoder dec(rep, cfg);
        for (std::size_t i = 0; i < reqs.size() / 2; ++i) dec.submit(reqs[i]);
        for (int s = 0; s < 5; ++s) dec.step();
        for (std::size_t i = reqs.size() / 2; i < reqs.size(); ++i) dec.submit(reqs[i]);
        dec.run();
        res = dec.take_finished();
        rep.close();
        rounds = rep.rounds();
    }
    follower.thread.join();
    const std::string n = name;
    check(follower.error.empty(), n + ": rank 1 finished cleanly (" + follower.error + ")");
    check(res.size() == reqs.size(), n + ": every request finished");
    for (const auto& r : res) {
        const auto it = std::ranges::find_if(reqs, [&](const CohortRequest& q) { return q.id == r.id; });
        check(it != reqs.end() && r.error.empty() && r.ids == solo(*it, vocab), n + ": ids == solo for " + std::to_string(r.id));
    }
    check(be0.log == be1.log, n + ": rank 1 made exactly rank 0's backend calls");
    check(be0.state() == be1.state(), n + ": per-lane state equal on both ranks");
    check(be0.forwards > 0 && be0.prefills > 0 && be0.commits > 0 && be0.releases > 0, n + ": every call kind exercised");
    check(follower.rounds == rounds, n + ": both ranks counted the same control messages");
    const std::uint64_t expect = local_ops ? be0.forwards + be0.prefills + 1U  // + close
                                           : be0.forwards + be0.prefills + be0.commits + be0.releases + be0.binds +
                                                 be0.controls + 1U;
    check(rounds == expect, n + ": control messages per call (" + std::to_string(rounds) + " vs " +
                                std::to_string(expect) + ")");
}

#ifdef STRIX_TEST_LANE_HOME
void run_resident_conversation(bool local_ops) {
    constexpr std::uint32_t vocab = 23;
    Pair link;
    FakeBackend be0(2, 8, vocab), be1(2, 8, vocab);
    for (auto* rank : {&be0, &be1}) {
        rank->positional = true;
        rank->resident.resize(2);
    }
    ReplicaOptions options;
    options.local_ops = local_ops;
    Follower follower;
    follower.start(be1, link.t1, options);
    {
        ReplicatedCohort rep(be0, link.t0, options);
        CohortRetention retention;
        retention.identity = {"fixture", "exact", "paired-resident-v1", 1};
        retention.resident = CohortRetention::Resident::conversation;
        {
            CohortLaneStore store(rep, retention);
            CohortConfig config;
            config.context_draft = false;
            config.lane_home = &store;
            CohortDecoder decoder(rep, config);
            const CohortRequest first{1, {1, 2, 3, 4}, 5, {}};
            const CohortRequest second{2, {5, 6, 7, 8}, 5, {}};
            decoder.submit(first);
            decoder.submit(second);
            decoder.run();
            const auto seeded = decoder.take_finished();
            check(seeded.size() == 2U && seeded[0].ids == solo(first, vocab) && seeded[1].ids == solo(second, vocab),
                  "paired resident: seeded both lanes");

            auto prompt = second.prompt;
            const auto previous = solo(second, vocab);
            prompt.insert(prompt.end(), previous.begin(), previous.end());
            prompt.push_back(9);
            CohortRequest follow{3, prompt, 3, {}};
            follow.retain = false;
            decoder.submit(follow);
            decoder.run();
            const auto warm = decoder.take_finished().at(0);
            check(warm.lane == 1U && warm.restored == 8U && warm.restored_reply == 4U && warm.ids == solo(follow, vocab),
                  "paired resident: lane 1 restored committed reply rows and left the pending anchor");
            check(store.stats().resident_reply_hits == 1U && store.stats().resident_reply_rows == 4U,
                  "paired resident: reply-hit accounting");

            follow.id = 4U;
            decoder.submit(follow);
            decoder.run();
            const auto cold = decoder.take_finished().at(0);
            check(cold.lane == 0U && cold.restored == 0U && cold.ids == warm.ids,
                  "paired resident: no-store reads but leaves no reusable record");

            auto prompt_only = second;
            prompt_only.id = 5U;
            prompt_only.retain_resident_reply = false;
            decoder.submit(prompt_only);
            decoder.run();
            (void)decoder.take_finished();
            follow.id = 6U;
            decoder.submit(follow);
            decoder.run();
            const auto partial = decoder.take_finished().at(0);
            check(partial.restored == second.prompt.size() && partial.restored_reply == 0U && partial.ids == warm.ids,
                  "paired resident: reply opt-out keeps only the prompt");
        }
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && be0.log == be1.log, "paired resident: follower ran the same lane operations");
}

// The home's disk tier over a pair: rank 0 saves a kept turn (its share at .r0, rank 1 its own at .r1 by the same
// handle), a new pair loads it (each rank reads its share), and the follow-up restores it: ids == solo on both ranks,
// the same lane operations on both ranks, and each rank's file under its own layout key. Both shares sit in the one
// generation the manifest names, and rank 1's is on disk when save_turn returns; a save whose rank 1 share fails
// publishes nothing, so the turn saved before it still loads.
std::filesystem::path lane_generation(const std::string& dir) {
    std::filesystem::path found;
    unsigned count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        if (entry.is_directory() && entry.path().filename().string().rfind("gen-", 0) == 0U) {
            found = entry.path();
            ++count;
        }
    check(count == 1U, "lane files: one generation directory (" + std::to_string(count) + ")");
    return found;
}
void run_lane_files() {
    const std::string dir = (std::filesystem::temp_directory_path() / "strix-replica-lane-files").string();
    std::filesystem::remove_all(dir);
    const std::uint32_t vocab = 23, lanes = 2, rows = 8;
    const auto make = [](std::uint64_t id, std::vector<std::uint32_t> prompt, std::uint32_t max_tokens) {
        CohortRequest r;
        r.id = id;
        r.prompt = std::move(prompt);
        r.max_tokens = max_tokens;
        auto t = std::make_shared<CohortTurn>();
        t->metadata = {"conv", "chat-v1", "pair", ""};
        t->max_state_bytes = 1U << 16;
        r.turn = t;
        return r;
    };
    CohortRetention ret;
    ret.identity = {"fake-model", "exact", "fake-lane-rows-v1", 1};
    ret.policy.max_entries = 4;
    ret.policy.max_bytes = 1U << 20;
    ret.policy.completed_turns = true;
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 8;
    std::vector<std::uint32_t> p;
    for (std::uint32_t k = 0; k < 20; ++k) p.push_back((k * 7U + 3U) % vocab);
    const auto run_one = [](CohortDecoder& dec, CohortRequest r) {
        const auto id = r.id;
        dec.submit(std::move(r));
        dec.run();
        for (auto& res : dec.take_finished())
            if (res.id == id) return res;
        throw std::runtime_error("request did not finish");
    };
    CohortTurn turn;
    turn.metadata = {"conv", "chat-v1", "pair", ""};
    turn.max_state_bytes = 1U << 16;
    CohortResult a, b;
    bool saved = false, loaded = false, complete_at_return = false;
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            a = run_one(dec, make(1, p, 6));
            saved = home.save_turn(turn, dir);
            // before anything else is sent: the published turn already has rank 1's share
            complete_at_return = saved && std::filesystem::exists(lane_generation(dir) / "lane.r1");
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && be0.log == be1.log, "lane files: rank 1 saved its share in step (" + follower.error + ")");
    }
    const auto generation = lane_generation(dir);
    check(saved && complete_at_return && std::filesystem::exists(generation / "lane.r0") &&
              std::filesystem::exists(generation / "lane.r1") && std::filesystem::exists(generation / "turn") &&
              std::filesystem::exists(dir + "/manifest"),
          "lane files: manifest + turn + one share per rank in one generation, complete when the save returns");
    {   // A later turn whose rank 1 share cannot be written: the save throws, nothing is published, and the pair stays alive.
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        be1.fail_lane_save = true;
        Follower follower;
        follower.start(be1, link.t1, {});
        bool threw = false;
        CohortResult after;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            auto longer = p;
            longer.push_back(5);
            (void)run_one(dec, make(3, longer, 4));
            try {
                (void)home.save_turn(turn, dir);
            } catch (const std::exception&) {
                threw = true;
            }
            // The pair survives rank 1's save error and continues serving requests.
            after = run_one(dec, make(4, p, 5));
            rep.close();
        }
        follower.thread.join();
        check(threw && follower.error.empty(), "lane files: a rank 1 share that cannot be written fails the save without stopping the pair");
        check(after.error.empty() && after.ids == solo(make(4, p, 5), vocab),
              "lane files: pair keeps serving after rank 1 save failure");
        check(lane_generation(dir) == generation, "lane files: the failed save left the published generation in place");
    }
    {   // Named-session load_turn with a missing rank 1 share throws an error (never silently runs cold) and keeps the pair alive.
        const auto saved_r1 = generation / "lane.r1";
        const auto backup_r1 = std::filesystem::path(dir) / "lane.r1.bak";
        std::filesystem::rename(saved_r1, backup_r1);
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        bool threw = false;
        std::uint64_t entries_after = 99U;
        CohortResult after;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            try {
                (void)home.load_turn(turn, dir);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            entries_after = home.stats().entries;
            after = run_one(dec, make(5, p, 5));
            rep.close();
        }
        follower.thread.join();
        std::filesystem::rename(backup_r1, saved_r1);
        check(threw && entries_after == 0U && follower.error.empty(),
              "lane files: named-session load_turn with missing .r1 reports error without stopping the pair");
        check(after.error.empty() && after.ids == solo(make(5, p, 5), vocab),
              "lane files: pair keeps serving after named-session load_turn .r1 error");
    }
    auto next = p;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    for (std::uint32_t k = 0; k < 5; ++k) next.push_back((k * 3U + 2U) % vocab);
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            loaded = home.load_turn(turn, dir);
            b = run_one(dec, make(2, next, 7));
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && be0.log == be1.log, "lane files: rank 1 loaded and restored in step (" + follower.error + ")");
    }
    check(loaded, "lane files: the saved turn loads into a new pair");
    check(b.error.empty() && b.ids == solo(make(2, next, 7), vocab), "lane files: the loaded follow-up == solo");
    check(b.restored == p.size() + a.ids.size() - 1U, "lane files: the whole turn restored (" + std::to_string(b.restored) + ")");
    std::filesystem::remove_all(dir);
}

struct ScopedEnvVar {
    std::string key;
    bool had_old = false;
    std::string old_val;
    ScopedEnvVar(const char* k, const char* value) : key(k) {
        if (const char* cur = strix::envcfg::lookup_unrecorded(k)) {
            had_old = true;
            old_val = cur;
        }
        set(value);
    }
    ~ScopedEnvVar() { set(had_old ? old_val.c_str() : nullptr); }
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), value ? value : "");
#else
        if (value) ::setenv(key.c_str(), value, 1);
        else ::unsetenv(key.c_str());
#endif
    }
};

// Pair disk root cache fault containment: missing, corrupt, and unwritable .r1 shares never kill the pair,
// output always matches solo, a broken .r1 is repaired on the next cold prefill, and rank 1 removes sibling
// old generations after rank 0 publishes.
void run_pair_disk_root_fault_containment() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / "strix-replica-disk-root-faults").string();
    fs::remove_all(dir);
    ScopedEnvVar env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

    const std::uint32_t vocab = 23, lanes = 2, rows = 8;
    const std::vector<std::uint32_t> sys = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<std::uint32_t> prompt_a = sys, prompt_b = sys, prompt_c = sys;
    for (std::uint32_t t : {10U, 11U, 12U, 13U, 14U, 15U}) prompt_a.push_back(t);
    for (std::uint32_t t : {20U, 21U, 22U, 19U, 18U, 17U}) prompt_b.push_back(t);
    for (std::uint32_t t : {9U, 12U, 15U, 18U, 21U, 3U}) prompt_c.push_back(t);

    const auto make_req = [](std::uint64_t id, std::vector<std::uint32_t> prompt, std::uint32_t max_tokens) {
        CohortRequest r;
        r.id = id;
        r.prompt = std::move(prompt);
        r.max_tokens = max_tokens;
        r.stable_prefix = 8U;
        return r;
    };
    const auto run_one = [](CohortDecoder& dec, CohortRequest r) {
        const auto id = r.id;
        dec.submit(std::move(r));
        dec.run();
        for (auto& res : dec.take_finished())
            if (res.id == id) return res;
        throw std::runtime_error("request did not finish");
    };
    CohortRetention ret;
    ret.identity = {"fake-model", "exact", "fake-lane-rows-v1", 1};
    ret.policy.max_entries = 4;
    ret.policy.max_bytes = 1U << 20;
    ret.disk_root_dir = dir;
    CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = 8;

    const auto find_root_dir = [&]() -> fs::path {
        if (!fs::exists(dir)) return {};
        for (const auto& entry : fs::directory_iterator(dir))
            if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) return entry.path();
        return {};
    };

    // 1. Unwritable .r1 during disk root save: pair survives, manifest is NOT published, pair keeps serving.
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        be1.fail_lane_save = true;
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult ra, rb;
        std::uint64_t saved = 99U;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            ra = run_one(dec, make_req(1, prompt_a, 5));
            saved = home.stats().disk_roots_saved;
            rb = run_one(dec, make_req(2, prompt_b, 5));
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "pair disk root unwritable .r1: pair survived (" + follower.error + ")");
        check(ra.error.empty() && ra.ids == solo(make_req(1, prompt_a, 5), vocab),
              "pair disk root unwritable .r1: first request == solo");
        check(rb.error.empty() && rb.ids == solo(make_req(2, prompt_b, 5), vocab) && rb.restored == 8U,
              "pair disk root unwritable .r1: subsequent request hits RAM on live pair");
        check(saved == 0U, "pair disk root unwritable .r1: failed save not counted");
        const auto root_dir = find_root_dir();
        check(root_dir.empty() || !fs::exists(root_dir / "manifest"),
              "pair disk root unwritable .r1: manifest was NOT published");
    }

    // 2. Seed a valid pair disk root on disk.
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult ra;
        std::uint64_t saved = 0U;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            ra = run_one(dec, make_req(1, prompt_a, 5));
            saved = home.stats().disk_roots_saved;
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && ra.error.empty() && ra.ids == solo(make_req(1, prompt_a, 5), vocab) &&
                  saved == 1U,
              "pair disk root seed: valid root saved");
    }
    const auto root_dir = find_root_dir();
    check(!root_dir.empty() && fs::exists(root_dir / "manifest"), "pair disk root seed: manifest published");
    const auto gen1 = lane_generation(root_dir.string());
    check(fs::exists(gen1 / "lane.r0") && fs::exists(gen1 / "lane.r1"), "pair disk root seed: both shares exist");

    // 3. Missing .r1: pair survives, cold prefill matches solo, root is repaired and reloads on next restart.
    fs::remove(gen1 / "lane.r1");
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult rb;
        std::uint64_t saved = 0U;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            rb = run_one(dec, make_req(2, prompt_b, 5));
            saved = home.stats().disk_roots_saved;
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "pair disk root missing .r1: pair survived (" + follower.error + ")");
        check(rb.error.empty() && rb.restored == 0U && rb.ids == solo(make_req(2, prompt_b, 5), vocab),
              "pair disk root missing .r1: recovered with cold prefill == solo");
        check(saved == 1U, "pair disk root missing .r1: repaired root saved (did not skip)");
    }
    const auto gen2 = lane_generation(root_dir.string());
    check(gen2 != gen1 && fs::exists(gen2 / "lane.r0") && fs::exists(gen2 / "lane.r1"),
          "pair disk root missing .r1: new generation repaired both shares and pruned old generation");

    // Verify next restart reloads the repaired root cleanly.
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult rc;
        std::uint64_t loaded = 0U;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            rc = run_one(dec, make_req(3, prompt_c, 5));
            loaded = home.stats().disk_roots_loaded;
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && rc.error.empty() && rc.restored == 8U && loaded == 1U &&
                  rc.ids == solo(make_req(3, prompt_c, 5), vocab),
              "pair disk root after missing .r1 repair: fresh pair restores repaired root == solo");
    }

    // 4. Corrupt .r1: pair survives, cold prefill matches solo, root is repaired and reloads on next restart.
    {
        const auto r1_path = (gen2 / "lane.r1").string();
        std::vector<std::uint8_t> raw;
        strix::session::checkpoint_io::read(r1_path, raw, strix::session::checkpoint_io::DirectIo::buffered, false);
        raw[raw.size() / 2U] ^= 0x5AU;
        strix::session::checkpoint_io::atomic_write(r1_path, std::as_bytes(std::span(raw)));
    }
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult rb;
        std::uint64_t saved = 0U;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            rb = run_one(dec, make_req(4, prompt_b, 5));
            saved = home.stats().disk_roots_saved;
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "pair disk root corrupt .r1: pair survived (" + follower.error + ")");
        check(rb.error.empty() && rb.restored == 0U && rb.ids == solo(make_req(4, prompt_b, 5), vocab),
              "pair disk root corrupt .r1: recovered with cold prefill == solo");
        check(saved == 1U, "pair disk root corrupt .r1: repaired root saved (did not skip)");
    }
    const auto gen3 = lane_generation(root_dir.string());
    check(gen3 != gen2 && fs::exists(gen3 / "lane.r0") && fs::exists(gen3 / "lane.r1"),
          "pair disk root corrupt .r1: new generation repaired both shares");
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult rc;
        std::uint64_t loaded = 0U;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            rc = run_one(dec, make_req(5, prompt_c, 5));
            loaded = home.stats().disk_roots_loaded;
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && rc.error.empty() && rc.restored == 8U && loaded == 1U &&
                  rc.ids == solo(make_req(5, prompt_c, 5), vocab),
              "pair disk root after corrupt .r1 repair: fresh pair restores repaired root == solo");
    }

    // 5. C6: Rank 1 sibling generation cleanup sends one non-blocking flush and removes old gen-* after explicit flush.
    {
        const auto prune_dir = fs::path(dir) / "peer-prune-check";
        fs::remove_all(prune_dir);
        fs::create_directories(prune_dir / "gen-0000000000000001");
        fs::create_directories(prune_dir / "gen-0000000000000002");
        fs::create_directories(prune_dir / "other-dir");
        const std::byte dummy[4] = {std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
        strix::session::checkpoint_io::atomic_write(prune_dir / "gen-0000000000000001" / "lane.r1", dummy);
        strix::session::checkpoint_io::atomic_write(prune_dir / "gen-0000000000000002" / "lane.r1", dummy);
        strix::session::checkpoint_io::atomic_write(prune_dir / "manifest", dummy);
        strix::session::checkpoint_io::atomic_write(prune_dir / "other-dir" / "keep.txt", dummy);

        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        Follower follower;
        follower.start(be1, link.t1, {});
        {
            ReplicatedCohort rep(be0, link.t0, {});
            const auto rounds_before = rep.rounds();
            rep.prune_lane_state_generations(prune_dir.string(), "0000000000000002");
            check(rep.rounds() == rounds_before + 1U,
                  "pair peer prune: sends a single non-blocking flush (no second blocking flush)");
            rep.keepalive();  // explicit flush ensures rank 1 completed the prune before inspecting disk
            check(!fs::exists(prune_dir / "gen-0000000000000001"),
                  "pair peer prune: rank 1 removed old sibling generation after flush");
            check(fs::exists(prune_dir / "gen-0000000000000002" / "lane.r1"),
                  "pair peer prune: kept generation preserved");
            check(fs::exists(prune_dir / "manifest") && fs::exists(prune_dir / "other-dir" / "keep.txt"),
                  "pair peer prune: manifest and non-generation directories preserved");
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "pair peer prune: follower exited cleanly");
    }

    // 6. C1: Abandoned save after rank 1 wrote its share discards rank 1's abandoned generation without touching published gen3.
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        Follower follower;
        follower.start(be1, link.t1, {});
        {
            ReplicatedCohort rep(be0, link.t0, {});
            // Create a fresh root directory where a first save fails on rank 0 AFTER lane.r1 succeeded.
            const auto ab_dir = (fs::path(dir) / "abandon-r1").string();
            fs::remove_all(ab_dir);
            CohortRetention ret_ab = ret;
            ret_ab.disk_root_dir = ab_dir;
            CohortLaneStore home_ab(rep, ret_ab);
            cfg.lane_home = &home_ab;
            CohortDecoder dec(rep, cfg);
            // Faults are thread-local to rank 0: 1st replace = lane.r0 succeeds; rank 1 writes lane.r1;
            // 2nd replace = turn file fails on rank 0 -> Abandon removes rank 0's dir and sends peer discard for rank 1.
            strix::session::checkpoint_io::faults() = {};
            strix::session::checkpoint_io::faults().fail = strix::session::checkpoint_io::Operation::replace;
            strix::session::checkpoint_io::faults().skip = 1;
            const auto r_ab = run_one(dec, make_req(6, prompt_a, 4));
            strix::session::checkpoint_io::faults() = {};
            rep.keepalive();
            check(r_ab.error.empty() && r_ab.ids == solo(make_req(6, prompt_a, 4), vocab),
                  "pair abandon discard: request == solo despite failed disk save");
            check(home_ab.stats().disk_roots_saved == 0U, "pair abandon discard: failed save not counted");
            unsigned leaked_gens = 0U;
            if (fs::exists(ab_dir)) {
                for (const auto& entry : fs::recursive_directory_iterator(ab_dir)) {
                    if (entry.is_directory() && entry.path().filename().string().rfind("gen-", 0) == 0U) ++leaked_gens;
                }
            }
            check(leaked_gens == 0U, "pair abandon discard: rank 1 abandoned generation was discarded (no leak)");
            // Also verify direct discard of a single generation preserves published sibling, and empty generation removes all gen-*.
            const auto d_dir = fs::path(dir) / "peer-discard-check";
            fs::remove_all(d_dir);
            fs::create_directories(d_dir / "gen-000000000000000a");
            fs::create_directories(d_dir / "gen-000000000000000b");
            const std::byte dummy[4] = {std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
            strix::session::checkpoint_io::atomic_write(d_dir / "gen-000000000000000a" / "lane.r1", dummy);
            strix::session::checkpoint_io::atomic_write(d_dir / "gen-000000000000000b" / "lane.r1", dummy);
            rep.discard_lane_state_generation(d_dir.string(), "000000000000000a");
            rep.keepalive();
            check(!fs::exists(d_dir / "gen-000000000000000a") && fs::exists(d_dir / "gen-000000000000000b" / "lane.r1"),
                  "pair discard single generation: removes only target generation and preserves published sibling");
            rep.discard_lane_state_generation(d_dir.string(), {});
            rep.keepalive();
            check(!fs::exists(d_dir), "pair discard all generations: removes remaining gen-* and empty parent dir");
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "pair abandon discard: follower exited cleanly (" + follower.error + ")");
    }

    // 7. C5: Oversized rank 1 share on disk reports kFbLoadFailed (not counted as loaded, not falsely counted as eviction).
    {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        be1.lane_share_scale = 4U;  // rank 1 loaded share = 8 * 4 * 4 = 128 bytes
        ReplicaOptions opt0;
        opt0.lane_state_budget_bytes = 64U;  // rank 0 fits (32B), rank 1 loaded share (128B) exceeds budget
        Follower follower;
        follower.start(be1, link.t1, {});
        CohortResult rc;
        CohortLaneStoreStats home_stats{};
        ReplicaLaneStats rep_stats{};
        {
            ReplicatedCohort rep(be0, link.t0, opt0);
            CohortLaneStore home(rep, ret);
            cfg.lane_home = &home;
            CohortDecoder dec(rep, cfg);
            auto req = make_req(7, prompt_c, 5);
            req.retain = false;  // isolate load behavior
            rc = run_one(dec, req);
            home_stats = home.stats();
            rep_stats = rep.lane_state_stats();
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "pair oversized .r1 load: follower survived (" + follower.error + ")");
        check(rc.error.empty() && rc.restored == 0U && rc.ids == solo(make_req(7, prompt_c, 5), vocab),
              "pair oversized .r1 load: ran cold with solo ids");
        check(home_stats.disk_roots_loaded == 0U && home_stats.restore_declined == 0U && rep_stats.peer_evicted == 0U,
              "pair oversized .r1 load: reported as load failure (not loaded, not restore_declined, not peer_evicted)");
    }

    // 8. C3: Non-I/O DeviceAllocationError on rank 1 save/load is NOT swallowed as a disk failure.
    for (const bool test_load : {false, true}) {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        if (test_load) be1.fail_lane_load_device_oom = true;
        else be1.fail_lane_save_device_oom = true;
        Follower follower;
        follower.start(be1, link.t1, {});
        bool lead_threw = false;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            try {
                if (test_load) {
                    (void)rep.load_lane_state((gen3 / "lane").string());
                } else {
                    const std::vector<std::uint32_t> tok = {1, 2, 3, 4};
                    rep.prefill(0U, tok, true);
                    const auto st = rep.capture_lane(0U, tok.size(), CohortBackend::LaneStatePurpose::prompt);
                    rep.save_lane_state(st, (fs::path(dir) / "oom-save-lane").string());
                }
                rep.close();
            } catch (const std::exception&) {
                lead_threw = true;
            }
        }
        follower.thread.join();
        check(lead_threw && !follower.error.empty() && follower.error.find("injected device oom") != std::string::npos,
              std::string("pair C3 ") + (test_load ? "load" : "save") +
                  ": DeviceAllocationError propagates out of follower instead of being swallowed (" + follower.error + ")");
    }

    // 9. Host std::bad_alloc on rank 1 optional lane-cache save/load is caught and reported as save/load failure
    // without killing the pair (unlike DeviceAllocationError / ProtocolError / logic_error which stay fatal).
    for (const bool test_load : {false, true}) {
        Pair link;
        FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
        be0.lane_state = be1.lane_state = true;
        be0.file_tag = "r0";
        be1.file_tag = "r1";
        if (test_load) be1.fail_lane_load_bad_alloc = true;
        else be1.fail_lane_save_bad_alloc = true;
        Follower follower;
        follower.start(be1, link.t1, {});
        bool lead_reported_failure = false;
        {
            ReplicatedCohort rep(be0, link.t0, {});
            if (test_load) {
                try {
                    (void)rep.load_lane_state((gen3 / "lane").string());
                } catch (const std::runtime_error&) {
                    lead_reported_failure = true;
                }
            } else {
                const std::vector<std::uint32_t> tok = {1, 2, 3, 4};
                rep.prefill(0U, tok, true);
                const auto st = rep.capture_lane(0U, tok.size(), CohortBackend::LaneStatePurpose::prompt);
                try {
                    rep.save_lane_state(st, (fs::path(dir) / "badalloc-save-lane").string());
                } catch (const std::runtime_error&) {
                    lead_reported_failure = true;
                }
            }
            // Pair is still healthy and can close cleanly.
            rep.close();
        }
        follower.thread.join();
        check(lead_reported_failure && follower.error.empty(),
              std::string("pair bad_alloc ") + (test_load ? "load" : "save") +
                  ": routed to lane failure without killing follower (" + follower.error + ")");
    }

    fs::remove_all(dir);
}

// The shared KV home over a pair: rank 0's CohortLaneStore keeps lane states through ReplicatedCohort; rank 1 captures
// and installs its own share of the same handle at the same point, and drops it when rank 0's home evicts it. A
// restored follow-up emits the solo ids and prefills only the new rows on both ranks; a refused rank 0 install sends
// nothing (the request runs cold on both ranks).
void run_lane_home(bool local_ops) {
    const std::string name = std::string("lane home (") + (local_ops ? "local" : "sent") + ")";
    const std::uint32_t vocab = 23, lanes = 2, rows = 8;
    Pair link;
    FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
    be0.lane_state = be1.lane_state = true;
    ReplicaOptions options;
    options.local_ops = local_ops;
    Follower follower;
    follower.start(be1, link.t1, options);
    const auto make = [](std::uint64_t id, std::vector<std::uint32_t> prompt, std::uint32_t max_tokens) {
        CohortRequest r;
        r.id = id;
        r.prompt = std::move(prompt);
        r.max_tokens = max_tokens;
        return r;
    };
    std::vector<std::uint32_t> p;
    for (std::uint32_t k = 0; k < 20; ++k) p.push_back((k * 7U + 3U) % vocab);
    CohortResult a, b, c;
    std::vector<CohortResult> later;
    std::uint64_t peak0 = 0;
    std::vector<CohortRequest> others;
    {
        ReplicatedCohort rep(be0, link.t0, options);
        CohortRetention ret;
        ret.identity = {"fake-model", "exact", "fake-lane-rows-v1", 1};
        ret.policy.max_entries = 2;  // evictions: rank 1 must drop the same shares
        ret.policy.max_bytes = 1U << 20;
        CohortLaneStore home(rep, ret);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 8;
        cfg.lane_home = &home;
        CohortDecoder dec(rep, cfg);
        const auto run_one = [&dec](CohortRequest r) {
            const auto id = r.id;
            dec.submit(std::move(r));
            dec.run();
            for (auto& res : dec.take_finished())
                if (res.id == id) return res;
            throw std::runtime_error("request did not finish");
        };
        a = run_one(make(1, p, 6));
        auto next = p;
        next.insert(next.end(), a.ids.begin(), a.ids.end());
        for (std::uint32_t k = 0; k < 5; ++k) next.push_back((k * 3U + 2U) % vocab);
        b = run_one(make(2, next, 7));
        be0.refuse_lane_restore = true;  // rank 0 declines: nothing reaches rank 1, both run cold
        c = run_one(make(3, next, 7));
        be0.refuse_lane_restore = false;
        for (std::uint32_t i = 0; i < 6; ++i) {
            std::vector<std::uint32_t> q;
            for (std::uint32_t k = 0; k < 12U + i; ++k) q.push_back((k * 5U + i * 11U + 1U) % vocab);
            others.push_back(make(10U + i, q, 5));
            later.push_back(run_one(others.back()));
        }
        peak0 = be0.peak_live;
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(a.error.empty() && a.ids == solo(make(1, p, 6), vocab) && a.restored == 0, name + ": first request == solo, cold");
    auto next = p;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    for (std::uint32_t k = 0; k < 5; ++k) next.push_back((k * 3U + 2U) % vocab);
    check(b.error.empty() && b.ids == solo(make(2, next, 7), vocab), name + ": restored follow-up == solo");
    check(b.restored == p.size() + a.ids.size() - 1U, name + ": prompt + reply restored (" + std::to_string(b.restored) + ")");
    check(c.error.empty() && c.restored == 0 && c.ids == b.ids, name + ": refused install runs cold, same ids");
    for (std::size_t i = 0; i < later.size(); ++i)
        check(later[i].error.empty() && later[i].ids == solo(others[i], vocab), name + ": later request == solo");
    check(be0.log == be1.log, name + ": rank 1 made exactly rank 0's calls (captures and installs included)");
    check(be0.state() == be1.state(), name + ": per-lane state equal on both ranks");
    check(std::ranges::count_if(be1.log, [](const std::string& s) { return s.rfind("Lr", 0) == 0; }) == 1,
          name + ": one install on rank 1 (the refused one sent nothing)");
    // without the drop records rank 1 would hold every share it ever captured (one per request at least)
    check(be1.peak_live <= peak0 + 2U && be1.peak_live < 2U + later.size(),
          name + ": rank 1 drops the shares rank 0 evicts (peak " + std::to_string(be1.peak_live) + " vs " +
              std::to_string(peak0) + ")");
}

// A rank 1 install refusal is not a failure of the pair: rank 0 returns its lane to a fresh, bound one, the request
// prefills from row 0 on both ranks with the solo ids, and the pair keeps serving (the next follow-up restores again).
void run_lane_peer_refusal(bool local_ops) {
    const std::string name = std::string("lane peer refusal (") + (local_ops ? "local" : "sent") + ")";
    const std::uint32_t vocab = 23, lanes = 2, rows = 8;
    Pair link;
    FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
    be0.lane_state = be1.lane_state = true;
    ReplicaOptions options;
    options.local_ops = local_ops;
    Follower follower;
    follower.start(be1, link.t1, options);
    const auto make = [](std::uint64_t id, std::vector<std::uint32_t> prompt, std::uint32_t max_tokens) {
        CohortRequest r;
        r.id = id;
        r.prompt = std::move(prompt);
        r.max_tokens = max_tokens;
        return r;
    };
    std::vector<std::uint32_t> p;
    for (std::uint32_t k = 0; k < 20; ++k) p.push_back((k * 7U + 3U) % vocab);
    CohortResult a, b, c;
    std::vector<std::uint32_t> next, third;
    ReplicaLaneStats stats;
    std::uint64_t installs0 = 0;
    {
        ReplicatedCohort rep(be0, link.t0, options);
        CohortRetention ret;
        ret.identity = {"fake-model", "exact", "fake-lane-rows-v1", 1};
        ret.policy.max_entries = 4;
        ret.policy.max_bytes = 1U << 20;
        CohortLaneStore home(rep, ret);
        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 8;
        cfg.lane_home = &home;
        CohortDecoder dec(rep, cfg);
        const auto run_one = [&dec](CohortRequest r) {
            const auto id = r.id;
            dec.submit(std::move(r));
            dec.run();
            for (auto& res : dec.take_finished())
                if (res.id == id) return res;
            throw std::runtime_error("request did not finish");
        };
        a = run_one(make(1, p, 6));
        next = p;
        next.insert(next.end(), a.ids.begin(), a.ids.end());
        for (std::uint32_t k = 0; k < 5; ++k) next.push_back((k * 3U + 2U) % vocab);
        be1.refuse_lane_restore = true;  // rank 1 declines the share rank 0 installs
        b = run_one(make(2, next, 7));
        be1.refuse_lane_restore = false;
        installs0 = static_cast<std::uint64_t>(
            std::ranges::count_if(be0.log, [](const std::string& s) { return s.rfind("Lr", 0) == 0; }));
        third = next;
        third.insert(third.end(), b.ids.begin(), b.ids.end());
        for (std::uint32_t k = 0; k < 4; ++k) third.push_back((k * 5U + 1U) % vocab);
        c = run_one(make(3, third, 6));
        stats = rep.lane_state_stats();
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && !follower.protocol_error, name + ": the pair kept running (" + follower.error + ")");
    check(a.error.empty() && a.ids == solo(make(1, p, 6), vocab), name + ": first request == solo");
    check(installs0 >= 1U, name + ": rank 0 had installed its share");
    check(b.error.empty() && b.ids == solo(make(2, next, 7), vocab), name + ": the declined follow-up == solo");
    check(b.restored == 0U, name + ": the declined follow-up prefilled from row 0 (" + std::to_string(b.restored) + ")");
    check(stats.peer_refused >= 1U, name + ": the declined install is counted");
    check(c.error.empty() && c.ids == solo(make(3, third, 6), vocab), name + ": the next follow-up == solo");
    check(c.restored != 0U, name + ": the next follow-up restores again (" + std::to_string(c.restored) + ")");
    check(be0.state() == be1.state(), name + ": per-lane state equal on both ranks");
    check(std::ranges::count_if(be1.log, [](const std::string& s) { return s.rfind("Lr", 0) == 0; }) >= 1,
          name + ": rank 1 installed the later share");
    check(be0.releases == be1.releases && be0.binds == be1.binds, name + ": the undo replayed on rank 1");
}
#endif  // STRIX_TEST_LANE_HOME

// Lane state budget: rank 0 announces its home's byte budget, rank 1 bounds ITS shares with it (an uneven cut: rank
// 1's share of a state is `scale` times rank 0's), least recently used first, and reports what it gave up. Rank 0 then
// declines the restore of such a state before either rank installs anything; no ProtocolError, the pair keeps running.
void run_lane_budget(bool local_ops, std::uint64_t scale, std::uint64_t budget) {
    const std::string name = "lane budget (" + std::string(local_ops ? "local" : "sent") + ", x" + std::to_string(scale) +
                             ", " + std::to_string(budget) + " B)";
    const std::uint32_t vocab = 23, lanes = 2, rows = 8;
    const std::uint64_t share1 = rows * 4U * scale;       // rank 1's bytes per state
    const std::uint64_t fit = budget == 0U ? 5U : std::min<std::uint64_t>(5U, budget / share1);  // states rank 1 keeps
    Pair link;
    FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
    be0.lane_state = be1.lane_state = true;
    be1.lane_share_scale = scale;
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.lane_state_budget_bytes = budget;
    ReplicaOptions follower_options;  // rank 1 is told the budget; its own field stays unset
    follower_options.local_ops = local_ops;
    Follower follower;
    follower.start(be1, link.t1, follower_options);
    std::vector<std::uint32_t> tokens;
    for (std::uint32_t k = 0; k < rows; ++k) tokens.push_back((k * 3U + 1U) % vocab);
    const auto installs = [](const FakeBackend& be) {
        return std::ranges::count_if(be.log, [](const std::string& s) { return s.rfind("Lr", 0) == 0; });
    };
    {
        ReplicatedCohort rep(be0, link.t0, options);
        rep.prefill(0U, tokens, true);
        std::vector<strix::session::RankState> states;
        for (std::uint32_t i = 0; i < 5U; ++i)
            states.push_back(rep.capture_lane(0U, rows, CohortBackend::LaneStatePurpose::prompt));
        rep.keepalive();
        rep.keepalive();  // rank 1's report of the last capture rides on the block after it
        const auto held = rep.lane_state_stats();
        check(held.budget_bytes == budget, name + ": the budget is the announced one");
        check(held.peer_entries == fit && held.peer_bytes == fit * share1,
              name + ": rank 1 holds " + std::to_string(fit) + " shares (" + std::to_string(held.peer_entries) + ", " +
                  std::to_string(held.peer_bytes) + " B)");
        check(budget == 0U || held.peer_bytes <= budget, name + ": rank 1 stays within the budget");
        check(held.peer_evicted == 5U - fit, name + ": rank 1 reported the shares it gave up");
        // the oldest states went on rank 1: their restore is declined before rank 0 installs
        const auto rounds = rep.rounds();
        for (std::uint64_t i = 0; i + fit < 5U; ++i)
            check(!rep.restore_lane(1U, states[static_cast<std::size_t>(i)], rows), name + ": a given-up state is declined");
        check(installs(be0) == 0, name + ": a declined restore installs nothing on rank 0");
        check(rep.rounds() == rounds, name + ": a declined restore sends nothing");
        check(rep.lane_state_stats().declined == 5U - fit, name + ": declined restores are counted");
        if (fit != 0U) {
            // the newest state is held by both ranks and installs on both
            check(rep.restore_lane(1U, states.back(), rows), name + ": a held state restores");
            check(installs(be0) == 1, name + ": rank 0 installed it");
            rep.release(1U);
            if (fit >= 2U && fit < 5U) {
                // least recently used first: states[3] is older in use than the restored states[4]
                states.push_back(rep.capture_lane(0U, rows, CohortBackend::LaneStatePurpose::prompt));
                check(!rep.restore_lane(1U, states[3], rows), name + ": the least recently used share went next");
                check(rep.restore_lane(1U, states[4], rows), name + ": the recently restored share stayed");
                rep.release(1U);
            }
        }
        // a view is a borrowed read of the live lane: never charged, never given up
        const auto before = rep.lane_state_stats().peer_evicted;
        {
            const auto view = rep.capture_lane(0U, rows, CohortBackend::LaneStatePurpose::view);
            rep.keepalive();
            rep.keepalive();
            check(rep.lane_state_stats().peer_evicted == before, name + ": a view is not charged to the budget");
        }
        states.clear();  // rank 0's home drops every state: rank 1 forgets them, given up or not
        rep.keepalive();
        rep.keepalive();
        check(rep.lane_state_stats().peer_entries == 0U && rep.lane_state_stats().peer_bytes == 0U,
              name + ": rank 1 holds nothing after the drops");
        rep.release(0U);
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && !follower.protocol_error, name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(*be1.live == 0U, name + ": no share left on rank 1");
    check(installs(be1) == installs(be0), name + ": rank 1 installed exactly what rank 0 installed");
    if (budget != 0U)
        check(be1.peak_live <= std::max<std::uint64_t>(fit, 1U) + 2U,
              name + ": rank 1's table stayed bounded (peak " + std::to_string(be1.peak_live) + ")");
}

// Prompt rows inside the decode forward replicate as ONE call per forward: rank 1 appends the same pieces and runs
// the same verify rows; ids == solo, and the prompts that arrive while lanes decode take no prefill call.
void run_forward_prompts(bool local_ops, bool chunked = false) {
    const std::string name = std::string(chunked ? "chunked prompts (" : "forward prompts (") +
                             (local_ops ? "local" : "sent") + ")";
    const std::uint32_t vocab = 23, lanes = 4, rows = 8;
    Pair link;
    FakeBackend be0(lanes, rows, vocab), be1(lanes, rows, vocab);
    be0.forward_limits = be1.forward_limits = ForwardPromptRows{4U, 3U, 1U, 64U, chunked ? rows : 0U};
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;
    Follower follower;
    follower.start(be1, link.t1, options);
    std::vector<CohortResult> res;
    const auto reqs = requests(6, vocab);
    std::uint64_t prefills_before = 0;
    {
        ReplicatedCohort rep(be0, link.t0, options);
        CohortConfig cfg;
        cfg.prompt_slice = 8;
        cfg.prior = {13.3, 0.113, 0.13, 0.0};
        CohortDecoder dec(rep, cfg);
        dec.submit(reqs[0]);
        for (int s = 0; s < 6; ++s) dec.step();
        prefills_before = be0.prefills;
        for (std::size_t i = 1; i < reqs.size(); ++i) dec.submit(reqs[i]);
        dec.run();
        res = dec.take_finished();
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res) {
        const auto it = std::ranges::find_if(reqs, [&](const CohortRequest& q) { return q.id == r.id; });
        check(it != reqs.end() && r.error.empty() && r.ids == solo(*it, vocab), name + ": ids == solo for " + std::to_string(r.id));
    }
    check(be0.mixed > 0 && be0.mixed == be1.mixed, name + ": mixed forwards ran on both ranks");
    if (chunked) {
        check(std::ranges::any_of(be0.log, [](const auto& line) { return line.find("piece/") != std::string::npos; }) &&
              std::ranges::any_of(be0.log, [](const auto& line) { return line.find("end/") != std::string::npos; }),
              name + ": both intermediate and final pieces crossed the wire");
    } else {
        check(be0.prefills == prefills_before, name + ": no prefill call for prompts that arrived while a lane decoded");
    }
    check(be0.log == be1.log, name + ": rank 1 made exactly rank 0's backend calls");
    check(be0.state() == be1.state(), name + ": per-lane state equal on both ranks");
}

// The optional hooks replicate: a group pass is a call; capture and a restore that found rows ride on the next
// message, and rank 1 must restore the same rows (a rank whose retained store differs stops with a protocol error).
void run_hooks(bool local_ops, bool diverge) {
    const std::string name = std::string("hooks (") + (local_ops ? "local" : "sent") + (diverge ? ", diverging" : "") + ")";
    Pair link;
    FakeBackend be0(3, 8, 23), be1(3, 8, 23);
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;
    // a diverging rank 1 cannot restore what rank 0 restores (set before its thread starts)
    be1.restores = !diverge;
    Follower follower;
    follower.start(be1, link.t1, options);
    const std::vector<std::uint32_t> p0 = {1, 2, 3, 4, 5}, p1 = {7, 8, 9};
    std::uint64_t restored = 0;
    try {
        ReplicatedCohort rep(be0, link.t0, options);
        const CohortPrompt members[2] = {{0, p0, true}, {1, p1, true}};
        rep.prefill_group(members);
        const CohortGroup groups[2] = {{0, 1}, {1, 1}};
        const std::uint32_t tokens[2] = {6, 10};
        std::uint32_t top[2] = {};
        rep.verify(groups, tokens, top);
        const std::uint32_t accept[2] = {1, 1};
        rep.commit(accept);
        rep.capture(0, be0.state().at(0));
        rep.release(0);
        std::vector<std::uint32_t> next = be0.retained.at(0);
        next.insert(next.end(), {11, 12, 13});
        restored = rep.restore(2, next);
        rep.prefill(2, std::span<const std::uint32_t>(next).subspan(static_cast<std::size_t>(restored), next.size() - 1U - restored),
                    false);
        rep.close();
    } catch (const std::exception&) {
        check(diverge, name + ": rank 0 failed only when the ranks diverge");
    }
    follower.thread.join();
    check(restored == p0.size() + 1U, name + ": rank 0 restored the captured context");
    if (diverge) {
        check(follower.protocol_error, name + ": rank 1 stopped with a protocol error");
        return;
    }
    check(follower.error.empty(), name + ": rank 1 finished cleanly");
    check(be0.log == be1.log, name + ": both ranks made the same calls");
    check(be0.state() == be1.state(), name + ": both ranks hold the same lanes");
    check(be0.retained == be1.retained, name + ": both ranks retained the same prefixes");
}

// A whole-prompt restore (prefill_emits_first, restore returns prompt.size()) replicates: rank 0 sends exactly the
// prompt (no anchor word past its end) and rank 1 restores the same rows; a rank 1 whose backend cannot restore a whole
// prompt stops with a protocol error before its backend sees the record.
void run_whole_restore(bool local_ops, bool follower_whole) {
    const std::string name = std::string("whole restore (") + (local_ops ? "local" : "sent") +
                             (follower_whole ? ")" : ", follower without whole restore)");
    Pair link;
    FakeBackend be0(2, 8, 23), be1(2, 8, 23);
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;
    const std::vector<std::uint32_t> kept = {1, 2, 3, 4, 5};
    be0.whole = true;
    be1.whole = follower_whole;  // set before rank 1's thread starts
    be0.retained.push_back(kept);
    be1.retained.push_back(kept);
    Follower follower;
    follower.start(be1, link.t1, options);
    std::vector<std::uint32_t> buffer = kept;
    buffer.push_back(kSentinel);  // the word right after the prompt in memory
    const std::span<const std::uint32_t> prompt(buffer.data(), kept.size());
    std::uint64_t restored = 0;
    try {
        ReplicatedCohort rep(be0, link.t0, options);
        restored = rep.restore(1, prompt);
        rep.close();
    } catch (const std::exception&) {
        check(!follower_whole, name + ": rank 0 failed only when rank 1 cannot restore the whole prompt");
    }
    follower.thread.join();
    check(restored == kept.size(), name + ": rank 0 restored the whole prompt");
    if (!follower_whole) {
        check(follower.protocol_error, name + ": rank 1 stopped with a protocol error (" + follower.error + ")");
        check(be1.log.empty(), name + ": rank 1's backend saw nothing of the refused record");
        return;
    }
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(be0.log == be1.log, name + ": both ranks made the same calls");
    check(be0.state() == be1.state() && be1.state().at(1) == kept, name + ": both ranks hold the whole prompt");
}

// bind_lane and control replicate: same calls, same order relative to prefill / verify / commit / release, a 64-bit
// request id above 2^32, multi-word, single-word and empty traits, empty and non-empty control words.
void run_bind_control(bool local_ops) {
    const std::string name = std::string("bind/control (") + (local_ops ? "local" : "sent") + ")";
    Pair link;
    FakeBackend be0(3, 8, 23), be1(3, 8, 23);
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;
    Follower follower;
    follower.start(be1, link.t1, options);
    const std::uint64_t big = (std::uint64_t{0xABCDU} << 32U) | 0x12345678U;
    const std::vector<std::uint32_t> traits = {7, 0xFFFFFFFFU, 3, 9, 11, 13, 15};
    const std::vector<std::uint32_t> one = {42};
    const std::vector<std::uint32_t> ctl = {1, 2, 0xFFFFFFFFU};
    const std::vector<std::uint32_t> p = {1, 2, 3};
    {
        ReplicatedCohort rep(be0, link.t0, options);
        rep.bind_lane(0, big, traits);
        rep.control({});
        rep.prefill(0, p, true);
        rep.bind_lane(1, 5, {});  // empty traits
        rep.control(ctl);
        rep.bind_lane(2, std::uint64_t{1} << 40U, one);
        rep.prefill(1, p, true);
        const CohortGroup groups[2] = {{0, 1}, {1, 1}};
        const std::uint32_t tokens[2] = {4, 5};
        std::uint32_t top[2] = {};
        rep.verify(groups, tokens, top);
        const std::uint32_t accept[2] = {1, 1};
        rep.commit(accept);
        rep.control(ctl);
        rep.release(0);
        rep.bind_lane(0, big + 1U, one);
        rep.control({});  // rides on close
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(be0.log == be1.log, name + ": rank 1 saw rank 0's exact call sequence");
    check(be0.binds == 4 && be1.binds == 4 && be0.controls == 4 && be1.controls == 4, name + ": every call arrived");
    check(!be1.log.empty() && be1.log.front() == "B0:" + std::to_string(big) + ":7,4294967295,3,9,11,13,15,",
          name + ": 64-bit id and multi-word traits intact");
    check(std::ranges::find(be1.log, "B1:5:") != be1.log.end(), name + ": empty traits");
    check(std::ranges::find(be1.log, "X") != be1.log.end(), name + ": empty control words");
    check(std::ranges::find(be1.log, "X1,2,4294967295,") != be1.log.end(), name + ": control words");
    // local: 2 prefills + verify + close; sent: also 4 binds, 4 controls, commit and release
    check(follower.rounds == (local_ops ? 4U : 14U),
          name + ": control message count (" + std::to_string(follower.rounds) + ")");
}

// bind_sampler binds rank 0's lane only: the same object reaches rank 0's backend, rank 1's backend never sees it, and
// the wire carries no word for it (same control messages as the run without it; rank 1's call log equals rank 0's).
void run_bind_sampler(bool local_ops) {
    const std::string name = std::string("bind sampler (") + (local_ops ? "local" : "sent") + ")";
    Pair link;
    FakeBackend be0(2, 8, 23), be1(2, 8, 23);
    ReplicaOptions options;
    options.local_ops = local_ops;
    Follower follower;
    follower.start(be1, link.t1, options);
    strix::TokenSamplingPolicy policy;
    policy.temperature = 1.0F;
    const auto sampler = std::make_shared<strix::TokenSampler>(policy);
    const std::vector<std::uint32_t> p = {1, 2, 3};
    {
        ReplicatedCohort rep(be0, link.t0, options);
        rep.bind_sampler(1, sampler);
        rep.bind_score_selection(0);
        rep.prefill(1, p, true);
        const CohortGroup groups[1] = {{1, 1}};
        const std::uint32_t tokens[1] = {4};
        std::uint32_t top[1] = {};
        rep.verify(groups, tokens, top);
        const std::uint32_t accept[1] = {1};
        rep.commit(accept);
        rep.release(1);
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(be0.bound_samplers.size() == 1U && be0.bound_samplers.front().first == 1U &&
              be0.bound_samplers.front().second == sampler,
          name + ": rank 0's lane received the request's sampler");
    check(be1.bound_samplers.empty(), name + ": rank 1 is never bound");
    check(be0.score_selections == std::vector<std::uint32_t>{0U} && be1.score_selections.empty(),
          name + ": only the deciding rank binds a score-reading selector");
    check(be0.log == be1.log, name + ": rank 1 saw rank 0's exact call sequence");
    // local: prefill + verify + close; sent: also commit and release. No message for the binding.
    check(follower.rounds == (local_ops ? 3U : 5U),
          name + ": control message count (" + std::to_string(follower.rounds) + ")");
}

// A scoped prefill carries the whole prompt's length to rank 1 (a route chosen by it is the same on both ranks), also
// across follow-up frames and for a 64-bit length; prompt cuts and the batch verify rectangle are rank 0's answers.
void run_scoped_prefill(bool local_ops) {
    const std::string name = std::string("scoped prefill (") + (local_ops ? "local" : "sent") + ")";
    Pair link;
    FakeBackend be0(2, 8, 23), be1(2, 8, 23);
    be0.tail = 16U;
    be0.batch_rows = 24U;
    be0.call_chunk = 50U;
    be0.rule = PromptPieceRule{64U, 8U};
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;
    Follower follower;
    follower.start(be1, link.t1, options);
    std::vector<std::uint32_t> head(70U), tail(3U);
    for (std::size_t i = 0; i < head.size(); ++i) head[i] = static_cast<std::uint32_t>(i % 23U);
    for (std::size_t i = 0; i < tail.size(); ++i) tail[i] = static_cast<std::uint32_t>(i + 1U);
    const std::uint64_t huge = (std::uint64_t{1} << 33U) + 7U;
    {
        ReplicatedCohort rep(be0, link.t0, options);
        check(rep.prompt_tail_rows() == 16U && rep.max_batch_verify_rows() == 24U && rep.prompt_call_chunk(100U) == 50U &&
                  rep.prompt_piece_rule().align == 64U && rep.prompt_piece_rule().short_rows == 8U,
              name + ": prompt cuts and the batch rectangle are rank 0's");
        rep.prefill_scoped(0, head, true, 73U);
        rep.prefill_scoped(0, tail, false, 73U);
        rep.prefill_scoped(1, tail, true, huge);
        const CohortGroup groups[2] = {{0, 1}, {1, 1}};
        const std::uint32_t tokens[2] = {4, 5};
        std::uint32_t top[2] = {};
        rep.verify(groups, tokens, top);
        const std::uint32_t accept[2] = {1, 1};
        rep.commit(accept);
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(be1.scopes == std::vector<std::uint64_t>{73U, 73U, huge} && be0.scopes == be1.scopes,
          name + ": rank 1 ran each slice with rank 0's prompt length");
    check(be0.log == be1.log && be0.state() == be1.state(), name + ": same calls and state on both ranks");
    check(be1.state()[0].size() == 74U, name + ": the framed slice arrived whole");
}

// A stepping backend (prompt_steps) gets every piece with its scope on both ranks: the follower holds the lane's
// whole prompt (sent once per pieced prompt, framed), the final and checkpoint flags travel; a whole call keeps
// prefill_scoped (the incumbent's call and wire bytes).
void run_stepped_request(bool local_ops) {
    const std::string name = std::string("stepped request (") + (local_ops ? "local" : "sent") + ")";
    Pair link;
    FakeBackend be0(2, 8, 23), be1(2, 8, 23);
    be0.steps = be1.steps = true;
    ReplicaOptions options;
    options.local_ops = local_ops;
    options.frame_words = 5;
    Follower follower;
    follower.start(be1, link.t1, options);
    std::vector<std::uint32_t> prompt(41U), other(9U);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::uint32_t>((i * 7U) % 23U);
    for (std::size_t i = 0; i < other.size(); ++i) other[i] = static_cast<std::uint32_t>(i + 2U);
    const std::span<const std::uint32_t> p(prompt);
    std::uint64_t rounds = 0;
    {
        ReplicatedCohort rep(be0, link.t0, options);
        check(rep.prompt_steps(), name + ": rank 0's stepping trait");
        rep.prefill_request(0, p.first(16), true, {.prompt_rows = 41U, .positions = 5U, .final = false, .prompt = p});
        rep.prefill_request(1, other, true, {.prompt_rows = 9U, .final = true, .prompt = other});  // whole: scoped
        rep.prefill_request(0, p.subspan(16, 16), false, {.prompt_rows = 41U, .final = false, .prompt = p});
        rep.prefill_request(0, p.subspan(32), false, {.prompt_rows = 41U, .final = true, .prompt = p});
        // a checkpoint piece of a fresh prompt and its continuation
        rep.prefill_request(1, p.first(8), true, {.prompt_rows = 41U, .final = false, .prompt = p, .checkpoint = true});
        rep.prefill_request(1, p.subspan(8), false, {.prompt_rows = 41U, .final = true, .prompt = p});
        rep.close();
        rounds = rep.rounds();
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(be0.log == be1.log && be0.state() == be1.state(), name + ": same calls, scopes and state on both ranks");
    check(be1.scopes == std::vector<std::uint64_t>{9U}, name + ": the whole call stayed prefill_scoped");
    const auto pieces = std::ranges::count_if(be1.log, [](const std::string& l) { return l.starts_with("S"); });
    check(pieces == 5, name + ": every piece carried its scope");
    const std::string whole = join(p);
    for (const auto& l : be1.log)
        if (l.starts_with("S0") || l.starts_with("S1")) check(l.ends_with(":" + whole), name + ": rank 1 saw the whole prompt");
    check(std::ranges::find(be1.log, std::string("S0:41:5:--:") + whole) != be1.log.end(), name + ": positions and flags");
    check(std::ranges::find(be1.log, std::string("S1:41:0:-C:") + whole) != be1.log.end(), name + ": checkpoint flag");
    check(be1.state()[0] == prompt && be1.state()[1] == prompt, name + ": pieces read the prompt in order");
    check(rounds == 7U, name + ": one control message per call (+ close)");
}

// The verify frame carries no score-read flag: both ranks run every group as read whatever rank 0 was told, so a
// backend that picks its route from the flag takes the same route on both ranks, and both can read the scores after.
void run_score_reads(strix::dist::Transport& t0, strix::dist::Transport& t1) {
    const std::string name = "score reads (collective)";
    FakeBackend be0(3, 8, 23), be1(3, 8, 23);
    ReplicaOptions options;
    options.collective_reads = true;
    options.frame_words = 5;
    Follower follower;
    follower.start(be1, t1, options);
    float read0 = -1.0F, read1 = -1.0F;
    try {
        ReplicatedCohort rep(be0, t0, options);
        const std::vector<std::uint32_t> p = {1, 2, 3};
        rep.prefill(0, p, true);
        rep.prefill(1, p, true);
        const CohortGroup groups[2] = {{0, 1, true}, {1, 1, false}};
        const std::uint32_t tokens[2] = {4, 5};
        std::uint32_t top[2] = {};
        rep.verify(groups, tokens, top);
        read0 = rep.read_final_logits(0)[0];  // lane 1 has no score consumer: never read
        const std::uint32_t accept[2] = {1, 1};
        rep.commit(accept);
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 failed (" + e.what() + ")");
    }
    follower.thread.join();
    check(follower.error.empty(), name + ": rank 1 finished cleanly (" + follower.error + ")");
    check(be0.log == be1.log, name + ": both ranks ran the same verify route and reads");
    check(std::ranges::find(be0.log, "V0x1r;1x1;4,5,") != be0.log.end(), name + ": rank 0 ran the scheduler's read flags");
    check(std::ranges::find(be1.log, "V0x1r;1x1;4,5,") != be1.log.end(), name + ": rank 1 ran the same read flags");
    check(read0 == 0.0F && read1 == -1.0F, name + ": the read lane's scores read back on rank 0");
}

void run_verify_allocation_failure() {
    Pair link;
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    Follower follower;
    follower.start(be1, link.t1, {});
    {
        ReplicatedCohort rep(be0, link.t0);
        rep.bind_lane(0, 1, {});  // A queued record must survive a failure before publication.
        const CohortGroup group{0, 2, false};
        const std::uint32_t tokens[] = {4, 5};
        std::uint32_t top[2] = {};
        // The inline frame has four body words, so this targets the first group allocation only.
        fail_allocation_size = sizeof(CohortGroup);
        bool threw = false;
        try {
            rep.verify({&group, 1}, tokens, top);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        fail_allocation_size = 0;
        check(threw, "verify allocation: rank 0 throws bad_alloc");
        check(rep.rounds() == 0, "verify allocation: no frame was published");
        if (threw && rep.rounds() == 0) {
            rep.verify({&group, 1}, tokens, top);
            const std::uint32_t accept[] = {1};
            rep.commit(accept);
            rep.close();
        }
    }
    follower.thread.join();
    check(follower.error.empty(), "verify allocation: rank 1 finishes cleanly after retry");
    check(be0.log == be1.log && be0.binds == 1 && be0.forwards == 1 && be0.commits == 1,
          "verify allocation: retry delivers the queued bind and verify once on both ranks");
}

void run_verify_backend_failure() {
    Pair link;
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    be0.on_verify = [] { throw std::runtime_error("rank 0 verify failed"); };
    be1.on_verify = [&] {
        std::byte unused{};
        link.t1.receive({&unused, 1});  // Simulate waiting for rank 0 inside the backend collective.
    };
    Follower follower;
    follower.start(be1, link.t1, {});
    {
        ReplicatedCohort rep(be0, link.t0);
        const CohortGroup group{0, 1, false};
        const std::uint32_t token = 4;
        std::uint32_t top = 0;
        bool rethrew = false;
        try {
            rep.verify({&group, 1}, {&token, 1}, {&top, 1});
        } catch (const std::runtime_error& e) {
            rethrew = std::string_view(e.what()) == "rank 0 verify failed";
        }
        check(rethrew && rep.rounds() == 1, "verify backend: rank 0 rethrows the failure after publishing");
        bool aborted = false;
        {
            std::lock_guard lock(link.wire->m);
            aborted = link.wire->aborted;
        }
        check(aborted, "verify backend: rank 0 aborts immediately while the replica still exists");
        if (!aborted) link.t0.abort("test cleanup");
        bool closed = false;
        try {
            rep.keepalive();
        } catch (const std::runtime_error& e) {
            // A backend failure that names the earlier abort; the regressed path tries to use the aborted link instead.
            closed = std::string_view(e.what()) == "cohort replica: link aborted by an earlier failure";
        } catch (const std::logic_error&) {
            // A contract violation would stop a CohortDecoder's loop.
        }
        check(closed, "verify backend: rank 0 refuses further work on the replica as a backend failure");
        follower.thread.join();
        check(follower.error == "link aborted: rank 0 verify failed", "verify backend: rank 1 exits its collective");
    }
}

// A rank 0 prefill failure after the call reached rank 1 (a tensor pair's prefill is collective: rank 1 waits in its
// gathers): rank 0 aborts the link before it rethrows, so rank 1 leaves its collective instead of waiting for the
// transport timeout. Every prefill entry (whole, scoped, group, request) takes the same path.
void run_prefill_backend_failure(int entry) {
    Pair link;
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    be0.on_prefill = [] { throw std::runtime_error("rank 0 prefill failed"); };
    be1.on_prefill = [&] {
        std::byte unused{};
        link.t1.receive({&unused, 1});  // Simulate waiting for rank 0 inside the backend collective.
    };
    Follower follower;
    follower.start(be1, link.t1, {});
    const std::string name = "prefill backend " + std::to_string(entry) + ": ";
    {
        ReplicatedCohort rep(be0, link.t0);
        const std::vector<std::uint32_t> prompt{3, 4, 5};
        bool rethrew = false;
        try {
            if (entry == 0) rep.prefill(0, prompt, true);
            else if (entry == 1) rep.prefill_scoped(0, prompt, true, prompt.size());
            else {
                const CohortPrompt member{0, prompt, true};
                rep.prefill_group({&member, 1});
            }
        } catch (const std::runtime_error& e) {
            rethrew = std::string_view(e.what()) == "rank 0 prefill failed";
        }
        check(rethrew && rep.rounds() == 1, name + "rank 0 rethrows the failure after publishing");
        bool aborted = false;
        {
            std::lock_guard lock(link.wire->m);
            aborted = link.wire->aborted;
        }
        check(aborted, name + "rank 0 aborts the link");
        if (!aborted) link.t0.abort("test cleanup");
        bool refused = false;
        try {
            rep.keepalive();
        } catch (const std::runtime_error& e) {
            refused = std::string_view(e.what()) == "cohort replica: link aborted by an earlier failure";
        } catch (const std::logic_error&) {
        }
        check(refused, name + "rank 0 refuses further work as a backend failure");
        follower.thread.join();
        check(follower.error == "link aborted: rank 0 prefill failed", name + "rank 1 exits its collective");
    }
}

// A rank 0 verify failure inside the decoder on a pair: every lane of the forward fails cleanly (its result is taken,
// rank 0's lane is freed), the decoder keeps stepping, a later request fails as a backend failure without touching the
// dead link, and close() after the abort does not throw.
void run_decoder_pair_failure() {
    const std::uint32_t vocab = 23;
    Pair link;
    FakeBackend be0(2, 4, vocab), be1(2, 4, vocab);
    be0.on_verify = [] { throw std::runtime_error("rank 0 verify failed"); };
    be1.on_verify = [&] {
        std::byte unused{};
        link.t1.receive({&unused, 1});  // rank 1 waits inside the collective until the abort wakes it
    };
    Follower follower;
    follower.start(be1, link.t1, {});
    const auto reqs = requests(3, vocab);
    std::vector<CohortResult> first, later;
    std::string thrown;
    {
        ReplicatedCohort rep(be0, link.t0);
        CohortDecoder dec(rep, CohortConfig{});
        dec.submit(reqs[0]);
        dec.submit(reqs[1]);
        try {
            dec.run();
            first = dec.take_finished();
            check(dec.live() == 0 && dec.idle(), "pair failure: no lane stays bound after the failed forward");
            dec.submit(reqs[2]);
            dec.run();
            later = dec.take_finished();
            rep.close();
        } catch (const std::exception& e) {
            thrown = e.what();
        }
    }
    follower.thread.join();
    check(thrown.empty(), "pair failure: the decoder loop and close() do not throw (" + thrown + ")");
    // The verify failure fails the lanes of that forward; a lane still in its prompt then fails its prefill cleanly.
    check(first.size() == 2, "pair failure: both requests return a result");
    // The fake backend is deterministic: exactly one lane fails in the verify, the other in its prefill after the abort.
    std::size_t by_verify = 0, by_abort = 0;
    for (const auto& r : first) {
        by_verify += r.error.find("verify: rank 0 verify failed") != std::string::npos ? 1U : 0U;
        by_abort += r.error.find("prefill:") != std::string::npos &&
                            r.error.find("link aborted by an earlier failure") != std::string::npos
                        ? 1U
                        : 0U;
        check(r.finish == "error", "pair failure: request " + std::to_string(r.id) + " fails cleanly (" + r.error + ")");
    }
    check(by_verify == 1 && by_abort == 1, "pair failure: one lane carries the verify error, the other the prefill abort (verify " +
                                               std::to_string(by_verify) + ", abort " + std::to_string(by_abort) + ")");
    check(be0.releases >= 2, "pair failure: rank 0 frees its lanes after the abort");
    check(later.size() == 1 && later[0].finish == "error" &&
              later[0].error.find("link aborted by an earlier failure") != std::string::npos,
          "pair failure: a later request fails as a backend failure");
    check(follower.error == "link aborted: rank 0 verify failed", "pair failure: rank 1 exits its collective");
}

void run_exchange_abort_allocation_failure() {
    const std::string reason(256, 'x');
    unsigned callbacks = 0;
    strix::dist::ExchangeTransport link([](auto, auto) {}, "exchange",
                                       [&](const std::string&) { ++callbacks; });
    fail_next_allocation = true;
    try {
        link.abort(reason);
    } catch (const std::bad_alloc&) {
        link.abort({});
    }
    const bool allocation_failed = !fail_next_allocation;
    fail_next_allocation = false;
    link.abort({});
    check(allocation_failed && link.aborted() && callbacks == 1,
          "exchange abort: failed reason capture still cancels exactly once");

    bool retried = false;
    strix::dist::ExchangeTransport retry([](auto, auto) {}, "exchange", [&](const std::string& why) {
        if (!why.empty()) throw std::bad_alloc{};
        retried = true;
    });
    try {
        retry.abort(reason);
    } catch (const std::bad_alloc&) {
        retry.abort({});
    }
    check(retry.aborted() && retried, "exchange abort: a failed callback does not swallow the empty retry");
}

void run_callbackless_exchange_rejection() {
    unsigned frames = 0;
    const auto exchange = [&](auto, auto) {
        ++frames;
        throw std::runtime_error("unexpected frame");
    };
    strix::dist::ExchangeTransport t0(exchange), t1(exchange);
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    bool leader_rejected = false, follower_rejected = false;
    try {
        ReplicatedCohort rep(be0, t0);
        rep.keepalive();
    } catch (const std::invalid_argument& e) {
        leader_rejected = std::string_view(e.what()).find("peer cancellation") != std::string_view::npos;
    } catch (const std::runtime_error&) {}
    try {
        (void)follow_cohort(be1, t1);
    } catch (const std::invalid_argument& e) {
        follower_rejected = std::string_view(e.what()).find("peer cancellation") != std::string_view::npos;
    } catch (const std::runtime_error&) {}
    check(leader_rejected && follower_rejected && frames == 0,
          "exchange admission: both ranks reject a missing abort callback before any frame");
}

void run_verify_publication_failure() {
    using namespace std::chrono_literals;
    struct PayloadFailure { unsigned frame; };
    Pair wire;
    auto t0 = exchange_adapter(wire.t0), t1 = exchange_adapter(wire.t1);
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    std::promise<void> receiving_payload;
    auto waiting = receiving_payload.get_future();
    wire.t1.tamper = [&](auto&, std::uint64_t index) {
        if (index == 1) receiving_payload.set_value();
    };
    wire.t0.tamper = [&](auto&, std::uint64_t index) {
        if (index != 1) return;
        if (waiting.wait_for(5s) != std::future_status::ready)
            throw std::runtime_error("follower did not enter the continuation exchange");
        throw PayloadFailure{1};
    };
    ReplicatedCohort rep(be0, t0);
    auto follow = std::async(std::launch::async, [&] {
        try {
            (void)follow_cohort(be1, t1);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string{};
    });
    const CohortGroup group{0, kReplicaBlockWords, false};
    const std::uint32_t tokens[kReplicaBlockWords] = {};
    std::uint32_t top[kReplicaBlockWords] = {};
    bool rethrew = false;
    try {
        rep.verify({&group, 1}, tokens, top);
    } catch (const PayloadFailure& error) {
        rethrew = error.frame == 1;
    } catch (const std::exception&) {}
    wire.t0.tamper = {};
    check(rethrew && rep.rounds() == 0, "verify publication: rethrows the original continuation failure");
    const bool cancelled = follow.wait_for(2s) == std::future_status::ready;
    check(cancelled && t0.aborted(), "verify publication: abort wakes the follower while both adapters live");
    if (!cancelled) wire.t0.abort("test cleanup");
    check(follow.get() == "link aborted: " && be0.forwards == 0 && be1.forwards == 0,
          "verify publication: empty abort reason reaches the peer before either backend runs");
    bool closed = false;
    try {
        rep.keepalive();
    } catch (const std::runtime_error& e) {
        closed = std::string_view(e.what()) == "cohort replica: link aborted by an earlier failure";
    } catch (const std::logic_error&) {}
    check(closed, "verify publication: rank 0 refuses reuse of the replica as a backend failure");
}

void run_follower_abort_allocation_failure() {
    Pair wire;
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    const std::runtime_error original(std::string(256, 'x'));
    be1.on_verify = [&] {
        fail_next_allocation = true;
        throw original;
    };
    auto follow = std::async(std::launch::async, [&] {
        try {
            (void)follow_cohort(be1, wire.t1);
        } catch (const std::runtime_error& e) {
            return std::string_view(e.what()) == original.what();
        } catch (const std::bad_alloc&) {
            return false;
        }
        return false;
    });
    ReplicatedCohort rep(be0, wire.t0);
    const CohortGroup group{0, 1, false};
    const std::uint32_t token = 4;
    std::uint32_t top = 0;
    rep.verify({&group, 1}, {&token, 1}, {&top, 1});
    check(follow.get(), "follower abort: preserves the original verify exception under allocation failure");
    std::lock_guard lock(wire.wire->m);
    check(wire.wire->aborted, "follower abort: cancels the link when building the reason fails");
}

void run_verify_transport_failure(strix::dist::Transport& t0, strix::dist::Transport& t1) {
    using namespace std::chrono_literals;
    const auto name = t0.name();
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    std::promise<void> entered;
    auto waiting = entered.get_future();
    be0.on_verify = [&] {
        if (waiting.wait_for(5s) != std::future_status::ready)
            throw std::runtime_error("follower did not enter verify");
        throw std::runtime_error("rank 0 verify failed");
    };
    be1.on_verify = [&] {
        std::byte unused{};
        entered.set_value();
        t1.receive({&unused, 1});
        throw std::runtime_error("test cleanup byte received");
    };
    auto follow = std::async(std::launch::async, [&] {
        try {
            (void)follow_cohort(be1, t1);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string{};
    });
    ReplicatedCohort rep(be0, t0);
    const CohortGroup group{0, 1, false};
    const std::uint32_t token = 4;
    std::uint32_t top = 0;
    bool rethrew = false;
    try {
        rep.verify({&group, 1}, {&token, 1}, {&top, 1});
    } catch (const std::runtime_error& e) {
        rethrew = std::string_view(e.what()) == "rank 0 verify failed";
    }
    check(rethrew && rep.rounds() == 1, name + ": rank 0 rethrows after publishing verify");
    const bool cancelled = follow.wait_for(2s) == std::future_status::ready;
    check(cancelled, name + ": abort wakes the collective before its deadline with both links alive");
    if (!cancelled) {
        const std::byte cleanup{};
        // Unblock the baseline's still-open transport instead of waiting for its full receive timeout.
        try { t0.send({&cleanup, 1}); } catch (const std::exception&) {}
    }
    const auto error = follow.get();
    check(!error.empty() && error != "test cleanup byte received" && error.find("timed out") == std::string::npos,
          name + ": follower exits with a cancellation error");
}

void run_exchange_verify_failure() {
    Pair wire;
    auto t0 = exchange_adapter(wire.t0), t1 = exchange_adapter(wire.t1);
    run_verify_transport_failure(t0, t1);
}

#ifdef STRIX_TEST_REPLICA_TRANSPORTS
void run_real_transports() {
    using namespace std::chrono_literals;
    using namespace strix::dist;
    auto [mem0, mem1] = memory_pair();
    run_score_reads(*mem0, *mem1);
    run_verify_transport_failure(*mem0, *mem1);

    int sockets[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
        throw std::runtime_error("USB4 host fixture: socketpair failed");
    auto usb0 = usb4_host_descriptors({sockets[0]}, {"stream"}, {1}, 0, 5s);
    auto usb1 = usb4_host_descriptors({sockets[1]}, {"stream"}, {1}, 0, 5s);
    run_score_reads(*usb0, *usb1);
    run_verify_transport_failure(*usb0, *usb1);

    // Use an ephemeral loopback port so concurrent test invocations normally get distinct listeners.
    const int probe = ::socket(AF_INET, SOCK_STREAM, 0);
    if (probe < 0) throw std::runtime_error("TCP fixture: socket failed");
    sockaddr_in loopback{};
    loopback.sin_family = AF_INET;
    loopback.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(loopback);
    const bool bound = ::bind(probe, reinterpret_cast<sockaddr*>(&loopback), length) == 0 &&
                       ::getsockname(probe, reinterpret_cast<sockaddr*>(&loopback), &length) == 0;
    ::close(probe);
    if (!bound) throw std::runtime_error("TCP fixture: could not choose a loopback port");
    const auto port = ntohs(loopback.sin_port);
    auto listen = std::async(std::launch::async, [port] { return tcp_listen(port, 5s); });
    auto tcp1 = tcp_connect("127.0.0.1", port, 5s);
    auto tcp0 = listen.get();
    run_score_reads(*tcp0, *tcp1);
    run_verify_transport_failure(*tcp0, *tcp1);
}
#endif

// One long prefill split into many frames arrives intact, and a closed replica refuses further calls.
void run_frames() {
    Pair link;
    FakeBackend be0(1, 4, 23), be1(1, 4, 23);
    ReplicaOptions options;
    options.frame_words = 7;
    Follower follower;
    follower.start(be1, link.t1, options);
    std::vector<std::uint32_t> prompt(1000);
    for (std::uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7919U) % 50021U;
    bool refused = false;
    {
        ReplicatedCohort rep(be0, link.t0, options);
        rep.prefill(0, prompt, true);
        rep.keepalive();
        rep.close();
        try {
            rep.prefill(0, prompt, false);
        } catch (const std::logic_error&) {
            refused = true;
        }
    }
    follower.thread.join();
    check(follower.error.empty(), "frames: rank 1 finished cleanly");
    check(be1.state().at(0) == prompt, "frames: the long prompt arrived whole on rank 1");
    check(follower.rounds == 3, "frames: prefill + keepalive + close");
    check(refused, "frames: a call after close() is refused");
}

// The shadow is a complete replica at split. The follower's control loop
// remains parked on the wire while its backend runs independent work.
struct SwitchFixture {
    FakeBackend device{2, 4, 23};
    bool ready = true, corrupt = false, fault = false, missing = false, publication_fault = false;
    std::uint64_t staged = 0, published = 0;
    std::function<void(ClusterOwnership)> on_stage;
    ReplicaOptions options;

    SwitchFixture(QueueTransport& wire, std::uint32_t rank, ClusterReplicaPlan plan = {11, 12, true, true, true}) {
        ClusterHandoffHooks hooks;
        hooks.quiesce = [this](ClusterOwnership) -> std::optional<ClusterCheckpoint> {
            if (!ready) return std::nullopt;
            const auto& ctx = device.state().front();
            if (ctx.empty()) return ClusterCheckpoint{0, 0, 11, corrupt ? 13U : 12U};
            std::uint64_t digest = 1;
            for (auto v : ctx) digest = 37 * digest + v;
            return ClusterCheckpoint{7, ctx.size(), 11, 12, missing ? 0 : digest,
                                     1U + next_id(ctx, 23) + (corrupt ? 1U : 0U), 1};
        };
        hooks.stage = [this](ClusterOwnership target, std::uint64_t epoch) {
            if (fault) throw std::runtime_error("graph failed");
            staged = epoch;
            if (on_stage) on_stage(target);
            if (publication_fault) throw std::bad_alloc();
            if (staged != epoch || published + 1U != epoch) throw std::logic_error("wrong publication");
        };
        hooks.context = this;
        hooks.publish = [](void* context, ClusterOwnership, std::uint64_t epoch) noexcept {
            static_cast<SwitchFixture*>(context)->published = epoch;
        };
        hooks.abort = [&wire] { wire.abort("handoff aborted"); };
        options.handoff = std::make_shared<ClusterHandoff>(rank, 123, plan, wire, std::move(hooks));
    }
};

// A local request may race either side of the first join vote. The follower's
// published role is still local while staging. Neither ordering may allow both
// the independent owner and the joint owner to launch on the same rank.
void run_join_admission_race() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;
    Pair link;
    SwitchFixture a(link.t0, 0), b(link.t1, 1);
    DeploymentCallbacks deployment;
    deployment.execution_identity = [] { return "fixture"; };
    ClusterAdmission admission;
    admission.peer_instance = "leader";
    admission.timeout = 10ms;
    unsigned reservations = 0;
    admission.reserve = [&](Owner, const HttpRequest&) { return std::make_shared<unsigned>(++reservations); };
    admission.request_split = [](auto) { return false; };
    bind_cluster_admission(deployment, {"fixture", 1, 2, strix::profile::Name::standard, true, true},
                           b.options.handoff, std::move(admission));
    const auto local = [&] { return deployment.cluster->acquire(false, "leader", {}); };
    bool tried = false, crossed = false;
    b.on_stage = [&](Owner target) {
        if (target != Owner::joint) return;
        tried = true;
        crossed = static_cast<bool>(local());
    };
    Follower follower;
    follower.start(b.device, link.t1, b.options);
    {
        ReplicatedCohort rep(a.device, link.t0, a.options);
        check(rep.handoff(Owner::local, 0), "idle split before join race");
        auto grant = local();
        check(grant && reservations == 1, "idle local reservation refused");
        const bool joined = rep.handoff(Owner::joint, 0);
        check(!joined, "join crossed a queued local lease");
        grant = {};
        if (!joined) check(rep.handoff(Owner::joint, 0), "retired local lease still blocked a join");
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && tried && !crossed && reservations == 1,
          "local admission crossed a staged join");
}

void run_handoff(bool deferred) {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;
    Pair link;
    SwitchFixture a(link.t0, 0), b(link.t1, 1);
    a.options.local_ops = b.options.local_ops = deferred;
    Follower follower;
    follower.start(b.device, link.t1, b.options);
    std::uint64_t tx = 0;
    link.t0.tamper = [&](auto& m, auto) { tx += m.size(); };
    {
        ReplicatedCohort rep(a.device, link.t0, a.options);
        CohortSessionHooks session;
        GenerationQueue queue;
        rep.bind_handoff(session, queue);
        std::vector<std::uint32_t> context(1024, 7);
        rep.prefill(0, context, true);
        auto step = [&](std::uint32_t token) {
            const CohortGroup group{0, 1};
            const std::uint32_t accept = 1;
            std::uint32_t top = 0;
            rep.verify({&group, 1}, {&token, 1}, {&top, 1});
            rep.commit({&accept, 1});
            context.push_back(token);
            check(top == next_id(context, 23) && a.device.state()[0] == context, "handoff exact continuation");
        };
        step(3);
        check(!a.options.handoff->request(Owner::local, 0ms) && !session.ownership_pending(), "timeout left intent");
        a.ready = false;
        bool split = false;
        std::thread incoming([&] { split = a.options.handoff->request(Owner::local, 5s); });
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!session.ownership_pending() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        session.service_ownership(1);
        const bool kept = session.ownership_pending() && a.options.handoff->ownership() == Owner::joint;
        a.ready = true;
        session.service_ownership(0);  // adapter reports a lane, scheduler reports idle
        a.missing = b.missing = true;
        session.service_ownership(1);  // even matching incomplete digests cannot authorize a split
        a.missing = b.missing = false;
        const auto before = tx;
        session.service_ownership(1);
        incoming.join();
        check(kept && split && a.options.handoff->ownership() == Owner::local, "split did not wait for readiness");
        check(tx - before == kReplicaBlockWords * 4U + 2U * 112U, "split sent state payload");
        check(b.device.state()[0] == context, "last deferred commit missing at boundary");
        const auto detached = tx;
        step(4);
        step(5);
        rep.keepalive();
        check(tx == detached && b.device.state()[0].size() + 2 == context.size(), "local step used wire");
        check(!rep.handoff(Owner::joint, 1), "stale shadow rejoined");
        step(6);
        // Simulate separately paid catch-up, outside the control protocol.
        b.device.prefill(0, context, true);
        check(rep.handoff(Owner::joint, 1), "caught-up shadow refused");
        step(7);
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && a.published == 2 && b.published == 2, "wrong handoff epochs");
    check(!a.options.handoff->request(Owner::joint, 0ms) && b.options.handoff->ownership() == Owner::closed,
          "closed binding admitted work");
    check(a.device.state() == b.device.state(), "replicated state after rejoin");
    const auto stats = a.options.handoff->status();
    check(stats.find("declined")->as_int() == 4 && stats.find("state_tx_bytes")->as_int() == 0 &&
          stats.find("splits")->as_int() == 1 && stats.find("joins")->as_int() == 1, "handoff receipt");
}

void run_handoff_request_concurrency() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;
    {
        Pair link;
        SwitchFixture a(link.t0, 0), b(link.t1, 1);
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            std::atomic<unsigned> wake_calls{0};
            a.options.handoff->set_owner_wake([&] { wake_calls.fetch_add(1, std::memory_order_relaxed); });

            // 1. Coalescing identical waiters + single writer: N concurrent split requests share one generation & one apply.
            constexpr std::size_t kWaiters = 6;
            std::atomic<std::size_t> entered{0};
            std::array<bool, kWaiters> results{};
            std::vector<std::thread> waiters;
            waiters.reserve(kWaiters);
            for (std::size_t i = 0; i < kWaiters; ++i) {
                waiters.emplace_back([&, i] {
                    entered.fetch_add(1, std::memory_order_release);
                    results[i] = a.options.handoff->request(Owner::local, 5s);
                });
            }
            const auto until1 = std::chrono::steady_clock::now() + 5s;
            while ((entered.load(std::memory_order_acquire) < kWaiters || !a.options.handoff->pending()) &&
                   std::chrono::steady_clock::now() < until1) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(15ms);
            unsigned apply_calls = 0;
            a.options.handoff->service([&](Owner t) {
                ++apply_calls;
                return rep.handoff(t, 0);
            });
            for (auto& w : waiters) w.join();
            const bool all_ok = std::all_of(results.begin(), results.end(), [](bool ok) { return ok; });
            check(all_ok && apply_calls == 1U && wake_calls.load() == 1U &&
                      a.options.handoff->ownership() == Owner::local,
                  "coalesced identical waiters share one generation and single writer apply");

            // 2. Mixed timeouts on coalesced waiters: short waiter timing out does not cancel long waiter.
            check(rep.handoff(Owner::joint, 0), "concurrency fixture reset to joint");
            a.ready = false;
            bool short_ok = true, long_ok = false;
            std::thread short_waiter([&] { short_ok = a.options.handoff->request(Owner::local, 30ms); });
            const auto until2 = std::chrono::steady_clock::now() + 5s;
            while (!a.options.handoff->pending() && std::chrono::steady_clock::now() < until2) std::this_thread::yield();
            std::thread long_waiter([&] { long_ok = a.options.handoff->request(Owner::local, 5s); });
            std::this_thread::sleep_for(10ms);
            a.options.handoff->service([&](Owner t) { return rep.handoff(t, 0); });  // retryable decline
            short_waiter.join();
            check(!short_ok && a.options.handoff->pending() && a.options.handoff->ownership() == Owner::joint,
                  "timed-out short waiter must not cancel coalesced long waiter");
            a.ready = true;
            a.options.handoff->service([&](Owner t) { return rep.handoff(t, 0); });
            long_waiter.join();
            check(long_ok && a.options.handoff->ownership() == Owner::local,
                  "coalesced long waiter completes after short waiter times out");

            // 3. Timeout while applying: bounded return (no unbounded second wait), while preserving full
            //    protection against abandoning or racing the in-flight ownership transition.
            check(rep.handoff(Owner::joint, 0), "concurrency fixture reset to joint before apply-timeout test");
            std::promise<void> in_apply, release_apply;
            auto in_apply_fut = in_apply.get_future();
            auto release_apply_fut = release_apply.get_future();
            bool timed_out_ok = true;
            std::chrono::milliseconds timed_out_elapsed{0};
            std::thread timed_out_waiter([&] {
                const auto t0 = std::chrono::steady_clock::now();
                timed_out_ok = a.options.handoff->request(Owner::local, 40ms);
                timed_out_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0);
            });
            const auto until3 = std::chrono::steady_clock::now() + 5s;
            while (!a.options.handoff->pending() && std::chrono::steady_clock::now() < until3) std::this_thread::yield();
            std::thread owner_apply([&] {
                a.options.handoff->service([&](Owner t) {
                    in_apply.set_value();
                    release_apply_fut.wait();
                    return rep.handoff(t, 0);
                });
            });
            in_apply_fut.wait();
            // Timed-out waiter must return promptly while apply is still blocked in flight.
            timed_out_waiter.join();
            check(!timed_out_ok && timed_out_elapsed < 1000ms,
                  "request timed out while applying without unbounded second wait");

            // While apply(local) is STILL in flight:
            //  - a conflicting request(joint) must NOT prematurely return true,
            //  - an identical request(local) coalesces onto the in-flight apply.
            std::atomic<bool> conflict_done{false}, coalesced_done{false};
            bool conflict_ok = false, coalesced_ok = false;
            std::thread conflict_waiter([&] {
                conflict_ok = a.options.handoff->request(Owner::joint, 5s);
                conflict_done.store(true, std::memory_order_release);
            });
            std::thread coalesced_waiter([&] {
                coalesced_ok = a.options.handoff->request(Owner::local, 5s);
                coalesced_done.store(true, std::memory_order_release);
            });
            std::this_thread::sleep_for(20ms);
            check(!conflict_done.load(std::memory_order_acquire) && !coalesced_done.load(std::memory_order_acquire),
                  "in-flight apply blocks conflicting target and holds coalesced waiter until commit");

            release_apply.set_value();
            owner_apply.join();
            coalesced_waiter.join();
            check(coalesced_ok && a.options.handoff->ownership() == Owner::local,
                  "in-flight apply finished cleanly without abandonment and woke coalesced waiter");

            const auto until4 = std::chrono::steady_clock::now() + 5s;
            while (!a.options.handoff->pending() && std::chrono::steady_clock::now() < until4) std::this_thread::yield();
            a.options.handoff->service([&](Owner t) { return rep.handoff(t, 0); });
            conflict_waiter.join();
            check(conflict_ok && a.options.handoff->ownership() == Owner::joint,
                  "conflicting target waiter serialized cleanly after in-flight apply completed");

            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "concurrency test follower stayed clean");
    }

    // 4. Synchronous wake calling service() on the same thread (no deadlock) + concurrent stress & close.
    {
        Pair link;
        SwitchFixture a(link.t0, 0), b(link.t1, 1);
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            a.options.handoff->set_owner_wake([&] {
                a.options.handoff->service([&](Owner t) { return rep.handoff(t, 0); });
            });
            check(a.options.handoff->request(Owner::local, 5s) && a.options.handoff->ownership() == Owner::local,
                  "synchronous wake calling service() completed without deadlock");
            check(a.options.handoff->request(Owner::joint, 5s) && a.options.handoff->ownership() == Owner::joint,
                  "synchronous wake rejoin completed without deadlock");
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "synchronous wake follower stayed clean");
    }

    // 5. Multi-threaded split/join/close stress (no deadlock, clean termination).
    {
        Pair link;
        SwitchFixture a(link.t0, 0), b(link.t1, 1);
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            std::atomic<bool> stop_service{false};
            std::thread owner([&] {
                while (!stop_service.load(std::memory_order_acquire)) {
                    if (a.options.handoff->pending()) {
                        a.options.handoff->service([&](Owner t) { return rep.handoff(t, 0); });
                    } else {
                        std::this_thread::yield();
                    }
                }
            });
            std::vector<std::thread> callers;
            for (int i = 0; i < 4; ++i) {
                callers.emplace_back([&, i] {
                    const Owner target = (i % 2 == 0) ? Owner::local : Owner::joint;
                    for (int iter = 0; iter < 12; ++iter) {
                        (void)a.options.handoff->request(target, 30ms);
                    }
                });
            }
            for (auto& c : callers) c.join();
            stop_service.store(true, std::memory_order_release);
            owner.join();
            rep.close();
            check(a.options.handoff->ownership() == Owner::closed && !a.options.handoff->pending(),
                  "concurrent split/join stress closed cleanly");
        }
        follower.thread.join();
        check(follower.error.empty(), "stress test follower stayed clean");
    }
}

#ifdef STRIX_TEST_LANE_HOME
void run_idle_handoff() {
    using namespace std::chrono_literals;
    Pair link;
    SwitchFixture a(link.t0, 0), b(link.t1, 1);
    Follower follower;
    follower.start(b.device, link.t1, b.options);
    {
        ReplicatedCohort rep(a.device, link.t0, a.options);
        CohortSessionHooks hooks;
        GenerationQueue queue;
        rep.bind_handoff(hooks, queue);
        CohortSession session(queue, rep, {}, std::move(hooks));
        unsigned wakes = 0;
        queue.set_idle_control([&] { ++wakes; });
        auto owner = std::async(std::launch::async, [&] {
            while (session.runtime().step(true)) {}
        });
        const bool released = a.options.handoff->request(ClusterOwnership::local, 5s);
        const bool rejoined = a.options.handoff->request(ClusterOwnership::joint, 5s);
        queue.shutdown();
        owner.get();
        check(released && rejoined && wakes && a.published == 2, "blocked owner did not wake for idle regroup");
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && b.published == 2, "idle peer failed to regroup");
}

void run_session_split() {
    using namespace std::chrono_literals;
    Pair link;
    SwitchFixture a(link.t0, 0), b(link.t1, 1);
    Follower follower;
    follower.start(b.device, link.t1, b.options);
    {
        ReplicatedCohort rep(a.device, link.t0, a.options);
        CohortSessionHooks hooks;
        hooks.arrival_gather = 0us;
        GenerationQueue queue;
        rep.bind_handoff(hooks, queue);
        CohortConfig config;
        config.context_draft = false;
        CohortSession session(queue, rep, config, std::move(hooks));
        session.set_fake_clock(1.0);
        const auto jobs = requests(2, 23);
        GenerationJob job;
        job.prompt = jobs[0].prompt;
        job.max_tokens = jobs[0].max_tokens;
        auto ticket = queue.submit(std::move(job));
        session.runtime().step(false);
        session.runtime().step(false);
        check(session.runtime().live() == 1, "handoff fixture lost C1");
        DeploymentCallbacks deployment;
        deployment.execution_identity = [] { return "fixture"; };
        ClusterAdmission incoming_control;
        incoming_control.peer_instance = "leader";
        incoming_control.timeout = 5s;
        incoming_control.reserve = [](ClusterOwnership target, const HttpRequest&) -> std::shared_ptr<void> {
            return target == ClusterOwnership::local ? std::make_shared<int>(1) : nullptr;
        };
        incoming_control.request_split = [&](auto timeout) {
            return a.options.handoff->request(ClusterOwnership::local, timeout);
        };
        bind_cluster_admission(deployment, {"fixture", 1, 2, strix::profile::Name::standard, true, true},
                               b.options.handoff, std::move(incoming_control));
        check(!deployment.cluster->acquire(false, "stale", {}), "changed peer was not rejected");
        ClusterLease grant;
        std::thread incoming([&] { grant = deployment.cluster->acquire(false, "leader", {}); });
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!a.options.handoff->pending() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        session.runtime().step(false);
        incoming.join();
        check(grant && b.options.handoff->ownership() == ClusterOwnership::local,
              "CohortSession did not service split at next step");
        const auto rounds = rep.rounds();
        // The adapter retires only the duplicate. Reuse its capacity for B.
        b.device.release(0);
        CohortDecoder peer(b.device, config);
        peer.submit(jobs[1]);
        for (int tick = 0; tick < 100 && (session.runtime().live() || !peer.idle()); ++tick) {
            if (session.runtime().live()) session.runtime().step(false);
            if (!peer.idle()) peer.step();
        }
        bool done = false;
        const auto ids = ticket->wait(0ms, done, false);
        const auto other = peer.take_finished();
        check(done && ticket->error().empty() && ids == solo(jobs[0], 23), "A IDs across C1 -> C2");
        check(other.size() == 1 && other[0].ids == solo(jobs[1], 23), "B IDs on released peer");
        check(rep.rounds() == rounds && queue.snapshot().completed == 1, "local session sent joint work");
        queue.shutdown();
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty(), "split follower did not close");
}

// Dynamic Coordinator PR-2a (Hy4 TP2 C=1 TP2 <-> C=2 DP2, 0 B wire, 0 weight reload):
// Exercises the exact ClusterHandoff + TpOneNode world-flip design:
//   - enable_tp() called once at startup (0 weight reloads across joint -> local -> joint).
//   - stage() invalidates captured graphs and verifies !tp_ep2_active().
//   - publish() (noexcept) flips ONLY world (2 <-> 1) via a TpOneNode scope and bumps epoch.
//   - Captured graphs are keyed on (world, epoch) and cleared on transition so joint -> local -> joint
//     never replays a stale graph from an earlier epoch.
//   - Full C=1 (joint, world=2) -> C=2 (local, world=1, 0 B wire, full drafters on BOTH ranks)
//     -> C=0 -> C=1 (joint, world=2) with exact solo output IDs and 0 weight reloads.
//   - tp_ep2_active() refusal (ClusterReplicaPlan::whole_weights = !tp_ep2_active -> complete() == false).
//   - whole_drafter enforcement on rank 1 when drafting is enabled.
//   - deployment.cpp header-less generation refusal intact on rank 1 + epoch/ownership fencing.
void run_hy4_tp2_dual_role_handoff() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;

    struct DummyWriter final : HttpResponseWriter {
        int status = 0;
        std::string body;
        std::vector<std::pair<std::string, std::string>> headers;
        void send(int code, std::string_view, std::string_view text,
                  const std::vector<std::pair<std::string, std::string>>& h) override {
            status = code;
            body = std::string(text);
            headers = h;
        }
        bool begin_stream(int, std::string_view, const std::vector<std::pair<std::string, std::string>>&) override {
            return false;
        }
        bool write(std::string_view) override { return false; }
        void end_stream() override {}
        bool client_gone() const override { return false; }
    };

    // Host double of Hy4 Forward's TpOneNode + (world, epoch) graph cache + EP2/drafter state.
    struct Hy4TpNode {
        FakeBackend device{1, 4, 23};
        struct TpState {
            std::uint32_t world = 1;
            std::uint64_t epoch = 0;
            bool ep2_active = false;
            bool tp_configured = false;
        } tp;
        struct TpOneNodeScope {
            TpState& t;
            std::uint32_t saved_world;
            explicit TpOneNodeScope(TpState& s) noexcept : t(s), saved_world(s.world) { t.world = 1U; }
            ~TpOneNodeScope() noexcept { t.world = saved_world; }
            TpOneNodeScope(const TpOneNodeScope&) = delete;
            TpOneNodeScope& operator=(const TpOneNodeScope&) = delete;
        };
        std::optional<TpOneNodeScope> local_scope;
        std::set<std::pair<std::uint32_t, std::uint64_t>> captured_graphs;
        std::vector<std::pair<std::uint32_t, std::uint64_t>> executed_graph_keys;
        std::uint64_t enable_tp_calls = 0;
        std::uint64_t weight_reloads = 0;
        std::uint64_t graph_invalidations = 0;
        bool has_whole_drafter = true;  // TURBO + DFly2 + MTP on both ranks
        bool active_lane = false;
        bool local_running = false;
        std::atomic<bool> slot_reserved{false};
        std::atomic<bool> joint_reserved{false};
        std::uint64_t joint_prefill_seq = 0;
        std::uint64_t local_prefill_seq = 0;
        std::uint64_t active_prefill_seq = 0;
        std::uint32_t rank = 0;
        DeploymentCallbacks endpoint;
        ReplicaOptions options;

        void record_prefill() {
            active_prefill_seq = (tp.world == 2U) ? ++joint_prefill_seq : ++local_prefill_seq;
        }

        void enable_tp_once(bool ep2) {
            if (tp.tp_configured) throw std::logic_error("enable_tp is not a runtime toggle");
            tp.tp_configured = true;
            tp.ep2_active = ep2;
            tp.world = 2U;
            ++enable_tp_calls;
        }
        void stage_world(bool to_local, std::uint64_t epoch) {
            if (!tp.tp_configured) throw std::logic_error("tp not configured");
            if (to_local && tp.ep2_active) throw std::logic_error("ep2 sharded experts cannot run local");
            captured_graphs.clear();
            ++graph_invalidations;
            (void)epoch;
        }
        void publish_world(bool to_local, std::uint64_t epoch) noexcept {
            if (to_local) {
                if (!local_scope) local_scope.emplace(tp);
            } else {
                local_scope.reset();
            }
            tp.epoch = epoch;
        }
        void record_forward_graph() {
            const std::pair<std::uint32_t, std::uint64_t> key{tp.world, tp.epoch};
            captured_graphs.insert(key);
            executed_graph_keys.push_back(key);
        }
        ClusterReplicaPlan replica_plan(std::uint64_t exec_fp, std::uint64_t layout_fp) const noexcept {
            return {exec_fp, layout_fp, !tp.ep2_active, true, true};
        }
    };

    const std::string shared_identity = "strix-worker-v1|hy4|deadbeef|turbo|profile=0000000000001234|route=tensor";
    constexpr std::uint64_t kExecFp = 0x1011ULL, kLayoutFp = 0x2022ULL;

    // 1. tp_ep2_active() refusal: EP2 sharding drops half the experts -> whole_weights = false -> complete() == false.
    {
        Pair ep2_link;
        unsigned wire_msgs = 0;
        ep2_link.t0.tamper = ep2_link.t1.tamper = [&](auto&, auto) { ++wire_msgs; };
        Hy4TpNode node;
        node.rank = 0;
        node.enable_tp_once(/*ep2=*/true);
        node.endpoint.execution_identity = [&] { return shared_identity; };
        node.endpoint.capacity_provider = [] { return fixed_slot_capacity(1, 0, 0, 1024); };
        const auto plan = node.replica_plan(kExecFp, kLayoutFp);
        check(!plan.whole_weights && !plan.complete(), "tp_ep2_active() marks ClusterReplicaPlan incomplete");
        ClusterHandoffHooks hooks;
        hooks.quiesce = [](Owner) -> std::optional<ClusterCheckpoint> { return ClusterCheckpoint{0, 0, kExecFp, kLayoutFp}; };
        hooks.stage = [&](Owner target, std::uint64_t ep) { node.stage_world(target == Owner::local, ep); };
        hooks.context = &node;
        hooks.publish = [](void* ctx, Owner target, std::uint64_t ep) noexcept {
            static_cast<Hy4TpNode*>(ctx)->publish_world(target == Owner::local, ep);
        };
        hooks.abort = [&] { ep2_link.t0.abort("ep2 abort"); };
        ClusterAdmission adm{"peer-1", 5s, [](Owner, const HttpRequest&) { return std::make_shared<int>(1); }};
        CohortReplicaOwner owner{node.endpoint, {"hy4-tp2", 0, 1, strix::profile::Name::turbo, false, true},
                                 777, plan, std::move(hooks), std::move(adm), /*whole_drafter=*/true};
        bool refused = false;
        try {
            bind_cohort_ownership(node.options, ep2_link.t0, std::move(owner), 0, 1, /*drafting=*/true, shared_identity);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused && !node.options.handoff && !node.endpoint.cluster && wire_msgs == 0U,
              "tp_ep2_active() cleanly refuses dual-role binding with 0 wire bytes");
    }

    // 2. whole_drafter enforcement on rank 1: TURBO + DFly2/MTP drafting requires whole_drafter on both ranks.
    {
        Pair draft_link;
        Hy4TpNode rank1;
        rank1.rank = 1;
        rank1.enable_tp_once(/*ep2=*/false);
        rank1.has_whole_drafter = false;  // missing DFly2 / MTP on rank 1
        rank1.endpoint.execution_identity = [&] { return shared_identity; };
        rank1.endpoint.capacity_provider = [] { return fixed_slot_capacity(1, 0, 0, 1024); };
        ClusterHandoffHooks hooks;
        hooks.quiesce = [](Owner) -> std::optional<ClusterCheckpoint> { return ClusterCheckpoint{0, 0, kExecFp, kLayoutFp}; };
        hooks.stage = [&](Owner target, std::uint64_t ep) { rank1.stage_world(target == Owner::local, ep); };
        hooks.context = &rank1;
        hooks.publish = [](void* ctx, Owner target, std::uint64_t ep) noexcept {
            static_cast<Hy4TpNode*>(ctx)->publish_world(target == Owner::local, ep);
        };
        hooks.abort = [&] { draft_link.t1.abort("draft abort"); };
        ClusterAdmission adm{"peer-0", 5s, [](Owner, const HttpRequest&) { return std::make_shared<int>(1); },
                             [](auto) { return true; }};
        CohortReplicaOwner owner{rank1.endpoint, {"hy4-tp2", 1, 1, strix::profile::Name::turbo, false, true},
                                 777, rank1.replica_plan(kExecFp, kLayoutFp), std::move(hooks), std::move(adm),
                                 /*whole_drafter=*/rank1.has_whole_drafter};
        bool refused = false;
        try {
            bind_cohort_ownership(rank1.options, draft_link.t1, std::move(owner), 1, 1, /*drafting=*/true, shared_identity);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused && !rank1.options.handoff && !rank1.endpoint.cluster,
              "dual-role rank 1 without whole_drafter (DFly2/MTP) is refused when drafting is enabled");
    }

    // 3. Full C=1 (joint, world=2) -> C=2 (local, world=1, 0 B wire) -> C=0 -> C=1 (joint, world=2) cycle.
    {
        Pair link;
        Hy4TpNode r0, r1;
        r0.rank = 0;
        r1.rank = 1;
        r0.enable_tp_once(/*ep2=*/false);
        r1.enable_tp_once(/*ep2=*/false);
        r0.device.on_prefill = [&] { r0.record_prefill(); };
        r1.device.on_prefill = [&] { r1.record_prefill(); };
        r0.device.on_verify = [&] { r0.record_forward_graph(); };
        r1.device.on_verify = [&] { r1.record_forward_graph(); };

        // Both ranks publish the exact same execution_identity for both joint and local.
        r0.endpoint.execution_identity = [&] { return shared_identity; };
        r1.endpoint.execution_identity = [&] { return shared_identity; };
        r0.endpoint.capacity_provider = [&] {
            return fixed_slot_capacity(1, r0.slot_reserved.load() ? 1 : 0, 0, 4096);
        };
        r1.endpoint.capacity_provider = [&] {
            return fixed_slot_capacity(1, r1.slot_reserved.load() ? 1 : 0, 0, 4096);
        };

        const auto make_hooks = [&](Hy4TpNode& node, QueueTransport& wire) {
            ClusterHandoffHooks hooks;
            hooks.quiesce = [&node](Owner target) -> std::optional<ClusterCheckpoint> {
                if (node.tp.ep2_active) return std::nullopt;
                if (node.rank == 1U && target == Owner::joint &&
                    (node.slot_reserved.load(std::memory_order_acquire) || node.local_running))
                    return std::nullopt;
                const auto& ctx = node.device.state().front();
                if (node.rank == 0U && target == Owner::local &&
                    node.joint_reserved.load(std::memory_order_acquire) && ctx.empty())
                    return std::nullopt;
                if (ctx.empty()) return ClusterCheckpoint{0, 0, kExecFp, kLayoutFp};
                std::uint64_t pd = (14695981039346656037ULL ^ node.active_prefill_seq) * 1099511628211ULL;
                std::uint64_t digest = 1;
                for (auto v : ctx) {
                    pd = (pd ^ v) * 1099511628211ULL;
                    digest = 37 * digest + v;
                }
                if (pd == 0U) pd = 1U;
                return ClusterCheckpoint{pd, ctx.size(), kExecFp, kLayoutFp, digest, 1U + next_id(ctx, 23), 1};
            };
            hooks.stage = [&node](Owner target, std::uint64_t ep) {
                // Verify world has NOT flipped yet during stage (flip happens in noexcept publish!).
                const std::uint32_t expected_before = (target == Owner::local) ? 2U : 1U;
                check(node.tp.world == expected_before, "TpOneNode world flips in publish, not stage");
                node.stage_world(target == Owner::local, ep);
            };
            hooks.context = &node;
            hooks.publish = [](void* ctx, Owner target, std::uint64_t ep) noexcept {
                auto* n = static_cast<Hy4TpNode*>(ctx);
                const bool to_local = target == Owner::local;
                n->publish_world(to_local, ep);
                if (n->rank == 1U && to_local) n->active_lane = false;
            };
            hooks.abort = [&wire] { wire.abort("hy4 dual-role aborted"); };
            return hooks;
        };
        const auto make_reserve = [](Hy4TpNode& node) {
            return [&node](Owner reserved_for, const HttpRequest&) -> std::shared_ptr<void> {
                bool expected = false;
                if (!node.slot_reserved.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return {};
                node.joint_reserved.store(reserved_for == Owner::joint, std::memory_order_release);
                return std::shared_ptr<void>(&node, [](void* p) noexcept {
                    auto* n = static_cast<Hy4TpNode*>(p);
                    n->joint_reserved.store(false, std::memory_order_release);
                    n->slot_reserved.store(false, std::memory_order_release);
                });
            };
        };

        ClusterAdmission adm0{"rank1-inst", 5s, make_reserve(r0)};
        CohortReplicaOwner owner0{r0.endpoint, {"hy4-tp2", 0, 1, strix::profile::Name::turbo, false, true},
                                  999, r0.replica_plan(kExecFp, kLayoutFp), make_hooks(r0, link.t0),
                                  std::move(adm0), /*whole_drafter=*/r0.has_whole_drafter};
        bind_cohort_ownership(r0.options, link.t0, std::move(owner0), 0, 1, /*drafting=*/true, shared_identity);

        ClusterAdmission adm1{"rank0-inst", 5s, make_reserve(r1),
                              [&](auto timeout) { return r0.options.handoff->request(Owner::local, timeout); }};
        CohortReplicaOwner owner1{r1.endpoint, {"hy4-tp2", 1, 1, strix::profile::Name::turbo, false, true},
                                  999, r1.replica_plan(kExecFp, kLayoutFp), make_hooks(r1, link.t1),
                                  std::move(adm1), /*whole_drafter=*/r1.has_whole_drafter};
        bind_cohort_ownership(r1.options, link.t1, std::move(owner1), 1, 1, /*drafting=*/true, shared_identity);

        // Verify deployment.cpp header-less generation refusal is intact on rank 1 (direct traffic cannot bypass).
        {
            HttpRequest direct;
            direct.method = "POST";
            direct.path = "/v1/chat/completions";
            DummyWriter w;
            ClusterLease lease;
            check(refuse_unavailable_ownership(direct, w, r1.endpoint, lease) && w.status == 409 && !lease,
                  "rank 1 refuses header-less direct generation traffic with 409");
            HttpRequest joint_on_r1 = direct;
            joint_on_r1.headers.emplace_back(kExpectWorkerHeader, worker_instance_id());
            joint_on_r1.headers.emplace_back(kExpectExecutionHeader, shared_identity);
            joint_on_r1.headers.emplace_back(kClusterOwnershipHeader, "joint");
            joint_on_r1.headers.emplace_back(kClusterPeerHeader, "rank0-inst");
            joint_on_r1.headers.emplace_back(kClusterGroupHeader, "hy4-tp2");
            DummyWriter w2;
            ClusterLease lease2;
            check(refuse_unavailable_ownership(joint_on_r1, w2, r1.endpoint, lease2) && w2.status == 409 && !lease2,
                  "rank 1 refuses joint ownership admission with 409");
        }

        std::atomic<std::uint64_t> wire_tx_bytes{0};
        link.t0.tamper = [&](auto& bytes, auto) { wire_tx_bytes.fetch_add(bytes.size()); };

        Follower follower;
        follower.start(r1.device, link.t1, r1.options);
        {
            ReplicatedCohort rep(r0.device, link.t0, r0.options);
            CohortSessionHooks session_hooks;
            session_hooks.arrival_gather = 0us;
            GenerationQueue queue0;
            rep.bind_handoff(session_hooks, queue0);
            CohortConfig cfg;
            cfg.context_draft = false;
            CohortSession session0(queue0, rep, cfg, std::move(session_hooks));
            session0.set_fake_clock(1.0);

            const auto jobs = requests(5, 23);

            // --- Phase 1: C=1 (joint, TP2 world=2, epoch=0) ---
            auto lease_a = r0.endpoint.cluster->acquire(true, "rank1-inst", {});
            check(lease_a && lease_a.epoch == 0U && r0.tp.world == 2U && r1.tp.world == 2U,
                  "C=1 joint acquires epoch 0 with world=2 on both ranks");
            // Before prefill runs, rank 0's slot is reserved while lane is still inactive: split must decline
            // rather than expiring the admitted joint lease.
            {
                std::atomic<bool> early_split_done{false};
                bool early_split_ok = true;
                std::thread early_split([&] {
                    early_split_ok = r0.options.handoff->request(Owner::local, 40ms);
                    early_split_done.store(true, std::memory_order_release);
                });
                const auto wait_end = std::chrono::steady_clock::now() + 2s;
                while (!r0.options.handoff->pending() && !early_split_done.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < wait_end)
                    std::this_thread::yield();
                session0.runtime().step(false);
                early_split.join();
                check(!early_split_ok && lease_a && r0.options.handoff->ownership() == Owner::joint,
                      "rank 0 quiesce(local) declines split-before-prefill when joint_reserved && !active");
            }
            GenerationJob job_a;
            job_a.prompt = jobs[0].prompt;
            job_a.max_tokens = jobs[0].max_tokens;
            job_a.cluster_lease = lease_a;
            auto ticket_a = queue0.submit(std::move(job_a));
            session0.runtime().step(false);
            session0.runtime().step(false);
            rep.keepalive();  // The next exchange waits for rank 1's verify before we inspect its graphs.
            check(session0.runtime().live() == 1U && r0.captured_graphs.contains({2U, 0U}) &&
                      r1.captured_graphs.contains({2U, 0U}),
                  "C=1 joint decoded in world=2 epoch=0 on both ranks");

            // --- Phase 2: C=2 arrives -> 2-phase ClusterHandoff joint -> local (epoch=1, world=1) ---
            ClusterLease lease_b;
            std::thread incoming_b([&] {
                lease_b = r1.endpoint.cluster->acquire(false, "rank0-inst", {});
            });
            const auto until = std::chrono::steady_clock::now() + 5s;
            while (!r0.options.handoff->pending() && std::chrono::steady_clock::now() < until)
                std::this_thread::yield();
            session0.runtime().step(false);  // services ownership handoff at step boundary
            incoming_b.join();
            check(lease_b && lease_b.epoch == 1U && r0.options.handoff->ownership() == Owner::local &&
                      r1.options.handoff->ownership() == Owner::local,
                  "2-phase ClusterHandoff transitioned C=1 -> C=2 (local, epoch 1)");
            check(r0.tp.world == 1U && r1.tp.world == 1U && r0.tp.epoch == 1U && r1.tp.epoch == 1U,
                  "TpOneNode flipped world=1 on both ranks at epoch 1");
            check(!r0.captured_graphs.contains({2U, 0U}) && r1.captured_graphs.empty() &&
                      r0.graph_invalidations == 1U && r1.graph_invalidations == 1U,
                  "stage invalidated stale (world=2, epoch=0) captured graphs on both ranks");
            check(!lease_a, "epoch 0 joint lease fenced immediately after split to epoch 1");

            // Rank 1 retires duplicate shadow and runs request B locally (0 B wire) while rank 0 finishes A locally (0 B wire).
            const auto wire_after_split = wire_tx_bytes.load();
            const auto rounds_after_split = rep.rounds();
            r1.device.release(0);
            r1.local_running = true;
            CohortDecoder peer_local(r1.device, cfg);
            peer_local.submit(jobs[1]);

            // While rank 1 holds local lease_b, an attempted join must be cleanly declined (ownership fencing!).
            peer_local.step();
            check(!r0.options.handoff->request(Owner::joint, 10ms) &&
                      r0.options.handoff->ownership() == Owner::local && r1.tp.world == 1U,
                  "rejoin refused while rank 1 holds active local lease");

            for (int tick = 0; tick < 200 && (session0.runtime().live() || !peer_local.idle()); ++tick) {
                if (session0.runtime().live()) session0.runtime().step(false);
                if (!peer_local.idle()) peer_local.step();
            }
            bool done_a = false;
            const auto ids_a = ticket_a->wait(0ms, done_a, false);
            const auto res_b = peer_local.take_finished();
            r1.local_running = false;
            r1.device.release(0);
            check(done_a && ticket_a->error().empty() && ids_a == solo(jobs[0], 23),
                  "Request A completed locally with exact solo IDs across C=1 -> C=2");
            check(res_b.size() == 1U && res_b[0].ids == solo(jobs[1], 23),
                  "Request B completed on rank 1 locally with exact solo IDs");
            check(wire_tx_bytes.load() == wire_after_split && rep.rounds() == rounds_after_split,
                  "C=2 DP2 decode on both ranks used 0 B wire");
            check(r0.captured_graphs.contains({1U, 1U}) && r1.captured_graphs.contains({1U, 1U}) &&
                      !r0.captured_graphs.contains({2U, 0U}) && !r1.captured_graphs.contains({2U, 0U}),
                  "local DP2 captured fresh (world=1, epoch=1) graphs without stale replays");

            // --- Phase 2b: Rank 0 serves a fresh local request during ClusterOwnership::local (epoch=1) ---
            // Must increment ONLY local_prefill_seq on rank 0 so joint_prefill_seq stays aligned with rank 1.
            session0.runtime().step(false);  // mirror SessionRuntime::run() top-of-loop sweep of completed lanes
            lease_a = {};
            lease_b = {};
            {
                auto lease_r0_local = r0.endpoint.cluster->acquire(false, "rank1-inst", {});
                check(lease_r0_local && lease_r0_local.epoch == 1U && r0.tp.world == 1U,
                      "rank 0 acquires local lease in epoch 1");
                GenerationJob job_local_r0;
                job_local_r0.prompt = jobs[3].prompt;
                job_local_r0.max_tokens = jobs[3].max_tokens;
                job_local_r0.stop_tokens = jobs[3].stop;
                job_local_r0.cluster_lease = lease_r0_local;
                auto ticket_local_r0 = queue0.submit(std::move(job_local_r0));
                for (int tick = 0; tick < 200 && session0.runtime().live() + queue0.snapshot().queued > 0; ++tick)
                    session0.runtime().step(false);
                bool done_local_r0 = false;
                const auto ids_local_r0 = ticket_local_r0->wait(0ms, done_local_r0, false);
                check(done_local_r0 && ticket_local_r0->error().empty() && ids_local_r0 == solo(jobs[3], 23),
                      "rank 0 local prefill+decode in epoch 1 produced exact solo IDs");
                check(wire_tx_bytes.load() == wire_after_split && rep.rounds() == rounds_after_split,
                      "rank 0 local prefill+decode in epoch 1 used 0 B wire");
                check(r0.local_prefill_seq == 1U && r0.joint_prefill_seq == 1U && r1.joint_prefill_seq == 1U,
                      "rank 0 local prefill incremented local_prefill_seq without drifting joint_prefill_seq");
                session0.runtime().step(false);
                lease_r0_local = {};
            }

            // --- Phase 3: C=0 -> release leases, then C=1 arrives -> 2-phase ClusterHandoff local -> joint (epoch=2, world=2) ---
            check(session0.runtime().live() == 0U && !r0.slot_reserved.load() && !r1.slot_reserved.load(),
                  "C=0 both ranks idle with zero active leases");

            // While rank 1 has slot_reserved (even before local_running), rank 1 quiesce(joint) must decline.
            {
                r1.slot_reserved.store(true, std::memory_order_release);
                std::atomic<bool> blocked_join_done{false};
                bool blocked_join_ok = true;
                std::thread blocked_join([&] {
                    blocked_join_ok = r0.options.handoff->request(Owner::joint, 40ms);
                    blocked_join_done.store(true, std::memory_order_release);
                });
                const auto wait_end = std::chrono::steady_clock::now() + 2s;
                while (!r0.options.handoff->pending() && !blocked_join_done.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < wait_end)
                    std::this_thread::yield();
                session0.runtime().step(false);
                blocked_join.join();
                r1.slot_reserved.store(false, std::memory_order_release);
                check(!blocked_join_ok && r0.options.handoff->ownership() == Owner::local,
                      "rank 1 quiesce(joint) declines while slot_reserved is set");
            }

            ClusterLease lease_c;
            std::thread incoming_c([&] {
                lease_c = r0.endpoint.cluster->acquire(true, "rank1-inst", {});
            });
            const auto until_join = std::chrono::steady_clock::now() + 5s;
            while (!r0.options.handoff->pending() && std::chrono::steady_clock::now() < until_join)
                std::this_thread::yield();
            session0.runtime().step(false);
            incoming_c.join();
            check(lease_c && lease_c.epoch == 2U && r0.options.handoff->ownership() == Owner::joint &&
                      r1.options.handoff->ownership() == Owner::joint,
                  "2-phase ClusterHandoff transitioned C=0 -> C=1 (joint, epoch 2)");
            check(r0.tp.world == 2U && r1.tp.world == 2U && r0.tp.epoch == 2U && r1.tp.epoch == 2U,
                  "TpOneNode reset restored world=2 on both ranks at epoch 2");
            check(r0.captured_graphs.empty() && r1.captured_graphs.empty() &&
                      r0.graph_invalidations == 2U && r1.graph_invalidations == 2U,
                  "stage invalidated (world=1, epoch=1) graphs before rejoin to epoch 2");

            // Start Request C in joint (world=2, epoch=2), decode 1 step, then perform a SECOND active
            // joint -> local split (epoch=3, world=1). Because joint_prefill_seq never drifted during
            // Phase 2b's rank 0 local prefill, both ranks compute identical prompt_digest -> zero ProtocolError!
            GenerationJob job_c;
            job_c.prompt = jobs[2].prompt;
            job_c.max_tokens = jobs[2].max_tokens;
            job_c.stop_tokens = jobs[2].stop;
            job_c.cluster_lease = lease_c;
            auto ticket_c = queue0.submit(std::move(job_c));
            session0.runtime().step(false);
            session0.runtime().step(false);
            rep.keepalive();  // Wait for rank 1's rejoined verify as above.
            check(session0.runtime().live() == 1U && r0.joint_prefill_seq == 2U && r1.joint_prefill_seq == 2U &&
                      r0.captured_graphs.contains({2U, 2U}) && r1.captured_graphs.contains({2U, 2U}) &&
                      !r0.captured_graphs.contains({2U, 0U}) && !r1.captured_graphs.contains({2U, 0U}),
                  "rejoined joint captured fresh (world=2, epoch=2) graphs with aligned joint_prefill_seq=2");

            // --- Phase 4: Second active joint -> local split (epoch=3, world=1) after prior rank 0 local prefill ---
            ClusterLease lease_d;
            std::thread incoming_d([&] {
                lease_d = r1.endpoint.cluster->acquire(false, "rank0-inst", {});
            });
            const auto until_split2 = std::chrono::steady_clock::now() + 5s;
            while (!r0.options.handoff->pending() && std::chrono::steady_clock::now() < until_split2)
                std::this_thread::yield();
            session0.runtime().step(false);
            incoming_d.join();
            check(lease_d && lease_d.epoch == 3U && r0.options.handoff->ownership() == Owner::local &&
                      r1.options.handoff->ownership() == Owner::local && r0.tp.world == 1U && r1.tp.world == 1U,
                  "second active joint -> local split succeeded at epoch 3 with zero prefill_seq drift / ProtocolError");

            const auto wire_after_split2 = wire_tx_bytes.load();
            const auto rounds_after_split2 = rep.rounds();
            r1.device.release(0);
            r1.local_running = true;
            CohortDecoder peer_local2(r1.device, cfg);
            peer_local2.submit(jobs[4]);
            for (int tick = 0; tick < 200 && (session0.runtime().live() || !peer_local2.idle()); ++tick) {
                if (session0.runtime().live()) session0.runtime().step(false);
                if (!peer_local2.idle()) peer_local2.step();
            }
            bool done_c = false;
            const auto ids_c = ticket_c->wait(0ms, done_c, false);
            const auto res_d = peer_local2.take_finished();
            r1.local_running = false;
            r1.device.release(0);
            check(done_c && ticket_c->error().empty() && ids_c == solo(jobs[2], 23),
                  "Request C completed locally with exact solo IDs across second active joint -> local split");
            check(res_d.size() == 1U && res_d[0].ids == solo(jobs[4], 23),
                  "Request D completed on rank 1 locally with exact solo IDs in epoch 3");
            check(wire_tx_bytes.load() == wire_after_split2 && rep.rounds() == rounds_after_split2,
                  "epoch 3 DP2 decode on both ranks used 0 B wire");

            // Verify 0 weight reloads, single enable_tp, single shared execution_identity, and clean receipt.
            check(r0.enable_tp_calls == 1U && r1.enable_tp_calls == 1U &&
                      r0.weight_reloads == 0U && r1.weight_reloads == 0U,
                  "0 weight reloads and single startup enable_tp across full multi-split cycle");
            check(r0.endpoint.execution_identity() == shared_identity &&
                      r1.endpoint.execution_identity() == shared_identity,
                  "local and joint share one execution_identity on both ranks");
            const auto st0 = r0.options.handoff->status();
            check(st0.find("splits")->as_int() == 2 && st0.find("joins")->as_int() == 1 &&
                      st0.find("epoch")->as_int() == 3 && st0.find("state_tx_bytes")->as_int() == 0,
                  "handoff receipt records 2 splits, 1 join, epoch 3, 0 state_tx_bytes");

            lease_c = {};
            lease_d = {};

            // --- Phase 5: Rank 0 acquires a local lease while idle in Owner::joint ---
            // admission.reserve(Owner::local) sets slot_reserved=true and joint_reserved=false, so
            // handoff->request(Owner::local) must NOT self-block in quiesce(local) and splits immediately.
            session0.runtime().step(false);
            check(session0.runtime().live() == 0U && r0.device.state().front().empty() &&
                      !r0.slot_reserved.load(std::memory_order_acquire) &&
                      !r0.joint_reserved.load(std::memory_order_acquire) &&
                      !r1.slot_reserved.load(std::memory_order_acquire),
                  "both ranks idle before returning to idle Owner::joint");
            {
                std::atomic<bool> rejoin_done{false};
                bool rejoined_idle = false;
                std::thread rejoin_idle([&] {
                    rejoined_idle = r0.options.handoff->request(Owner::joint, 5s);
                    rejoin_done.store(true, std::memory_order_release);
                });
                const auto until_rejoin_idle = std::chrono::steady_clock::now() + 5s;
                while (!r0.options.handoff->pending() && !rejoin_done.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < until_rejoin_idle)
                    std::this_thread::yield();
                session0.runtime().step(false);
                rejoin_idle.join();
                check(rejoined_idle && r0.options.handoff->ownership() == Owner::joint &&
                          r1.options.handoff->ownership() == Owner::joint && r0.options.handoff->epoch() == 4U &&
                          r0.tp.world == 2U && r1.tp.world == 2U,
                      "returned to idle Owner::joint at epoch 4");

                std::atomic<bool> split_done{false};
                ClusterLease lease_r0_idle_local;
                const auto t0 = std::chrono::steady_clock::now();
                std::thread r0_idle_split([&] {
                    lease_r0_idle_local = r0.endpoint.cluster->acquire(false, "rank1-inst", {});
                    split_done.store(true, std::memory_order_release);
                });
                const auto until_idle_split = std::chrono::steady_clock::now() + 5s;
                while (!r0.options.handoff->pending() && !split_done.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < until_idle_split)
                    std::this_thread::yield();
                session0.runtime().step(false);
                r0_idle_split.join();
                const auto elapsed = std::chrono::steady_clock::now() - t0;
                check(lease_r0_idle_local && lease_r0_idle_local.epoch == 5U && elapsed < 2s &&
                          r0.options.handoff->ownership() == Owner::local &&
                          r1.options.handoff->ownership() == Owner::local &&
                          r0.tp.world == 1U && r1.tp.world == 1U &&
                          r0.slot_reserved.load(std::memory_order_acquire) &&
                          !r0.joint_reserved.load(std::memory_order_acquire),
                      "rank 0 acquire(false) while idle in Owner::joint splits cleanly and immediately");
                lease_r0_idle_local = {};
                check(!r0.slot_reserved.load(std::memory_order_acquire) &&
                          !r0.joint_reserved.load(std::memory_order_acquire),
                      "releasing rank 0 local lease clears slot_reserved and joint_reserved");
            }

            queue0.shutdown();
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && !follower.protocol_error, "hy4 dual-role follower closed cleanly");
    }
}

void run_pair_cohort_dual_follower_lifecycle() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;

    const auto make_handoff = [](std::uint32_t rank, QueueTransport& wire) {
        ClusterHandoffHooks hooks;
        hooks.quiesce = [](Owner) -> std::optional<ClusterCheckpoint> {
            return ClusterCheckpoint{0, 0, 11, 12};
        };
        hooks.stage = [](Owner, std::uint64_t) {};
        hooks.publish = [](void*, Owner, std::uint64_t) noexcept {};
        hooks.abort = [&wire] { wire.abort("dual follower lifecycle abort"); };
        return std::make_shared<ClusterHandoff>(rank, 777, ClusterReplicaPlan{11, 12, true, true, true}, wire,
                                                std::move(hooks));
    };

    // 1. Clean shutdown on kOpStop: runtime().run() exits promptly without any stop_requested() poller
    //    (covers both owner_on_caller == false and owner_on_caller == true), and stopped() succeeds cleanly.
    {
        Pair link;
        FakeBackend be0(1, 4, 23), joint1(1, 4, 23), local1(1, 4, 23);
        ReplicaOptions opt0, opt1;
        opt0.handoff = make_handoff(0, link.t0);
        opt1.handoff = make_handoff(1, link.t1);

        CohortConfig cfg;
        cfg.context_draft = false;
        CohortSessionHooks hooks;
        hooks.arrival_gather = 0us;
        ApiConfig api;
        PairCohortDualFollower dual(joint1, local1, link.t1, cfg, std::move(hooks), opt1, std::move(api),
                                    std::shared_ptr<const BpeTokenizer>{}, 8U);

        std::promise<void> exited;
        auto exited_fut = exited.get_future();
        std::thread owner([&] {
            dual.runtime().run();
            exited.set_value();
        });
        std::this_thread::sleep_for(20ms);
        {
            ReplicatedCohort rep(be0, link.t0, opt0);
            rep.close();  // sends kOpStop to follower_thread_
        }
        const bool finished = exited_fut.wait_for(3s) == std::future_status::ready;
        if (!finished) {
            dual.runtime().shutdown();
            dual.shutdown();
        }
        owner.join();
        check(finished && dual.stop_requested(), "PairCohortDualFollower: kOpStop shuts down runtime().run() without hanging");
        bool threw = false;
        try {
            dual.stopped();
        } catch (const std::exception&) {
            threw = true;
        }
        check(!threw, "PairCohortDualFollower: clean kOpStop stopped() does not throw");
    }

    // 2. Follower exception propagation: a protocol error in follow_cohort() shuts down runtime().run()
    //    promptly (never hangs!) and rethrows the captured ProtocolError from stopped().
    {
        Pair link;
        FakeBackend be0(1, 4, 23), joint1(1, 4, 23), local1(1, 4, 23);
        // Corrupt the round word of the first control block so follow_cohort() throws ProtocolError.
        link.t0.tamper = [](std::vector<std::byte>& m, std::uint64_t index) {
            if (index == 0U && m.size() == strix::serve::kReplicaBlockWords * 4U) m[2U * 4U] ^= std::byte{1};
        };
        ReplicaOptions opt0, opt1;
        opt0.handoff = make_handoff(0, link.t0);
        opt1.handoff = make_handoff(1, link.t1);

        CohortConfig cfg;
        cfg.context_draft = false;
        CohortSessionHooks hooks;
        hooks.arrival_gather = 0us;
        ApiConfig api;
        PairCohortDualFollower dual(joint1, local1, link.t1, cfg, std::move(hooks), opt1, std::move(api),
                                    std::shared_ptr<const BpeTokenizer>{}, 8U);

        std::promise<void> exited;
        auto exited_fut = exited.get_future();
        std::thread owner([&] {
            dual.runtime().run();
            exited.set_value();
        });
        std::this_thread::sleep_for(20ms);
        {
            ReplicatedCohort rep(be0, link.t0, opt0);
            const std::vector<std::uint32_t> prompt{1, 2, 3};
            try {
                rep.prefill(0, prompt, true);
                rep.close();
            } catch (const std::exception&) {
            }
        }
        const bool finished = exited_fut.wait_for(3s) == std::future_status::ready;
        if (!finished) {
            dual.runtime().shutdown();
            dual.shutdown();
        }
        owner.join();
        check(finished && dual.stop_requested() && opt1.handoff->ownership() == Owner::failed,
              "PairCohortDualFollower: protocol error shuts down runtime().run() promptly and fails handoff");
        bool caught_protocol_error = false;
        try {
            dual.stopped();
        } catch (const strix::pair::ProtocolError&) {
            caught_protocol_error = true;
        } catch (const std::exception&) {
        }
        check(caught_protocol_error, "PairCohortDualFollower: stopped() propagates captured ProtocolError");
    }

    // 3. Clean local shutdown before kOpStop (e.g., SIGINT on rank 1) joins cleanly without false error throw.
    {
        Pair link;
        FakeBackend joint1(1, 4, 23), local1(1, 4, 23);
        ReplicaOptions opt1;
        opt1.handoff = make_handoff(1, link.t1);

        CohortConfig cfg;
        cfg.context_draft = false;
        CohortSessionHooks hooks;
        hooks.arrival_gather = 0us;
        ApiConfig api;
        PairCohortDualFollower dual(joint1, local1, link.t1, cfg, std::move(hooks), opt1, std::move(api),
                                    std::shared_ptr<const BpeTokenizer>{}, 8U);

        std::promise<void> exited;
        auto exited_fut = exited.get_future();
        std::thread owner([&] {
            dual.runtime().run();
            exited.set_value();
        });
        std::this_thread::sleep_for(20ms);
        dual.runtime().shutdown();
        dual.shutdown();
        const bool finished = exited_fut.wait_for(3s) == std::future_status::ready;
        owner.join();
        bool threw = false;
        try {
            dual.stopped();
        } catch (const std::exception&) {
            threw = true;
        }
        check(finished && !threw, "PairCohortDualFollower: local shutdown joins cleanly without false throw");
    }
}
#endif

void run_handoff_failures() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;
    for (unsigned component = 0; component < 3; ++component) {
        Pair link;
        unsigned sent = 0;
        link.t0.tamper = link.t1.tamper = [&](auto&, auto) { ++sent; };
        for (unsigned rank = 0; rank < 2; ++rank) {
            bool refused = false;
            try {
                SwitchFixture sharded(rank ? link.t1 : link.t0, rank,
                    {11, 12, component != 0, component != 1, component != 2});
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused && !sent, "matching sharded fingerprints admitted");
        }
    }
    {
        Pair link;
        link.t0.deadline = 3s;
        link.t1.deadline = 150ms;
        SwitchFixture a(link.t0, 0), b(link.t1, 1);
        unsigned callbacks = 0;
        b.options.on_keepalive = [&] { ++callbacks; };
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        ReplicatedCohort rep(a.device, link.t0, a.options);
        check(rep.handoff(Owner::local, 0), "split before timed interval");
        std::this_thread::sleep_for(500ms);
        check(rep.handoff(Owner::joint, 0), "join after transport deadline");
        rep.close();
        follower.thread.join();
        check(follower.error.empty() && !callbacks, "heartbeat touched the local backend");
    }
    for (unsigned fault = 0; fault < 3; ++fault) {
        Pair link;
        SwitchFixture a(link.t0, 0), b(link.t1, 1);
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        ReplicatedCohort rep(a.device, link.t0, a.options);
        check(rep.handoff(Owner::local, 0), "initial split");
        if (fault == 2) {
            DeploymentCallbacks deployment;
            deployment.execution_identity = [] { return "fixture"; };
            ClusterAdmission admission;
            admission.peer_instance = "peer";
            admission.timeout = 100ms;
            admission.reserve = [](Owner, const HttpRequest&) { return std::make_shared<int>(0); };
            bind_cluster_admission(deployment, {"fixture", 0, 2, strix::profile::Name::standard, true, true},
                                   a.options.handoff, std::move(admission));
            auto lease = deployment.cluster->acquire(false, "peer", {});
            check(lease && lease.epoch == 1, "local lease missing committed epoch");
            // A deadline can be recorded before the failing rank is known.
            link.t0.abort_pair({strix::pair::Failure::unknown_rank, strix::pair::FailureReason::deadline},
                               "failed control");
            check(!lease && !deployment.cluster->acquire(false, "peer", {}), "transport failure left lease valid");
            bool stopped = false;
            try { rep.keepalive(); } catch (const std::runtime_error&) { stopped = true; }
            check(stopped, "local owner ignored transport failure");
        } else {
            (fault ? b : a).publication_fault = true;
            bool failed = false;
            try { (void)rep.handoff(Owner::joint, 0); } catch (const std::exception&) { failed = true; }
            check(failed, "join publication fault ignored");
        }
        follower.thread.join();
        check(a.published == 1 && b.published == 1 && a.options.handoff->ownership() == Owner::failed &&
              b.options.handoff->ownership() == Owner::failed, "failed join published a new role");
    }
    for (unsigned test = 0; test < 7; ++test) {
        Pair link;
        SwitchFixture a(link.t0, 0), b(link.t1, 1);
        if (test == 0) b.ready = false;
        if (test == 1) b.corrupt = true;
        if (test == 2) b.fault = true;
        if (test == 3) link.t0.tamper = [](auto& bytes, auto index) {
            if (index == 1 && bytes.size() == 112) bytes[8] ^= std::byte{1};  // corrupted round
        };
        if (test == 4) b.options.handoff.reset();
        if (test == 5) a.publication_fault = true;
        if (test == 6) b.publication_fault = true;
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        bool failed = false;
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            try {
                check(!rep.handoff(ClusterOwnership::local, 0), "split without agreement");
                check(a.options.handoff->ownership() == ClusterOwnership::joint, "decline lost ownership");
                rep.close();
            } catch (const std::exception&) {
                failed = true;
            }
        }
        follower.thread.join();
        if (test >= 5)
            check(!a.options.handoff->request(Owner::local, 0ms) && !b.options.handoff->wait_for(Owner::local, 0ms) &&
                  !a.options.handoff->epoch() && !b.options.handoff->epoch(), "uncommitted epoch served");
        check(failed == (test != 0) && !a.published && !b.published, "handoff failure publication");
        check(a.options.handoff->ownership() == (test ? ClusterOwnership::failed : ClusterOwnership::closed),
              "failed handoff became runnable");
    }
}

// Multi-lane v2 switch fixture: emits one per-lane ClusterCheckpoint per active slot
// via ClusterHandoffHooks::quiesce_lanes so a TP2 pair with replicated KV (live >= 2)
// can validate and split immediately without waiting to drain to live <= 1.
struct MultiLaneSwitchFixture {
    FakeBackend device;
    bool ready = true;
    bool missing_state = false;
    bool corrupt_lane = false;
    std::uint32_t corrupt_index = 1U;
    bool wrong_lane_id = false;
    bool drop_last_lane = false;
    bool bad_layout = false;
    bool bad_lane_count_field = false;
    std::uint64_t staged = 0, published = 0;
    std::vector<ClusterCheckpoint> last_quiesce;
    ReplicaOptions options;

    MultiLaneSwitchFixture(QueueTransport& wire, std::uint32_t rank, std::uint32_t lanes = 4U,
                           ClusterReplicaPlan plan = {11, 12, true, true, true})
        : device(lanes, 16U, 23U) {
        ClusterHandoffHooks hooks;
        hooks.quiesce_lanes = [this](ClusterOwnership) -> std::optional<std::vector<ClusterCheckpoint>> {
            if (!ready) return std::nullopt;
            std::vector<ClusterCheckpoint> cps;
            const auto& all = device.state();
            for (std::uint32_t lane = 0; lane < all.size(); ++lane) {
                const auto& ctx = all[lane];
                if (ctx.empty()) continue;
                std::uint64_t digest = 1U + lane;
                for (auto v : ctx) digest = 37U * digest + v;
                const std::uint64_t req = 100U + lane;
                const std::uint64_t cont = 1U + next_id(ctx, 23U);
                ClusterCheckpoint cp{req, ctx.size(), 11U, 12U, digest, cont, 1U, lane};
                cps.push_back(cp);
            }
            if (drop_last_lane && !cps.empty()) cps.pop_back();
            if (missing_state && !cps.empty()) cps.back().state = 0U;
            if (corrupt_lane && corrupt_index < cps.size()) cps[corrupt_index].continuation += 1U;
            if (wrong_lane_id && !cps.empty()) cps.back().lane += 1U;
            if (bad_layout && !cps.empty()) cps.back().layout = 99U;
            if (bad_lane_count_field && !cps.empty()) cps.back().lanes = 2U;
            last_quiesce = cps;
            return cps;
        };
        hooks.stage = [this](ClusterOwnership, std::uint64_t epoch) {
            staged = epoch;
            if (published + 1U != epoch) throw std::logic_error("multi-lane wrong publication");
        };
        hooks.context = this;
        hooks.publish = [](void* context, ClusterOwnership, std::uint64_t epoch) noexcept {
            static_cast<MultiLaneSwitchFixture*>(context)->published = epoch;
        };
        hooks.abort = [&wire] { wire.abort("multi-lane handoff aborted"); };
        options.handoff = std::make_shared<ClusterHandoff>(rank, 456U, plan, wire, std::move(hooks));
    }
};

// Dynamic Coordinator PR-2b: active live == 2 and live == 4 joint -> local splits succeed
// immediately without drain stall, verify per-lane checkpoints on both ranks, and split
// lanes across ranks with 0 B KV wire.
void run_multi_lane_handoff() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;

    for (const std::uint32_t width : {2U, 4U}) {
        for (const bool deferred : {true, false}) {
            Pair link;
            MultiLaneSwitchFixture a(link.t0, 0U, 4U), b(link.t1, 1U, 4U);
            a.options.local_ops = b.options.local_ops = deferred;
            Follower follower;
            follower.start(b.device, link.t1, b.options);
            std::uint64_t tx = 0;
            link.t0.tamper = [&](auto& m, auto) { tx += m.size(); };
            {
                ReplicatedCohort rep(a.device, link.t0, a.options);
                CohortSessionHooks session;
                GenerationQueue queue;
                rep.bind_handoff(session, queue);
                check(a.options.handoff->supports_multi_lane() && b.options.handoff->supports_multi_lane(),
                      "multi-lane handoff advertises supports_multi_lane");

                std::vector<std::vector<std::uint32_t>> expected(width);
                for (std::uint32_t lane = 0; lane < width; ++lane) {
                    expected[lane].resize(6U + lane * 3U);
                    for (std::size_t k = 0; k < expected[lane].size(); ++k)
                        expected[lane][k] = static_cast<std::uint32_t>((lane * 7U + k * 3U + 1U) % 23U);
                    rep.prefill(lane, expected[lane], true);
                }

                // Decode 2 joint lockstep steps across all `width` active lanes.
                for (int s = 0; s < 2; ++s) {
                    std::vector<CohortGroup> groups;
                    std::vector<std::uint32_t> tokens, top(width, 0U), accept(width, 1U);
                    for (std::uint32_t lane = 0; lane < width; ++lane) {
                        groups.push_back({lane, 1U, false, width});
                        tokens.push_back(next_id(expected[lane], 23U));
                    }
                    rep.verify(groups, tokens, top);
                    rep.commit(accept);
                    for (std::uint32_t lane = 0; lane < width; ++lane) {
                        expected[lane].push_back(tokens[lane]);
                        check(top[lane] == next_id(expected[lane], 23U) && a.device.state()[lane] == expected[lane],
                              "multi-lane joint step exact continuation");
                    }
                }

                // Trigger joint -> local split while ALL `width` lanes are live (no drain stall!).
                const auto before_split_tx = tx;
                bool split_ok = false;
                std::thread incoming([&] { split_ok = a.options.handoff->request(Owner::local, 5s); });
                const auto until = std::chrono::steady_clock::now() + 5s;
                while (!session.ownership_pending() && std::chrono::steady_clock::now() < until)
                    std::this_thread::yield();
                session.service_ownership(width);
                incoming.join();

                check(split_ok && a.options.handoff->ownership() == Owner::local &&
                          b.options.handoff->wait_for(Owner::local, 5s) &&
                          b.options.handoff->ownership() == Owner::local && a.published == 1U && b.published == 1U,
                      "multi-lane active split succeeded immediately at live=" + std::to_string(width));
                check(a.last_quiesce.size() == width && a.last_quiesce == b.last_quiesce,
                      "both ranks matched identical per-lane checkpoint vectors at live=" + std::to_string(width));
                // Control wire = kOpHandoff block + 2 SwitchFrames (112 B each) + width * LaneCheckpointWire (56 B).
                const std::uint64_t expected_control_tx = kReplicaBlockWords * 4U + 2U * 112U + std::uint64_t{width} * 56U;
                check(tx - before_split_tx == expected_control_tx,
                      "multi-lane split sent exact control metadata only (0 B KV wire)");
                for (std::uint32_t lane = 0; lane < width; ++lane)
                    check(b.device.state()[lane] == expected[lane],
                          "last deferred commit flushed on every lane before multi-lane split");

                // Zero-copy lane split across ranks: rank 0 keeps [0, half), rank 1 keeps [half, width).
                // Neither rank re-prefills or transfers KV over the wire (0 B wire!).
                const std::uint32_t half = width / 2U;
                const auto tx_after_split = tx;
                const auto rounds_after_split = rep.rounds();
                for (std::uint32_t lane = half; lane < width; ++lane) rep.release(lane);
                for (std::uint32_t lane = 0; lane < half; ++lane) b.device.release(lane);

                for (int s = 0; s < 3; ++s) {
                    // Rank 0 decodes its half locally through ReplicatedCohort (0 B wire).
                    {
                        std::vector<CohortGroup> g0;
                        std::vector<std::uint32_t> t0, top0(half, 0U), acc0(half, 1U);
                        for (std::uint32_t lane = 0; lane < half; ++lane) {
                            g0.push_back({lane, 1U, false, half});
                            t0.push_back(next_id(expected[lane], 23U));
                        }
                        rep.verify(g0, t0, top0);
                        rep.commit(acc0);
                        for (std::uint32_t lane = 0; lane < half; ++lane) {
                            expected[lane].push_back(t0[lane]);
                            check(top0[lane] == next_id(expected[lane], 23U) && a.device.state()[lane] == expected[lane],
                                  "rank 0 split-lane local decode exact continuation");
                        }
                    }
                    // Rank 1 decodes its half locally directly from already-replicated KV (0 B wire).
                    {
                        std::vector<CohortGroup> g1;
                        std::vector<std::uint32_t> t1, top1(width - half, 0U), acc1(width - half, 1U);
                        for (std::uint32_t lane = half; lane < width; ++lane) {
                            g1.push_back({lane, 1U, false, width - half});
                            t1.push_back(next_id(expected[lane], 23U));
                        }
                        b.device.verify(g1, t1, top1);
                        b.device.commit(acc1);
                        for (std::uint32_t lane = half; lane < width; ++lane) {
                            expected[lane].push_back(t1[lane - half]);
                            check(top1[lane - half] == next_id(expected[lane], 23U) &&
                                      b.device.state()[lane] == expected[lane],
                                  "rank 1 split-lane local decode exact continuation from zero-copy replicated KV");
                        }
                    }
                }
                check(tx == tx_after_split && rep.rounds() == rounds_after_split,
                      "DP2 split-lane decode on both ranks used 0 B wire");

                // Stale multi-lane shadow cannot rejoin; once caught up on all active lanes, rejoin succeeds.
                check(!rep.handoff(Owner::joint, half), "stale multi-lane shadow declined rejoin cleanly");
                for (std::uint32_t lane = half; lane < width; ++lane) b.device.release(lane);
                for (std::uint32_t lane = 0; lane < half; ++lane) b.device.prefill(lane, expected[lane], true);
                check(rep.handoff(Owner::joint, half), "caught-up multi-lane shadow rejoined cleanly");
                check(a.options.handoff->ownership() == Owner::joint &&
                          b.options.handoff->wait_for(Owner::joint, 5s) &&
                          b.options.handoff->ownership() == Owner::joint,
                      "multi-lane rejoin restored joint ownership on both ranks");

                const auto status = a.options.handoff->status();
                check(status.find("splits")->as_int() == 1 && status.find("joins")->as_int() == 1 &&
                          status.find("declined")->as_int() == 1 && status.find("state_tx_bytes")->as_int() == 0,
                      "multi-lane handoff status reports 0 state_tx_bytes");
                rep.close();
            }
            follower.thread.join();
            check(follower.error.empty() && !follower.protocol_error, "multi-lane follower closed cleanly");
        }
    }

    // Sparse non-zero physical slots (lanes {1, 3} active while {0, 2} idle, and single non-zero lane {2}).
    {
        Pair link;
        MultiLaneSwitchFixture a(link.t0, 0U, 4U), b(link.t1, 1U, 4U);
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            const std::vector<std::uint32_t> p1{2, 4, 6}, p3{9, 11, 13, 15};
            rep.prefill(1U, p1, true);
            rep.prefill(3U, p3, true);
            check(rep.handoff(Owner::local, 2U) && b.options.handoff->wait_for(Owner::local, 5s),
                  "sparse multi-lane {1,3} split succeeded");
            check(a.last_quiesce.size() == 2U && a.last_quiesce[0].lane == 1U && a.last_quiesce[1].lane == 3U &&
                      a.last_quiesce == b.last_quiesce,
                  "sparse multi-lane checkpoints preserved exact physical lane indices");
            check(rep.handoff(Owner::joint, 2U) && b.options.handoff->wait_for(Owner::joint, 5s),
                  "sparse multi-lane {1,3} rejoin succeeded");
            rep.release(1U);
            check(rep.handoff(Owner::local, 1U) && b.options.handoff->wait_for(Owner::local, 5s),
                  "single non-zero slot {3} split succeeded");
            check(a.last_quiesce.size() == 1U && a.last_quiesce[0].lane == 3U && a.last_quiesce == b.last_quiesce,
                  "single non-zero slot checkpoint preserved physical lane index");
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty() && !follower.protocol_error, "sparse multi-lane follower closed cleanly");
    }

    // Backwards-compatibility: legacy v1 single-lane quiesce still declines live >= 2 with 0 wire bytes.
    {
        Pair link;
        SwitchFixture a(link.t0, 0U), b(link.t1, 1U);
        check(!a.options.handoff->supports_multi_lane() && !b.options.handoff->supports_multi_lane(),
              "legacy single-lane handoff reports supports_multi_lane == false");
        Follower follower;
        follower.start(b.device, link.t1, b.options);
        std::uint64_t tx = 0;
        link.t0.tamper = [&](auto& m, auto) { tx += m.size(); };
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            const auto before = tx;
            check(!rep.handoff(Owner::local, 2U) && !rep.handoff(Owner::local, 4U),
                  "legacy single-lane handoff declines live >= 2");
            check(tx == before && a.options.handoff->ownership() == Owner::joint,
                  "legacy single-lane live >= 2 decline touches 0 wire bytes");
            rep.close();
        }
        follower.thread.join();
        check(follower.error.empty(), "legacy single-lane follower closed cleanly");
    }
}

void run_multi_lane_handoff_failures() {
    using namespace std::chrono_literals;
    using Owner = ClusterOwnership;

    // 0: per-lane continuation mismatch in lane 2 of 4-lane vector -> ProtocolError on both ranks
    // 1: lane count mismatch (rank 0 reports 4 lanes, rank 1 reports 3) -> ProtocolError, no deadlock
    // 2: lane index mismatch ({0,1} vs {0,2}) -> ProtocolError on both ranks
    // 3: wire tamper of phase-0 LaneCheckpointWire payload -> ProtocolError + abort
    // 4: bad layout in lane checkpoint -> ProtocolError
    // 5: bad per-lane `lanes` count field (lanes == 2) -> ProtocolError
    // 6: incomplete per-lane receipt (state == 0 on both ranks) -> clean decline, stays joint
    for (unsigned mode = 0; mode < 7U; ++mode) {
        Pair link;
        const std::uint32_t width = (mode == 2U || mode == 3U) ? 2U : 4U;
        MultiLaneSwitchFixture a(link.t0, 0U, 4U), b(link.t1, 1U, 4U);
        if (mode == 0U) { b.corrupt_lane = true; b.corrupt_index = 2U; }
        if (mode == 1U) b.drop_last_lane = true;
        if (mode == 2U) b.wrong_lane_id = true;
        if (mode == 3U) {
            link.t0.tamper = [width](std::vector<std::byte>& bytes, std::uint64_t) {
                if (bytes.size() == std::size_t{width} * 56U) bytes[56U] ^= std::byte{1};
            };
        }
        if (mode == 4U) b.bad_layout = true;
        if (mode == 5U) b.bad_lane_count_field = true;
        if (mode == 6U) { a.missing_state = true; b.missing_state = true; }

        Follower follower;
        follower.start(b.device, link.t1, b.options);
        bool lead_failed = false;
        bool lead_protocol_error = false;
        {
            ReplicatedCohort rep(a.device, link.t0, a.options);
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                const std::vector<std::uint32_t> p{1U + lane, 5U + lane, 9U + lane};
                rep.prefill(lane, p, true);
            }
            try {
                const bool ok = rep.handoff(Owner::local, width);
                check(!ok, "multi-lane failure mode " + std::to_string(mode) + " must not commit");
                if (mode == 6U) {
                    check(a.options.handoff->ownership() == Owner::joint,
                          "incomplete per-lane receipt declined cleanly without poisoning");
                }
                rep.close();
            } catch (const strix::pair::ProtocolError&) {
                lead_failed = true;
                lead_protocol_error = true;
            } catch (const std::exception&) {
                lead_failed = true;
            }
        }
        follower.thread.join();
        if (mode == 6U) {
            check(!lead_failed && follower.error.empty() && !a.published && !b.published &&
                      a.options.handoff->ownership() == Owner::closed &&
                      b.options.handoff->ownership() == Owner::closed,
                  "multi-lane incomplete receipt declined cleanly and closed");
        } else {
            check(lead_failed && !a.published && !b.published,
                  "multi-lane mismatch mode " + std::to_string(mode) + " failed closed without publishing");
            check(a.options.handoff->ownership() == Owner::failed &&
                      b.options.handoff->ownership() == Owner::failed,
                  "multi-lane mismatch mode " + std::to_string(mode) + " poisoned both ranks to failed");
            check(lead_protocol_error || follower.protocol_error,
                  "multi-lane mismatch mode " + std::to_string(mode) + " reported ProtocolError");
        }
    }
}

#ifdef STRIX_TEST_LANE_HOME
void run_multi_lane_session_split() {
    using namespace std::chrono_literals;
    Pair link;
    MultiLaneSwitchFixture a(link.t0, 0U, 4U), b(link.t1, 1U, 4U);
    Follower follower;
    follower.start(b.device, link.t1, b.options);
    {
        ReplicatedCohort rep(a.device, link.t0, a.options);
        CohortSessionHooks hooks;
        hooks.arrival_gather = 0us;
        GenerationQueue queue;
        rep.bind_handoff(hooks, queue);
        CohortConfig config;
        config.context_draft = false;
        CohortSession session(queue, rep, config, std::move(hooks));
        session.set_fake_clock(1.0);
        const auto jobs = requests(5, 23);
        std::vector<std::shared_ptr<GenerationTicket>> tickets;
        for (std::size_t i = 0; i < 4U; ++i) {
            GenerationJob job;
            job.prompt = jobs[i].prompt;
            job.max_tokens = jobs[i].max_tokens;
            job.stop_tokens = jobs[i].stop;
            tickets.push_back(queue.submit(std::move(job)));
        }
        // Step until all 4 lanes are admitted AND prefilled (actively decoding in joint mode, no drain!).
        const auto all_prefilled = [&] {
            return std::ranges::all_of(a.device.state(), [](const auto& ctx) { return !ctx.empty(); });
        };
        for (int tick = 0; tick < 20 && (session.runtime().live() < 4U || !all_prefilled()); ++tick)
            session.runtime().step(false);
        check(session.runtime().live() == 4U && all_prefilled(), "multi-lane session reached live == 4 active decoding");

        DeploymentCallbacks deployment;
        deployment.execution_identity = [] { return "fixture"; };
        ClusterAdmission incoming_control;
        incoming_control.peer_instance = "leader";
        incoming_control.timeout = 5s;
        incoming_control.reserve = [](ClusterOwnership target, const HttpRequest&) -> std::shared_ptr<void> {
            return target == ClusterOwnership::local ? std::make_shared<int>(1) : nullptr;
        };
        incoming_control.request_split = [&](auto timeout) {
            return a.options.handoff->request(ClusterOwnership::local, timeout);
        };
        bind_cluster_admission(deployment, {"fixture", 1, 4, strix::profile::Name::standard, true, true},
                               b.options.handoff, std::move(incoming_control));
        ClusterLease grant;
        std::thread incoming([&] { grant = deployment.cluster->acquire(false, "leader", {}); });
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!a.options.handoff->pending() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        // Single step services ownership split immediately at live == 4 without waiting to drain!
        session.runtime().step(false);
        incoming.join();
        check(grant && grant.epoch == 1U && b.options.handoff->ownership() == ClusterOwnership::local &&
                  a.options.handoff->ownership() == ClusterOwnership::local,
              "CohortSession serviced live == 4 split immediately at next step without draining");
        check(a.last_quiesce.size() == 4U && a.last_quiesce == b.last_quiesce,
              "CohortSession live == 4 split matched all 4 per-lane checkpoints across ranks");
        const auto rounds_after_split = rep.rounds();
        for (std::uint32_t lane = 0; lane < 4U; ++lane) b.device.release(lane);
        CohortDecoder peer(b.device, config);
        peer.submit(jobs[4]);
        for (int tick = 0; tick < 200 && (session.runtime().live() || !peer.idle()); ++tick) {
            if (session.runtime().live()) session.runtime().step(false);
            if (!peer.idle()) peer.step();
        }
        for (std::size_t i = 0; i < 4U; ++i) {
            bool done = false;
            const auto ids = tickets[i]->wait(0ms, done, false);
            check(done && tickets[i]->error().empty() && ids == solo(jobs[i], 23),
                  "CohortSession job " + std::to_string(i) + " matched solo IDs across live == 4 split");
        }
        const auto peer_out = peer.take_finished();
        check(peer_out.size() == 1U && peer_out[0].ids == solo(jobs[4], 23),
              "released peer completed local job with exact solo IDs");
        check(rep.rounds() == rounds_after_split && queue.snapshot().completed == 4U,
              "post-split live == 4 decode used 0 control rounds / 0 B wire");
        queue.shutdown();
        rep.close();
    }
    follower.thread.join();
    check(follower.error.empty() && !follower.protocol_error, "multi-lane session split follower closed cleanly");
}
#endif

// Rank 0's third control block carries a wrong round: rank 1 stops with a protocol error before applying it.
void run_tamper() {
    Pair link;
    FakeBackend be0(2, 4, 23), be1(2, 4, 23);
    link.t0.tamper = [](std::vector<std::byte>& m, std::uint64_t index) {
        if (index == 2 && m.size() == strix::serve::kReplicaBlockWords * 4U) m[2U * 4U] ^= std::byte{1};  // round lo
    };
    Follower follower;
    follower.start(be1, link.t1, {});
    bool lead_failed = false;
    {
        ReplicatedCohort rep(be0, link.t0);
        const std::vector<std::uint32_t> p{1, 2, 3};
        try {
            rep.prefill(0, p, true);
            rep.prefill(1, p, true);
            rep.prefill(0, p, false);  // tampered
            rep.prefill(1, p, false);
            rep.close();
        } catch (const std::exception&) {
            lead_failed = true;
        }
    }
    follower.thread.join();
    check(follower.protocol_error, "tamper: rank 1 reports a protocol error (" + follower.error + ")");
    check(be1.prefills == 2, "tamper: rank 1 applied only the two intact messages");
    check(lead_failed, "tamper: rank 0 sees the broken pair");
}

}  // namespace

int main() {
#ifdef STRIX_TEST_LANE_HOME
    run_idle_handoff();
    run_session_split();
    run_multi_lane_session_split();
    run_hy4_tp2_dual_role_handoff();
    run_pair_cohort_dual_follower_lifecycle();
#endif
    run_join_admission_race();
    run_handoff(true);
    run_handoff(false);
    run_handoff_request_concurrency();
    run_handoff_failures();
    run_multi_lane_handoff();
    run_multi_lane_handoff_failures();
    run_layer_slots();
    run_layer_units();
    run_identity(true, "local ops");
    run_identity(false, "collective ops");
    run_frames();
    run_bind_control(true);
    run_bind_control(false);
    run_bind_sampler(true);
    run_bind_sampler(false);
    run_scoped_prefill(true);
    run_scoped_prefill(false);
    run_stepped_request(true);
    run_stepped_request(false);
    run_whole_restore(true, true);
    run_whole_restore(false, true);
    run_whole_restore(true, false);
    run_whole_restore(false, false);
    run_hooks(true, false);
    run_hooks(false, false);
    run_forward_prompts(true);
    run_forward_prompts(false);
    run_forward_prompts(true, true);
    run_forward_prompts(false, true);
    run_hooks(true, true);
    run_hooks(false, true);
#ifdef STRIX_TEST_LANE_HOME
    run_lane_home(true);
    run_lane_home(false);
    run_lane_files();
    run_pair_disk_root_fault_containment();
    run_resident_conversation(true);
    run_resident_conversation(false);
    run_lane_peer_refusal(true);
    run_lane_peer_refusal(false);
#endif
    for (const bool local_ops : {true, false}) {
        run_lane_budget(local_ops, 1U, 0U);     // no budget: rank 1 keeps what rank 0's home holds
        run_lane_budget(local_ops, 4U, 300U);   // uneven cut: two of rank 1's shares fit
        run_lane_budget(local_ops, 4U, 100U);   // not one share fits: every restore is declined, the pair runs on
        run_lane_budget(local_ops, 1U, 4096U);  // ample budget: nothing is given up
    }
    run_tamper();
    Pair wire;
    run_score_reads(wire.t0, wire.t1);
    run_verify_allocation_failure();
    run_verify_backend_failure();
    for (int entry = 0; entry < 3; ++entry) run_prefill_backend_failure(entry);
    run_decoder_pair_failure();
    run_exchange_abort_allocation_failure();
    run_callbackless_exchange_rejection();
    run_exchange_verify_failure();
    run_verify_publication_failure();
    run_follower_abort_allocation_failure();
#ifdef STRIX_TEST_REPLICA_TRANSPORTS
    run_real_transports();
#endif
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "replicated cohort tests: ok\n";
    return 0;
}
