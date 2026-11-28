#pragma once
// MiniMax served decode on the shared multi-request decoder (opt-in route, STRIX_MM_SERVE_COHORT=1 on both ranks).
//
// Adapter only: the scheduling is serve::CohortDecoder, the slot contract serve::FixedKvCohort and the pair
// replication serve::ReplicatedCohort (rank 0 schedules, rank 1 makes the same backend calls in the same order). This
// file binds the engine's calls to the FixedKvCohort decoder traits and assembles the two rank sides:
//  - prefill_slot_first: one request's WHOLE prompt in one engine prefill (the prompt slice covers the context), the
//    first id is the prefill's greedy pick (the emits-first route, as the private lead's prefill units).
//  - decode_slots: ONE engine step of <= 8 rows {slot, token, frontier} for the lanes of a round.
//  - stage_slot_rows / commit_slot_rows: the draft windows of several lanes (the shared context drafts, the private
//    lead's prompt lookup, and the device drafter's) in ONE engine step; the KV is positional, so a commit only moves
//    each slot's frontier by its kept rows and a discard leaves nothing to undo (rejected rows are overwritten by the
//    slot's next rows before any row reads them, as the private lead's `pos += accepted + 1`).
//  - propose_slot: the DSpark device drafter's block from the lane's pending token (a two-rank forward: collective).
//    A lane holds a drafter context as the private lead keeps one: asked by the request (bind_slot trait word 0, rank 0's
//    admission prior, drafter_trait) and only while at most `drafter_inflight` lanes are live; an admission beyond that
//    retires every context for good. The engine's draft taps are on while a context lives (always with taps_always).
//    Each step appends the drafter context's kept rows (the runner's append mask), as the private lead's steps do.
//  - sample_slot_row(s): the pair sampling of the step's rows (strix/serve/pair_sampling.hpp through the runner: the
//    follower sends its vocabulary slice, rank 0 decides). A collective call: ReplicaOptions::collective_reads.
//  - release_slot: the slot's frontier returns to 0 and its drafter context is retired.
// Collective engine calls (both ranks must make them): prefill, step (the forward's own exchanges), draft (the
// drafter's candidate exchange) and sampling (slice exchange). Rank-local: frontiers, drafter-context and taps state,
// all derived from the replicated calls, so both ranks hold the same state; commits ride the next replica message.
//
// Native is the engine's call surface (the production binding wraps the runner; tests bind a host fake):
//   std::uint32_t slots() const;  bool drafter() const;  void set_taps(bool on);  void retire(std::uint32_t mask);
//   std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context);
//   std::vector<std::uint32_t> step(std::span<const engine::Row> rows, std::uint32_t append);
//   void draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
//              std::vector<double>& probability);
//   void sample_outputs(std::size_t rows, std::uint32_t mask, std::span<const serve::PairSamplingRow> choices,
//                       std::span<std::uint32_t> out);
// The link side (control_link) needs exchange_bytes(out, in, bytes) and abort(why) of the engine.
#include "minimax/dspark/minimax_auto.hpp"
#include "minimax/dspark/minimax_dspark.hpp"
#include "strix/dist/exchange_transport.hpp"
#include "strix/minimax/prefill_types.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/pair_sampling.hpp"
#include "strix/serve/replicated_cohort.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::minimax::serve::cohort {

inline constexpr std::uint32_t kStepRows = 8;  // Engine::step: at most 8 rows per call (one per slot plus drafts)

// Both ranks build the decoder with the same options (pair-agreed data: capacity, drafter mode and in-flight cap).
struct Options {
    std::uint64_t capacity = 0;          // positions per slot
    bool sampling = false;               // pair sampling agreed
    std::uint32_t drafter_inflight = 0;  // live lanes that may hold drafter contexts (0 = no device drafts)
    bool taps_always = false;            // DSpark mode on: the draft taps stay on
};

template <class Native>
class Decoder {
public:
    Decoder(Native& native, Options options) : native_(native), options_(options), taps_(options.taps_always) {}

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > native_.slots() || lanes > kStepRows)
            throw std::invalid_argument("minimax cohort: lanes must be 1 .. min(engine slots, 8)");
        frontier_.assign(lanes, 0U);
        pending_.assign(lanes, 0U);
        live_.assign(lanes, false);
        context_.assign(lanes, false);
        wants_.assign(lanes, false);
    }

    // Per-request words (both ranks): word 0 = the request asks for a drafter context (drafter_trait).
    void bind_slot(std::uint32_t slot, std::uint64_t /*request_id*/, std::span<const std::uint32_t> traits) {
        check_slot(slot);
        wants_[slot] = !traits.empty() && traits[0] != 0U;
    }

    // The whole prompt in one engine prefill (the route's prompt slice covers the context); a continuation slice
    // would cut the engine's prefill chunks elsewhere than the private path does, so it is refused.
    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        if (!first) throw std::logic_error("minimax cohort: a prompt is read by ONE prefill call");
        if (tokens.empty()) throw std::invalid_argument("minimax cohort: empty prompt");
        resolve_stage();
        if (context_[slot]) retire(1U << slot);  // a reused slot never inherits a context
        const auto others = static_cast<std::uint32_t>(std::count(live_.begin(), live_.end(), true)) -
                            (live_[slot] ? 1U : 0U);
        bool context = false;
        if (drafter_enabled()) {
            if (others + 1U > options_.drafter_inflight) {  // an admission beyond the cap retires every context
                std::uint32_t mask = 0;
                for (std::size_t s = 0; s < context_.size(); ++s)
                    if (context_[s]) mask |= 1U << s;
                if (mask != 0U) retire(mask);
            }
            context = wants_[slot] && others + 1U <= options_.drafter_inflight;
        }
        wants_[slot] = false;
        sync_taps(context);
        frontier_[slot] = 0U;
        const std::uint32_t next = native_.prefill(slot, tokens, 0U, context);
        frontier_[slot] = tokens.size();
        pending_[slot] = next;
        live_[slot] = true;
        context_[slot] = context;
        last_rows_ = 1U;  // the prefill's last row is the readable score row 0
        return next;
    }

    void decode_slots(const std::vector<std::uint32_t>& slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        if (slots.empty() || slots.size() > kStepRows || slots.size() != tokens.size() || top.size() != tokens.size())
            throw std::invalid_argument("minimax cohort: one decode row per lane, at most 8");
        resolve_stage();
        rows_.clear();
        std::uint32_t append = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check_slot(slots[i]);
            for (std::size_t j = 0; j < i; ++j)
                if (slots[j] == slots[i]) throw std::logic_error("minimax cohort: a slot twice in one decode step");
            rows_.push_back({slots[i], tokens[i], frontier_[slots[i]]});
            if (context_[slots[i]]) append |= 1U << slots[i];
        }
        run(top, append);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            ++frontier_[slots[i]];
            pending_[slots[i]] = top[i];
        }
        last_rows_ = static_cast<std::uint32_t>(slots.size());
    }

    // The mixed pass: every lane's rows (its pending token, then its drafts) at consecutive positions in ONE step.
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        resolve_stage();
        rows_.clear();
        std::uint32_t append = 0;
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& lane = lanes[i];
            check_slot(lane.slot);
            if (lane.rows == 0U) throw std::logic_error("minimax cohort: a staged lane holds at least one row");
            for (std::size_t j = 0; j < i; ++j)
                if (lanes[j].slot == lane.slot) throw std::logic_error("minimax cohort: a slot twice in one stage");
            for (std::uint32_t r = 0; r < lane.rows; ++r, ++at) {
                if (at >= tokens.size()) throw std::invalid_argument("minimax cohort: staged rows exceed the tokens");
                rows_.push_back({lane.slot, tokens[at], frontier_[lane.slot] + r});
            }
            if (context_[lane.slot]) append |= 1U << lane.slot;
        }
        if (at == 0U || at != tokens.size() || top.size() != tokens.size() || at > kStepRows)
            throw std::invalid_argument("minimax cohort: staged rows must match the tokens, at most 8");
        run(top, append);
        staged_.assign(lanes.begin(), lanes.end());
        staged_top_.assign(top.begin(), top.end());
        last_rows_ = 0U;  // a staged pass writes picks, not readable score rows
    }

    void commit_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> /*tokens*/,
                          std::span<const std::uint32_t> keep) {
        if (staged_.empty()) throw std::logic_error("minimax cohort: commit without a staged pass");
        if (lanes.size() != staged_.size() || keep.size() != lanes.size())
            throw std::logic_error("minimax cohort: commit lanes differ from the staged pass");
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (lanes[i].slot != staged_[i].slot || lanes[i].rows != staged_[i].rows || keep[i] > lanes[i].rows)
                throw std::logic_error("minimax cohort: commit lanes differ from the staged pass");
        }
        // Positional KV: the kept rows advance the frontier; rows past it are overwritten before they are read.
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto slot = lanes[i].slot;
            frontier_[slot] += keep[i];
            if (keep[i] != 0U) pending_[slot] = staged_top_[at + keep[i] - 1U];
            at += lanes[i].rows;
        }
        staged_.clear();
    }

    [[nodiscard]] std::uint32_t max_mixed_rows() const { return kStepRows; }
    [[nodiscard]] std::uint32_t max_slot_window() const { return kStepRows; }

    // The device drafter: a block from the lane's pending token at its frontier, for lanes holding a context. Asked by
    // the scheduler each round: true only while a context lives, so rounds without one send no proposal calls.
    [[nodiscard]] bool drafter_enabled() const { return options_.drafter_inflight != 0U && native_.drafter(); }
    [[nodiscard]] bool device_drafts() const {
        return drafter_enabled() && std::find(context_.begin(), context_.end(), true) != context_.end();
    }
    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(slot);
        tokens.clear();
        probability.clear();
        if (!context_[slot] || room == 0U || frontier_[slot] + dspark::block + 1U >= options_.capacity) return;
        resolve_stage();
        native_.draft(slot, pending_[slot], frontier_[slot], tokens, probability);
        if (tokens.size() > room) tokens.resize(room);
        if (probability.size() > tokens.size()) probability.resize(tokens.size());
    }

    [[nodiscard]] bool samples_on_device() const { return options_.sampling; }
    [[nodiscard]] bool samples_in_round() const { return options_.sampling; }
    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) {
        strix::serve::CohortSample sample{row, &sampler, position, 0U};
        sample_slot_rows(std::span(&sample, 1));
        return sample.token;
    }
    // One pair sampling call over the last call's rows (the private path's per-step sample mask).
    void sample_slot_rows(std::span<strix::serve::CohortSample> samples) {
        if (!options_.sampling) throw std::logic_error("minimax cohort: sampling is not agreed on this pair");
        std::array<strix::serve::PairSamplingRow, kStepRows> choices{};
        std::array<std::uint32_t, kStepRows> out{};
        std::uint32_t mask = 0;
        for (const auto& s : samples) {
            if (s.lane >= last_rows_ || s.sampler == nullptr || ((mask >> s.lane) & 1U) != 0U)
                throw std::logic_error("minimax cohort: a sampled row outside the last call's score rows");
            mask |= 1U << s.lane;
            choices[s.lane] = {s.sampler, s.position, {}};
        }
        if (mask == 0U) return;
        native_.sample_outputs(last_rows_, mask, std::span<const strix::serve::PairSamplingRow>(choices).first(last_rows_),
                               std::span(out).first(last_rows_));
        for (auto& s : samples) s.token = out[s.lane];
    }

    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        frontier_[slot] = 0U;
        live_[slot] = false;
        wants_[slot] = false;
        if (context_[slot]) {
            retire(1U << slot);
            sync_taps(false);
        }
    }

    [[nodiscard]] std::uint64_t frontier(std::uint32_t slot) const { return frontier_.at(slot); }
    [[nodiscard]] bool context(std::uint32_t slot) const { return context_.at(slot); }
    [[nodiscard]] bool taps() const noexcept { return taps_; }

private:
    void check_slot(std::uint32_t slot) const {
        if (slot >= frontier_.size()) throw std::out_of_range("minimax cohort: slot outside the allocated lanes");
    }
    // FixedKvCohort resolves every staged pass (commit or discard) before other work; a stage left open is a bug.
    void resolve_stage() const {
        if (!staged_.empty()) throw std::logic_error("minimax cohort: engine work while a staged pass is unresolved");
    }
    void retire(std::uint32_t mask) {
        native_.retire(mask);
        for (std::size_t s = 0; s < context_.size(); ++s)
            if ((mask >> s) & 1U) context_[s] = false;
    }
    // The draft taps follow the contexts (taps cost capture work in every call), between calls on both ranks.
    void sync_taps(bool opening) {
        const bool any = std::find(context_.begin(), context_.end(), true) != context_.end();
        const bool want = options_.taps_always || (drafter_enabled() && (opening || any));
        if (want == taps_) return;
        native_.set_taps(want);
        taps_ = want;
    }
    void run(std::span<std::uint32_t> top, std::uint32_t append) {
        const auto next = native_.step(std::span<const engine::Row>(rows_), append);
        if (next.size() != rows_.size()) throw std::runtime_error("minimax cohort: step returned a wrong row count");
        for (std::size_t i = 0; i < next.size(); ++i) top[i] = next[i];
    }

    Native& native_;
    Options options_;
    bool taps_ = false;
    std::vector<std::uint64_t> frontier_;          // committed positions per slot
    std::vector<std::uint32_t> pending_;           // the greedy pick at the frontier (the drafter's anchor)
    std::vector<bool> live_, context_, wants_;     // lane holds a request / a drafter context / asked for one
    std::vector<engine::Row> rows_;                // the rows of the current engine step
    std::vector<strix::serve::SlotRows> staged_;   // the unresolved staged pass (empty = none)
    std::vector<std::uint32_t> staged_top_;        // its picks, for the pending token of each kept prefix
    std::uint32_t last_rows_ = 0;                  // readable score rows of the last call (0 after a staged pass)
};

template <class Native>
using Backend = strix::serve::FixedKvCohort<Decoder<Native>>;

[[nodiscard]] inline std::uint32_t context_positions(std::uint64_t capacity) {
    if (capacity < 2U || capacity > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("minimax cohort: capacity outside 2 .. 2^32 - 1");
    return static_cast<std::uint32_t>(capacity);
}

// Both ranks build the same backend: the same lanes, rows per forward, positions and drafter options.
template <class Native>
std::unique_ptr<Backend<Native>> make_backend(Native& native, std::uint32_t lanes, Options options) {
    const auto positions = context_positions(options.capacity);
    return std::make_unique<Backend<Native>>(std::make_unique<Decoder<Native>>(native, options), positions, kStepRows,
                                             lanes);
}

// The decoder's configuration for this route: a prompt is ONE prefill call (the private path's prefill rows), and the
// lanes draft from their context (the private lead's prompt lookup) beside the device drafter's blocks. Prompt pacing:
// the private lead admits the next whole prompt without waiting for decode time (it reconsiders the next candidate at
// once), so a waiting prompt owes no decode time (prompt_share 0: one prompt call and one decode pass per step). The
// shared default share 1 would hold each admission until the decoders got as many ms as the previous prefill took.
// Burst admission: the private lead reads every prompt of a burst before its first decode step, so the burst's lanes
// decode together (same-turn pair trace: its 8-lane steps cost ~72 ms over the first ~30 tokens against ~113 ms for
// lanes one token apart; one prompt + one decode pass per step staggered the lanes, added thin passes and a staggered
// tail: C8 x0.92 of the lead).
// Draft windows while at most two lanes are live (same-turn pair arms, one binary, lookup on vs off): one lane decoded
// 95 tokens in 3.43 vs 4.13 s, two lanes 29.7 vs 29.2 tok/s, four lanes 37.7 vs 39.2 tok/s (a window step costs about
// two plain steps there); eight lanes leave no spare rows. The private lead opened no window at four lanes either.
[[nodiscard]] inline strix::serve::CohortConfig config(std::uint64_t capacity, bool windows = true) {
    strix::serve::CohortConfig c;
    c.prompt_slice = context_positions(capacity);
    c.prompt_share = 0.0;
    c.burst_admission = true;
    c.max_draft_by_live = {c.max_draft, c.max_draft, 0U};
    if (!windows) {
        c.context_draft = false;
        c.max_draft = 0U;
    }
    return c;
}

// commit / release are rank-local (frontiers, contexts); sampling and drafts are pair exchanges, so reads are calls on
// both ranks. One frame per Engine::exchange_bytes call (at most 64 KiB).
[[nodiscard]] inline strix::serve::ReplicaOptions replica_options() {
    strix::serve::ReplicaOptions o;
    o.local_ops = true;
    o.collective_reads = true;
    o.frame_words = 16384U;
    return o;
}

// The replica link over the engine's control channel (the private lead's Control channel), aborting through it.
template <class Engine>
std::unique_ptr<strix::dist::ExchangeTransport> control_link(Engine& engine) {
    return std::make_unique<strix::dist::ExchangeTransport>(
        [&engine](std::span<const std::byte> out, std::span<std::byte> in) {
            engine.exchange_bytes(out.data(), in.data(), out.size());
        },
        "minimax-control", [&engine](const std::string& why) { engine.abort(why); });
}

// Rank 0: the replicated backend the CohortSession drives. Members are destroyed replica first, then the backend,
// then the link; close() before destruction ends rank 1's follow().
template <class Native>
struct Lead {
    std::unique_ptr<strix::dist::ExchangeTransport> link;
    std::unique_ptr<Backend<Native>> backend;
    std::unique_ptr<strix::serve::ReplicatedCohort> replica;
    void close() noexcept {
        try {
            if (replica) replica->close();
        } catch (...) {  // the peer is gone: its own abort ends it
        }
    }
};

template <class Native, class Engine>
Lead<Native> make_lead(Native& native, Engine& engine, std::uint32_t lanes, Options options) {
    Lead<Native> lead;
    lead.link = control_link(engine);
    lead.backend = make_backend(native, lanes, options);
    lead.replica = std::make_unique<strix::serve::ReplicatedCohort>(*lead.backend, *lead.link, replica_options());
    return lead;
}

// Rank 1: makes rank 0's backend calls on its own backend until rank 0 closes. Returns the messages handled.
template <class Native, class Engine>
std::uint64_t follow(Native& native, Engine& engine, std::uint32_t lanes, Options options) {
    auto link = control_link(engine);
    auto backend = make_backend(native, lanes, options);
    return strix::serve::follow_cohort(*backend, *link, replica_options());
}

// Rank 0's drafter admission prior, as the private lead's (minimax_lead.hpp admit): mode on asks for a context for every
// greedy one-chunk prompt with room for the block; auto asks only where the frozen structural prior (dspark::AutoRequest)
// promotes the prompt. The concurrency part (in-flight cap, retire on a later admission) is the decoder's, from the
// replicated calls. prompt_text decodes the prompt for the structural features (empty = no features).
struct DrafterPolicy {
    dspark::Mode mode = dspark::Mode::off;
    dspark::Prior prior = dspark::Prior::structural_v1;
    bool assets = false;          // a drafter is loaded (both ranks)
    std::uint32_t inflight = 0;   // Options::drafter_inflight
    std::uint64_t max_rows = 0;   // the engine's prefill chunk: longer prompts keep the grouped prefill (no taps)
    std::function<std::string(const std::vector<std::uint32_t>&)> prompt_text;
};

[[nodiscard]] inline bool drafter_trait(const DrafterPolicy& p, const strix::serve::GenerationJob& job,
                                        std::uint64_t capacity) {
    if (!p.assets || p.mode == dspark::Mode::off || p.inflight == 0U || job.sampling.temperature != 0.0) return false;
    const std::uint64_t prompt = job.prompt.size();
    const bool room = prompt + dspark::block + 1U < capacity;
    if (p.mode == dspark::Mode::on) return prompt <= p.max_rows && room;
    dspark::Features structure;
    if (p.prior == dspark::Prior::structural_v1 && prompt <= p.max_rows && prompt < dspark::long_prompt_tokens &&
        p.prompt_text)
        structure = dspark::features(p.prompt_text(job.prompt));
    dspark::AutoRequest request;
    request.admit({p.mode, p.assets, 0U, false, prompt, p.max_rows, job.max_tokens, room, p.prior, structure});
    return request.state == dspark::AutoRequest::State::active;
}

// Request admission of this route, as the private lead admits: named sessions stay on the default route; a prompt must
// leave a decode row in the context; sampling only when the pair agreed it. A request ends "context" where the private
// lead ends it (its last row at position capacity - 2). The request's words carry rank 0's drafter prior (bind_slot).
[[nodiscard]] inline strix::serve::CohortSessionHooks session_hooks(std::uint64_t capacity, bool sampling,
                                                                    TokenSamplerOptions sampler_options,
                                                                    DrafterPolicy drafter,
                                                                    std::function<void()> idle) {
    strix::serve::CohortSessionHooks hooks;
    hooks.validate = [capacity, sampling](const strix::serve::GenerationJob& job) {
        if (!job.session.empty() || !job.session_id.empty())
            throw std::invalid_argument("MiniMax cohort route: named sessions are served by the default route");
        if (job.copy_rows != 0U || job.window_rows != 0U)
            throw std::invalid_argument("MiniMax cohort route: copy_rows / window_rows are not supported");
        if (job.prompt.empty() || job.prompt.size() + 1U >= capacity)
            throw std::invalid_argument("prompt of " + std::to_string(job.prompt.size()) +
                                        " tokens does not fit the context (" + std::to_string(capacity) + ")");
        if (job.sampling.temperature != 0.0 && !sampling)
            throw std::invalid_argument("temperature: sampling is unavailable");
    };
    hooks.prepare = [capacity, sampler_options, drafter = std::move(drafter)](const strix::serve::GenerationJob& job,
                                                                             strix::serve::CohortRequest& request) {
        request.sampler_options = sampler_options;
        request.context_tokens = static_cast<std::uint32_t>(capacity - job.prompt.size());
        request.traits = {drafter_trait(drafter, job, capacity) ? 1U : 0U};
    };
    hooks.idle = std::move(idle);
    hooks.idle_interval = std::chrono::milliseconds(1000);  // the private lead's idle heartbeat
    return hooks;
}

}  // namespace strix::minimax::serve::cohort
