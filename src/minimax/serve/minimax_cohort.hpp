#pragma once
// MiniMax served decode on the shared multi-request decoder (opt-in route, STRIX_MM_SERVE_COHORT=1 on both ranks).
//
// Adapter only: the scheduling is serve::CohortDecoder, the slot contract serve::FixedKvCohort and the pair
// replication serve::ReplicatedCohort (rank 0 schedules, rank 1 makes the same backend calls in the same order). This
// file binds the engine's calls to the FixedKvCohort decoder traits and assembles the two rank sides:
//  - prefill_slot_first: one request's WHOLE prompt in one Engine::prefill call (the prompt slice covers the context),
//    the first id is the prefill's greedy pick (the emits-first route, as the private lead's prefill units).
//  - decode_slots: ONE Engine::step of <= 8 rows {slot, token, frontier} for the lanes of a round.
//  - stage_slot_rows / commit_slot_rows: draft windows of several lanes in ONE Engine::step; the KV is positional,
//    so a commit only moves each slot's frontier by its kept rows and a discard leaves nothing to undo (rejected rows
//    are overwritten by the slot's next rows before any row reads them, as the private lead's `pos += accepted + 1`).
//  - sample_slot_row(s): the pair sampling of the step's rows (strix/serve/pair_sampling.hpp through the runner: the
//    follower sends its vocabulary slice, rank 0 decides). A collective call: ReplicaOptions::collective_reads.
//  - release_slot: the slot's frontier returns to 0.
// Collective engine calls (both ranks must make them): prefill, step (the forward's own exchanges) and sampling (slice
// exchange). Rank-local: frontier bookkeeping only (commit / release), so commits ride the next replica message.
//
// Native is the engine's call surface (the production binding wraps the runner; tests bind a host fake):
//   std::uint32_t slots() const;
//   std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0);
//   std::vector<std::uint32_t> step(std::span<const engine::Row> rows);
//   void sample_outputs(std::size_t rows, std::uint32_t mask, std::span<const serve::PairSamplingRow> choices,
//                       std::span<std::uint32_t> out);
// The link side (control_link) needs exchange_bytes(out, in, bytes) and abort(why) of the engine.
#include "strix/dist/exchange_transport.hpp"
#include "strix/minimax/prefill_types.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/pair_sampling.hpp"
#include "strix/serve/replicated_cohort.hpp"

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

template <class Native>
class Decoder {
public:
    Decoder(Native& native, bool sampling) : native_(native), sampling_(sampling) {}

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > native_.slots() || lanes > kStepRows)
            throw std::invalid_argument("minimax cohort: lanes must be 1 .. min(engine slots, 8)");
        frontier_.assign(lanes, 0U);
    }

    // The whole prompt in one engine prefill (the route's prompt slice covers the context); a continuation slice
    // would cut the engine's prefill chunks elsewhere than the private path does, so it is refused.
    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        if (!first) throw std::logic_error("minimax cohort: a prompt is read by ONE prefill call");
        if (tokens.empty()) throw std::invalid_argument("minimax cohort: empty prompt");
        resolve_stage();
        frontier_[slot] = 0U;
        const std::uint32_t next = native_.prefill(slot, tokens, 0U);
        frontier_[slot] = tokens.size();
        last_rows_ = 1U;  // the prefill's last row is the readable score row 0
        return next;
    }

    void decode_slots(const std::vector<std::uint32_t>& slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        if (slots.empty() || slots.size() > kStepRows || slots.size() != tokens.size() || top.size() != tokens.size())
            throw std::invalid_argument("minimax cohort: one decode row per lane, at most 8");
        resolve_stage();
        rows_.clear();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check_slot(slots[i]);
            for (std::size_t j = 0; j < i; ++j)
                if (slots[j] == slots[i]) throw std::logic_error("minimax cohort: a slot twice in one decode step");
            rows_.push_back({slots[i], tokens[i], frontier_[slots[i]]});
        }
        run(top);
        for (const auto slot : slots) ++frontier_[slot];
        last_rows_ = static_cast<std::uint32_t>(slots.size());
    }

    // The mixed pass: every lane's rows (its pending token, then its drafts) at consecutive positions in ONE step.
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        resolve_stage();
        rows_.clear();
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
        }
        if (at == 0U || at != tokens.size() || top.size() != tokens.size() || at > kStepRows)
            throw std::invalid_argument("minimax cohort: staged rows must match the tokens, at most 8");
        run(top);
        staged_.assign(lanes.begin(), lanes.end());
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
        for (std::size_t i = 0; i < lanes.size(); ++i) frontier_[lanes[i].slot] += keep[i];
        staged_.clear();
    }

    [[nodiscard]] std::uint32_t max_mixed_rows() const { return kStepRows; }
    [[nodiscard]] std::uint32_t max_slot_window() const { return kStepRows; }

    [[nodiscard]] bool samples_on_device() const { return sampling_; }
    [[nodiscard]] bool samples_in_round() const { return sampling_; }
    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) {
        strix::serve::CohortSample sample{row, &sampler, position, 0U};
        sample_slot_rows(std::span(&sample, 1));
        return sample.token;
    }
    // One pair sampling call over the last call's rows (the private path's per-step sample mask).
    void sample_slot_rows(std::span<strix::serve::CohortSample> samples) {
        if (!sampling_) throw std::logic_error("minimax cohort: sampling is not agreed on this pair");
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
    }

    [[nodiscard]] std::uint64_t frontier(std::uint32_t slot) const { return frontier_.at(slot); }

private:
    void check_slot(std::uint32_t slot) const {
        if (slot >= frontier_.size()) throw std::out_of_range("minimax cohort: slot outside the allocated lanes");
    }
    // FixedKvCohort resolves every staged pass (commit or discard) before other work; a stage left open is a bug.
    void resolve_stage() const {
        if (!staged_.empty()) throw std::logic_error("minimax cohort: engine work while a staged pass is unresolved");
    }
    void run(std::span<std::uint32_t> top) {
        const auto next = native_.step(std::span<const engine::Row>(rows_));
        if (next.size() != rows_.size()) throw std::runtime_error("minimax cohort: step returned a wrong row count");
        for (std::size_t i = 0; i < next.size(); ++i) top[i] = next[i];
    }

    Native& native_;
    bool sampling_ = false;
    std::vector<std::uint64_t> frontier_;          // committed positions per slot
    std::vector<engine::Row> rows_;                // the rows of the current engine step
    std::vector<strix::serve::SlotRows> staged_;   // the unresolved staged pass (empty = none)
    std::uint32_t last_rows_ = 0;                  // readable score rows of the last call (0 after a staged pass)
};

template <class Native>
using Backend = strix::serve::FixedKvCohort<Decoder<Native>>;

[[nodiscard]] inline std::uint32_t context_positions(std::uint64_t capacity) {
    if (capacity < 2U || capacity > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("minimax cohort: capacity outside 2 .. 2^32 - 1");
    return static_cast<std::uint32_t>(capacity);
}

// Both ranks build the same backend: the same lanes, rows per forward and positions.
template <class Native>
std::unique_ptr<Backend<Native>> make_backend(Native& native, std::uint64_t capacity, std::uint32_t lanes,
                                              bool sampling) {
    return std::make_unique<Backend<Native>>(std::make_unique<Decoder<Native>>(native, sampling),
                                             context_positions(capacity), kStepRows, lanes);
}

// The decoder's configuration for this route.
// windows = false on the pair: ReplicatedCohort runs every verify group as read (its frame carries no score-read flag)
// and FixedKvCohort refuses a window that reads scores, so drafts cannot be verified over the pair yet.
[[nodiscard]] inline strix::serve::CohortConfig config(std::uint64_t capacity, bool windows) {
    strix::serve::CohortConfig c;
    c.prompt_slice = context_positions(capacity);  // a prompt is ONE prefill call: the private path's prefill rows
    if (!windows) {
        c.context_draft = false;
        c.max_draft = 0U;
    }
    return c;
}

// commit / release are rank-local (frontiers); sampling is a pair exchange, so reads are calls on both ranks.
// One frame per Engine::exchange_bytes call (at most 64 KiB).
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
Lead<Native> make_lead(Native& native, Engine& engine, std::uint64_t capacity, std::uint32_t lanes, bool sampling) {
    Lead<Native> lead;
    lead.link = control_link(engine);
    lead.backend = make_backend(native, capacity, lanes, sampling);
    lead.replica = std::make_unique<strix::serve::ReplicatedCohort>(*lead.backend, *lead.link, replica_options());
    return lead;
}

// Rank 1: makes rank 0's backend calls on its own backend until rank 0 closes. Returns the messages handled.
template <class Native, class Engine>
std::uint64_t follow(Native& native, Engine& engine, std::uint64_t capacity, std::uint32_t lanes, bool sampling) {
    auto link = control_link(engine);
    auto backend = make_backend(native, capacity, lanes, sampling);
    return strix::serve::follow_cohort(*backend, *link, replica_options());
}

// Request admission of this route, as the private lead admits: named sessions stay on the default route; a prompt must
// leave a decode row in the context; sampling only when the pair agreed it. A request ends "context" where the private
// lead ends it (its last row at position capacity - 2).
[[nodiscard]] inline strix::serve::CohortSessionHooks session_hooks(std::uint64_t capacity, bool sampling,
                                                                    TokenSamplerOptions sampler_options,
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
    hooks.prepare = [capacity, sampler_options](const strix::serve::GenerationJob& job,
                                                strix::serve::CohortRequest& request) {
        request.sampler_options = sampler_options;
        request.context_tokens = static_cast<std::uint32_t>(capacity - job.prompt.size());
    };
    hooks.idle = std::move(idle);
    hooks.idle_interval = std::chrono::milliseconds(1000);  // the private lead's idle heartbeat
    return hooks;
}

}  // namespace strix::minimax::serve::cohort
