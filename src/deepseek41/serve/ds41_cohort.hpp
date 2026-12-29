#pragma once
// DeepSeek V4.1 served through the shared multi-request decoder: the FixedKvCohort decoder of the DeepSeek batch engine.
//
// Host-only template over the engine operations `Ops` (apps/deepseek41_serve_main.cpp on the device, a fake engine in the
// CPU test). No scheduling lives here: the shared CohortDecoder plans the steps, the draft rows and the prompt pieces;
// this adapter only turns its calls into the engine's calls:
//  - decode_slots (one row per lane) = ONE Ops::step over the lanes' rows (BatchForward::step: every row's bits are
//    those of its request alone, so the row order is free).
//  - stage_slot_rows / commit_slot_rows (the mixed pass) = ONE Ops::step of every lane's window (a segment of
//    consecutive rows per slot), then Ops::commit(slot, keep) for each window that dropped rows (BatchForward::commit
//    rolls back the dropped rows of the slot's segment of the last step). A discarded window (keep 0: its lane failed or
//    was released) leaves the slot unusable until its next prompt resets it: BatchForward keeps at least one row.
//  - prefill_slot_first = Ops::prefill of the piece after the slot's state (the device prefill continues the exported
//    state at a nonzero position), returning the greedy id of the piece's last row.
//  - prefill_group_first (grouped whole short prompts, CohortConfig::prompt_group) = ONE Ops::prefill_group pass over
//    fresh slots (DevicePrefill::run_group: each member's state and first id are those of its solo prefill), within
//    the capacity both ranks agreed (CohortDecoderConfig::group; members < 2 = no grouping).
//  - slot state (the shared KV home, CohortLaneStore) = Ops::capture (the slot's whole attention state at its position:
//    rings, compressor carries, caches, Engram history) and Ops::restore (installed into a fresh slot whole or not at
//    all). A capture is defined only at the slot's position (the compressor carries cannot be cut earlier), which is
//    what the home asks (rows = the lane's committed rows). A speculative verification window has no prefill
//    equality proof. Retain the completed prompt separately and never promote those reply rows to a prompt.
// Every engine call is collective on the pair (both ranks make it): rank 1 runs the same adapter behind follow_cohort
// with ReplicaOptions{local_ops = true (commit and release touch only rank-local state: positions and slot room)}.
#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_driver.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/session/kv.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/cost/acceptance_calibration.hpp"
#include "strix/deepseek41/dspark/ds41_sampled.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/spec/lookup/cohort_copy15_policy.hpp"
#include "strix/spec/verify/pair_round.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::deepseek41::serve {

using ::strix::serve::FixedKvCohort;
using ::strix::serve::PromptPieceRule;
using ::strix::serve::SlotRows;
namespace dspark = ::strix::ds41::dspark;

// One step row (BatchRow's fields): the slot and the token the row reads.
struct CohortRow {
    std::uint32_t slot = 0;
    std::uint32_t token = 0;
};

struct CohortDecoderConfig {
    std::uint32_t slots = 0;        // engine slots (the cohort's lanes)
    std::uint32_t capacity = 0;     // positions of one slot (--context)
    std::uint32_t row_limit = 0;    // physical rows of one step over every lane (BatchForward::row_limit)
    std::uint32_t window_rows = 0;  // rows of one lane's segment (BatchForward::max_rows: a verify window)
    std::uint32_t max_draft = 0;    // drafts of one window (<= window_rows - 1); 0 = plain rows only
    // Grouped whole prompts: the pair's agreed device prefill group capacity and policy (members < 2 = solo prompts).
    ::strix::serve::PrefillGroupCapacity group{0U};
    ::strix::serve::PrefillGroupPolicy group_policy{};
    // Prefix sharing inside a burst (CohortConfig::burst_prefix_rows): the boundary alignment of a shared prompt
    // prefix (the prefix cache block of the private lead, --prefix-block; a multiple of window_rows, so the device
    // prefill continues the restored state at a window boundary); 0 = off (no KV home).
    std::uint32_t prefix_block = 0;
    // Bounded prompt pieces beside decoding lanes (strix/serve/stepped_prompt.hpp): rows of one piece, the device
    // prefill's default piece (each piece steps the whole prompt's task by its own units); 0 = whole prompts. Set only
    // for Ops that step (prefill_begin / prefill_advance / prefill_cancel).
    std::uint32_t prompt_piece_rows = 0;
    std::uint32_t draft_ranks = 0;  // 0 = lookup only, 1 = rank 0, 2 = each slot's owner
    bool coop_draft = false;        // world=2 cooperative EP2 DSpark: both ranks draft all lanes in lockstep
    std::uint32_t rank = 0;
    std::uint32_t draft_live = 0;  // 0 = limited only by the row budget
    bool context_draft = true;
    bool price_mixed_rows = false;
    bool dynamic_draft_gate = false;
    bool local_slot_proposal_rounds = false;
    bool keep_draft_probes = false;
    ::strix::serve::DecodeRoute decode_route = ::strix::serve::DecodeRoute::cohort;
    std::uint32_t native_fixed_rows = 0;
    bool native_calibration = true;
    spec::ExpertWindow expert_window{};
    std::function<spec::ExpertWindow()> native_price{};
    // Batched device sampling (samples_in_round / sample_slot_window below). Both ranks set it alike: the pair makes
    // the same collective calls. Off = one call per sampled row.
    bool sample_batch = false;
};

// A regular DS41 pair owns complementary expert and head slices. Neither
// --pair-mode replica (two local ranks per worker) nor extra slots proves
// that either one of these ranks can continue independently.
[[nodiscard]] inline ::strix::serve::ReplicaOptions ds41_cohort_replica(
    const CohortDecoderConfig& cfg, std::uint64_t cache_bytes, dist::Transport& link, std::string_view execution,
    std::optional<::strix::serve::CohortReplicaOwner> owner = std::nullopt) {
    ::strix::serve::ReplicaOptions options;
    options.lane_state_budget_bytes = cache_bytes;
    options.collective_reads = true;  // split head and split-owner proposals
    options.local_proposals = cfg.draft_ranks != 2U && !cfg.coop_draft;
    options.local_slot_proposal_rounds = cfg.coop_draft ? false : cfg.local_slot_proposal_rounds;
    options.collective_window_samples = cfg.sample_batch;  // a window's rows in one collective call
    if (owner) {
        const bool drafting = cfg.draft_ranks != 0U || (cfg.context_draft && cfg.max_draft != 0U);
        ::strix::serve::bind_cohort_ownership(options, link, std::move(*owner), cfg.rank,
                                              std::min(cfg.slots, cfg.row_limit), drafting, execution);
    }
    return options;
}

template <class Ops>
class Ds41CohortDecoder {
public:
    static constexpr bool stage_whole_round = requires(Ops& ops, TokenSampler& sampler) {
        ops.sample(0U, sampler, 0U);
    };

    [[nodiscard]] bool samples_on_device() const noexcept { return stage_whole_round; }
    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position)
        requires(stage_whole_round) {
        return ops_.sample(row, sampler, position);
    }

    static constexpr bool reads_logits = requires(Ops& ops, std::span<float> out) {
        { ops.logits.width() } -> std::convertible_to<std::uint32_t>;
        ops.logits.read(0U, out);
        ops.logits.read_window(0U, out);
    };
    [[nodiscard]] bool final_logits_supported() const noexcept { return reads_logits; }
    [[nodiscard]] std::uint32_t logit_width() const requires(reads_logits) { return ops_.logits.width(); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) requires(reads_logits) {
        ops_.logits.read(row, out);
    }
    void read_slot_window_logits(std::uint32_t slot, std::uint32_t offset, std::span<float> out) requires(reads_logits) {
        ops_.logits.read_window(window_row(slot, offset), out);
    }

    static constexpr bool stage_window_scores = requires(Ops& ops, TokenSampler& sampler) {
        ops.sample_window_row(0U, sampler, 0U);
    };

    [[nodiscard]] bool mixed_slot_scores_supported() const noexcept { return stage_window_scores; }
    std::uint32_t sample_slot_window_row(std::uint32_t slot, std::uint32_t offset,
                                        TokenSampler& sampler, std::uint64_t position)
        requires(stage_window_scores) {
        const auto at = window_row(slot, offset);
        const auto token = ops_.sample_window_row(at, sampler, position);
        if (device_drafts()) staged_top_[at] = token;
        return token;
    }

    // Batched device sampling (CohortDecoderConfig::sample_batch, ds41_cohort_samples.hpp): the round's one-row lanes
    // in ONE Ops::sample_rows call (ids, draws and counts as sample_slot_row per entry) and one lane's window in ONE
    // Ops::sample_window_rows call (the ids sample_slot_window_row would return row by row, uncounted: the shared
    // decoder keeps the coupled prefix and counts the rows it uses). Off: the row-by-row calls above.
    static constexpr bool batch_samples = stage_whole_round &&
        requires(Ops& ops, std::span<::strix::serve::CohortSample> rows, TokenSampler& sampler, std::span<std::uint32_t> picks) {
            ops.sample_rows(rows);
            ops.sample_window_rows(0U, sampler, std::uint64_t{0}, picks);
        };
    [[nodiscard]] bool samples_in_round() const noexcept requires(batch_samples) { return cfg_.sample_batch; }
    void sample_slot_rows(std::span<::strix::serve::CohortSample> rows) requires(batch_samples) { ops_.sample_rows(rows); }
    [[nodiscard]] bool samples_slot_windows() const noexcept requires(batch_samples && stage_window_scores) {
        return cfg_.sample_batch;
    }
    bool sample_slot_window(std::uint32_t slot, TokenSampler& sampler, std::uint64_t first, std::span<std::uint32_t> picks)
        requires(batch_samples && stage_window_scores) {
        if (!cfg_.sample_batch || picks.empty()) return false;
        const auto at = window_row(slot, 0U);
        (void)window_row(slot, static_cast<std::uint32_t>(picks.size() - 1U));  // the whole window is this slot's
        ops_.sample_window_rows(at, sampler, first, picks);
        // As sample_slot_window_row records each decided row. Rows past the kept prefix hold ids the caller drops:
        // commit_slot_rows reads the last kept row only.
        if (device_drafts()) std::copy(picks.begin(), picks.end(), staged_top_.begin() + at);
        return true;
    }

    Ds41CohortDecoder(Ops& ops, CohortDecoderConfig config) : ops_(ops), cfg_(config) {
        if (cfg_.slots == 0U || cfg_.capacity == 0U || cfg_.window_rows == 0U || cfg_.row_limit < cfg_.window_rows)
            throw std::invalid_argument("DeepSeek cohort decoder: positive slots, capacity and window rows");
        if (cfg_.max_draft + 1U > cfg_.window_rows)
            throw std::invalid_argument("DeepSeek cohort decoder: max_draft + 1 exceeds the window rows");
        if (cfg_.rank > 1U || cfg_.draft_ranks > 2U || (cfg_.draft_ranks != 0U && !kModelDraft))
            throw std::invalid_argument("DeepSeek cohort decoder: invalid DSpark binding");
        pos_.assign(cfg_.slots, 0U);
        if (cfg_.draft_ranks != 0U) {
            pending_.resize(cfg_.slots);
            proposals_.resize(cfg_.slots);
            staged_top_.reserve(cfg_.row_limit);
        }
        usable_.assign(cfg_.slots, false);
        prompt_only_.assign(cfg_.slots, false);
        stepped_rows_.assign(cfg_.slots, 0U);
    }

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > cfg_.slots) throw std::invalid_argument("DeepSeek cohort decoder: lanes exceed the slots");
    }

    void bind_slot(std::uint32_t slot, std::uint64_t, std::span<const std::uint32_t> traits)
        requires requires(Ops& ops) { ops.bind_slot(slot, traits); }
    {
        check_slot(slot);
        ops_.bind_slot(slot, traits);
    }

    // ---- prompts
    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        if (tokens.empty()) throw std::invalid_argument("DeepSeek cohort decoder: empty prompt piece");
        if (first) {
            ops_.reserve(slot);  // a fresh request with room for the context
            pos_[slot] = 0U;
            usable_[slot] = true;
        }
        require_usable(slot);
        const std::uint64_t end = std::uint64_t{pos_[slot]} + tokens.size();
        if (end >= cfg_.capacity) throw std::invalid_argument("DeepSeek cohort decoder: prompt exceeds the slot capacity");
        const std::uint32_t next = ops_.prefill(slot, tokens, pos_[slot]);
        pos_[slot] = static_cast<std::uint32_t>(end);
        if (first) prompt_only_[slot] = true;
        if (device_drafts()) pending_[slot] = next;
        return next;
    }
    // Stepped prompts (strix/serve/stepped_prompt.hpp): the device prefill task of the whole prompt in a fresh slot, run
    // by its own units as pieces arrive (the same units as prefill_slot_first's run); the slot holds the state when the
    // task ends.
    void prefill_slot_begin(std::uint32_t slot, std::span<const std::uint32_t> prompt)
        requires requires(Ops& o, std::uint32_t s, std::span<const std::uint32_t> p) { o.prefill_begin(s, p); }
    {
        check_slot(slot);
        if (prompt.empty()) throw std::invalid_argument("DeepSeek cohort decoder: empty prompt piece");
        if (prompt.size() >= cfg_.capacity) throw std::invalid_argument("DeepSeek cohort decoder: prompt exceeds the slot capacity");
        ops_.reserve(slot);
        pos_[slot] = 0U;
        usable_[slot] = true;
        ops_.prefill_begin(slot, prompt);
        stepped_rows_[slot] = static_cast<std::uint32_t>(prompt.size());
    }
    bool prefill_slot_advance(std::uint32_t slot, std::uint64_t rows, std::uint32_t& next)
        requires requires(Ops& o, std::uint32_t s, std::uint32_t& n) { { o.prefill_advance(s, std::uint64_t{}, n) } -> std::convertible_to<bool>; }
    {
        check_slot(slot);
        if (!ops_.prefill_advance(slot, rows, next)) return false;
        pos_[slot] = stepped_rows_[slot];
        prompt_only_[slot] = true;
        if (device_drafts()) pending_[slot] = next;
        return true;
    }
    void prefill_slot_cancel(std::uint32_t slot)
        requires requires(Ops& o, std::uint32_t s) { o.prefill_cancel(s); }
    {
        check_slot(slot);
        ops_.prefill_cancel(slot);
        usable_[slot] = false;  // the slot's state is partial until its next prompt resets it
    }

    // Grouped whole prompts (fresh slots): ONE device pass; each member's state and first id equal its solo prefill.
    [[nodiscard]] ::strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        return cfg_.group.with_opt_in_burst(cfg_.group.rows);
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const { return ops_.route_class(rows); }
    void prefill_group_first(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> firsts) {
        if (slots.empty() || prompts.size() != slots.size() || firsts.size() != slots.size())
            throw std::invalid_argument("DeepSeek cohort decoder: one prompt and one first id per group member");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check_slot(slots[i]);
            if (prompts[i].empty() || prompts[i].size() >= cfg_.capacity)
                throw std::invalid_argument("DeepSeek cohort decoder: a group member's prompt is empty or exceeds the slot");
            for (std::size_t j = 0; j < i; ++j)
                if (slots[j] == slots[i]) throw std::invalid_argument("DeepSeek cohort decoder: two group members on one slot");
        }
        for (const auto slot : slots) {
            ops_.reserve(slot);
            pos_[slot] = 0U;
            usable_[slot] = true;
        }
        try {
            if (slots.size() == 1U) firsts[0] = ops_.prefill(slots[0], prompts[0], 0U);
            else ops_.prefill_group(slots, prompts, firsts);
        } catch (...) {
            for (const auto slot : slots) usable_[slot] = false;
            throw;
        }
        for (std::size_t i = 0; i < slots.size(); ++i) {
            pos_[slots[i]] = static_cast<std::uint32_t>(prompts[i].size());
            prompt_only_[slots[i]] = true;
            if (device_drafts()) pending_[slots[i]] = firsts[i];
        }
    }

    // One call reads the whole piece the decoder hands (the device prefill plans its own pieces inside the call).
    [[nodiscard]] PromptPieceRule prefill_piece_rule() const { return PromptPieceRule{0U, 0U}; }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const { return rows; }

    void with_decode_overlap(::strix::serve::DecodeOverlap& overlap, const std::function<void()>& forward)
        requires requires(Ops& ops) { ops.with_decode_overlap(overlap, forward); }
    {
        ops_.with_decode_overlap(overlap, forward);
    }

    // ---- one row per lane
    void decode_slots(const std::vector<std::uint32_t>& window, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        ::strix::serve::check_slot_decode(kWho, window, tokens.size(), top.size(), limits());
        rows_.clear();
        for (std::size_t k = 0; k < window.size(); ++k) {
            require_usable(window[k]);
            if (std::uint64_t{pos_[window[k]]} + 1U >= cfg_.capacity)
                throw std::invalid_argument("DeepSeek cohort decoder: a decode row past the slot capacity");
            rows_.push_back({window[k], tokens[k]});
        }
        const auto ids = ops_.step(std::span<const CohortRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("DeepSeek cohort decoder: step returned a wrong row count");
        for (std::size_t k = 0; k < rows_.size(); ++k) {
            top[k] = ids[k];
            keep_rows(rows_[k].slot, static_cast<std::uint32_t>(k), 1U, top[k]);
            ++pos_[rows_[k].slot];
            prompt_only_[rows_[k].slot] = false;
        }
    }

    // ---- verify windows (the mixed pass): every lane's window in ONE step
    [[nodiscard]] std::uint32_t max_slot_window() const { return cfg_.max_draft + 1U; }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return cfg_.row_limit; }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, bool /*reads_scores*/ = false) {
        if (staged_) throw std::logic_error("DeepSeek cohort decoder: a staged pass is still open");
        ::strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(), limits());
        rows_.clear();
        for (const auto& lane : lanes) {
            require_usable(lane.slot);
            if (std::uint64_t{pos_[lane.slot]} + lane.rows >= cfg_.capacity)
                throw std::invalid_argument("DeepSeek cohort decoder: a window past the slot capacity");
            for (std::uint32_t j = 0; j < lane.rows; ++j) rows_.push_back({lane.slot, tokens[rows_.size()]});
        }
        const auto ids = ops_.step(std::span<const CohortRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("DeepSeek cohort decoder: step returned a wrong row count");
        std::copy(ids.begin(), ids.end(), top.begin());
        if (device_drafts()) staged_top_.assign(ids.begin(), ids.end());
        staged_ = true;
    }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> /*tokens*/,
                          std::span<const std::uint32_t> keep) {
        if (!staged_) throw std::logic_error("DeepSeek cohort decoder: commit without a staged pass");
        staged_ = false;  // resolved whatever happens below: the engine holds no second checkpoint
        ::strix::serve::check_slot_keeps(kWho, lanes, keep);
        std::uint32_t first = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto at = first;
            first += lanes[i].rows;
            const auto slot = lanes[i].slot;
            if (keep[i] == 0U) {  // discarded: no rollback to zero rows exists; the slot waits for its next prompt
                usable_[slot] = false;
                continue;
            }
            if (keep[i] < lanes[i].rows) ops_.commit(slot, keep[i]);
            if (device_drafts()) keep_rows(slot, at, keep[i], staged_top_[at + keep[i] - 1U]);
            pos_[slot] += keep[i];
            prompt_only_[slot] = false;
        }
    }

    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        ops_.release(slot);
        usable_[slot] = false;
        pos_[slot] = 0U;
    }

    // CohortDecoder owns selection, room, row prices, acceptance and stop handling.
    // A scheduled proposal includes the authoritative anchor, including a sampled first token after prefill.
    [[nodiscard]] bool device_drafts() const { return cfg_.draft_ranks != 0U; }
    [[nodiscard]] bool proposes_in_round() const { return device_drafts(); }
    [[nodiscard]] bool propose_slot_local(std::uint32_t, std::uint32_t) const { return true; }

    void propose_slots(std::span<const ::strix::serve::CohortProposal> lanes) {
        if constexpr (kModelDraft) {
            if (!device_drafts()) return;
            constexpr auto batch = static_cast<std::size_t>(model_data::deepseek_v4_1_flash::drafter::policy::forward_rows);
            constexpr auto words_per_lane = 2U * dspark::block_size;
            using Wire = std::array<std::uint32_t, words_per_lane>;
            for (auto& proposal : proposals_) proposal.count = 0U;
            const auto encode = [](const spec::pair_round::SlotDraft& lane, const dspark::Draft& result) {
                Wire words{};
                for (std::size_t i = 0; i < lane.room; ++i) {
                    words[i] = result.tokens[i + 1U];
                    words[dspark::block_size + i] = std::bit_cast<std::uint32_t>(result.confidence[i]);
                }
                return words;
            };
            const auto draft = [this, &encode](std::span<const spec::pair_round::SlotDraft> local, std::span<Wire> out) {
                if constexpr (requires { ops_.draft_batch(local); }) {
                    const auto proposals = ops_.draft_batch(local);
                    for (std::size_t i = 0; i < local.size(); ++i) out[i] = encode(local[i], proposals[i]);
                } else {
                    for (std::size_t i = 0; i < local.size(); ++i) {
                        const auto& lane = local[i];
                        out[i] = encode(lane, ops_.draft(lane.slot, lane.anchor, lane.position, lane.room));
                    }
                }
            };
            const bool lead_only = cfg_.rank == 0U && cfg_.local_slot_proposal_rounds &&
                                   ::strix::serve::lead_owns_proposal_round(lanes);
            std::array<spec::pair_round::SlotDraft, batch> inputs{};
            std::array<Wire, batch> results{};
            for (std::size_t offset = 0U; offset < lanes.size(); offset += batch) {
                const auto chunk = lanes.subspan(offset, std::min(batch, lanes.size() - offset));
                for (std::size_t i = 0; i < chunk.size(); ++i) {
                    const auto& lane = chunk[i];
                    check_slot(lane.lane);
                    require_usable(lane.lane);
                    if (lane.position != 0U && lane.position != pos_[lane.lane])
                        throw std::logic_error("DeepSeek cohort decoder: DSpark frontier is out of step");
                    const auto anchor = lane.position == 0U ? pending_[lane.lane] : lane.pending;
                    inputs[i] = {lane.lane, anchor, pos_[lane.lane], std::min(lane.room, dspark::block_size)};
                }
                if (cfg_.draft_ranks == 2U && !cfg_.coop_draft && !lead_only) {
                    spec::pair_round::draft_from_slot_owners<words_per_lane, batch>(
                        cfg_.rank, std::span(inputs).first(chunk.size()), std::span<Wire>(results).first(chunk.size()),
                        draft, [this](auto out, auto in) { ops_.exchange_drafts(out, in); });
                } else {
                    draft(std::span(inputs).first(chunk.size()), std::span<Wire>(results).first(chunk.size()));
                }
                for (std::size_t i = 0; i < chunk.size(); ++i) {
                    auto& proposal = proposals_[chunk[i].lane];
                    proposal.words = results[i];
                    proposal.count = inputs[i].room;
                }
            }
        }
    }

    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) const {
        tokens.clear();
        probability.clear();
        if (!device_drafts()) return;
        const auto& proposal = proposals_.at(slot);
        const auto count = std::min(room, proposal.count);
        tokens.assign(proposal.words.begin(), proposal.words.begin() + count);
        for (std::size_t i = 0; i < count; ++i)
            probability.push_back(dspark::sigmoid(std::bit_cast<float>(proposal.words[dspark::block_size + i])));
    }

    // ---- slot state (the shared KV home)
    [[nodiscard]] bool slot_state_supported() const { return true; }
    [[nodiscard]] bool decode_rows_reusable() const { return !device_drafts() && cfg_.max_draft == 0U; }
    [[nodiscard]] session::RankState capture_slot_state(std::uint32_t slot, std::uint64_t rows,
                                                        ::strix::serve::CohortBackend::LaneStatePurpose purpose) {
        check_slot(slot);
        require_usable(slot);
        if (rows != pos_[slot])
            throw std::invalid_argument("DeepSeek cohort decoder: a slot state is captured at the slot's position only");
        const bool compatible = decode_rows_reusable() || prompt_only_[slot];
        if (purpose == ::strix::serve::CohortBackend::LaneStatePurpose::prompt && !compatible)
            throw std::invalid_argument("DeepSeek cohort decoder: verification state cannot be a prompt checkpoint");
        auto state = ops_.capture(slot);
        if (!state.owner) throw std::runtime_error("DeepSeek cohort decoder: the engine captured no state");
        const auto bytes = state.bytes + sizeof(SlotImage);
        return {std::make_shared<const SlotImage>(SlotImage{std::move(state), compatible}), bytes};
    }
    [[nodiscard]] bool restore_slot_state(std::uint32_t slot, const session::RankState& state, std::uint64_t rows) {
        check_slot(slot);
        if (!state.owner || !rows || rows >= cfg_.capacity - 1U) return false;
        const auto& image = *static_cast<const SlotImage*>(state.owner.get());
        if (!image.prompt_compatible) return false;
        ops_.reserve(slot);
        pos_[slot] = 0U;
        usable_[slot] = true;
        bool ok = false;
        try {
            ok = ops_.restore(slot, image.state, rows);
        } catch (...) {
            usable_[slot] = false;  // unusable until release (the CohortBackend::restore_lane contract)
            throw;
        }
        if (ok) pos_[slot] = static_cast<std::uint32_t>(rows);
        prompt_only_[slot] = true;  // the home installs prompt checkpoints, or starts a cold prompt
        return ok;  // refused: the slot is fresh (reserved, position 0), the request prefills cold
    }

    // Direct slot fork (FixedKvCohort::fork_slot / fork_lane_from):
    // Opt-in STRIX_DS41_GPU_FORK_SLOT=1 uses Ops::fork_slot (GPU D2D copy_slot) when Ops offers it, avoiding the
    // D2H/H2D export_state+import_state round-trip; default (0) preserves exact capture_slot_state+restore_slot_state.
    [[nodiscard]] bool supports_fork_slot() const { return slot_state_supported(); }
    [[nodiscard]] bool fork_slot(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) {
        if (src == dst || src >= cfg_.slots || dst >= cfg_.slots) return false;
        if (staged_ || rows == 0U || rows >= cfg_.capacity - 1U) return false;
        if (!usable_[src] || pos_[src] != rows) return false;
        if (!(decode_rows_reusable() || prompt_only_[src])) return false;
        if constexpr (kOpsForks) {
            if (::strix::envcfg::strict_flag("STRIX_DS41_GPU_FORK_SLOT", false)) {
                ops_.reserve(dst);
                pos_[dst] = 0U;
                usable_[dst] = true;
                bool ok = false;
                try {
                    ok = ops_.fork_slot(src, dst, rows);
                } catch (...) {
                    usable_[dst] = false;
                    throw;
                }
                if (ok) pos_[dst] = static_cast<std::uint32_t>(rows);
                prompt_only_[dst] = true;
                return ok;
            }
        }
        session::RankState state;
        try {
            state = capture_slot_state(src, rows, ::strix::serve::CohortBackend::LaneStatePurpose::prompt);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const ::strix::DeviceAllocationError&) {
            throw;
        } catch (const std::exception&) {
            return false;
        }
        if (!state.owner) return false;
        return restore_slot_state(dst, state, rows);
    }

    [[nodiscard]] std::uint32_t position(std::uint32_t slot) const { return pos_.at(slot); }

private:
    // A view can outlive its originating slot. Keep its provenance on the
    // immutable image so release and restore cannot turn a reply into a prompt.
    struct SlotImage {
        session::RankState state;
        bool prompt_compatible;
    };
    [[nodiscard]] std::uint32_t window_row(std::uint32_t slot, std::uint32_t offset) const {
        if (!staged_) throw std::logic_error("DeepSeek cohort decoder: no scored verify pass");
        const auto first = std::ranges::find(rows_, slot, &CohortRow::slot);
        const auto at = static_cast<std::size_t>(first - rows_.begin()) + offset;
        if (at >= rows_.size() || rows_[at].slot != slot)
            throw std::invalid_argument("DeepSeek cohort decoder: scored row outside its window");
        return static_cast<std::uint32_t>(at);
    }

    static constexpr bool kOpsForks = requires(Ops& ops) {
        { ops.fork_slot(std::uint32_t{}, std::uint32_t{}, std::uint64_t{}) } -> std::convertible_to<bool>;
    };
    static constexpr bool kModelDraft = requires(Ops& ops, std::span<const std::byte> out, std::span<std::byte> in) {
        { ops.draft(0U, 0U, std::uint64_t{0}, 1U) } -> std::same_as<dspark::Draft>;
        ops.keep_rows(0U, 0U, 1U, 0U);
        ops.exchange_drafts(out, in);
    };
    void keep_rows(std::uint32_t slot, std::uint32_t first, std::uint32_t count, std::uint32_t next) {
        if constexpr (kModelDraft) {
            if (!device_drafts()) return;
            ops_.keep_rows(slot, first, count, next);
            pending_[slot] = next;
        }
    }

    static constexpr const char* kWho = "DeepSeek cohort decoder";
    [[nodiscard]] ::strix::serve::SlotWindowLimits limits() const {
        return {cfg_.slots, max_slot_window(), cfg_.row_limit};
    }
    void check_slot(std::uint32_t slot) const { ::strix::serve::check_slot_index(kWho, slot, cfg_.slots); }
    void require_usable(std::uint32_t slot) const {
        if (!usable_[slot]) throw std::logic_error("DeepSeek cohort decoder: the slot holds no live request");
    }

    Ops& ops_;
    CohortDecoderConfig cfg_;
    std::vector<std::uint32_t> pos_;
    std::vector<bool> prompt_only_;
    std::vector<bool> usable_;
    std::vector<std::uint32_t> stepped_rows_;  // prefill_slot_begin: the open task's prompt rows
    std::vector<CohortRow> rows_;
    std::vector<std::uint32_t> staged_top_;
    struct Proposal {
        std::array<std::uint32_t, 2U * dspark::block_size> words{};
        std::uint32_t count = 0;
    };
    std::vector<std::uint32_t> pending_;
    std::vector<Proposal> proposals_;
    bool staged_ = false;
};

// The lone lane uses the same DSpark forward and the same two-rank proposal
// call as a mixed round. The shared block policy and row prior own the window.
class Ds41LaneDraft final : public ::strix::serve::FixedKvLaneBinding {
public:
    Ds41LaneDraft(::strix::serve::CohortBackend& target, const ::strix::serve::CohortConfig& config)
        : target_(target), slots_(target.lanes()), prior_(config.prior), lookup_(config.context_draft) {}

    [[nodiscard]] bool ready(std::uint32_t lane) const override { return lane < slots_.size(); }
    spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        auto& slot = slots_.at(lane);
        slot = std::make_unique<Slot>(target_, lane);
        slot->chain.start(anchor, position);
        return &slot->chain;
    }
    std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (!lookup_) return {};
        return {{.chain = chain_drafter(lane, anchor, position), .name = "dspark", .copy = false},
                {.name = "lookup", .tune = [](spec::BlockConfig& c) { c.copy = true; }, .base = true}};
    }
    void tune(spec::BlockConfig& config) const override {
        config = spec::parallel_block_config(spec::ds41_dspark(), config.chain_seed_flush_ms, config);
        config.copy = false;
    }
    void seed(spec::BlockDrafter& drafter) const override {
        std::array<double, dspark::block_size + 1U> curve{};
        for (std::size_t i = 0; i < curve.size(); ++i)
            curve[i] = verify_prior(prior_, static_cast<std::uint32_t>(i + 1U));
        drafter.seed_verify_curve(std::span<const double>(curve), static_cast<std::uint32_t>(curve.size()));
    }

private:
    static double verify_prior(const ::strix::serve::CycleCost& prior, std::uint32_t rows) {
        return prior.fixed_ms + prior.lane_ms + prior.row_ms * rows;
    }

    struct Slot final : spec::BlockForward {
        Slot(::strix::serve::CohortBackend& backend, std::uint32_t slot)
            : target(backend), lane(slot), chain(spec::ds41_dspark(), *this) {}

        void forward(const spec::BlockRequest& req, std::vector<std::uint32_t>& tokens,
                     std::vector<float>& confidence) override {
            const ::strix::serve::CohortProposal proposal{lane, req.k, 0U, req.anchor_pos, req.ids.front()};
            target.propose_round(std::span(&proposal, 1));
            target.propose(lane, req.k, tokens, probability);
            for (const auto p : probability) confidence.push_back(static_cast<float>(p));
        }
        void accept(std::span<const std::uint32_t>) override {}  // the target's commit already delivered the kept taps

        ::strix::serve::CohortBackend& target;
        std::uint32_t lane;
        spec::ParallelBlockDrafter chain;
        std::vector<double> probability;
    };

    ::strix::serve::CohortBackend& target_;
    std::vector<std::unique_ptr<Slot>> slots_;
    ::strix::serve::CycleCost prior_;
    bool lookup_;
};

// Adapt the native pair's window controller to the shared singleton target.
class Ds41NativeDraftPolicy final : public ::strix::serve::NativeLaneDraftPolicy {
public:
    explicit Ds41NativeDraftPolicy(const CohortDecoderConfig& config)
        : controller_(config.slots), orders_(config.slots), calibration_(config.slots), fixed_rows_(config.native_fixed_rows), native_price_(config.native_price) {
        controller_.set_expert_window(config.expert_window);
        if (config.native_calibration) controller_.seed_serving_prior();
    }

    bool plan(const ::strix::serve::NativeLaneRequest& request) override {
        auto& order = orders_.at(request.lane);
        if (order != request.id) {
            controller_.reset(request.lane);
            order = request.id;
            calibration_[request.lane] = {};
        }
        const auto limit = std::min(request.room, dspark::BatchWindowController::max_window);
        if (fixed_rows_ != 0U) return limit > 1U;
        if (native_price_) {
            const auto price = native_price_();
            if (price.bytes_per_second > 0.0) controller_.set_expert_window(price);
        }
        return controller_.plan_drafts(std::span(&request.lane, 1U), std::span(&limit, 1U), limit).front();
    }

    std::uint32_t choose_rows(const ::strix::serve::NativeLaneRequest& request,
                              std::span<const double> probability) override {
        const auto limit = static_cast<std::uint32_t>(probability.size()) + 1U;
        if (fixed_rows_ != 0U) return std::min(limit, fixed_rows_);
        for (std::size_t row = 0; row < probability.size(); ++row) {
            double p = probability[row];
            if (request.sampler && request.sampler->policy().temperature > 0) {
                // The native proposal wire carries confidence only. Use its
                // pre-verify forecast and keep evidence local to this request.
                features_.at(row) = {p, 0.};
                p = calibration_[request.lane].predict(request.sampler->policy().temperature, row, features_[row]);
            }
            draft_.confidence.at(row) = static_cast<float>(std::log(p) - std::log1p(-p));
        }
        return controller_.choose_rows(std::span(&request.lane, 1U), std::span(&limit, 1U), limit,
                                       {true}, std::span(&draft_, 1U)).front();
    }

    void observe(const ::strix::serve::NativeLaneRequest& request, const spec::StepRecord& record) override {
        if (fixed_rows_ == 0U && request.sampler && record.proposed && request.sampler->policy().temperature > 0)
            calibration_[request.lane].observe(request.sampler->policy().temperature,
                std::span(features_).first(record.proposed), record.accepted);
        if (fixed_rows_ == 0U && record.proposed != 0U)
            controller_.observe(request.lane, draft_, record.proposed, record.accepted);
    }

private:
    dspark::BatchWindowController controller_;
    std::vector<std::optional<std::uint64_t>> orders_;
    std::vector<spec::AcceptanceCalibration> calibration_;
    std::array<spec::DraftFeatures, dspark::block_size> features_{};
    std::uint32_t fixed_rows_;
    std::function<spec::ExpertWindow()> native_price_;
    dspark::Draft draft_{};
};

inline void bind_ds41_copy15(::strix::serve::CohortConfig& config, std::uint32_t draft_ranks) {
    if (config.context_draft && draft_ranks != 0U && ::strix::env_flag_default_off("STRIX_DS41_COPY15")) {
        config.draft.copy_probe_cap = lookup::cohort_copy15_cap;
        config.draft.copy_probe = &lookup::cohort_copy15_probe;
    }
}

// The shared decoder's scheduling data for DeepSeek: context drafts (the lane's own n-gram copies, the prompt-lookup
// mechanism of the private lead) of at most max_draft per window; one prompt call reads the whole prompt (the device
// prefill pieces it inside the call).
// Prompt pacing, as the private lead: a waiting whole prompt owes no decode time (prompt_share 0), and the prompts of
// a burst are read back to back before the burst's first decode step (burst_admission). A DeepSeek step costs about
// the same for one lane as for eight (pair: 40 ms one row, 61 ms eight rows of one phase); with one prompt and one
// decode pass per step the lanes were staggered and the 8-row steps read 14.3 experts/layer at 72.6 ms against 6.1 at
// 60.8 ms for lanes in phase (same-turn pair arms, no drafts: C8 prose 82 vs 127 tok/s of the private lead).
[[nodiscard]] inline ::strix::serve::CohortConfig ds41_cohort_scheduling(const CohortDecoderConfig& c) {
    ::strix::serve::CohortConfig config;
    config.decode_route = c.decode_route;
    if (c.slots > c.row_limit) config.decode_lanes_per_step = c.row_limit;
    if (c.decode_route == ::strix::serve::DecodeRoute::automatic && c.draft_ranks != 0U && c.max_draft != 0U)
        config.make_native_draft_policy = [c] { return std::make_unique<Ds41NativeDraftPolicy>(c); };
    config.context_draft = c.context_draft && c.max_draft != 0U;
    bind_ds41_copy15(config, c.draft_ranks);
    config.max_draft = c.max_draft;
    config.sampled_drafts = c.max_draft != 0U && dspark::sampled_enabled();
    config.price_mixed_rows = c.price_mixed_rows;
    config.ragged_verify = c.draft_ranks != 0U && c.max_draft != 0U &&
        ::strix::env_flag_default_off("STRIX_COHORT_RAGGED_VERIFY");
    // Let the drafts arm measure an actual depth-one pass. The round selector
    // can then choose plain or lookup-only when DSpark costs more than it saves.
    config.verify_first_device_draft = c.price_mixed_rows;
    if (c.draft_ranks != 0U && c.max_draft != 0U) {
        const std::uint32_t max_live = c.row_limit < 2U ? 0U : c.row_limit - 1U;
        const auto regime_max = ::strix::serve::lane_spec_regime_max_live();
        const auto paid_live = c.draft_live == 0U ? max_live : std::min(c.draft_live, max_live);
        const auto lookup_max = c.context_draft ? ::strix::serve::lookup_draft_max_live() : 0U;
        const bool hybrid_lookup = !c.dynamic_draft_gate && lookup_max > paid_live;
        const auto live = c.dynamic_draft_gate
                              ? max_live
                              : (hybrid_lookup ? std::min(lookup_max, max_live) : paid_live);
        for (std::uint32_t lanes = 1U; lanes <= live; ++lanes) {
            // Give each lane a depth that fits when all are ready; keep depth
            // one above half-width so the planner can spend the remaining rows.
            const auto depth = std::max(c.row_limit / lanes - 1U, 1U);
            config.max_draft_by_live.push_back(std::min(c.max_draft, depth));
        }
        if (!c.dynamic_draft_gate || config.max_draft_by_live.empty()) config.max_draft_by_live.push_back(0U);
        config.lane_speculation = {.enabled = true, .max_rows = 1U + std::min(c.max_draft, dspark::block_size), .log = true,
                                   .max_draft_by_live = {std::min(c.max_draft, dspark::block_size), 0U}};
        if (c.keep_draft_probes) {
            auto& arms = config.lane_speculation.arm_selector;
            arms.first_probe = dspark::BatchWindowController::explore_every;
            arms.min_arm_passes = arms.probe_passes;
            arms.reprobe_plain_every = dspark::BatchWindowController::explore_every;
            arms.retire_after = 0U;
            arms.probe_drafts = true;
        }
        if (c.dynamic_draft_gate) {
            // Keep paid DSpark capped at <= regime_max (default 4, configurable via STRIX_SERVE_LANE_SPEC_MAX_LIVE)
            // while free lookup runs across wider steps.
            config.device_draft_max_live = c.draft_live != 0U
                                               ? std::min(c.draft_live, regime_max)
                                               : regime_max;
            auto& gate = config.slot_draft_gate;
            gate.enabled = true;
            gate.source_aware = true;
            gate.busy_lanes = config.device_draft_max_live + 1U;
            gate.busy_rows = c.row_limit;
            gate.min_lanes = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::min_lanes;
            gate.warmup_samples = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::warmup_samples;
            gate.ewma_alpha = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::ewma_alpha;
            gate.reprobe_interval = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::reprobe_interval;
            gate.reprobe_hit_interval = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::reprobe_hit_interval;
            gate.margin = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::margin;
            gate.routed_experts = static_cast<std::uint32_t>(model_data::deepseek_v4_1_flash::moe::n_routed_experts);
            gate.active_experts = static_cast<std::uint32_t>(model_data::deepseek_v4_1_flash::moe::num_experts_per_tok);
            // Architectural weight-byte ratios in units of one TP2 routed expert across all layers
            // (used only before live measured round costs converge or under exact_schedule; bandwidth cancels).
            gate.dense_expert_ratio = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::dense_expert_ratio;
            gate.draft_fixed_expert_ratio = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::draft_fixed_expert_ratio;
            gate.draft_slot_expert_ratio = model_data::deepseek_v4_1_flash::drafter::policy::slot_draft_gate::draft_slot_expert_ratio;
        } else if (hybrid_lookup) {
            // Opt-in hybrid lookup (STRIX_SERVE_LOOKUP_MAX_LIVE): keep paid DSpark capped at paid_live
            // (<= regime_max) while free lookup drafting stays open up to lookup_max (e.g. C=5..32 for SoT v2).
            config.device_draft_max_live = paid_live != 0U ? std::min(paid_live, regime_max) : regime_max;
        }
    }
    config.prompt_slice = c.capacity;
    config.prompt_share = 0.0;
    config.burst_admission = true;
    // Opt-in one-pass burst admission (STRIX_SERVE_BURST_ONE_PASS=1): preserves default C1/C8 and EXACT timing.
    config.burst_one_pass = false;
    // Use the pair's agreed policy and let the capacity report any executor refusal.
    config.prompt_group = c.group_policy;
    // requests of a burst sharing a prompt prefix (the same document, edit C8): the first reads it, the others restore
    // its checkpoint at the last shared block boundary (the private lead served them from its prefix cache)
    config.burst_prefix_rows = c.prefix_block;
    config.burst_prefix_align = c.prefix_block;
    config.burst_prefix_auto = false;
    // Beside decoding lanes a prompt is read in pieces of the device prefill's default piece, one decode round each
    // (share 0): the decoders' gap is one piece, not the whole prompt. STRIX_SERVE_PROMPT_PIECES=0 = whole prompts.
    if (c.prompt_piece_rows != 0U && c.prompt_piece_rows < c.capacity)
        ::strix::serve::bind_mixed_service(config, {c.prompt_piece_rows, 0.0}, ::strix::serve::PromptPieceRule{1U, 0U},
                                           c.capacity);
    return config;
}

template <class Ops>
[[nodiscard]] std::unique_ptr<FixedKvCohort<Ds41CohortDecoder<Ops>>> make_ds41_cohort(Ops& ops, CohortDecoderConfig config) {
    using Decoder = Ds41CohortDecoder<Ops>;
    auto decoder = std::make_unique<Decoder>(ops, config);
    const auto lanes = config.slots;
    const auto rows = config.row_limit;
    const auto context = config.capacity;
    return std::make_unique<FixedKvCohort<Decoder>>(std::move(decoder), context, rows, lanes,
        typename FixedKvCohort<Decoder>::PrefillPolicy{}, std::max(rows, lanes));
}

}  // namespace strix::deepseek41::serve
