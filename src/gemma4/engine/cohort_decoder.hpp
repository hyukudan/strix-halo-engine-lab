#pragma once

// Gemma 4 / Nemotron Bolt E4B bound to the shared multi-request decoder (strix::serve::CohortDecoder) through the shared
// adapter strix::serve::FixedKvCohort. This file is the family adapter only: it turns the slot hooks FixedKvCohort detects into
// engine::Backend calls (forward_rows, prefill_rows, prefill_rows_batch) and DraftSession calls. Scheduling, draft
// pricing, prompt slicing and sampling are the shared decoder's.
//
// Invariant: every lane runs the rows of its solo run. A lane's prompt is split exactly as the Coordinator splits a
// prompt alone (prompt_chunk_rows: prefill_rows chunks ending on chunk multiples, a remainder of at most 8 rows before
// the anchor through forward_rows), its stream is bound with the solo regime (bind_request(prompt, 1): the decode
// attention form of the one-prompt command line, never the live lane count), and each decode row is one row of a
// forward_rows pass whose rows the backend computes independently. Greedy ids are the target's picks, so drafts never
// change them.
//
// The whole prompt (the chunk rule needs its length, the drafter the token after each prompt row) and the request's
// generation length reach the adapter as CohortRequest::traits (cohort_traits below), bound per slot by bind_slot.
#include "coordinator.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <cstdint>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace strix::gemma4::engine {

// Per-request words of the cohort route: {tag, max_tokens, flags, prompt...}; flags bit 0 = sampled request, bits 1-2 =
// DraftMode (0 off, 1 on, 2 automatic).
inline constexpr std::uint32_t kCohortTraitsTag = 0x47344331U;  // "G4C1"
[[nodiscard]] std::vector<std::uint32_t> cohort_traits(std::span<const std::uint32_t> prompt, std::uint32_t max_tokens,
                                                       bool sampled, DraftMode mode);

class Gemma4CohortDecoder {
public:
    // The backend and the drafter assets outlive the decoder.
    explicit Gemma4CohortDecoder(Backend& backend, DraftFactory drafts = {}, std::uint32_t draft_k = 7U);
    ~Gemma4CohortDecoder();
    Gemma4CohortDecoder(const Gemma4CohortDecoder&) = delete;
    Gemma4CohortDecoder& operator=(const Gemma4CohortDecoder&) = delete;

    // Rows of one native forward_rows frame (the backend contract: at most 8 rows, any lanes). Every device launch of
    // this adapter has this width or less.
    static constexpr std::uint32_t kFrameRows = 8;
    // Rows of one decode / verify pass of this adapter: bounded native frames, issued one after
    // the other (ragged lanes may leave spare rows in a frame). A lane's rows never split across frames
    // (one transaction, one frame), and a frame's rows are computed
    // independently of the rows beside them, so every row is the row of its lane's lone frame.
    static constexpr std::uint32_t kPassRows = 32;

    void allocate_slots(std::uint32_t lanes);
    void bind_slot(std::uint32_t slot, std::uint64_t request_id, std::span<const std::uint32_t> traits);
    void release_slot(std::uint32_t slot);

    // Plain prefill route: `tokens` are the next prompt rows of the slot (the last prompt token stays the first decode
    // row). first = true starts the slot's request (fresh stream, solo regime, drafter).
    void prefill_slot(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first);
    // Grouped whole prompts: members whose prompt is ONE prefill_rows chunk (route class 0) share one
    // prefill_rows_batch call; any other member runs its solo split.
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const;
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const;
    void prefill_slots(std::span<const strix::serve::CohortPrompt> members);
    // Bounded prompt pieces beside decoding lanes, only where a cut cannot change bits (prefill rows == decode rows).
    [[nodiscard]] strix::serve::PromptPieceRule prefill_piece_rule() const;
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const { return rows; }

    // One forward_rows pass, one row per slot, every row committed before returning.
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top, bool reads_scores);
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const;
    void read_slot_logits(std::uint32_t row, std::span<float> out) const;

    // Mixed verify pass: the windows of several slots in ONE forward_rows pass, each slot its own transaction.
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top);
    void commit_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep);
    // One physical verify frame, and the logical round the shared scheduler may split over several of them
    // (CohortBackend::max_round_verify_rows; the scheduler counts the frames of a split round).
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return kFrameRows; }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const { return kPassRows; }
    [[nodiscard]] std::uint32_t max_slot_window() const { return draft_limit() + 1U; }

    // The engine drafter (DraftFactory: DFlash, EAGLE, MTP, prompt lookup) of a greedy slot.
    [[nodiscard]] bool device_drafts() const { return bool(drafts_) && draft_k_ != 0U; }
    [[nodiscard]] std::uint32_t draft_limit() const { return device_drafts() ? draft_k_ : 0U; }
    void propose_slots(std::span<const strix::serve::CohortProposal> lanes);
    [[nodiscard]] bool proposes_in_round() const { return device_drafts() && multi_stream_drafts(); }
    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability);
    // true when the factory's sessions draft at more than one live stream (MTP); DFlash drafts at C1 only.
    [[nodiscard]] bool multi_stream_drafts() const { return multi_stream_; }

    // Retained prefixes (FixedKvCohort restore / capture, the shared decoder's CohortRequest::reuse / retain): the
    // committed state of a finished request is kept (a StreamState fork, LRU within max_entries and max_bytes) and a
    // later prompt that starts with exactly those tokens begins from a fork of it (a conversation's next turn).
    // Exactness: a retained state holds decode rows, and a later prompt's solo run would write the same positions with
    // prefill_rows, so a state is retained only where the backend's prefill rows equal its decode rows
    // (Backend::prefill_matches_decode); elsewhere capture keeps nothing and every request prefills its whole prompt.
    // A drafter is seeded at the restored frontier (DraftSession::seed); one that cannot be seeded declines the
    // restore and the request starts fresh. Disabled (the default of this class): restore returns 0, capture keeps
    // nothing: the incumbent calls.
    struct PrefixPolicy {
        bool enabled = false;
        std::size_t max_entries = 16;
        std::uint64_t max_bytes = 0;
    };
    struct PrefixStats {
        std::uint64_t restored = 0, restored_rows = 0, missed = 0, declined = 0, captured = 0, skipped = 0, evicted = 0;
        std::uint64_t bytes = 0;
        std::size_t entries = 0;
    };
    void set_prefix_policy(const PrefixPolicy& policy);
    [[nodiscard]] const PrefixPolicy& prefix_policy() const noexcept { return prefix_; }
    [[nodiscard]] const PrefixStats& prefix_stats() const noexcept { return prefix_stats_; }
    [[nodiscard]] std::uint64_t restore_slot(std::uint32_t slot, std::span<const std::uint32_t> prompt);
    void capture_slot(std::uint32_t slot, std::span<const std::uint32_t> committed);

    // Diagnostics (host tests): backend calls this adapter issued.
    struct Calls {
        std::uint64_t forward = 0, forward_rows = 0, prefill = 0, prefill_rows = 0, prefill_batch = 0;
        std::uint64_t split_passes = 0;    // passes issued as more than one native frame
        std::uint32_t max_frame_rows = 0;  // the widest native frame issued (never above kFrameRows)
    };
    [[nodiscard]] const Calls& calls() const noexcept { return calls_; }

private:
    struct Slot;
    struct Retained;
    Slot& slot(std::uint32_t index);
    void select_draft(Slot& s);
    void keep_hidden(Slot& s, std::span<const float> row);
    void evict_prefixes();
    [[nodiscard]] std::uint32_t proposal_room(const Slot& slot, std::uint32_t room) const;
    void start(Slot& s);
    void prompt_rows(Slot& s, std::size_t count);
    void finish_chunk(Slot& s, KvTxn& tx, const PrefillRows& rows, std::uint64_t position, std::size_t n);
    void prompt_pass(Slot& s, std::size_t n);
    ForwardResult forward(std::span<const RowPlan> plans);
    ForwardResult forward_frame(std::span<const RowPlan> plans);
    std::uint32_t pick(const ForwardResult& out, std::size_t row) const;
    void stage_context(Slot& s, const ForwardResult& out, std::size_t first_row, std::size_t rows,
                       std::span<const std::uint32_t> next, std::span<const std::uint64_t> positions);

    Backend& backend_;
    DraftFactory drafts_;
    std::uint32_t draft_k_ = 0;
    bool multi_stream_ = false;
    std::size_t chunk_ = 0;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::uint64_t generation_ = 0;
    // The score rows of the last decode_slots pass (read_slot_logits).
    std::vector<float> logits_;
    std::size_t logit_rows_ = 0;
    // The last mixed pass: its result and each row's greedy pick, kept until commit_slot_rows.
    ForwardResult staged_;
    std::vector<std::uint32_t> staged_picks_;
    Calls calls_;
    PrefixPolicy prefix_;
    PrefixStats prefix_stats_;
    std::vector<Retained> retained_;  // most recently used first
};

using Gemma4Cohort = strix::serve::FixedKvCohort<Gemma4CohortDecoder>;

// The shared decoder's configuration for this family: drafts only from the engine drafter (no context drafts), at
// most 7 per window, DFlash only while one lane is live (as the Coordinator), prompt slices of one prefill chunk,
// bounded pieces of `decoding_rows` beside decoding lanes only when prefill rows equal decode rows, grouped prompts of
// at most one chunk.
[[nodiscard]] strix::serve::CohortConfig cohort_config(const Backend& backend, const Gemma4CohortDecoder& decoder,
                                                std::uint32_t decoding_rows = 64);

// Verify placement of a drafted round (STRIX_SERVE_MIXED_SINGLE_PASS, the shared switch). 1: one native
// frame: lanes draft only while the frame has room beside their anchors. Unset or 0: the round may use every
// frame of the pass (kPassRows rows), so eight or more decoding lanes keep draft rows. Scheduling only: every emitted
// id is the target's greedy pick. Native frames remain bounded to eight rows.
[[nodiscard]] strix::serve::MixedVerifyPass cohort_verify_pass();

}  // namespace strix::gemma4::engine
