#pragma once
// Muse-Glimmer-1.5 shared-weight multi-slot serving adapter over strix::serve::FixedKvCohort.
//
// Host-only template over `Ops` (BatchOps on GPU in serve.cpp, or a fake Ops in CPU unit tests).
// No scheduling lives here: strix::serve::CohortDecoder plans decode rounds, verify windows, and
// prompt slices; this adapter translates FixedKvCohort slot hooks into shared-weight batch calls:
//  - prefill_slot_first: prefills the slot's prompt on its dedicated KV slab, returning the greedy first token.
//  - decode_slots: ONE batch_step over all active slots (R = active lanes, sharing all 52 layers' weights).
//  - stage_slot_rows / commit_slot_rows: ONE batch_step over all drafted + 1-row lanes (R = sum(lane.rows)),
//    then advances each slot's committed position by keep[i] (device ring/slab rollback is zero-cost).
//  - propose_slots / propose_slot: ONE batched DFlash-2 assistant pass over all drafting slots (C * 16 rows).
//  - read_slot_logits: copies target-capped logits for sampled lanes.
#include "reference.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::models::muse_glimmer {

struct MuseCohortConfig {
    std::uint32_t slots = 1;
    std::uint32_t context = 16384;
    std::uint32_t block_rows = 16;
    bool use_drafter = false;
    std::uint32_t prompt_tile = 0;
    std::uint32_t target_tile_rows = 32U;
    std::vector<std::uint32_t> max_draft_by_live{};
    bool burst_admission = false;
};

template <class Ops = BatchOps>
class MuseCohortDecoder {
public:
    MuseCohortDecoder(Ops& ops, MuseCohortConfig cfg) : ops_(ops), cfg_(cfg) {
        if (cfg_.slots == 0U || cfg_.context == 0U || cfg_.block_rows == 0U)
            throw std::invalid_argument("Muse cohort decoder: positive slots, context and block_rows required");
        max_draft_ = (cfg_.use_drafter && ops_.has_drafter() && cfg_.block_rows > 1U)
            ? (cfg_.block_rows - 1U) : 0U;
        pos_.assign(cfg_.slots, 0U);
        usable_.assign(cfg_.slots, false);
        pending_.assign(cfg_.slots, 0U);
        proposals_.resize(cfg_.slots);
    }

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > cfg_.slots)
            throw std::invalid_argument("Muse cohort decoder: lanes exceed slots");
        ops_.prepare_slots(lanes, cfg_.context);
    }

    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        pos_[slot] = 0U;
        usable_[slot] = false;
        pending_[slot] = 0U;
        proposals_[slot].clear();
    }

    // ---- prompts (emits-first route)
    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        if (tokens.empty())
            throw std::invalid_argument("Muse cohort decoder: empty prompt piece");
        if (first) {
            pos_[slot] = 0U;
            usable_[slot] = true;
            proposals_[slot].clear();
        }
        require_usable(slot);
        const std::uint64_t end = std::uint64_t{pos_[slot]} + tokens.size();
        if (end >= cfg_.context)
            throw std::invalid_argument("Muse cohort decoder: prompt exceeds slot context");
        const std::uint32_t next = ops_.prefill_slot(slot, pos_[slot], tokens);
        pos_[slot] = static_cast<std::uint32_t>(end);
        pending_[slot] = next;
        last_logit_rows_ = 1U;
        return next;
    }

    [[nodiscard]] strix::serve::PromptPieceRule prefill_piece_rule() const {
        return strix::serve::PromptPieceRule{0U, 0U};
    }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const { return rows; }

    // ---- one row per lane (shared-weight decode pass)
    void decode_slots(const std::vector<std::uint32_t>& window, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        if (window.size() != tokens.size() || window.size() != top.size())
            throw std::invalid_argument("Muse cohort decoder: mismatched decode_slots spans");
        segments_.clear();
        segments_.reserve(window.size());
        for (std::size_t k = 0; k < window.size(); ++k) {
            const auto slot = window[k];
            check_slot(slot);
            require_usable(slot);
            if (std::uint64_t{pos_[slot]} + 1U >= cfg_.context)
                throw std::invalid_argument("Muse cohort decoder: decode row exceeds slot context");
            segments_.push_back(SlotSegment{slot, pos_[slot], tokens.subspan(k, 1U)});
        }
        const auto ids = ops_.batch_step(segments_);
        if (ids.size() != window.size())
            throw std::runtime_error("Muse cohort decoder: batch_step returned wrong row count");
        for (std::size_t k = 0; k < window.size(); ++k) {
            top[k] = ids[k];
            pending_[window[k]] = ids[k];
            ++pos_[window[k]];
        }
        last_logit_rows_ = static_cast<std::uint32_t>(window.size());
    }

    // ---- final logits for sampled lanes
    [[nodiscard]] bool final_logits_supported() const noexcept { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return ops_.vocab_size(); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) {
        if (row >= last_logit_rows_)
            throw std::out_of_range("Muse cohort decoder: logit row out of range");
        ops_.read_logits(row, out);
    }

    // ---- mixed verify pass (shared-weight speculative verification across C slots)
    [[nodiscard]] std::uint32_t max_slot_window() const { return max_draft_ + 1U; }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return cfg_.slots * (max_draft_ + 1U); }

    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes,
                         std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top,
                         bool reads_scores = false) {
        if (staged_)
            throw std::logic_error("Muse cohort decoder: a staged pass is still open");
        segments_.clear();
        segments_.reserve(lanes.size());
        std::size_t offset = 0;
        for (const auto& lane : lanes) {
            check_slot(lane.slot);
            require_usable(lane.slot);
            if (lane.rows == 0U || lane.rows > max_slot_window())
                throw std::invalid_argument("Muse cohort decoder: invalid staged lane width");
            if (std::uint64_t{pos_[lane.slot]} + lane.rows >= cfg_.context)
                throw std::invalid_argument("Muse cohort decoder: staged window exceeds slot context");
            if (offset + lane.rows > tokens.size())
                throw std::invalid_argument("Muse cohort decoder: staged tokens truncated");
            segments_.push_back(SlotSegment{lane.slot, pos_[lane.slot], tokens.subspan(offset, lane.rows)});
            offset += lane.rows;
        }
        if (offset != tokens.size() || offset != top.size())
            throw std::invalid_argument("Muse cohort decoder: mismatched staged row count");
        const auto ids = [&] {
            if constexpr (requires { ops_.batch_step_scored(segments_); })
                return reads_scores ? ops_.batch_step_scored(segments_) : ops_.batch_step(segments_);
            else
                return ops_.batch_step(segments_);
        }();
        if (ids.size() != offset)
            throw std::runtime_error("Muse cohort decoder: staged batch_step returned wrong row count");
        std::copy(ids.begin(), ids.end(), top.begin());
        staged_top_.assign(ids.begin(), ids.end());
        staged_ = true;
        last_logit_rows_ = static_cast<std::uint32_t>(offset);
    }

    void commit_slot_rows(std::span<const strix::serve::SlotRows> lanes,
                          std::span<const std::uint32_t> /*tokens*/,
                          std::span<const std::uint32_t> keep) {
        if (!staged_)
            throw std::logic_error("Muse cohort decoder: commit without staged pass");
        if (lanes.size() != keep.size())
            throw std::invalid_argument("Muse cohort decoder: commit keep count mismatch");
        std::size_t offset = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto slot = lanes[i].slot;
            const auto k = keep[i];
            if (k > lanes[i].rows)
                throw std::invalid_argument("Muse cohort decoder: keep exceeds staged rows");
            if (k == 0U) {
                usable_[slot] = false;
            } else {
                pos_[slot] += k;
                pending_[slot] = staged_top_[offset + k - 1U];
            }
            offset += lanes[i].rows;
        }
        staged_ = false;
    }

    // ---- batched DFlash-2 proposals
    [[nodiscard]] bool device_drafts() const noexcept { return max_draft_ != 0U; }
    [[nodiscard]] std::uint32_t draft_limit() const noexcept { return max_draft_; }

    void propose_slots(std::span<const strix::serve::CohortProposal> lanes) {
        if (!device_drafts() || lanes.empty()) return;
        std::vector<SlotProposalInput> batch;
        batch.reserve(lanes.size());
        std::uint32_t max_room = 0U;
        for (const auto& lane : lanes) {
            check_slot(lane.lane);
            require_usable(lane.lane);
            if (lane.room == 0U) continue;
            max_room = std::max(max_room, std::min(lane.room, max_draft_));
            batch.push_back(SlotProposalInput{lane.lane, pos_[lane.lane], pending_[lane.lane]});
        }
        if (batch.empty() || max_room == 0U) return;
        const auto drafts = [&] {
            if constexpr (requires { ops_.propose_batch(batch, max_room); })
                return ops_.propose_batch(batch, max_room);
            else
                return ops_.propose_batch(batch);
        }();
        const std::uint32_t stride = cfg_.block_rows - 1U;
        if (drafts.size() != batch.size() * stride)
            throw std::runtime_error("Muse cohort decoder: propose_batch returned wrong token count");
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto slot = batch[i].slot;
            proposals_[slot].assign(drafts.begin() + static_cast<std::ptrdiff_t>(i * stride),
                                    drafts.begin() + static_cast<std::ptrdiff_t>((i + 1U) * stride));
        }
    }

    void propose_slot(std::uint32_t slot, std::uint32_t room,
                      std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(slot);
        tokens.clear();
        probability.clear();
        if (!device_drafts() || room == 0U) return;
        if (proposals_[slot].empty()) {
            // Single-slot fallback if FixedKvCohort asks without a prior propose_slots call.
            SlotProposalInput one{slot, pos_[slot], pending_[slot]};
            proposals_[slot] = ops_.propose_batch(std::span<const SlotProposalInput>(&one, 1U));
        }
        const std::size_t take = std::min<std::size_t>(room, proposals_[slot].size());
        tokens.assign(proposals_[slot].begin(), proposals_[slot].begin() + static_cast<std::ptrdiff_t>(take));
        probability.assign(take, 0.75);
        proposals_[slot].clear();
    }

    [[nodiscard]] std::uint32_t slot_pos(std::uint32_t slot) const {
        check_slot(slot);
        return pos_[slot];
    }

private:
    void check_slot(std::uint32_t slot) const {
        if (slot >= cfg_.slots)
            throw std::out_of_range("Muse cohort decoder: slot out of range");
    }
    void require_usable(std::uint32_t slot) const {
        if (!usable_[slot])
            throw std::logic_error("Muse cohort decoder: slot is not initialized");
    }

    Ops& ops_;
    MuseCohortConfig cfg_;
    std::uint32_t max_draft_ = 0;
    std::vector<std::uint32_t> pos_;
    std::vector<bool> usable_;
    std::vector<std::uint32_t> pending_;
    std::vector<std::vector<std::uint32_t>> proposals_;
    std::vector<SlotSegment> segments_;
    std::vector<std::uint32_t> staged_top_;
    std::uint32_t last_logit_rows_ = 0;
    bool staged_ = false;
};

template <class Ops = BatchOps>
[[nodiscard]] std::unique_ptr<strix::serve::FixedKvCohort<MuseCohortDecoder<Ops>>>
make_muse_cohort(Ops& ops, MuseCohortConfig cfg) {
    using Decoder = MuseCohortDecoder<Ops>;
    auto decoder = std::make_unique<Decoder>(ops, cfg);
    const std::uint32_t row_limit = cfg.slots * decoder->max_slot_window();
    return std::make_unique<strix::serve::FixedKvCohort<Decoder>>(
        std::move(decoder), cfg.context, row_limit, cfg.slots,
        typename strix::serve::FixedKvCohort<Decoder>::PrefillPolicy{},
        std::max(row_limit, cfg.slots));
}

// Keep total verified rows per round C * (1 + D) <= target_tile_rows (32 for sm_120a
// packed_rows<4, true>) so speculative rounds stay within a single weight-pass tile
// instead of spilling to a second tile at high concurrency.
[[nodiscard]] inline std::vector<std::uint32_t>
muse_draft_caps_for_tile(std::uint32_t slots, std::uint32_t max_draft, std::uint32_t target_tile_rows = 32U) {
    std::vector<std::uint32_t> caps;
    if (slots == 0U || max_draft == 0U || target_tile_rows == 0U) return caps;
    caps.reserve(slots);
    for (std::uint32_t live = 1U; live <= slots; ++live) {
        const std::uint32_t budget = target_tile_rows / live;
        caps.push_back(budget > 1U ? std::min(max_draft, budget - 1U) : 0U);
    }
    return caps;
}

[[nodiscard]] inline strix::serve::CohortConfig muse_cohort_config(const MuseCohortConfig& cfg, bool has_drafter,
                                                                   std::uint32_t prompt_tile = 0U) {
    strix::serve::CohortConfig out;
    out.max_draft = (cfg.use_drafter && has_drafter && cfg.block_rows > 1U) ? (cfg.block_rows - 1U) : 0U;
    out.max_draft_by_live = !cfg.max_draft_by_live.empty()
        ? cfg.max_draft_by_live
        : muse_draft_caps_for_tile(cfg.slots, out.max_draft, cfg.target_tile_rows);
    out.context_draft = false;
    out.burst_admission = cfg.burst_admission;
    if (prompt_tile != 0U) out.prompt_slice = prompt_tile;
    else if (cfg.prompt_tile != 0U) out.prompt_slice = cfg.prompt_tile;
    return out;
}

} // namespace strix::models::muse_glimmer
