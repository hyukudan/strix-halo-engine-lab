#pragma once
// GLM served through the shared multi-request decoder: the FixedKvCohort decoder of the GLM pair engine.
//
// Host-only template over the engine operations `Ops` (apps/glm_serve_main.cpp EngineOps on the device, a fake engine
// in the CPU tests). No scheduling lives here: the shared CohortDecoder plans the steps, the draft rows and the prompt
// pieces; this adapter only turns its calls into the engine's calls, as the private lead made them:
//  - decode_slots (one row per lane) = Engine::step, rows in ascending slot order (Lead::step_all). With the drafter on
//    and room for a draft per lane (2 * lanes <= kMaxRows, the G2 rule), the rows run as one-row verify windows
//    instead (spec_stage + spec_keep), so every lane's drafter chain stays seeded (G2 with k = 0).
//  - stage_slot_rows / commit_slot_rows (the mixed pass) = ONE Engine::verify_multi of every lane's window
//    (spec_stage), then per lane Engine::commit of the kept rows and the drafter catch-up over them (spec_keep): the
//    split of EngineOps::spec_verify, which composes the same two halves. commit_slot_rows only records the kept rows;
//    the next engine call (prefill, decode, stage, propose) settles them first, so a step sends no commit message.
//  - propose_slot = the lane's MTP drafter chain (SlotSpec seeded by the prefill bootstrap or the last catch-up),
//    extended by spec_draft up to the room the decoder asks for.
//  - prefill_slot_first = Engine::prefill / prefill_mtp in the lead's chunks (cut points at multiples of the chunk from
//    position 0, `last` on the prompt's final chunk), returning the greedy id of the prompt's last row.
// Every engine call is collective on the pair (both ranks make it; ids are merged): rank 1 runs the same adapter behind
// follow_cohort with ReplicaOptions{local_ops = true (commit and release are bookkeeping; their engine work rides in
// the next call), collective_reads = true (propose runs drafter forwards)}.
//
// Exactness: Engine::step and verify_multi are batch invariant per row (each lane's ids equal its run alone), the kept
// rows are the greedy acceptance of the decoder (longest prefix where draft j + 1 equals the target's pick at row j),
// the same rule as sp::accept_greedy. A non-finite row the plain run would process (inside the kept rows) fails the
// request, as plain greedy does.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/prompt_piece.hpp"
#include "strix/serve/row_budget.hpp"

#include "glm_serve_control.hpp"

#include <algorithm>
#include <memory>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::glm::serve {

using ::strix::serve::FixedKvCohort;
using ::strix::serve::PromptPieceRule;
using ::strix::serve::SlotRows;

// Verify rows of one spec_stage call: per row the merged greedy id and the non-finite flag (0 = finite).
struct SpecStageOut {
    std::vector<std::uint32_t> id, flag;
};

struct CohortDecoderConfig {
    std::uint32_t slots = 0;          // engine slots (the cohort's lanes)
    std::uint64_t capacity = 0;       // positions of one slot
    bool mtp = false;                 // prompts prefilled with the MTP bootstrap (drafter chain seeded)
    std::uint32_t kmax = 0;           // drafts of one window (the CLI kmax); 0 = one row per lane, plain steps only
    std::uint32_t prefill_chunk = 0;  // rows of one prefill call (the lead's chunk); 0 = the whole piece in one call
};

template <class Ops>
class GlmCohortDecoder {
public:
    GlmCohortDecoder(Ops& ops, CohortDecoderConfig config) : ops_(ops), cfg_(config) {
        if (cfg_.slots == 0U || cfg_.slots > kMaxRows || cfg_.capacity == 0U)
            throw std::invalid_argument("GLM cohort decoder: slots 1..8 and a capacity");
        if (cfg_.kmax + 1U > kMaxRows) throw std::invalid_argument("GLM cohort decoder: kmax + 1 exceeds the step rows");
        if (cfg_.kmax != 0U && !cfg_.mtp) throw std::invalid_argument("GLM cohort decoder: drafts need the MTP drafter");
        pos_.assign(cfg_.slots, 0U);
    }

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > cfg_.slots) throw std::invalid_argument("GLM cohort decoder: lanes exceed the slots");
    }

    // ---- prompts
    // Total prompt rows of the next prefill call (FixedKvCohort's PrefillPolicy, from prefill_scoped); 0 = unknown,
    // the call is then the prompt's last piece.
    void set_prompt_rows(std::uint64_t rows) noexcept { prompt_rows_ = rows; }

    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        settle_keeps();
        if (tokens.empty()) throw std::invalid_argument("GLM cohort decoder: empty prompt piece");
        if (first) {
            ops_.reset(slot);
            pos_[slot] = 0U;
        }
        const std::uint64_t end = pos_[slot] + tokens.size();
        if (end >= cfg_.capacity) throw std::invalid_argument("GLM cohort decoder: prompt exceeds the slot capacity");
        const std::uint64_t total = prompt_rows_ != 0U ? prompt_rows_ : end;
        if (end > total) throw std::logic_error("GLM cohort decoder: prompt piece past the prompt");
        std::uint32_t next = 0;
        std::size_t at = 0;
        while (at < tokens.size()) {
            std::size_t n = tokens.size() - at;
            if (cfg_.prefill_chunk != 0U) {
                const auto into = static_cast<std::size_t>(pos_[slot] % cfg_.prefill_chunk);
                n = std::min<std::size_t>(n, cfg_.prefill_chunk - into);
            }
            const auto chunk = tokens.subspan(at, n);
            const bool last = pos_[slot] + n == total;
            next = cfg_.mtp ? ops_.prefill_mtp(slot, chunk, pos_[slot], last) : ops_.prefill(slot, chunk, pos_[slot]);
            pos_[slot] += n;
            at += n;
        }
        return next;
    }

    // The lead's cut points: multiples of the chunk (from position 0), and one call reads at most one chunk.
    [[nodiscard]] PromptPieceRule prefill_piece_rule() const {
        return PromptPieceRule{cfg_.prefill_chunk, 0U};
    }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const {
        return cfg_.prefill_chunk != 0U ? std::min<std::uint64_t>(rows, cfg_.prefill_chunk) : rows;
    }

    // ---- one row per lane
    void decode_slots(const std::vector<std::uint32_t>& window, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        if (window.size() != tokens.size() || top.size() != tokens.size() || window.empty() || window.size() > kMaxRows)
            throw std::invalid_argument("GLM cohort decoder: decode rows do not match the lanes");
        settle_keeps();
        order_by_slot(window);
        rows_.clear();
        for (const auto k : order_) rows_.push_back(row(window[k], tokens[k], 0U));
        if (drafts_on() && 2U * window.size() <= kMaxRows) {
            // G2 with no drafts: one-row windows keep every lane's drafter chain seeded (catch-up at each kept row)
            const auto v = ops_.spec_stage(std::span<const WireRow>(rows_));
            check_rows(v, rows_.size());
            for (std::size_t r = 0; r < rows_.size(); ++r) {
                if (v.flag[r] != 0U) throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
                top[order_[r]] = v.id[r];
            }
            for (std::size_t r = 0; r < rows_.size(); ++r) {
                const std::uint32_t cu[1] = {v.id[r]};
                ops_.spec_keep(rows_[r].slot, static_cast<std::uint32_t>(r), rows_[r].pos, 1U,
                               std::span<const std::uint32_t>(cu));
                ++pos_[rows_[r].slot];
            }
            return;
        }
        const auto ids = ops_.step(std::span<const WireRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("GLM cohort decoder: step returned a wrong row count");
        for (std::size_t r = 0; r < rows_.size(); ++r) {
            top[order_[r]] = ids[r];
            ++pos_[rows_[r].slot];
        }
    }

    // ---- verify windows (the mixed pass)
    [[nodiscard]] std::uint32_t max_slot_window() const { return drafts_on() ? cfg_.kmax + 1U : 1U; }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return kMaxRows; }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        if (staged_) throw std::logic_error("GLM cohort decoder: a staged pass is still open");
        settle_keeps();
        lane_offset_.assign(lanes.size(), 0U);
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            check_slot(lanes[i].slot);
            if (lanes[i].rows == 0U || lanes[i].rows > max_slot_window())
                throw std::invalid_argument("GLM cohort decoder: a window of 1..kmax + 1 rows");
            lane_offset_[i] = static_cast<std::uint32_t>(at);
            at += lanes[i].rows;
        }
        if (at != tokens.size() || top.size() != at || at == 0U || at > kMaxRows)
            throw std::invalid_argument("GLM cohort decoder: staged rows do not match the windows");
        // verify_multi takes the windows sorted by slot (Engine::verify_multi), each at consecutive positions
        lane_order_.resize(lanes.size());
        std::iota(lane_order_.begin(), lane_order_.end(), std::size_t{0});
        std::ranges::sort(lane_order_, [&](std::size_t a, std::size_t b) { return lanes[a].slot < lanes[b].slot; });
        rows_.clear();
        staged_row0_.assign(lanes.size(), 0U);
        for (const auto i : lane_order_) {
            if (i != lane_order_.front() && lanes[i].slot == rows_.back().slot)
                throw std::invalid_argument("GLM cohort decoder: two windows of one slot");
            staged_row0_[i] = static_cast<std::uint32_t>(rows_.size());
            for (std::uint32_t j = 0; j < lanes[i].rows; ++j)
                rows_.push_back(row(lanes[i].slot, tokens[lane_offset_[i] + j], j));
        }
        staged_out_ = ops_.spec_stage(std::span<const WireRow>(rows_));
        check_rows(staged_out_, rows_.size());
        for (std::size_t i = 0; i < lanes.size(); ++i)
            for (std::uint32_t j = 0; j < lanes[i].rows; ++j)
                top[lane_offset_[i] + j] = staged_out_.id[staged_row0_[i] + j];
        staged_ = true;
    }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        if (!staged_) throw std::logic_error("GLM cohort decoder: commit without a staged pass");
        staged_ = false;  // resolved whatever happens below: the engine holds no second checkpoint
        if (keep.size() != lanes.size() || lanes.size() != lane_offset_.size())
            throw std::invalid_argument("GLM cohort decoder: one kept count per staged window");
        // first the aborts (a kept row the plain run would process is non-finite), then the commits in slot order
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (keep[i] > lanes[i].rows) throw std::invalid_argument("GLM cohort decoder: kept rows past the window");
            for (std::uint32_t j = 0; j < keep[i]; ++j)
                if (staged_out_.flag[staged_row0_[i] + j] != 0U)
                    throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
        }
        for (const auto i : lane_order_) {
            if (keep[i] == 0U) continue;  // discarded window (its lane was released): nothing committed
            const std::uint32_t row0 = staged_row0_[i];
            // catch-up pairs (h_j, x_{j+1}) of the kept rows: the accepted drafts, then the target's pick after them
            catch_up_.assign(tokens.begin() + lane_offset_[i] + 1, tokens.begin() + lane_offset_[i] + keep[i]);
            catch_up_.push_back(staged_out_.id[row0 + keep[i] - 1U]);
            // settled by the next engine call (settle_keeps): the commit itself is rank-local bookkeeping
            kept_.push_back({lanes[i].slot, row0, pos_[lanes[i].slot], keep[i], catch_up_});
            pos_[lanes[i].slot] += keep[i];
        }
    }

    // ---- drafts: the lane's MTP chain
    [[nodiscard]] bool device_drafts() const { return drafts_on(); }

    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(slot);
        settle_keeps();
        tokens.clear();
        probability.clear();
        if (!drafts_on() || room == 0U) return;
        const std::uint32_t want = std::min(room, cfg_.kmax);
        if (!usable(slot)) return;
        while (ops_.spec_state(slot).drafts.size() < want) {
            (void)ops_.spec_draft(slot);
            if (!usable(slot)) return;  // the drafter flagged a row: no drafts until the next catch-up seeds the chain
        }
        const auto& st = ops_.spec_state(slot);
        const std::size_t n = std::min<std::size_t>(want, st.drafts.size());
        tokens.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(n));
        for (std::size_t j = 0; j < n; ++j) probability.push_back(j < st.conf.size() ? double(st.conf[j]) : 0.0);
    }

    // The next prompt resets the slot (Engine::reset): a released lane's unsettled keep is dropped (its commit and
    // catch-up would only feed state the reset discards).
    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        std::erase_if(kept_, [slot](const Kept& k) { return k.slot == slot; });
    }

    [[nodiscard]] std::uint64_t position(std::uint32_t slot) const { return pos_.at(slot); }

private:
    // One lane's committed window, not yet applied to the engine: Engine::commit of its kept rows and the drafter
    // catch-up over them (spec_keep), run at the start of the next engine call on each rank, in commit order.
    struct Kept {
        std::uint32_t slot = 0, row0 = 0;
        std::uint64_t pos = 0;
        std::uint32_t keep = 0;
        std::vector<std::uint32_t> catch_up;
    };
    void settle_keeps() {
        for (const auto& k : kept_)
            ops_.spec_keep(k.slot, k.row0, k.pos, k.keep, std::span<const std::uint32_t>(k.catch_up));
        kept_.clear();
    }
    [[nodiscard]] bool drafts_on() const noexcept { return cfg_.kmax != 0U; }
    [[nodiscard]] bool usable(std::uint32_t slot) const {
        const auto& st = ops_.spec_state(slot);
        return st.seeded && !st.disabled && st.p == pos_[slot] && !st.drafts.empty();
    }
    void check_slot(std::uint32_t slot) const {
        if (slot >= cfg_.slots) throw std::out_of_range("GLM cohort decoder: slot out of range");
    }
    static void check_rows(const SpecStageOut& v, std::size_t rows) {
        if (v.id.size() < rows || v.flag.size() < rows)
            throw std::runtime_error("GLM cohort decoder: verify returned a wrong row count");
    }
    [[nodiscard]] WireRow row(std::uint32_t slot, std::uint32_t token, std::uint32_t j) const {
        const std::uint64_t pos = pos_[slot] + j;
        if (pos + 1U >= cfg_.capacity) throw std::invalid_argument("GLM cohort decoder: row past the slot capacity");
        return WireRow{slot, token, pos};
    }
    void order_by_slot(const std::vector<std::uint32_t>& window) {
        order_.resize(window.size());
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        std::ranges::sort(order_, [&](std::size_t a, std::size_t b) { return window[a] < window[b]; });
        for (std::size_t r = 0; r < window.size(); ++r) {
            check_slot(window[order_[r]]);
            if (r != 0U && window[order_[r]] == window[order_[r - 1U]])
                throw std::invalid_argument("GLM cohort decoder: two rows of one slot in a step");
        }
    }

    Ops& ops_;
    CohortDecoderConfig cfg_;
    std::vector<std::uint64_t> pos_;  // per slot: the next position (rows committed)
    std::uint64_t prompt_rows_ = 0;
    std::vector<std::size_t> order_, lane_order_;
    std::vector<WireRow> rows_;
    std::vector<std::uint32_t> lane_offset_, staged_row0_, catch_up_;
    SpecStageOut staged_out_;
    bool staged_ = false;
    std::vector<Kept> kept_;  // committed windows the next engine call settles (commit order)
};

// The shared decoder's scheduling data for the GLM pair: drafts are the MTP chain only (no context drafts, as the
// lead), at most kmax per window; the row-cost prior is the lead's G2 seed (30 + 11 * rows + 2.5 * windows ms) until
// the decoder's own fit of the observed steps replaces it; one prompt slice = one lead chunk between decode rounds.
// Prompt pacing = the lead's PrefillInterleave base: a chunk owes the decoding requests ONE decode round
// (PrefillDecodeDebt), so every step runs one prompt slice and one decode pass. That is prompt_share 0 (no time
// debt); the default share 1 holds the next admission until the decoders got as many ms as the prompt pass took,
// i.e. ~prompt_ms / step_ms rounds (a 33-row GLM pair prompt ~360-460 ms vs a 1-lane step ~80 ms: ~5 rounds).
[[nodiscard]] inline ::strix::serve::CohortConfig glm_cohort_scheduling(const CohortDecoderConfig& c) {
    ::strix::serve::CohortConfig config;
    config.context_draft = false;
    config.max_draft = c.kmax;
    config.prior = ::strix::serve::CycleCost{30.0, 11.0, 2.5, 0.0};
    config.prompt_slice = c.prefill_chunk != 0U ? c.prefill_chunk : static_cast<std::uint32_t>(c.capacity);
    config.prompt_share = 0.0;
    // Draft depth per live lane count = the lane's fair share of the step's spare rows, ceil((kMaxRows - live) / live),
    // 0 once a draft per lane no longer fits (2 * live > kMaxRows: the G2 rule, plain steps). Every proposed draft is
    // one MTP forward on both ranks before the row plan runs; the lead drafts lazily (draft_round only for a row its
    // cost model buys), so a deeper chain than the forward can verify is pure cost (C4: 12 drafts for 4 spare rows).
    config.max_draft_by_live.resize(kMaxRows);
    for (std::uint32_t live = 1; live <= kMaxRows; ++live)
        config.max_draft_by_live[live - 1U] =
            2U * live > kMaxRows ? 0U : std::min(c.kmax, (kMaxRows - live + live - 1U) / live);
    return config;
}

// The decoder bound to the shared backend: the prefill policy hands each call its prompt's total rows.
template <class Ops>
[[nodiscard]] std::unique_ptr<FixedKvCohort<GlmCohortDecoder<Ops>>> make_glm_cohort(Ops& ops, CohortDecoderConfig config) {
    using Decoder = GlmCohortDecoder<Ops>;
    auto decoder = std::make_unique<Decoder>(ops, config);
    const auto lanes = config.slots;
    const auto context = static_cast<std::uint32_t>(std::min<std::uint64_t>(config.capacity, ~std::uint32_t{0}));
    return std::make_unique<FixedKvCohort<Decoder>>(
        std::move(decoder), context, kMaxRows, lanes,
        [](Decoder& d, std::uint64_t prompt_rows, bool /*first*/) { d.set_prompt_rows(prompt_rows); });
}

}  // namespace strix::glm::serve
