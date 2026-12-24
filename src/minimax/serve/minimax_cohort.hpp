#pragma once
// MiniMax served decode on the shared multi-request decoder (default route with two or more slots, default_route; STRIX_MM_SERVE_COHORT=0 / =1 on a rank forces the private lead / this route).
//
// Adapter only: the scheduling is serve::CohortDecoder, the slot contract serve::FixedKvCohort and the pair
// replication serve::ReplicatedCohort (rank 0 schedules, rank 1 makes the same backend calls in the same order). This
// file binds the engine's calls to the FixedKvCohort decoder traits and assembles the two rank sides:
//  - prefill_slot_first: one request's WHOLE prompt in one engine prefill (the prompt slice covers the context), the
//    first id is the prefill's greedy pick (the emits-first route, as the private lead's prefill units).
//  - prefill_group_first: whole cold prompts of several lanes in the engine's multi-slot prefill (Engine::prefill_slots:
//    units of the interleaved prefill group width, one head call; each member == its prefill_slot_first run), offered
//    through prefill_group_capacity / prefill_route_class to the shared scheduler's plan_prefill_group.
//  - decode_slots: ONE engine step of <= 8 rows {slot, token, frontier} for the lanes of a round.
//  - stage_slot_rows / commit_slot_rows: the draft windows of several lanes (the shared context drafts, the private
//    lead's prompt lookup, and the device drafter's) in ONE engine step; the KV is positional, so a commit only moves
//    each slot's frontier by its kept rows and a discard leaves nothing to undo (rejected rows are overwritten by the
//    slot's next rows before any row reads them, as the private lead's `pos += accepted + 1`).
//  - propose_slot: the DSpark device drafter's block from the lane's pending token (a two-rank forward: collective).
//    A lane holds a drafter context as the private lead keeps one: asked by the request (bind_slot trait word 0, rank 0's
//    admission prior, drafter_trait) while fewer than `drafter_inflight` contexts are live; an excess admission declines
//    DSpark on the new slot without retiring existing live contexts. The engine's draft taps are on while a context lives
//    (always with taps_always).
//    Greedy steps use the runner's append mask. A scored pass owns its tap buffer until the final keep arrives.
//  - sample_slot_row(s): the pair sampling of the step's rows (strix/serve/pair_sampling.hpp through the runner: the
//    follower sends its vocabulary slice, rank 0 decides). A collective call: ReplicaOptions::collective_reads.
//  - release_slot: the slot's frontier returns to 0 and its drafter context is retired.
// Collective engine calls (both ranks must make them): prefill, step (the forward's own exchanges), draft (the
// drafter's candidate exchange) and sampling (slice exchange). Rank-local: frontiers, drafter-context and taps state,
// all derived from the replicated calls, so both ranks hold the same state; commits ride the next replica message.
//
// Native is the engine's call surface (the production binding wraps the runner; tests bind a host fake):
//   std::uint32_t slots() const;  bool drafter() const;  void set_taps(bool on);  void retire(std::uint64_t mask);
//   std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool context);
//   unsigned group_width() const;  std::uint64_t group_member_rows() const;  bool int4_regime(std::uint64_t rows) const;
//   void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
//                      std::span<std::uint32_t> firsts);
//   std::vector<std::uint32_t> step(std::span<const engine::Row> rows, std::uint64_t append);
//   void draft(std::uint32_t slot, std::uint32_t anchor, std::uint64_t pos, std::vector<std::uint32_t>& tokens,
//              std::vector<double>& probability);
//   void sample_outputs(std::size_t rows, std::uint32_t mask, std::span<const serve::PairSamplingRow> choices,
//                       std::span<std::uint32_t> out);
// Optional lane state (the shared KV home): std::vector<std::uint8_t> export_state(slot, rows),
//   void import_state(slot, rows, captured_rows, bytes), std::size_t state_row_bytes() const.
// The link side (control_link) needs exchange_bytes(out, in, bytes) and abort(why) of the engine.
#include "minimax/dspark/minimax_auto.hpp"
#include "minimax/dspark/minimax_dspark.hpp"
#include "strix/dist/exchange_transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/minimax/prefill_types.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/pair_sampling.hpp"
#include "strix/serve/pair_round_pricing.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/spec/verify/pair_round.hpp"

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

inline constexpr std::uint32_t kStepRows = 8;  // native attention tile and legacy target workspace

[[nodiscard]] inline std::uint32_t score_rows(std::uint32_t target_rows) {
    return strix::serve::wide_cohort_rows_enabled() ? target_rows : std::min(target_rows, kStepRows);
}
// Prompt route classes of the grouped prefill (bits: PrefillGroupCapacity::rejected_class_mask): a prompt of one engine
// chunk on the EXL3 route groups; a longer prompt or one in the INT4 regime runs alone.
inline constexpr std::uint32_t kRouteGroup = 1U, kRouteSolo = 2U;
// The family's short-prompt limit for grouping (PrefillGroupPolicy::short_rows: prompts below it group). A pair pass
// has a large fixed part (198-row prompt 830 ms, 8K 1.49 ms/row: fit ~550 ms + ~1.4 ms/row): grouping saves one fixed
// part per member and holds the first member's first id for the unit; at 1024 rows the fixed part is still ~28 %.
inline constexpr std::uint32_t kGroupShortRows = 1025U;

// Both ranks build the decoder with the same options (pair-agreed data: capacity, drafter mode and in-flight cap).
struct Options {
    std::uint64_t capacity = 0;          // positions per slot
    bool sampling = false;               // pair sampling agreed
    std::uint32_t drafter_inflight = 0;  // live lanes that may hold drafter contexts (0 = no device drafts)
    bool taps_always = false;            // DSpark mode on: the draft taps stay on
    std::uint64_t reuse_rows = 0;        // retained prefixes: the engine's prefill reuse alignment (0 = no reuse)
    std::uint64_t state_budget = 0;      // agreed per-rank host budget for retained state
    strix::serve::PairLaneSpec lane_spec = strix::serve::PairLaneSpec::legacy;
    std::uint32_t step_rows = kStepRows;
    bool single_slot_copy_verify = false;
};

template <class Native>
class Decoder {
public:
    Decoder(Native& native, Options options) : native_(native), options_(options), taps_(options.taps_always) {
        if (options_.step_rows < kStepRows || options_.step_rows > exec::kCohortTableMaxRows)
            throw std::invalid_argument("minimax cohort: invalid target row capacity");
    }

    void allocate_slots(std::uint32_t lanes) {
        resolve_stage();
        const auto limit = wide() ? strix::serve::kPairLaneSpecSlots
                                  : std::min(strix::serve::kPairLaneSpecSlots, options_.step_rows);
        if (lanes == 0U || lanes > native_.slots() || lanes > limit)
            throw std::invalid_argument("minimax cohort: invalid slot count");
        frontier_.assign(lanes, 0U);
        pending_.assign(lanes, 0U);
        live_.assign(lanes, false);
        context_.assign(lanes, false);
        bindings_.assign(lanes, {});
        prefixes_.assign(lanes, {});
        restored_.assign(lanes, 0U);
        restored_context_.assign(lanes, false);
        resident_draft_contexts_.assign(lanes, std::nullopt);
        prefill_draft_contexts_.assign(lanes, std::nullopt);
    }

private:
    static constexpr bool has_draft_context_io() noexcept {
        return requires(Native& n, std::uint32_t slot, const dspark::ContextSnapshot& s, std::uint64_t frontier) {
            { n.export_draft_context(slot) } -> std::convertible_to<dspark::ContextSnapshot>;
            n.import_draft_context(slot, s, frontier);
        };
    }
    static constexpr bool has_boundary_draft_context_export() noexcept {
        return requires(Native& n, std::uint32_t slot, std::uint64_t rows) {
            { n.export_draft_context(slot, rows) } -> std::convertible_to<dspark::ContextSnapshot>;
        };
    }
    [[nodiscard]] bool has_resident_draft_context(std::uint32_t slot, std::uint64_t frontier) const noexcept {
        if constexpr (!has_draft_context_io()) {
            return false;
        } else {
            return slot < resident_draft_contexts_.size() && resident_draft_contexts_[slot].has_value() &&
                   dspark::context_snapshot_covers(*resident_draft_contexts_[slot], frontier);
        }
    }
    [[nodiscard]] std::optional<dspark::ContextSnapshot> export_draft_context_at(
        std::uint32_t slot, std::uint64_t rows) {
        if constexpr (!has_draft_context_io()) {
            return std::nullopt;
        } else {
            if (rows == 0U || !context_[slot] || !drafter_enabled()) return std::nullopt;
            if (slot < prefill_draft_contexts_.size() && prefill_draft_contexts_[slot]) {
                if (auto trimmed = dspark::trim_context_snapshot(*prefill_draft_contexts_[slot], rows))
                    return trimmed;
            }
            dspark::ContextSnapshot snapshot;
            if constexpr (has_boundary_draft_context_export()) {
                snapshot = native_.export_draft_context(slot, rows);
            } else {
                snapshot = native_.export_draft_context(slot);
            }
            return dspark::trim_context_snapshot(snapshot, rows);
        }
    }
    // The follower receives only the restored prefix and one anchor. Keep
    // the original length so both ranks apply the same precision policy.
    struct Binding {
        bool wants = false, yields = false;
        std::uint32_t prompt_rows = 0;
        static Binding from(std::span<const std::uint32_t> traits) noexcept {
            return {!traits.empty() && traits[0] != 0U, traits.size() > 1U && traits[1] != 0U,
                    traits.size() > 2U ? traits[2] : 0U};
        }
    };
    [[nodiscard]] std::uint64_t match_prefix(std::uint32_t slot, std::span<const std::uint32_t> prompt,
                                             Binding request) const {
        if (slot >= prefixes_.size() || !options_.reuse_rows) return 0U;
        const auto rows = request.prompt_rows ? request.prompt_rows : prompt.size();
        if (rows < prompt.size() || rows >= options_.capacity) return 0U;
        const auto n = prefixes_[slot].match(prompt, options_.reuse_rows, native_.int4_regime(rows), false);
        if (n > 0U && request.wants && !request.yields && drafter_enabled() &&
            !has_resident_draft_context(slot, n))
            return 0U;
        return n;
    }
    void reset_prefix(std::uint32_t slot) {
        prefixes_[slot].reset(0, 0);
        restored_[slot] = 0;
        restored_context_[slot] = false;
        resident_draft_contexts_[slot].reset();
        prefill_draft_contexts_[slot].reset();
        draft_ready_[slot] = false;
        round_probabilities_[slot].clear();
    }

public:
    // The lane home probes unbound slots. Only a successful restore may
    // consume a yielding drafter request or move a committed frontier.
    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t slot, std::span<const std::uint32_t> prompt,
                                                     std::span<const std::uint32_t> traits) const noexcept {
        try { return match_prefix(slot, prompt, Binding::from(traits)); }
        catch (...) { return 0U; }  // a policy that cannot be inspected offers no hit
    }
    std::uint64_t restore_slot(std::uint32_t slot, std::span<const std::uint32_t> prompt) {
        check_slot(slot);
        const auto n = match_prefix(slot, prompt, bindings_[slot]);
        if (!n) return 0U;
        resolve_stage();
        if (context_[slot] || restored_context_[slot]) retire(std::uint64_t{1} << slot);
        restored_context_[slot] = false;
        prefill_draft_contexts_[slot].reset();
        bool restored_ctx = false;
        if constexpr (has_draft_context_io()) {
            if (bindings_[slot].wants && drafter_enabled() && resident_draft_contexts_[slot]) {
                if (auto trimmed = dspark::trim_context_snapshot(*resident_draft_contexts_[slot], n)) {
                    native_.import_draft_context(slot, *trimmed, n);
                    restored_ctx = true;
                }
            }
        }
        if (!restored_ctx) bindings_[slot].wants = false;
        restored_context_[slot] = restored_ctx;
        prefixes_[slot].reset(n, prefixes_[slot].regime());
        restored_[slot] = frontier_[slot] = n;
        return n;
    }
    void capture_slot(std::uint32_t slot, std::span<const std::uint32_t> committed) {
        check_slot(slot);
        if (options_.reuse_rows) {
            prefixes_[slot].capture(committed, options_.reuse_rows);
            if constexpr (has_draft_context_io()) {
                const auto aligned_rows = strix::serve::CohortPrefillPrefix::aligned(
                    std::min<std::uint64_t>(prefixes_[slot].written(), committed.size()), options_.reuse_rows);
                if (context_[slot] && drafter_enabled() && aligned_rows > 0U)
                    resident_draft_contexts_[slot] = export_draft_context_at(slot, aligned_rows);
                else
                    resident_draft_contexts_[slot].reset();
            }
        }
    }
    void bind_slot(std::uint32_t slot, std::uint64_t /*request_id*/, std::span<const std::uint32_t> traits) {
        check_slot(slot);
        bindings_[slot] = Binding::from(traits);
    }

    // The whole prompt in one engine prefill call. Bounded pieces beside decoding lanes step the same engine task
    // (prefill_slot_begin / _advance, strix/serve/stepped_prompt.hpp): a continuation slice of another cut is never
    // run, a piece only advances the whole prompt's task by its own chunk units.
    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        const auto admitted = admit_prefill(slot, tokens, first);
        const std::uint32_t next = native_.prefill(slot, tokens, admitted.pos0, admitted.context);
        return complete_prefill(slot, admitted, tokens.size(), next);
    }
    // Stepped prompts: the engine's prefill task of the whole prompt (the same begin and chunk units as prefill()).
    void prefill_slot_begin(std::uint32_t slot, std::span<const std::uint32_t> prompt)
        requires requires(Native& n, std::span<const std::uint32_t> p) { n.prefill_begin(std::uint32_t{}, p, std::uint64_t{}, bool{}); }
    {
        check_slot(slot);
        stepped_ = admit_prefill(slot, prompt, true);
        stepped_rows_ = prompt.size();
        stepped_open_ = true;
        native_.prefill_begin(slot, prompt, stepped_.pos0, stepped_.context);
    }
    bool prefill_slot_advance(std::uint32_t slot, std::uint64_t rows, std::uint32_t& next)
        requires requires(Native& n, std::uint32_t& id) { { n.prefill_advance(std::uint64_t{}, id) } -> std::convertible_to<bool>; }
    {
        check_slot(slot);
        resolve_stage();
        if (!native_.prefill_advance(rows, next)) return false;
        stepped_open_ = false;
        (void)complete_prefill(slot, stepped_, stepped_rows_, next);
        return true;
    }
    void prefill_slot_cancel(std::uint32_t slot)
        requires requires(Native& n) { n.prefill_cancel(); }
    {
        check_slot(slot);
        native_.prefill_cancel();
        stepped_open_ = false;
        frontier_[slot] = 0U;
        reset_prefix(slot);
        sync_taps(false);
    }

private:
    struct PrefillAdmission {
        std::uint64_t pos0 = 0;
        bool context = false;
    };
    // The admission of one prompt (restored rows, drafter contexts, taps), shared by the whole and the stepped calls.
    PrefillAdmission admit_prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        const std::uint64_t pos0 = first ? 0U : restored_[slot];
        const bool had_restored_context = !first && restored_context_[slot];
        restored_[slot] = 0U;
        restored_context_[slot] = false;
        if (!first && pos0 == 0U) throw std::logic_error("minimax cohort: a prompt is read by ONE prefill call");
        if (tokens.empty()) throw std::invalid_argument("minimax cohort: empty prompt");
        resolve_stage();
        if (bindings_[slot].prompt_rows && pos0 + tokens.size() != bindings_[slot].prompt_rows)
            throw std::invalid_argument("minimax cohort: prefill differs from the bound prompt length");
        reset_prefix(slot);
        if (context_[slot]) retire(std::uint64_t{1} << slot);  // a reused slot never inherits a context
        const auto active_contexts = static_cast<std::uint32_t>(std::count(context_.begin(), context_.end(), true));
        bool context = false;
        if (drafter_enabled()) {
            // Excess admissions decline DSpark only for the new slot so existing live slots keep their contexts.
            context = (pos0 == 0U || had_restored_context) && bindings_[slot].wants &&
                      active_contexts < options_.drafter_inflight;
        }
        bindings_[slot].wants = false;
        sync_taps(context);
        frontier_[slot] = pos0;
        return {pos0, context};
    }
    std::uint32_t complete_prefill(std::uint32_t slot, PrefillAdmission admitted, std::uint64_t rows, std::uint32_t next) {
        const std::uint64_t pos0 = admitted.pos0;
        const bool context = admitted.context;
        frontier_[slot] = pos0 + rows;
        prefixes_[slot].reset(frontier_[slot], options_.reuse_rows && native_.int4_regime(frontier_[slot]));
        pending_[slot] = next;
        live_[slot] = true;
        context_[slot] = context;
        if constexpr (has_draft_context_io() && !has_boundary_draft_context_export()) {
            prefill_draft_contexts_[slot].reset();
            const auto aligned_rows = strix::serve::CohortPrefillPrefix::aligned(frontier_[slot], options_.reuse_rows);
            if (context && drafter_enabled() && aligned_rows > 0U)
                prefill_draft_contexts_[slot] =
                    dspark::trim_context_snapshot(native_.export_draft_context(slot), aligned_rows);
        }
        last_rows_ = 1U;  // the prefill's last row is the readable score row 0
        return next;
    }
    PrefillAdmission stepped_{};
    std::uint64_t stepped_rows_ = 0;
    bool stepped_open_ = false;

public:

    // Grouped whole prompts (FixedKvCohort's emits-first group route): the engine's multi-slot prefill. Each member's
    // state and first id are those of prefill_slot_first(slot, prompt, true): cold prompts only (a restored prefix
    // restarts one lane's prefill, the scheduler never groups it), and no member keeps a drafter context: a group
    // admits >= 2 lanes, so with drafter_inflight <= 1 the solo calls would have retired every context before any
    // decode (the admission rule of prefill_slot_first). When drafter_inflight >= 2, Engine::prefill_slots clears
    // tap_sink and run_unit has no per-member tap buffers, so grouped prefill is refused to preserve DSpark contexts.
    // Score rows: member i is row i (sample_slot_rows reads them like a step's rows).
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        strix::serve::PrefillGroupCapacity c;
        const unsigned width = native_.group_width();
        if (width < 2U || (drafter_enabled() && options_.drafter_inflight >= 2U)) {
            c.members = 0U;
            c.reason = width < 2U
                           ? "minimax: no interleaved multi-slot prefill unit"
                           : "minimax: grouped prefill cannot capture per-member drafter taps (drafter_inflight >= 2)";
            return c;
        }
        const std::uint64_t lanes = std::min<std::uint64_t>(frontier_.size(), kStepRows);  // one head call's rows
        c.members = lanes;
        c.member_rows = native_.group_member_rows();
        c.rows = lanes * c.member_rows;
        c.passes = static_cast<std::uint32_t>((lanes + width - 1U) / width);  // engine units of `width` members
        c.max_members_per_pass = std::min<std::uint64_t>(lanes, width);
        c.max_rows_per_pass = c.max_members_per_pass * c.member_rows;
        c.rejected_class_mask = kRouteSolo;
        c.reason = "minimax-multi-slot-prefill";
        return c.with_opt_in_burst(c.rows);
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const {
        return rows == 0U || rows > native_.group_member_rows() || native_.int4_regime(rows) ? kRouteSolo : kRouteGroup;
    }
    void prefill_group_first(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> firsts) {
        if (slots.size() < 2U || slots.size() > kStepRows || prompts.size() != slots.size() || firsts.size() != slots.size())
            throw std::logic_error("minimax cohort: a prompt group holds 2 .. 8 members");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check_slot(slots[i]);
            if (restored_[slots[i]] != 0U) throw std::logic_error("minimax cohort: a grouped prompt starts cold");
            if (prompts[i].empty() || prefill_route_class(prompts[i].size()) != kRouteGroup)
                throw std::invalid_argument("minimax cohort: a grouped prompt outside the group route");
            for (std::size_t j = 0; j < i; ++j)
                if (slots[j] == slots[i]) throw std::logic_error("minimax cohort: a slot twice in one group");
        }
        if (prefill_group_capacity().members < 2U) throw std::logic_error("minimax cohort: no grouped prefill offered");
        resolve_stage();
        if (drafter_enabled()) {  // retire only group member slots being overwritten; keep unrelated live contexts
            std::uint64_t mask = 0;
            for (const auto slot : slots)
                if (context_[slot]) mask |= std::uint64_t{1} << slot;
            if (mask != 0U) retire(mask);
        }
        for (const auto slot : slots) {
            reset_prefix(slot);
            bindings_[slot].wants = false;
        }
        sync_taps(false);
        native_.prefill_group(slots, prompts, firsts);
        for (std::size_t i = 0; i < slots.size(); ++i)
            (void)complete_prefill(slots[i], {}, prompts[i].size(), firsts[i]);
        last_rows_ = static_cast<std::uint32_t>(slots.size());
    }

    void decode_slots(const std::vector<std::uint32_t>& slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        strix::serve::check_slot_decode(kWho, slots, tokens.size(), top.size(), limits());
        if (!wide() || deferred_taps_) resolve_stage();
        else for (const auto& lane : staged_) {
            if (std::ranges::find(slots, lane.slot) != slots.end())
                throw std::logic_error("minimax cohort: decode of a staged slot");
        }
        decode_work_ = {};
        for (std::size_t first = 0; first < slots.size(); first += options_.step_rows) {
            const auto count = std::min<std::size_t>(options_.step_rows, slots.size() - first);
            decode_pass(std::span(slots).subspan(first, count), tokens.subspan(first, count), top.subspan(first, count));
            count_pass(decode_work_, count);
        }
    }

    void decode_pass(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                     std::span<std::uint32_t> top) {
        rows_.clear();
        std::uint64_t append = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            rows_.push_back({slots[i], tokens[i], frontier_[slots[i]]});
            if (context_[slots[i]]) append |= std::uint64_t{1} << slots[i];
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
                         std::span<std::uint32_t> top, bool reads_scores = false) {
        resolve_stage();
        strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(), limits());
        if (reads_scores && (!options_.sampling || tokens.size() > max_mixed_score_rows()))
            throw std::logic_error("minimax cohort: sampled windows require one readable verify pass");
        mixed_work_ = {};
        strix::serve::for_each_slot_pass(lanes, options_.step_rows, [&](std::size_t first, std::size_t count,
                                                             std::size_t offset, std::size_t rows) {
            stage_pass(lanes.subspan(first, count), tokens.subspan(offset, rows), top.subspan(offset, rows), reads_scores);
            count_pass(mixed_work_, rows);
        });
        staged_.assign(lanes.begin(), lanes.end());
        staged_top_.assign(top.begin(), top.end());
        last_rows_ = reads_scores ? static_cast<std::uint32_t>(tokens.size()) : 0U;
    }

    void stage_pass(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top, bool reads_scores) {
        rows_.clear();
        std::uint64_t append = 0;
        std::size_t at = 0;
        for (const auto& lane : lanes) {
            for (std::uint32_t r = 0; r < lane.rows; ++r, ++at)
                rows_.push_back({lane.slot, tokens[at], frontier_[lane.slot] + r});
            if (context_[lane.slot]) append |= std::uint64_t{1} << lane.slot;
        }
        // A scored window fits one pass. Its sampled prefix can be longer or
        // shorter than the greedy match, so retain the native taps in place.
        run(top, reads_scores ? 0U : append);
        deferred_taps_ = reads_scores ? append : 0U;
    }

    void commit_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> /*tokens*/,
                          std::span<const std::uint32_t> keep) {
        if (staged_.empty()) throw std::logic_error("minimax cohort: commit without a staged pass");
        if (lanes.size() != staged_.size())
            throw std::logic_error("minimax cohort: commit lanes differ from the staged pass");
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (lanes[i].slot != staged_[i].slot || lanes[i].rows != staged_[i].rows)
                throw std::logic_error("minimax cohort: commit lanes differ from the staged pass");
        }
        strix::serve::check_slot_keeps(kWho, lanes, keep);
        if (deferred_taps_) native_.commit_taps(rows_, deferred_taps_, lanes, keep);
        deferred_taps_ = 0U;
        last_rows_ = 0U;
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

    [[nodiscard]] std::uint32_t max_mixed_rows() const { return options_.step_rows; }
    [[nodiscard]] bool mixed_slot_scores_supported() const { return options_.sampling; }
    [[nodiscard]] bool mixed_window_sampling_enabled() const {
        return strix::serve::wide_cohort_rows_enabled() || max_mixed_round_rows() == max_mixed_rows();
    }
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const { return score_rows(options_.step_rows); }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const {
        return strix::serve::pair_round_rows(options_.lane_spec, static_cast<std::uint32_t>(frontier_.size()), options_.step_rows);
    }
    [[nodiscard]] std::uint32_t max_slot_window() const {
        return options_.single_slot_copy_verify ? options_.step_rows : kStepRows;
    }
    [[nodiscard]] strix::serve::CohortVerifyWork mixed_slot_work() const { return mixed_work_; }
    [[nodiscard]] strix::serve::CohortVerifyWork decode_slot_work() const { return decode_work_; }

    // The device drafter: a block from the lane's pending token at its frontier, for lanes holding a context. Asked by
    // the scheduler each round: true only while a context lives, so rounds without one send no proposal calls.
    [[nodiscard]] bool drafter_enabled() const { return options_.drafter_inflight != 0U && native_.drafter(); }
    [[nodiscard]] bool device_drafts() const {
        return drafter_enabled() && std::find(context_.begin(), context_.end(), true) != context_.end();
    }
    [[nodiscard]] bool proposes_in_round() const {
        if (batch_drafts()) return true;
        if constexpr (requires { native_.owns_draft_slots(); }) return native_.owns_draft_slots();
        else return false;
    }
    void propose_slots(std::span<const strix::serve::CohortProposal> proposals) {
        for (const auto& proposal : proposals) {
            if (proposal.output == strix::serve::CohortOutput::sampled) {
                check_slot(proposal.lane);
                pending_[proposal.lane] = proposal.pending;
            }
        }
        if constexpr (requires { native_.draft_batch(proposals, std::span(round_drafts_), std::span(round_probabilities_)); } ||
                      requires { native_.draft_batch(proposals, std::span(round_drafts_)); }) {
            if (batch_drafts()) {
                resolve_stage();
                draft_ready_.fill(false);
                for (auto& prob : round_probabilities_) prob.clear();
                std::array<strix::serve::CohortProposal, strix::serve::kPairLaneSpecSlots> lanes{};
                std::size_t count = 0;
                for (auto proposal : proposals) {
                    const auto slot = proposal.lane;
                    check_slot(slot);
                    if (!context_[slot] || proposal.room == 0U || !draft_position(slot)) continue;
                    proposal.pending = pending_[slot];
                    proposal.position = frontier_[slot];
                    lanes.at(count++) = proposal;
                }
                if constexpr (requires { native_.draft_batch(std::span(lanes).first(count), std::span(round_drafts_),
                                                             std::span(round_probabilities_)); }) {
                    native_.draft_batch(std::span(lanes).first(count), std::span(round_drafts_),
                                        std::span(round_probabilities_));
                } else {
                    native_.draft_batch(std::span(lanes).first(count), std::span(round_drafts_));
                }
                for (const auto& lane : std::span(lanes).first(count)) draft_ready_[lane.lane] = true;
                return;
            }
        }
        if constexpr (requires { native_.owns_draft_slots(); }) {
            if (!native_.owns_draft_slots()) return;
            resolve_stage();
            draft_ready_.fill(false);
            std::array<strix::spec::pair_round::SlotDraft, kStepRows> lanes{};
            std::array<std::array<std::uint32_t, dspark::block>, kStepRows> results{};
            std::size_t count = 0;
            for (const auto& proposal : proposals) {
                const auto slot = proposal.lane;
                check_slot(slot);
                if (context_[slot] && proposal.room != 0U && draft_position(slot)) {
                    if (count == lanes.size()) throw std::logic_error("MiniMax slot draft: too many lanes");
                    lanes[count++] = {slot, pending_[slot], frontier_[slot]};
                }
            }
            native_.draft_owned_slots(std::span(lanes).first(count), std::span(results).first(count));
            for (std::size_t i = 0; i < count; ++i) {
                round_drafts_[lanes[i].slot] = results[i];
                draft_ready_[lanes[i].slot] = true;
            }
        }
    }
    [[nodiscard]] bool propose_slot_local(std::uint32_t slot, std::uint32_t room) const {
        return proposes_in_round() && slot < draft_ready_.size() &&
            (draft_ready_[slot] || room == 0U || !context_[slot] || !draft_position(slot));
    }
    void propose_slot(const strix::serve::CohortProposal& proposal, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(proposal.lane);
        if (proposal.output == strix::serve::CohortOutput::sampled) pending_[proposal.lane] = proposal.pending;
        propose_slot(proposal.lane, proposal.room, tokens, probability);
    }
    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(slot);
        tokens.clear();
        probability.clear();
        if (!context_[slot] || room == 0U || !draft_position(slot)) return;
        resolve_stage();
        if (draft_ready_[slot]) {
            const auto& draft = round_drafts_[slot];
            tokens.assign(draft.begin(), draft.end());
            probability = std::move(round_probabilities_[slot]);
            round_probabilities_[slot].clear();
            draft_ready_[slot] = false;
        } else if constexpr (requires { native_.owns_draft_slots(); }) {
            if (native_.owns_draft_slots()) {
                const strix::spec::pair_round::SlotDraft lane{slot, pending_[slot], frontier_[slot]};
                std::array<std::uint32_t, dspark::block> draft{};
                native_.draft_owned_slots(std::span(&lane, 1), std::span(&draft, 1));
                tokens.assign(draft.begin(), draft.end());
            } else native_.draft(slot, pending_[slot], frontier_[slot], tokens, probability);
        } else native_.draft(slot, pending_[slot], frontier_[slot], tokens, probability);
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
    std::uint32_t sample_slot_window_row(std::uint32_t slot, std::uint32_t row, TokenSampler& sampler,
                                         std::uint64_t position) {
        std::uint32_t offset = 0;
        for (const auto& group : staged_) {
            if (group.slot == slot && row < group.rows)
                return sample_slot_row(offset + row, sampler, position);
            offset += group.rows;
        }
        throw std::logic_error("minimax cohort: no scored row for the staged slot");
    }
    // One pair sampling call over the last call's rows (the private path's per-step sample mask).
    void sample_slot_rows(std::span<strix::serve::CohortSample> samples) {
        if (!options_.sampling) throw std::logic_error("minimax cohort: sampling is not agreed on this pair");
        strix::serve::sample_cohort_pair_rows(samples, last_rows_, [&](const auto& mask, auto choices, auto out) {
            if constexpr (requires { native_.sample_outputs(last_rows_, mask, choices, out); })
                native_.sample_outputs(last_rows_, mask, choices, out);
            else
                native_.sample_outputs(last_rows_, strix::serve::sampling_row_wire_mask(mask), choices, out);
        });
    }

    // Lane state of the shared KV home (CohortLaneStore through FixedKvCohort capture_lane / restore_lane): each rank
    // keeps its own share, the slot's K / V / index rows (Engine::export_rows layout), read and installed rank-locally
    // in the replicated call order. Offered when the native exports rows and prefix reuse is agreed (the runner's
    // resident frontier is what lets a prefill restart past row 0). A restore covers whole reuse-aligned prefixes
    // only, so the continuation prefill tiles like the cold one and every id equals the cold run; any other row count
    // is refused (the lane prefills cold). Decode rows are not prefill bits: decode_rows_reusable is false.
    [[nodiscard]] bool slot_state_supported() const {
        if constexpr (requires { native_.export_state(0U, std::uint64_t{}); }) return options_.reuse_rows != 0U;
        else return false;
    }
    [[nodiscard]] bool decode_rows_reusable() const { return false; }
    [[nodiscard]] std::uint64_t slot_prefill_rows(const strix::session::RankState& state) const {
        const auto* image = static_cast<const SlotImage*>(state.owner.get());
        return image ? image->prefill_rows : 0U;
    }
    // a restore ends at a multiple of the engine's prefill reuse rows, so the follow-up prefill tiles like the cold one
    [[nodiscard]] std::uint64_t restore_alignment() const { return std::max<std::uint64_t>(options_.reuse_rows, 1U); }
    [[nodiscard]] strix::session::RankState capture_slot_state(std::uint32_t slot, std::uint64_t rows,
                                                               strix::serve::CohortBackend::LaneStatePurpose /*purpose*/) {
        check_slot(slot);
        if constexpr (requires { native_.export_state(0U, std::uint64_t{}); }) {
            if (rows == 0U || rows > frontier_[slot])
                throw std::invalid_argument("minimax cohort: a slot state is captured inside the slot's frontier");
            resolve_stage();
            auto image = std::make_shared<SlotImage>();
            image->bytes = native_.export_state(slot, rows);
            image->prefill_rows = std::min(rows, prefixes_[slot].written());
            image->int4 = prefixes_[slot].regime() != 0U;
            if constexpr (has_draft_context_io()) {
                const auto draft_rows =
                    strix::serve::CohortPrefillPrefix::aligned(image->prefill_rows, options_.reuse_rows);
                if (context_[slot] && drafter_enabled() && draft_rows > 0U)
                    image->draft_context = export_draft_context_at(slot, draft_rows);
            }
            strix::session::RankState state;
            state.bytes = image->bytes.size();
            state.owner = std::move(image);
            return state;
        } else {
            throw std::logic_error("minimax cohort: no slot state on this native");
        }
    }
    // The v2 image contains [prefill rows u64 LE][flags u8 (bit0=INT4, bit1=draft_context)][rank-local planes][optional draft_context].
    [[nodiscard]] std::string slot_state_layout() const {
        if constexpr (requires { native_.state_layout(); }) return native_.state_layout();
        else return "minimax-slot-rows-v2";
    }
    [[nodiscard]] std::vector<std::uint8_t> encode_slot_state(const strix::session::RankState& state) const {
        const auto* image = static_cast<const SlotImage*>(state.owner.get());
        if (image == nullptr) throw std::invalid_argument("minimax cohort: an empty slot state");
        const bool has_draft = image->draft_context.has_value();
        const std::size_t draft_bytes = has_draft ? dspark::kContextSnapshotWireBytes : 0U;
        std::vector<std::uint8_t> out(9U + image->bytes.size() + draft_bytes);
        for (unsigned b = 0; b < 8U; ++b) out[b] = static_cast<std::uint8_t>(image->prefill_rows >> (8U * b));
        out[8] = static_cast<std::uint8_t>((image->int4 ? 1U : 0U) | (has_draft ? 2U : 0U));
        std::copy(image->bytes.begin(), image->bytes.end(), out.begin() + 9);
        if (has_draft) {
            const auto& snap = *image->draft_context;
            if (snap.k.size() != dspark::kContextSnapshotKvElements ||
                snap.v.size() != dspark::kContextSnapshotKvElements ||
                snap.positions.size() != dspark::window)
                throw std::invalid_argument("minimax cohort: invalid draft context snapshot geometry");
            std::size_t off = 9U + image->bytes.size();
            const auto put_u16 = [&](std::uint16_t val) {
                out[off++] = static_cast<std::uint8_t>(val & 0xFFU);
                out[off++] = static_cast<std::uint8_t>((val >> 8U) & 0xFFU);
            };
            for (const auto v : snap.k) put_u16(v);
            for (const auto v : snap.v) put_u16(v);
            for (const auto pos : snap.positions) {
                const auto u = static_cast<std::uint64_t>(pos);
                for (unsigned b = 0; b < 8U; ++b) out[off++] = static_cast<std::uint8_t>((u >> (8U * b)) & 0xFFU);
            }
        }
        return out;
    }
    [[nodiscard]] strix::session::RankState decode_slot_state(std::vector<std::uint8_t> bytes) const {
        if (bytes.size() <= 9U || bytes[8] > 3U) throw std::runtime_error("minimax cohort: invalid slot state header");
        const bool has_draft = (bytes[8] & 2U) != 0U;
        const std::size_t draft_bytes = has_draft ? dspark::kContextSnapshotWireBytes : 0U;
        if (bytes.size() <= 9U + draft_bytes)
            throw std::runtime_error("minimax cohort: invalid slot state header");
        auto image = std::make_shared<SlotImage>();
        for (unsigned b = 0; b < 8U; ++b) image->prefill_rows |= std::uint64_t{bytes[b]} << (8U * b);
        image->int4 = (bytes[8] & 1U) != 0U;
        const std::size_t kv_end = bytes.size() - draft_bytes;
        image->bytes.assign(bytes.begin() + 9, bytes.begin() + static_cast<std::ptrdiff_t>(kv_end));
        if constexpr (requires { native_.state_row_bytes(); }) {
            const auto width = native_.state_row_bytes();
            if (!width || image->bytes.size() % width || image->bytes.size() / width > options_.capacity ||
                image->prefill_rows > image->bytes.size() / width)
                throw std::runtime_error("minimax cohort: a slot state file of another row size");
        }
        if (has_draft) {
            dspark::ContextSnapshot snap;
            snap.k.resize(dspark::kContextSnapshotKvElements);
            snap.v.resize(dspark::kContextSnapshotKvElements);
            snap.positions.resize(dspark::window);
            std::size_t off = kv_end;
            const auto get_u16 = [&]() -> std::uint16_t {
                const std::uint16_t lo = bytes[off++];
                const std::uint16_t hi = bytes[off++];
                return static_cast<std::uint16_t>(lo | (hi << 8U));
            };
            for (auto& v : snap.k) v = get_u16();
            for (auto& v : snap.v) v = get_u16();
            for (auto& pos : snap.positions) {
                std::uint64_t u = 0;
                for (unsigned b = 0; b < 8U; ++b) u |= std::uint64_t{bytes[off++]} << (8U * b);
                pos = static_cast<std::int64_t>(u);
            }
            const auto draft_rows = options_.reuse_rows
                ? strix::serve::CohortPrefillPrefix::aligned(image->prefill_rows, options_.reuse_rows)
                : image->prefill_rows;
            auto trimmed = draft_rows > 0U ? dspark::trim_context_snapshot(snap, draft_rows) : std::nullopt;
            if (!trimmed) throw std::runtime_error("minimax cohort: invalid draft context snapshot");
            image->draft_context = std::move(*trimmed);
        }
        strix::session::RankState state;
        state.bytes = image->bytes.size();
        state.owner = std::move(image);
        return state;
    }
    [[nodiscard]] bool restore_slot_state(std::uint32_t slot, const strix::session::RankState& state, std::uint64_t rows) {
        check_slot(slot);
        if constexpr (requires { native_.import_state(0U, std::uint64_t{}, std::uint64_t{}, std::span<const std::uint8_t>{}); }) {
            const auto& request = bindings_[slot];
            if (!options_.reuse_rows || !rows || rows % options_.reuse_rows || rows >= request.prompt_rows ||
                request.prompt_rows >= options_.capacity || !state.owner) return false;
            const auto* image = static_cast<const SlotImage*>(state.owner.get());
            if (rows > image->prefill_rows || image->int4 != native_.int4_regime(request.prompt_rows)) return false;
            std::optional<dspark::ContextSnapshot> restored_draft;
            if constexpr (has_draft_context_io()) {
                if (request.wants && drafter_enabled() && image->draft_context)
                    restored_draft = dspark::trim_context_snapshot(*image->draft_context, rows);
            }
            if (request.wants && drafter_enabled() && !request.yields && !restored_draft) return false;
            const auto* bytes = &image->bytes;
            const std::size_t row_bytes = native_.state_row_bytes();
            if (!row_bytes || state.bytes != bytes->size() || bytes->size() % row_bytes ||
                bytes->size() / row_bytes < rows || bytes->size() / row_bytes > options_.capacity) return false;
            resolve_stage();
            if (context_[slot] || restored_context_[slot]) retire(std::uint64_t{1} << slot);
            reset_prefix(slot);
            native_.import_state(slot, rows, bytes->size() / row_bytes, std::span<const std::uint8_t>(*bytes));
            if constexpr (has_draft_context_io()) {
                if (restored_draft) {
                    native_.import_draft_context(slot, *restored_draft, rows);
                    restored_context_[slot] = true;
                } else {
                    bindings_[slot].wants = false;
                }
            } else {
                bindings_[slot].wants = false;
            }
            restored_[slot] = frontier_[slot] = rows;
            prefixes_[slot].reset(rows, image->int4);
            return true;
        } else {
            return false;
        }
    }

    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        if (deferred_taps_) resolve_stage();
        const bool had_restored_context = restored_context_[slot];
        frontier_[slot] = 0U;
        live_[slot] = false;
        bindings_[slot] = {};
        restored_[slot] = 0U;
        restored_context_[slot] = false;
        draft_ready_[slot] = false;
        round_probabilities_[slot].clear();
        prefill_draft_contexts_[slot].reset();
        if (context_[slot] || had_restored_context) {
            retire(std::uint64_t{1} << slot);
            sync_taps(false);
        }
    }

    [[nodiscard]] std::uint64_t frontier(std::uint32_t slot) const { return frontier_.at(slot); }
    [[nodiscard]] bool context(std::uint32_t slot) const { return context_.at(slot); }
    [[nodiscard]] bool taps() const noexcept { return taps_; }

private:
    static constexpr const char* kWho = "minimax cohort";
    [[nodiscard]] strix::serve::SlotWindowLimits limits() const {
        return {static_cast<std::uint32_t>(frontier_.size()), max_slot_window(), max_mixed_round_rows()};
    }
    [[nodiscard]] bool wide() const { return options_.lane_spec != strix::serve::PairLaneSpec::legacy; }
    [[nodiscard]] bool batch_drafts() const { return options_.lane_spec == strix::serve::PairLaneSpec::speculate; }
    [[nodiscard]] bool draft_position(std::uint32_t slot) const {
        const auto pos = frontier_[slot];
        return pos < options_.capacity && options_.capacity - pos > dspark::block + 1U;
    }
    void count_pass(strix::serve::CohortVerifyWork& work, std::size_t rows) const {
        if (!wide()) return;
        const auto n = static_cast<std::uint32_t>(rows);
        ++work.passes;
        ++work.eager;
        work.physical_rows += n;
        work.max_pass_rows = std::max(work.max_pass_rows, n);
    }
    void check_slot(std::uint32_t slot) const {
        strix::serve::check_slot_index(kWho, slot, static_cast<std::uint32_t>(frontier_.size()));
    }
    // FixedKvCohort resolves every staged pass (commit or discard) before other work; a stage left open is a bug.
    void resolve_stage() const {
        if (!staged_.empty()) throw std::logic_error("minimax cohort: engine work while a staged pass is unresolved");
    }
    void retire(std::uint64_t mask) {
        native_.retire(mask);
        for (std::size_t s = 0; s < context_.size(); ++s)
            if ((mask >> s) & 1U) context_[s] = false;
    }
    // The draft taps follow the contexts (taps cost capture work in every call), between calls on both ranks.
    void sync_taps(bool opening) {
        const bool any = std::find(context_.begin(), context_.end(), true) != context_.end();
        // an open stepped prompt that opens a drafter context keeps the taps on until its task ends
        const bool stepping = stepped_open_ && stepped_.context;
        const bool want = options_.taps_always || (drafter_enabled() && (opening || any || stepping));
        if (want == taps_) return;
        native_.set_taps(want);
        taps_ = want;
    }
    void run(std::span<std::uint32_t> top, std::uint64_t append) {
        const auto next = native_.step(std::span<const engine::Row>(rows_), append);
        if (next.size() != rows_.size()) throw std::runtime_error("minimax cohort: step returned a wrong row count");
        for (std::size_t i = 0; i < next.size(); ++i) top[i] = next[i];
    }

    std::array<std::array<std::uint32_t, dspark::block>, strix::serve::kPairLaneSpecSlots> round_drafts_{};
    std::array<std::vector<double>, strix::serve::kPairLaneSpecSlots> round_probabilities_{};
    std::array<bool, strix::serve::kPairLaneSpecSlots> draft_ready_{};
    strix::serve::CohortVerifyWork mixed_work_{}, decode_work_{};
    Native& native_;
    Options options_;
    bool taps_ = false;
    std::vector<std::uint64_t> frontier_;          // committed positions per slot
    std::vector<std::uint32_t> pending_;           // the greedy pick at the frontier (the drafter's anchor)
    std::vector<bool> live_, context_;            // lane holds a request / a drafter context
    std::vector<Binding> bindings_;
    std::vector<strix::serve::CohortPrefillPrefix> prefixes_;
    struct SlotImage {                             // one rank's share of a slot state (the shared KV home's payload)
        std::vector<std::uint8_t> bytes;           // Engine::export_rows layout
        std::uint64_t prefill_rows = 0;            // leading rows a prefill wrote
        bool int4 = false;
        std::optional<dspark::ContextSnapshot> draft_context;  // DSpark context snapshot at prefill_rows (if live)
    };
    std::vector<std::uint64_t> restored_;          // rows restored for the slot's next prefill (0 = cold prefill)
    std::vector<bool> restored_context_;           // DSpark context snapshot restored for the slot's next prefill
    std::vector<std::optional<dspark::ContextSnapshot>> resident_draft_contexts_;  // resident same-slot snapshots
    std::vector<std::optional<dspark::ContextSnapshot>> prefill_draft_contexts_;   // prefill-boundary snapshots (1-arg native fallback)
    std::vector<engine::Row> rows_;                // the rows of the current engine step
    std::vector<strix::serve::SlotRows> staged_;   // the unresolved staged pass (empty = none)
    std::vector<std::uint32_t> staged_top_;        // its picks, for the pending token of each kept prefix
    std::uint64_t deferred_taps_ = 0;              // live contexts in the unresolved scored pass
    std::uint32_t last_rows_ = 0;                  // readable score rows of the last call (0 after commit)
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
    return std::make_unique<Backend<Native>>(std::make_unique<Decoder<Native>>(native, options), positions, options.step_rows,
                                             lanes, typename Backend<Native>::PrefillPolicy{},
                                             strix::serve::pair_round_rows(options.lane_spec, lanes, options.step_rows));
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
// The route's default by the server's slots (STRIX_MM_SERVE_COHORT unset; =1 / =0 force it on / off). One slot keeps
// the private lead: its lone lane runs the shared lane speculator (DSpark 7-row block and prompt lookup under one
// spec::ArmSelector, minimax_speculation.hpp), while this route's single lane only gets the round's context drafts
// (the adapter binds no lane_chain_drafter yet). Same node and command (cluster1, served B=1 greedy, 128 tokens):
// this route 27.75 tok/s with 2..4-row lookup windows and 158 of 334 traced steps carrying no draft row; the private
// lead 30.3 tok/s with 7-row DSpark blocks (48 cycles, 79 of 131 drafts kept). Two or more slots take this route.
[[nodiscard]] constexpr bool default_route(std::uint32_t slots) noexcept { return slots >= 2U; }

[[nodiscard]] inline strix::serve::CohortConfig config(
    std::uint64_t capacity, bool windows = true, std::uint32_t slots = kStepRows,
    strix::serve::PairLaneSpec lane_spec = strix::serve::PairLaneSpec::legacy, std::uint32_t step_rows = kStepRows,
    std::optional<std::uint32_t> lane_spec_cap = std::nullopt,
    const strix::serve::PairRoundPrices* prices = nullptr, bool short_first = true) {
    strix::serve::CohortConfig c;
    c.admission = short_first ? strix::serve::QueueSelection::short_first : strix::serve::QueueSelection::fifo;
    c.prompt_slice = context_positions(capacity);
    c.prompt_share = 0.0;
    c.sampled_drafts = windows && lane_spec != strix::serve::PairLaneSpec::plain;
    c.burst_admission = true;
    // Grouped whole prompts (Decoder::prefill_group_first): default on; STRIX_SERVE_PREFILL_GROUP=0 keeps one prefill per
    // prompt (STRIX_SERVE_PREFILL_GROUP_MEMBERS / _ROWS narrow it). A group stays within the engine's capacity.
    const auto env = [](const char* name) {
        const char* v = strix::envcfg::text(name);
        return std::string(v == nullptr ? "" : v);
    };
    c.prompt_group = strix::serve::PrefillGroupPolicy::from_env(env, strix::serve::PrefillGroupPolicy::Mode::automatic,
                                                                kGroupShortRows);
    if (env("STRIX_SERVE_PREFILL_GROUP_ROWS").empty()) c.prompt_group.max_rows = kStepRows * (kGroupShortRows - 1U);
    if (lane_spec == strix::serve::PairLaneSpec::speculate) {
        if (lane_spec_cap) {
            if (prices) c.prior.measured_verify_ms = prices->verify_ms;
            strix::serve::configure_pair_mixed_rounds(c, slots, step_rows, dspark::kPackedBlocks,
                prices ? prices->draft_block_ms : c.prior.row_ms, prices ? prices->draft_depth_ms : 0.0, *lane_spec_cap);
        } else
            strix::serve::configure_pair_lane_spec(c, slots, step_rows, dspark::kPackedBlocks, c.prior.row_ms, 0.0);
    } else if (lane_spec == strix::serve::PairLaneSpec::legacy)
        c.max_draft_by_live = {c.max_draft, c.max_draft, 0U};
    if (!windows || lane_spec == strix::serve::PairLaneSpec::plain) {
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
    auto replica = replica_options();
    replica.lane_state_budget_bytes = options.state_budget;
    lead.replica = std::make_unique<strix::serve::ReplicatedCohort>(*lead.backend, *lead.link, replica);
    return lead;
}

// Rank 1: makes rank 0's backend calls on its own backend until rank 0 closes. Returns the messages handled.
// on_keepalive: rank 1's idle work after rank 0's keepalive (the private follower's heartbeat quiesce).
template <class Native, class Engine>
std::uint64_t follow(Native& native, Engine& engine, std::uint32_t lanes, Options options,
                     std::function<void()> on_keepalive = {}) {
    auto link = control_link(engine);
    auto backend = make_backend(native, lanes, options);
    auto replica = replica_options();
    replica.on_keepalive = std::move(on_keepalive);
    return strix::serve::follow_cohort(*backend, *link, std::move(replica));
}

// Rank 0's drafter admission prior, as the private lead's (minimax_lead.hpp admit): mode on asks for a context for every
// greedy prompt of at most DrafterPolicy::max_rows rows with room for the block; auto asks only where the frozen
// structural prior (dspark::AutoRequest)
// promotes the prompt. The concurrency part (in-flight cap, retire on a later admission) is the decoder's, from the
// replicated calls. prompt_text decodes the prompt for the structural features (empty = no features).
// A prompt of at least this many rows that asks for a drafter context yields it to a resident prefix (trait word 1):
// a later turn of a chat restores its retained rows and decodes without the context instead of running a cold
// prefill for the taps. Shorter prompts keep the context (their cold prefill is one short pass).
inline constexpr std::uint64_t kPrefixYieldRows = 128;

struct DrafterPolicy {
    dspark::Mode mode = dspark::Mode::off;
    dspark::Prior prior = dspark::Prior::structural_v1;
    bool assets = false;          // a drafter is loaded (both ranks)
    std::uint32_t inflight = 0;   // Options::drafter_inflight
    bool live_gate = false;       // the route picks each round's drafts from observed acceptance (probe-v1 prose)
    std::uint64_t chunk_rows = 0; // the engine's prefill chunk: a longer prompt's context yields to a resident prefix
                                  // (so does every prompt of at least kPrefixYieldRows rows)
    std::uint64_t max_rows = 0;   // one engine chunk or the context capacity when streaming taps are admitted
    std::function<std::string(const std::vector<std::uint32_t>&)> prompt_text;
};

[[nodiscard]] inline bool drafter_trait(const DrafterPolicy& p, const strix::serve::GenerationJob& job,
                                        std::uint64_t capacity) {
    if (!p.assets || p.mode == dspark::Mode::off || p.inflight == 0U) return false;
    const std::uint64_t prompt = job.prompt.size();
    const bool room = prompt + dspark::block + 1U < capacity;
    if (p.mode == dspark::Mode::on) return prompt <= p.max_rows && room;
    dspark::Features structure;
    if (p.prior != dspark::Prior::unqualified_v1 && prompt <= p.max_rows && prompt < dspark::long_prompt_tokens &&
        p.prompt_text)
        structure = dspark::features(p.prompt_text(job.prompt));
    dspark::AutoRequest request;
    request.admit({p.mode, p.assets, 0U, false, prompt, p.max_rows, job.max_tokens, room, p.prior, structure,
                   p.live_gate});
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
        // named requests decode without the device drafter (as the private session cache: restores keep the lane)
        const bool named = !job.session.empty() || !job.session_id.empty();
        const bool context = !named && drafter_trait(drafter, job, capacity);
        const bool yields = context && ((drafter.chunk_rows != 0U && job.prompt.size() > drafter.chunk_rows) ||
                                        job.prompt.size() >= kPrefixYieldRows);
        request.traits = {context ? 1U : 0U, yields ? 1U : 0U, static_cast<std::uint32_t>(job.prompt.size())};
    };
    hooks.idle = std::move(idle);
    hooks.idle_interval = std::chrono::milliseconds(1000);  // the private lead's idle heartbeat
    return hooks;
}

}  // namespace strix::minimax::serve::cohort
