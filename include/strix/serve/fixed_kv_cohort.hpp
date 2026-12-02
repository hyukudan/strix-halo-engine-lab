#pragma once

#include "strix/serve/startup_phases.hpp"

#include "strix/env_flags.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/session/prefill_arena.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/slot_windows.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"
#include "strix/spec/drafter_source.hpp"
#include "strix/spec/verify/resident_block_policy.hpp"

#include <algorithm>
#include <concepts>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::serve {

// Bind a resident decoder with preallocated KV slots to the greedy cohort
// contract. Its decode_slots callback must execute one forward for all rows
// and publish the frontiers together, before returning the selected tokens.
// A decoder that also offers final_logits_supported() / logit_width() /
// read_slot_logits(row, out) serves sampled requests: the final scores of the
// last decode_slots() call are copied out only when a sampled lane asks.
// A decoder that offers prefill_slot_first(lane, tokens, first) -> id reads
// the lane's WHOLE prompt by prefill and decides the first id from the final
// row of each prefill call (CohortBackend::prefill_emits_first), as its own
// single-session prefill does: a served lane then runs the same prefill rows
// as that session. The call's final scores are its row 0 (read_slot_logits),
// copied out only when a sampled lane asks, like a one-lane decode window.
// A decoder with shared scratch may bind its row capacity, per-call row
// requirement and completion fence (kPrefillArena). Successful prefill calls
// complete synchronously. A failed call fences the arena and its member slots.
// A decoder that also offers prefill_group_first(slots, prompts, firsts) or
// prefill_group_first(members, firsts), prefill_group_capacity() and
// prefill_route_class(rows) runs waiting whole prompts as ONE grouped work on the emits-first route (the scheduler's
// plan_prefill_group): each member's state and first id equal its prefill_slot_first run, and its final scores are the
// group's row of its position among the members (read_slot_logits(row)).
// A decoder that offers per-slot verify windows serves greedy lanes whose group carries drafts (CohortConfig::max_draft):
// stage_slot_window(slot, tokens, top) stages tokens.size() rows on the slot (the pending token, then the drafts) and
// writes each row's greedy pick, commit_slot_window(slot, tokens, keep) keeps the leading `keep` rows (0 discards the
// window) and max_slot_window() bounds the rows of one window. Each window is its own forward; the one-row lanes of the
// same verify run after the window as one decode_slots pass, so their score rows stay the readable ones. Such a
// decoder holds one window at a time: a verify with two windows is refused (the cohort's live-lane rule,
// CohortConfig::max_draft_by_live, keeps drafts to one lane). Greedy ids are the target's picks, so a window commits
// exactly what one-row decode would have committed. Windows are greedy-only: a window writes picks, not readable
// scores, so a drafted group passed with reads_scores is refused before any work (the scheduler drafts only lanes with
// no score consumer). A staged window is always resolved before any other backend work: commit() keeps its prefix, and
// a verify or prefill that comes first (its lane was released and the slot reused, or the commit never came), or a
// companion one-row pass that throws after staging, discards it with commit_slot_window(slot, tokens, 0), so the
// decoder's one rollback checkpoint is never overwritten. A decoder whose window checkpoint is shared with its eager
// one-row appends declares slot_window_alone() const -> true: a verify mixing its window with one-row lanes is then
// refused before any work.
// A decoder that offers the MIXED pass (stage_slot_rows / commit_slot_rows / max_mixed_rows / max_slot_window) verifies
// the windows of several lanes in ONE forward: stage_slot_rows(lanes, tokens, top) stages lanes[i].rows rows on slot
// lanes[i].slot for every i (tokens in lane order; ragged rows: sum of the rows, at most max_mixed_rows()) and writes
// each row's greedy pick; commit_slot_rows(lanes, tokens, keep) keeps the leading keep[i] rows of each lane (0 discards
// the lane's rows). Each lane holds its own rollback state (session::RowAppendState::stage_batch: a checkpoint per
// lane), so the picks and the kept state of a lane are those of its lone window. A verify with at least one window runs
// every drafted lane and every one-row lane without a score consumer in that one staged pass (a staged one-row lane
// keeps its row); a one-row lane that reads scores runs after it in a decode_slots pass, so its score row stays the
// readable one. A verify of one-row lanes only keeps the decode_slots pass (no staging, the incumbent programs).
using SlotRows = session::SlotRows;

// A decoder that offers BOTH prefill calls also declares which one it serves with at run time
// (prefill_emits_first() const -> bool, fixed for its lifetime). This is an arithmetic lever whose resolved value
// must match the CLI; it must never be selected by slot, cohort width or arrival order. Read once at construction.
// An engine's lone-lane speculation pieces (CohortConfig::lane_speculation) are bound with bind_lanes(): the binding
// answers CohortBackend's lane hooks as they are asked (the model drafter of a lane, the speculator's data and seeds,
// whether a lane's drafter inputs are complete). Without a binding the hooks keep their defaults (copy drafts only).
// Optional slot hooks (each one detected on the decoder; absent = the CohortBackend default, so a decoder that offers
// none behaves as before). Every hook that may touch device state first resolves a staged window (discard, as a
// prefill does) and withdraws the readable score rows, so the one rollback checkpoint and the score rows stay sound:
//  - release_slot(slot): the lane is free (CohortBackend::release). While a window is staged the call is deferred
//    until the stage is resolved (commit or discard), so a staged slot is never released under its checkpoint.
//  - propose_slot(slot, room, tokens, probability): the device drafter's proposal for the slot's next window
//    (CohortBackend::device_drafts / propose).
//  - restore_slot(slot, prompt) -> rows and capture_slot(slot, committed): the decoder's retained prefixes
//    (CohortBackend::restore / capture). Through this adapter a restore covers at most prompt.size() - 1 rows: the
//    lane's last prompt row is always read by a prefill call (a larger answer is refused as a contract error).
//  - slot_state_supported() const, capture_slot_state(slot, rows, purpose) -> session::RankState,
//    restore_slot_state(slot, state, rows) -> bool and decode_rows_reusable() const: the lane state of the shared KV
//    home (CohortBackend::lane_state_supported / capture_lane / restore_lane / decode_rows_reusable), same contract;
//    capture_slot_state reads the slot's state without disturbing the score rows of the last call.
//  - prefill_group_capacity() -> PrefillGroupCapacity, prefill_route_class(rows) -> class and prefill_slots(members):
//    one grouped prompt pass (CohortBackend::prompt_group_capacity / prompt_route_class / prefill_group) on the plain
//    prefill route; the emits-first route groups through prefill_group_first (above), else reads one member.
//  - samples_on_device() const -> bool and sample_slot_row(row, sampler, position) -> id: device sampling of the
//    row read_slot_logits(row, ...) would return (CohortBackend::samples_on_device / sample_final).
//  - propose_slots(proposals): one drafter pass for the round's lanes (CohortBackend::propose_round), before the
//    round's propose_slot calls; offered with propose_slot only.
//  - samples_in_round() const -> bool and sample_slot_rows(samples): the round's sampled rows in one call
//    (CohortBackend::samples_in_round / sample_round); each entry's lane field names the score row sample_slot_row
//    would read. Offered with sample_slot_row only.
//  - bind_slot(slot, request_id, traits) and control(words): per-request words and engine control messages.
class FixedKvLaneBinding {
public:
    virtual ~FixedKvLaneBinding() = default;
    [[nodiscard]] virtual spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                            std::uint64_t position) = 0;
    // Several drafters under the shared selector (CohortBackend::lane_chain_arms); empty = chain_drafter alone.
    [[nodiscard]] virtual std::vector<spec::ChainArm> chain_arms(std::uint32_t /*lane*/, std::uint32_t /*anchor*/,
                                                                 std::uint64_t /*position*/) {
        return {};
    }
    virtual void tune(spec::BlockConfig& /*config*/) const {}
    virtual void seed(spec::BlockDrafter& /*drafter*/) const {}
    [[nodiscard]] virtual bool ready(std::uint32_t lane) const = 0;
    [[nodiscard]] virtual bool resident_draft_available(bool /*sampled*/) const { return false; }
    [[nodiscard]] virtual exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t, std::uint32_t,
        std::uint64_t, std::uint32_t, std::span<const std::uint32_t>, TokenSampler*) { return {}; }
    // A served drafter may also supply the ordinary verify planner's round proposals.
    [[nodiscard]] virtual bool round_drafts() const { return false; }
    virtual bool reserve_resident_round(std::span<CohortProposal>) { return false; }
    virtual void propose_round(std::span<const CohortProposal>) {}
    virtual void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>&, std::vector<double>&) {}
};

// A process may hold both weight images when the engine binds a request policy.
inline bool request_weight_routing_enabled() { return envcfg::flag("STRIX_SERVE_REQUEST_WEIGHTS", true); }

// A lone verification window runs within one physical pass even when the
// logical cohort spans several passes.
[[nodiscard]] inline bool windows_in_split_round(std::uint32_t rows, std::uint32_t round_rows,
                                                  bool enabled_by_default) {
    return round_rows <= rows || envcfg::flag("STRIX_SERVE_SPLIT_SPEC", enabled_by_default);
}

// Drafted rounds over a shared verify pass. A process may explicitly override admission.
[[nodiscard]] inline bool mixed_rounds_enabled(bool enabled_by_default = false) {
    return envcfg::flag("STRIX_SERVE_MIXED_ROUNDS", enabled_by_default);
}
[[nodiscard]] inline bool explicit_block_rounds_requested(bool named, std::uint32_t slots) {
    return named && slots > 1U && envcfg::flag("STRIX_SERVE_EXPLICIT_BLOCK_ROUNDS", true, EnvFlagMatch::exact);
}
[[nodiscard]] inline MixedVerifyPass mixed_verify_pass(bool prefer_single, bool require_single = false) {
    constexpr auto control = "STRIX_SERVE_MIXED_SINGLE_PASS";
    constexpr auto match = EnvFlagMatch::first_character;
    if (!envcfg::flag(control, prefer_single || require_single, match)) return MixedVerifyPass::split;
    return require_single || env_flag_default_off(control, match) ? MixedVerifyPass::single : MixedVerifyPass::prefer_single;
}
struct ServedLanePolicy {
    std::uint32_t max_live = 1U;
    bool served_block = false;
    bool model_only = false;
    bool native_block_round = false;
    bool automatic_block = false;
    bool wide_named_block = false;
    LaneCostPolicy cost_policy = LaneCostPolicy::legacy;

    [[nodiscard]] std::uint32_t limit(bool verify_matches_decode, std::uint32_t slots,
                                      std::uint32_t verify_rows = UINT32_MAX) const noexcept {
        if (!verify_matches_decode || verify_rows < 2U) return 1U;
        return std::min({max_live, slots, verify_rows - 1U});
    }
};

// The candidate starts with a plain decode receipt at each live width.
// Allocation still uses the slot capacity, since any slot can take part.
[[nodiscard]] inline ServedLanePolicy resolve_served_lane_policy(
    bool hip, const spec::ResolvedDrafter& block, std::uint32_t slots, bool wide_enabled, bool exact_schedule = false) {
    const bool named = block.enabled() && block.source == spec::DrafterSource::explicit_file;
    const bool automatic = block.enabled() && spec::is_auto_drafter(block.source);
    const bool explicit_round = explicit_block_rounds_requested(named, slots);
    const bool wide_named = named && wide_cohort_admits(slots, wide_enabled);
    const bool mixed = mixed_rounds_enabled(automatic || explicit_round || wide_named);
    auto cost_policy = LaneCostPolicy::legacy;
    if (automatic) {
        // Unset keeps the plain route until native measurements qualify a
        // width. The explicit experiment may use a clock outside EXACT.
        const auto requested = envcfg::number<unsigned>("STRIX_SERVE_LANE_COST_GATE", 2U, 0U, 1U);
        if (requested == 0U) cost_policy = LaneCostPolicy::off;
        else if (exact_schedule) cost_policy = LaneCostPolicy::exact;
        else cost_policy = requested == 1U ? LaneCostPolicy::measured : LaneCostPolicy::unqualified;
    }
    const auto candidate = automatic ? (hip ? 8U : 64U) : slots;
    const bool admit_mixed = mixed && (cost_policy == LaneCostPolicy::legacy || cost_policy == LaneCostPolicy::measured);
    const auto live = admit_mixed ? std::min(slots, lane_speculation_max_live(candidate)) : 1U;
    const bool served_block = spec::served_block_verify_enabled(block.enabled());
    return {.max_live = live, .served_block = served_block, .model_only = served_block && named,
            .native_block_round = live > 1U && (automatic || explicit_round), .automatic_block = automatic,
            .wide_named_block = wide_named, .cost_policy = cost_policy};
}

[[nodiscard]] inline ServedLanePolicy admit_served_lane_policy(ServedLanePolicy policy, const CohortBackend& backend,
                                                               bool verify_matches_decode, bool resident_block) {
    const bool native = backend.device_drafts();
    policy.served_block = policy.served_block && resident_block;
    policy.max_live = policy.limit(verify_matches_decode, backend.lanes(),
                                   std::min(backend.max_round_verify_rows(), backend.rows_per_round()));
    if (policy.automatic_block && !native) policy.max_live = 1U;
    policy.native_block_round = policy.native_block_round && native && policy.max_live > 1U;
    return policy;
}

// Bindings select their graph and pricing defaults. The process-wide switches
// allow the same physical work to run eagerly and with the incumbent pricing.
[[nodiscard]] inline bool mixed_program_enabled(bool enabled_by_default = false) {
    return envcfg::flag("STRIX_INKLING_MIXED_PROGRAM", enabled_by_default);
}
[[nodiscard]] inline bool mixed_row_cost_enabled(bool enabled_by_default = false) {
    return envcfg::flag("STRIX_SERVE_MIXED_ROW_COST", enabled_by_default);
}

struct ResidentWindowPreparation {
    unsigned captures = 0U;
    std::uint64_t bytes = 0U;
    const char* decline = nullptr;
};

template <class Decoder>

class FixedKvCohort final : public CohortBackend {
    static constexpr bool kDecodeOverlap = requires(Decoder& decoder, DecodeOverlap& overlap,
                                                    const std::function<void()>& forward) {
        decoder.with_decode_overlap(overlap, forward);
    };

public:
    [[nodiscard]] bool supports_decode_overlap() const override { return kDecodeOverlap; }
    void with_decode_overlap(DecodeOverlap& overlap, const std::function<void()>& forward) override {
        if constexpr (kDecodeOverlap) decoder_->with_decode_overlap(overlap, forward);
        else forward();
    }
    using PrefillPolicy = std::function<void(Decoder&, const CohortPrefillScope&, bool)>;
    using RequestWeightPolicy = std::function<const char*(Decoder&, const CohortPrefillScope&)>;

    [[nodiscard]] exec::RouteCounters startup_route_counters() const noexcept override { return startup_routes_; }

    // Run after the slot allocation and prefix reservation of the selected
    // service. The pre-slot snapshot prices the full lazy slot promises.
    template <class Memory, class ReadMemory>
    ResidentWindowPreparation prepare_window_programs(ResidentKvBudget budget, std::uint64_t admission_free,
        ResidentSlotFootprint footprint, Memory& memory, ReadMemory read_memory) {
        if (!decoder_->window_programs()) {
            decoder_->set_window_programs(false);
            return {0U, 0U, "resident route"};
        }
        budget.slots = lanes_;
        constexpr bool expands_slots = requires(Decoder& decoder) {
            { decoder.multi_slot_window_programs() } -> std::convertible_to<bool>;
            decoder.prewarm_window_programs(true, true);
        };
        const auto prepare = [&](bool extra_slots) -> ResidentWindowPreparation {
            const auto captures = [&] {
                const exec::RouteCounterScope count(exec::route_counters_enabled() ? &startup_routes_ : nullptr);
                if constexpr (expands_slots) return decoder_->prewarm_window_programs(true, extra_slots);
                else return decoder_->prewarm_window_programs(true);
            }();
            const auto bytes = decoder_->window_program_bytes();
            memory = read_memory();
            const auto plan = budget.plan(admission_free, memory.total, footprint, 0U, bytes, paged_prefix_budget());
            if (captures != 0U && plan.slots == lanes_ && plan.keep_window_programs)
                return {captures, bytes, nullptr};
            decoder_->set_window_programs(false);
            memory = read_memory();
            return {0U, bytes, captures == 0U ? "no captured widths" : "resident slot or prefix capacity"};
        };
        return measure_startup("verify_graph_warmup", [&] {
            if constexpr (expands_slots) {
                if (decoder_->multi_slot_window_programs()) {
                    const auto expanded = prepare(true);
                    if (!expanded.decline) return expanded;
                    // The expanded cache is gone before repricing slot 0's
                    // incumbent programs against the same slots and prefix.
                    decoder_->set_window_programs(true);
                }
            }
            return prepare(false);
        });
    }

    FixedKvCohort(std::unique_ptr<Decoder> decoder, std::uint32_t context,
                  std::uint32_t rows, std::uint32_t lanes, PrefillPolicy policy = {}, std::uint32_t round_rows = 0U)
        : decoder_(std::move(decoder)), context_(context), rows_(rows), lanes_(lanes),
          round_rows_(round_rows == 0U ? rows : round_rows), prefill_policy_(std::move(policy)),
          generations_(lanes), active_slots_(lanes) {
        if (!decoder_ || context_ == 0U || lanes_ == 0U || rows_ == 0U || lanes_ > round_rows_ || round_rows_ < rows_)
            throw std::invalid_argument("invalid fixed KV cohort geometry");
        if constexpr (kSelectsRoute) emits_first_ = decoder_->prefill_emits_first();
        if constexpr (kPrefillArena) {
            auto* resident = decoder_.get();
            prefill_arena_ = std::make_unique<session::PrefillArena>(resident->prefill_scratch_capacity(), lanes_,
                [resident] { return resident->prefill_scratch_ready(); });
        }
        window_.reserve(lanes_);
        decoder_->allocate_slots(lanes_);
    }

    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t rows_per_round() const override { return round_rows_; }
    bool aborts_verify_lanes() const override { return true; }
    std::uint32_t max_positions() const override { return context_; }

    [[nodiscard]] bool prefill_emits_first() const override { return emits_first_; }

    void bind_request_weights(RequestWeightPolicy policy, bool live_decode = false, bool by_width = false) {
        request_weight_policy_ = std::move(policy);
        live_decode_weights_ = live_decode;
        live_decode_weight_widths_ = by_width;
    }
    [[nodiscard]] bool live_decode_weight_routes() const override { return live_decode_weights_; }
    [[nodiscard]] bool live_decode_weight_widths() const override { return live_decode_weight_widths_; }
    [[nodiscard]] bool incumbent_decode_weight_route() const override {
        if constexpr (requires(const Decoder& decoder) { decoder.incumbent_decode_weight_route(); })
            return decoder_->incumbent_decode_weight_route();
        return false;
    }
    [[nodiscard]] bool supports_decode_independent_prompt_kv() const override {
        if constexpr (requires(const Decoder& decoder) { decoder.supports_decode_independent_prompt_kv(); })
            return decoder_->supports_decode_independent_prompt_kv();
        return false;
    }
    const char* request_weight_route(std::uint32_t lane, std::uint64_t positions) override {
        return request_weight_route_scoped(lane, {0U, positions});
    }
    const char* request_weight_route_scoped(std::uint32_t, const CohortPrefillScope& scope) override {
        if (!request_weight_policy_) return nullptr;
        require_prefill_idle();
        // A tentative successor owns state and may still reference the old image.
        discard_staged();
        return request_weight_policy_(*decoder_, scope);
    }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        prefill_scoped(lane, tokens, first, 0);
    }

    void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                        std::uint64_t prompt_tokens) override {
        prefill_request(lane, tokens, first, {prompt_tokens});
    }

    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const CohortPrefillScope& scope) override {
        auto lease = lease_prefill(lane, tokens.size());
        discard_staged();  // before any backend work: a staged window's rollback state must not be overwritten
        // A new sequence on the slot starts its generation record afresh: generations order the windows of ONE
        // sequence, and a scheduler (a new decoder over the same backend) may number its sequences from 1 again.
        if (first && lane < generations_.size()) generations_[lane] = {};
        if (prefill_policy_) prefill_policy_(*decoder_, scope, first);
        withdraw();  // a prefill call replaces the decoder's score rows: no verify window stays readable
        if constexpr (kEmitsFirst) {
            if (emits_first_) {
                // The window is now this lane's prefill at row 0.
                bool publishes_scores = true;
                if constexpr (requires { decoder_->prefill_slot_piece(lane, tokens, first, scope.final); }) {
                    prefill_top_ = decoder_->prefill_slot_piece(lane, tokens, first, scope.final);
                    publishes_scores = scope.final;
                } else {
                    prefill_top_ = decoder_->prefill_slot_first(lane, tokens, first);
                }
                if (lease) lease->complete();
                if (publishes_scores) prefill_lane_ = lane;
                return;
            }
        }
        if constexpr (kPlainPrefill) decoder_->prefill_slot(lane, tokens, first);
        if (lease) lease->complete();
    }

    // Grouped whole prompts: emits-first decoders through prefill_group_first (capacity capped at the lanes), plain-route
    // decoders through prefill_slots; else the backend defaults (no grouping, the solo loop).
    [[nodiscard]] PrefillGroupCapacity prompt_group_capacity() const override {
        if constexpr (kGroups) {
            if (emits_first_) {
                auto capacity = decoder_->prefill_group_capacity();
                capacity.members = std::min<std::uint64_t>(capacity.members, lanes_);
                return capacity;
            }
        }
        if constexpr (kSlotGroups) {
            if (!emits_first_) return decoder_->prefill_group_capacity();  // the plain route's grouped prompt pass
        }
        return CohortBackend::prompt_group_capacity();
    }
    [[nodiscard]] std::uint32_t prompt_route_class(std::uint64_t rows) const override {
        if constexpr (kGroups) {
            if (emits_first_) return decoder_->prefill_route_class(rows);
        }
        if constexpr (kSlotGroups) {
            if (!emits_first_) return decoder_->prefill_route_class(rows);
        }
        return CohortBackend::prompt_route_class(rows);
    }
    [[nodiscard]] std::uint32_t prompt_route_class_scoped(std::uint64_t rows, std::uint64_t positions) const override {
        if constexpr (requires { decoder_->prefill_route_class(rows, positions); }) {
            if (emits_first_) return decoder_->prefill_route_class(rows, positions);
        }
        return prompt_route_class(rows);
    }
    void prefill_group(std::span<const CohortPrompt> members) override {
        if constexpr (kGroups) {
            if (emits_first_) {
                auto lease = lease_prefill_group(members);
                discard_staged();
                withdraw();
                group_slots_.clear();
                group_prompts_.clear();
                for (const auto& member : members) {
                    if (!member.first) throw std::logic_error("fixed KV cohort: a group member must start its prompt");
                    if (prefill_policy_) prefill_policy_(*decoder_, {member.tokens.size(), member.positions}, true);
                    if (member.lane < generations_.size()) generations_[member.lane] = {};
                    group_slots_.push_back(member.lane);
                    if constexpr (!kScopedGroups) group_prompts_.push_back(member.tokens);
                }
                group_tops_.assign(members.size(), 0U);
                if constexpr (kScopedGroups) decoder_->prefill_group_first(members, group_tops_);
                else decoder_->prefill_group_first(group_slots_, group_prompts_, group_tops_);
                if (lease) lease->complete();
                group_lanes_ = group_slots_;  // the member order is the decoder's score row order
                return;
            }
        }
        if constexpr (kSlotGroups) {
            if (emits_first_) throw std::logic_error("fixed KV cohort: no grouped prompt pass on the emits-first route");
            auto lease = lease_prefill_group(members);
            discard_staged();
            withdraw();
            for (const auto& member : members)
                if (member.first && member.lane < generations_.size()) generations_[member.lane] = {};
            decoder_->prefill_slots(members);
            if (lease) lease->complete();
        } else {
            CohortBackend::prefill_group(members);
        }
    }

    [[nodiscard]] std::uint32_t prefill_top(std::uint32_t lane) override {
        if (!emits_first_) return CohortBackend::prefill_top(lane);
        if (const auto row = group_row(lane); row != kNoLane) return group_tops_[row];
        if (lane == kNoLane || lane != prefill_lane_)
            throw std::logic_error("fixed KV cohort: first id requested for a lane not just prefilled");
        return prefill_top_;
    }

    std::uint32_t prompt_tail_rows() const override {
        if constexpr (requires { decoder_->prefill_tail_rows(); }) return decoder_->prefill_tail_rows();
        else return 0U;
    }

    // Bounded prompt slices: a decoder offering prefill_piece_rule() and prefill_call_chunk_rows(rows) states where its
    // prefill chunks may be cut without changing bits and how it chunks one prefill call (CohortBackend).
    PromptPieceRule prompt_piece_rule() const override {
        if constexpr (kPieces) return decoder_->prefill_piece_rule();
        else return {};
    }
    std::uint64_t prompt_call_chunk(std::uint64_t rows) const override {
        if constexpr (kPieces) return decoder_->prefill_call_chunk_rows(rows);
        else return rows;
    }

    [[nodiscard]] ForwardPromptRows forward_prompt_rows() const override {
        if constexpr (kCoForward) {
            if (emits_first_ && lanes_ > 1U) return decoder_->co_forward_limits();
        }
        return {};
    }

    [[nodiscard]] bool co_forward_prompt_eligible(const CohortPrefillScope& scope) const override {
        if constexpr (kCoForward) return decoder_->co_forward_prompt_eligible(scope);
        return false;
    }

    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        if constexpr (kCoForward) {
            const auto limits = forward_prompt_rows();
            if (limits.enabled() && !prompts.empty()) {
                before_work();
                validate_decode_groups(groups, tokens, top);
                const bool staged = tokens.size() != groups.size();
                if (staged && (!kMixed || limits.unified_verify_rows == 0U))
                    throw std::invalid_argument("fixed KV cohort: co-forward cannot stage verify windows");
                std::size_t prompt_rows = 0;
                for (const auto& member : prompts) {
                    if (member.lane >= lanes_ || active_slots_[member.lane] != 0U || member.tokens.empty() ||
                        member.tokens.size() > limits.piece(member.first) || member.tokens.size() > limits.rows - prompt_rows)
                        throw std::invalid_argument("fixed KV cohort: invalid co-forward prompt group");
                    active_slots_[member.lane] = 1U;
                    prompt_rows += member.tokens.size();
                    if (member.final) group_lanes_.push_back(member.lane);
                }
                const auto scores = tokens.size() + group_lanes_.size();
                if (prompt_rows + tokens.size() > limits.co_forward_rows ||
                    (limits.members != 0U && prompts.size() + groups.size() > limits.members) ||
                    (staged && scores > limits.unified_verify_rows))
                    throw std::invalid_argument("fixed KV cohort: co-forward exceeds its capacity");

                co_forward_members_.clear();
                mixed_lanes_.clear();
                if (staged) window_tokens_.assign(tokens.begin(), tokens.end());
                const auto append_decode = [&] {
                    std::uint32_t offset = 0;
                    for (const auto& group : groups) {
                        if (group.rows > max_window(group.lane) ||
                            (limits.unified_window_rows != 0U && group.rows > limits.unified_window_rows))
                            throw std::invalid_argument("fixed KV cohort: co-forward window exceeds its lane capacity");
                        co_forward_members_.push_back({group.lane, tokens.subspan(offset, group.rows), group.rows, false});
                        if (staged) {
                            groups_.push_back(static_cast<std::uint32_t>(windows_.size()));
                            windows_.push_back({group.lane, group.lane, offset, group.rows, group.reads_scores});
                            mixed_lanes_.push_back({group.lane, group.rows});
                        } else {
                            window_.push_back(group.lane);
                            groups_.push_back(kOneRow);
                        }
                        offset += group.rows;
                    }
                };
                const bool decode_first = limits.decode_first || staged;
                if (decode_first) append_decode();
                for (const auto& member : prompts)
                    co_forward_members_.push_back({member.lane, member.tokens, member.final ? 1U : 0U, member.first});
                if (!decode_first) append_decode();

                co_forward_top_.resize(scores);
                auto lease = lease_co_forward(prompt_rows + tokens.size());
                try {
                    decoder_->forward_slots_with_prompts(co_forward_members_, co_forward_top_, staged ? groups.size() : 0U);
                    if (staged) {
                        mixed_staged_ = true;
                        staged_ = true;
                    }
                    if (lease) lease->complete();
                } catch (...) {
                    try {
                        discard_staged();
                    } catch (...) {
                        // Preserve the launch or lease failure.
                    }
                    withdraw();
                    throw;
                }
                for (const auto& member : prompts)
                    if (member.first) generations_[member.lane] = {};
                const auto prompt_offset = decode_first ? tokens.size() : 0U;
                const auto verify_offset = decode_first ? 0U : group_lanes_.size();
                const auto outputs = std::span(co_forward_top_);
                const auto prompt_picks = outputs.subspan(prompt_offset, group_lanes_.size());
                group_tops_.assign(prompt_picks.begin(), prompt_picks.end());
                std::ranges::copy(outputs.subspan(verify_offset, tokens.size()), top.begin());
                co_forward_scores_ = static_cast<std::uint32_t>(verify_offset);
                group_score_offset_ = static_cast<std::uint32_t>(prompt_offset);
                verify_work_.physical_rows = static_cast<std::uint32_t>(prompt_rows + tokens.size());
                verify_work_.max_pass_rows = verify_work_.physical_rows;
                verify_work_.passes = verify_work_.eager = 1U;
                verify_pending_ = !groups.empty();
                return;
            }
        }
        CohortBackend::verify_with_prompts(prompts, groups, tokens, top);
    }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        require_prefill_idle();
        discard_staged(true);
        withdraw();
        validate_decode_groups(groups, tokens, top);
        if constexpr (kMixed) {
            // A lone window (one group) keeps the decoder's window path when it has one (its window programs); any
            // verify of several lanes with a window takes the mixed pass.
            bool mixed = kStageWholeRound;  // a variable, not a constant condition (MSVC C4127 under /WX)
            if constexpr (!kStageWholeRound) {
                const bool lone_window = kWindows && groups.size() == 1U;
                mixed = !lone_window && std::ranges::any_of(groups, [](const CohortGroup& g) { return g.rows != 1U; });
            }
            if constexpr (kSelectiveMixedScores) {
                mixed = mixed || (decoder_->mixed_slot_scores_supported() &&
                    std::ranges::any_of(groups, &CohortGroup::reads_scores));
            }
            if (mixed) {
                discard_decode_advance();
                verify_mixed(groups, tokens, top);
                return;
            }
        }
        // A decoder with the score-read hook may use a pick-only form when no lane needs final scores.
        bool reads_scores = false;
        std::size_t offset = 0;
        for (const auto& group : groups) {
            if (group.rows == 1U) {
                window_.push_back(group.lane);
                window_rows_.push_back(offset);
                groups_.push_back(kOneRow);
                reads_scores = reads_scores || group.reads_scores;
            } else {
                if constexpr (!kWindows) throw std::logic_error("fixed KV cohort requires one decode row per lane");
                if (group.rows == 0U || group.rows > max_window(group.lane) || !windows_.empty())
                    throw std::logic_error("fixed KV cohort: one verify window of at most max_slot_window() rows");
                if (group.reads_scores && !kWindowLogits)
                    throw std::logic_error("fixed KV cohort: a verify window is greedy-only (no readable scores)");
                windows_.push_back({group.lane, group.lane, static_cast<std::uint32_t>(offset), group.rows, group.reads_scores});
                groups_.push_back(0U);
            }
            offset += group.rows;
        }
        if (offset != tokens.size() || top.size() != tokens.size())
            throw std::invalid_argument("fixed KV cohort: verify tokens do not match the groups");
        if constexpr (kWindowAlone) {
            // A decoder whose staged window shares its rollback checkpoint with the eager one-row appends runs a window
            // only alone; refused before any work (the by-live draft cap keeps windows to one live lane).
            if (!windows_.empty() && !window_.empty() && decoder_->slot_window_alone())
                throw std::logic_error("fixed KV cohort: this decoder runs a verify window alone");
        }
        try {
            if constexpr (kWindows) {
                if (!windows_.empty()) discard_decode_advance();
                for (const auto& w : windows_) {
                    const auto rows = tokens.subspan(w.offset, w.rows);
                    window_tokens_.assign(rows.begin(), rows.end());
                    if constexpr (kStageScoredWindow)
                        decoder_->stage_slot_window(w.slot, rows, top.subspan(w.offset, w.rows), w.reads_scores);
                    else
                        decoder_->stage_slot_window(w.slot, rows, top.subspan(w.offset, w.rows));
                    staged_ = true;  // resolved by commit(), else discarded before the next backend work
                    staged_slot_ = w.slot;
                }
            }
            if (!window_.empty()) {
                if (windows_.empty()) {
                    decode(tokens, top, reads_scores);
                } else {
                    one_tokens_.resize(window_.size());
                    one_top_.resize(window_.size());
                    for (std::size_t row = 0; row < window_.size(); ++row) one_tokens_[row] = tokens[window_rows_[row]];
                    decode(one_tokens_, one_top_, reads_scores);
                    for (std::size_t row = 0; row < window_.size(); ++row) top[window_rows_[row]] = one_top_[row];
                }
            }
        } catch (...) {
            // This verify will never be committed: unwind its staged window now. The first error is the one reported;
            // a discard that fails too stays staged and is retried before the next backend work.
            try {
                discard_staged();
            } catch (...) {
            }
            withdraw();
            throw;
        }
        verify_pending_ = true;
    }

    [[nodiscard]] bool prefers_device_greedy_prefix() const override {
        if constexpr (requires(const Decoder& decoder) { decoder.prefers_device_greedy_prefix(); })
            return decoder_->prefers_device_greedy_prefix();
        return false;
    }

    bool verify_greedy_prefixes(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                std::span<std::uint32_t> keep) override {
        if constexpr (kMixed && requires(Decoder& d, std::span<const SlotRows> slots) {
            d.stage_slot_rows(slots, tokens, top, false, stops, keep);
        }) {
            if (groups.size() < 2U || std::ranges::any_of(groups, [](const auto& g) { return g.reads_scores; }) ||
                std::ranges::none_of(groups, [](const auto& g) { return g.rows > 1U; })) return false;
            if (stops.size() != groups.size() || keep.size() != groups.size())
                throw std::invalid_argument("fixed KV cohort: one greedy prefix output and stop set per group");
            require_prefill_idle();
            discard_staged();
            withdraw();
            validate_decode_groups(groups, tokens, top);
            verify_mixed(groups, tokens, top, stops, keep);
            return true;
        }
        return false;
    }

    bool reserve_resident_round(std::span<CohortProposal> lanes, std::size_t stop_ids) override {
        if constexpr (kMixed && requires(const Decoder& decoder) { decoder.admits_resident_round_inputs(stop_ids); }) {
            if constexpr (requires(Decoder& decoder) { decoder.discard_resident_preview(); })
                decoder_->discard_resident_preview();
            const bool admitted = !staged_ && lanes_binding_ && decoder_->admits_resident_round_inputs(stop_ids) &&
                                  lanes_binding_->reserve_resident_round(lanes);
            if (!admitted) discard_decode_advance();
            return admitted;
        }
        return false;
    }

    void verify_resident_greedy(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) override {
        if constexpr (kMixed && requires(Decoder& d, std::span<const SlotRows> slots, std::span<std::uint32_t> ids) {
            d.stage_resident_slot_rows(slots, ids, top, stops, keep, usable);
        }) {
            if (groups.size() < 2U || stops.size() != groups.size() || keep.size() != groups.size() ||
                usable.size() != groups.size() || tokens.size() > max_batch_verify_rows() ||
                std::ranges::any_of(groups, &CohortGroup::reads_scores))
                throw std::invalid_argument("fixed KV cohort: invalid resident greedy round");
            require_prefill_idle();
            discard_staged(true);
            withdraw();
            validate_decode_groups(groups, tokens, top);
            verify_mixed(groups, tokens, top, stops, keep, usable);
        } else {
            CohortBackend::verify_resident_greedy(groups, tokens, top, stops, keep, usable);
        }
    }

    [[nodiscard]] bool supports_resident_sampled() const override {
        if constexpr (kMixed && requires(const Decoder& d) { d.admits_resident_sampled(); })
            return lanes_binding_ && decoder_->admits_resident_sampled();
        return false;
    }

    void verify_resident_sampled(std::span<const CohortGroup> groups, std::span<std::uint32_t> tokens,
                                 std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops,
                                 std::span<std::uint32_t> usable) override {
        if constexpr (kMixed && requires(Decoder& d, std::span<const SlotRows> slots) {
            d.stage_resident_sampled_slot_rows(slots, tokens, top, stops, usable);
        }) {
            if (groups.size() < 2U || stops.size() != groups.size() || usable.size() != groups.size() ||
                tokens.size() > max_scored_verify_rows() || tokens.size() > max_batch_verify_rows())
                throw std::invalid_argument("fixed KV cohort: invalid sampled resident round");
            require_prefill_idle();
            discard_staged();
            withdraw();
            validate_decode_groups(groups, tokens, top);
            verify_mixed(groups, tokens, top, stops, {}, usable, tokens);
        } else {
            CohortBackend::verify_resident_sampled(groups, tokens, top, stops, usable);
        }
    }

    // The most rows (pending token plus drafts) of a lane's group: the decoder's window bound, else one row.
    [[nodiscard]] std::uint32_t max_window(std::uint32_t lane) const override {
        if constexpr (kWindows || kMixed) {
            const auto cap = std::max<std::uint32_t>(decoder_->max_slot_window(), 1U);
            if constexpr (requires(const Decoder& decoder) { decoder.max_slot_window(lane); })
                return std::clamp<std::uint32_t>(decoder_->max_slot_window(lane), 1U, cap);
            return cap;
        }
        return 1U;
    }

    // A mixed decoder runs a rectangle (or any ragged set) of windows in one pass: its row bound.
    [[nodiscard]] std::uint32_t max_batch_verify_rows() const override {
        if constexpr (kMixed) return decoder_->max_mixed_rows();
        else return 0U;
    }

    [[nodiscard]] std::uint32_t max_round_verify_rows() const override {
        if constexpr (kMixed && requires(const Decoder& decoder) { decoder.max_mixed_round_rows(); })
            return std::min(round_rows_, decoder_->max_mixed_round_rows());
        return CohortBackend::max_round_verify_rows();
    }

    [[nodiscard]] CohortVerifyWork verify_work() const override { return verify_work_; }
    using DecodeRoundTrace = std::function<void(std::uint64_t, const CohortVerifyWork&, std::size_t, unsigned)>;
    void bind_decode_round_trace(DecodeRoundTrace trace) { decode_round_trace_ = std::move(trace); }
    void trace_decode_round(std::uint64_t round, const CohortVerifyWork& work,
                            std::size_t solo_passes, unsigned solo_rows) const override {
        if (decode_round_trace_) decode_round_trace_(round, work, solo_passes, solo_rows);
    }

    [[nodiscard]] bool supports_final_logits() const override {
        if constexpr (kReadsLogits) return decoder_->final_logits_supported();
        else return false;
    }

    std::span<const float> read_final_logits(std::uint32_t lane) override {
        if constexpr (kReadsLogits) {
            return read_row(final_row(lane));
        } else {
            return CohortBackend::read_final_logits(lane);
        }
    }

    void commit(std::span<const std::uint32_t> keep) override { finish_verify(keep, false); }
    void commit_or_abort(std::span<const std::uint32_t> keep) override { finish_verify(keep, true); }
    void discard_verify() override { before_work(); }
    [[nodiscard]] bool selected_commit_pending() const override {
        if constexpr (kSelectedCommit) return mixed_staged_ && decoder_->selected_commit_pending();
        return false;
    }
    void commit_selected(std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal) override {
        if (keep.size() != terminal.size()) throw std::invalid_argument("fixed KV cohort: one terminal token per group");
        finish_verify(keep, true, terminal);
    }

private:
    void finish_verify(std::span<const std::uint32_t> keep, bool allow_abort,
                       std::span<const std::uint32_t> terminal = {}) {
        if (!verify_pending_) throw std::logic_error("fixed KV cohort: commit without a pending verify window");
        require_prefill_idle();
        if (keep.size() != groups_.size())
            throw std::logic_error("fixed KV cohort: commit needs one kept count per verify group");
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            if (!allow_abort && keep[g] == 0U)
                throw std::logic_error("fixed KV cohort: a commit must keep the guaranteed row");
            const bool window = groups_[g] != kOneRow;
            if (!window && keep[g] > 1U)
                throw std::logic_error("fixed KV cohort: a guaranteed row keeps zero or one row");
            if (window && keep[g] > windows_.at(groups_[g]).rows)
                throw std::logic_error("fixed KV cohort: a window keeps at most its staged rows");
        }
        if constexpr (kMixed) {
            if (mixed_staged_) {
                mixed_keep_.assign(mixed_lanes_.size(), 0U);
                for (std::size_t g = 0; g < groups_.size(); ++g)
                    if (groups_[g] != kOneRow && windows_[groups_[g]].lane != kNoLane)
                        mixed_keep_[groups_[g]] = keep[g];  // a lane released since the verify discards its rows
                if constexpr (kSelectedCommit) {
                    if (selected_commit_pending()) {
                        if (terminal.size() != windows_.size())
                            throw std::logic_error("fixed KV cohort: missing staged terminal tokens");
                        decoder_->commit_slot_rows(mixed_lanes_, window_tokens_, mixed_keep_, terminal);
                    } else {
                        decoder_->commit_slot_rows(mixed_lanes_, window_tokens_, mixed_keep_);
                    }
                } else {
                    decoder_->commit_slot_rows(mixed_lanes_, window_tokens_, mixed_keep_);
                }
                mixed_staged_ = false;
                staged_ = false;
                withdraw();
                flush_releases();
                return;
            }
        }
        if constexpr (kWindows) {
            for (std::size_t g = 0; g < groups_.size(); ++g) {
                if (groups_[g] == kOneRow) continue;
                const auto& w = windows_.front();
                // A lane released since the verify discards its window: its slot is reset by its next first prefill.
                decoder_->commit_slot_window(w.slot, std::span<const std::uint32_t>(window_tokens_),
                                             w.lane == kNoLane ? 0U : keep[g]);
                staged_ = false;
            }
        }
        withdraw();
        flush_releases();
    }

public:
    // Lone-lane speculation: the bound engine pieces (owned here, destroyed before the decoder they may reference).
    void bind_lanes(std::unique_ptr<FixedKvLaneBinding> binding) { lanes_binding_ = std::move(binding); }
    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        if (!lanes_binding_) return nullptr;
        require_prefill_idle();
        discard_decode_advance();
        return lanes_binding_->chain_drafter(lane, anchor, position);
    }
    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                              std::uint64_t position) override {
        if (!lanes_binding_) return {};
        require_prefill_idle();
        discard_decode_advance();
        return lanes_binding_->chain_arms(lane, anchor, position);
    }
    void tune_lane_speculation(spec::BlockConfig& config) const override {
        if (lanes_binding_) lanes_binding_->tune(config);
    }
    void seed_lane_speculation(spec::BlockDrafter& drafter) const override {
        if (lanes_binding_) lanes_binding_->seed(drafter);
    }
    [[nodiscard]] bool lane_speculation_ready(std::uint32_t lane) const override {
        return lanes_binding_ ? lanes_binding_->ready(lane) : CohortBackend::lane_speculation_ready(lane);
    }

    [[nodiscard]] bool resident_draft_available(bool sampled) const override {
        return lanes_binding_ && lanes_binding_->resident_draft_available(sampled);
    }
    [[nodiscard]] exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t lane, std::uint32_t anchor,
        std::uint64_t position, std::uint32_t room, std::span<const std::uint32_t> stops, TokenSampler* sampler) override {
        if (!lanes_binding_) return {};
        require_prefill_idle();
        if constexpr (requires(Decoder& decoder) {
                          decoder.discard_plain_decode_advance();
                          decoder.discard_mixed_decode_advance();
                      }) {
            decoder_->discard_plain_decode_advance();
            decoder_->discard_mixed_decode_advance();
            discard_staged(true);
        } else {
            discard_staged();
        }
        withdraw();
        const auto result = lanes_binding_->resident_draft_step(lane, anchor, position, room, stops, sampler);
        if (result.keep == 0U) discard_decode_advance();
        return result;
    }

    // The lane is free: its pending results (first id, score row) are withdrawn; a released row of a pending window
    // keeps its place for commit. A subsequent first prefill resets the reused slot's frontier and history.
    [[nodiscard]] bool supports_kv_recompute() const override {
        if constexpr (requires(const Decoder& decoder) { decoder.supports_kv_recompute(); })
            return decoder_->supports_kv_recompute();
        return false;
    }

    void release(std::uint32_t lane) override {
        if (prefill_arena_ && !prefill_arena_->can_retire(lane))
            throw std::runtime_error("fixed KV cohort: retiring lane still has prefill work in flight");
        discard_decode_advance();
        generations_.at(lane).live = false;
        if (lane == prefill_lane_) prefill_lane_ = kNoLane;
        std::ranges::replace(group_lanes_, lane, kNoLane);
        std::ranges::replace(window_, lane, kNoLane);
        for (auto& w : windows_)
            if (w.lane == lane) w.lane = kNoLane;
        if constexpr (kReleases) {
            if (staged_) pending_releases_.push_back(lane);  // released once the stage is resolved
            else decoder_->release_slot(lane);
        }
    }

    // A decoder with propose_slot may still decline at run time (device_drafts() const -> bool, e.g. no drafter loaded).
    [[nodiscard]] bool device_drafts() const override {
        if constexpr (kProposes && requires(const Decoder& view) { { view.device_drafts() } -> std::convertible_to<bool>; })
            return decoder_->device_drafts();
        else if constexpr (kProposes) return true;
        else return lanes_binding_ && lanes_binding_->round_drafts();
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        if constexpr (kProposes) {
            before_work();
            decoder_->propose_slot(lane, room, tokens, probability);
        } else if (lanes_binding_ && lanes_binding_->round_drafts()) {
            before_work();
            lanes_binding_->propose(lane, room, tokens, probability);
        } else {
            CohortBackend::propose(lane, room, tokens, probability);
        }
    }
    void propose(const CohortProposal& lane, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        if constexpr (requires(Decoder& d) { d.propose_slot(lane, tokens, probability); }) {
            before_work();
            decoder_->propose_slot(lane, tokens, probability);
        } else {
            propose(lane.lane, lane.room, tokens, probability);
        }
    }
    [[nodiscard]] bool proposes_in_round() const override {
        if constexpr (kRoundProposes && requires(const Decoder& view) { { view.proposes_in_round() } -> std::convertible_to<bool>; })
            return std::as_const(*decoder_).proposes_in_round();
        return kRoundProposes;
    }
    // A decoder may name the proposals that run no engine work (propose_slot_local(slot, room) const -> bool).
    [[nodiscard]] bool proposal_is_local(std::uint32_t lane, std::uint32_t room) const override {
        if constexpr (kProposes && requires(const Decoder& view) { { view.propose_slot_local(lane, room) } -> std::convertible_to<bool>; })
            return !staged_ && decoder_->propose_slot_local(lane, room);
        else return false;
    }
    [[nodiscard]] bool proposal_round_is_local(std::span<const CohortProposal> lanes) const override {
        if constexpr (kRoundProposes && requires(const Decoder& d) {
                          { d.proposal_round_is_local(lanes) } -> std::convertible_to<bool>;
                      })
            return !staged_ && decoder_->proposal_round_is_local(lanes);
        else return false;
    }
    void propose_round(std::span<const CohortProposal> lanes) override {
        if constexpr (kRoundProposes) {
            if (!proposes_in_round() || proposal_round_is_local(lanes)) return;
            before_work();
            decoder_->propose_slots(lanes);
        } else if constexpr (!kProposes) {
            if (lanes_binding_ && lanes_binding_->round_drafts()) {
                before_work();
                lanes_binding_->propose_round(lanes);
            }
        } else {
            CohortBackend::propose_round(lanes);
        }
    }

    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                                    std::span<const std::uint32_t> traits) const noexcept override {
        if constexpr (requires(const Decoder& decoder) {
            { decoder.resident_prefix_rows(lane, prompt, traits) } noexcept -> std::same_as<std::uint64_t>;
        }) {
            return std::as_const(*decoder_).resident_prefix_rows(lane, prompt, traits);
        } else {
            return 0;
        }
    }
    [[nodiscard]] unsigned paged_kv_block_rows() const override {
        if constexpr (requires(const Decoder& decoder) { decoder.paged_kv_block_rows(); })
            return decoder_->paged_kv_block_rows();
        return 0U;
    }

    void set_paged_prefix_budget(std::uint64_t bytes) { paged_prefix_budget_ = bytes; }
    [[nodiscard]] std::uint64_t paged_prefix_budget() const override { return paged_prefix_budget_; }

    [[nodiscard]] std::uint64_t lane_prefix_bytes(std::uint32_t lane, std::uint64_t rows) override {
        if constexpr (requires(Decoder& decoder) { decoder.slot_prefix_bytes(lane, rows); })
            return decoder_->slot_prefix_bytes(lane, rows);
        return 0U;
    }

    [[nodiscard]] std::unique_ptr<const CohortPrefixImage> capture_lane_prefix(
        std::uint32_t lane, std::uint64_t rows) override {
        if constexpr (requires(Decoder& decoder) { decoder.capture_slot_prefix(lane, rows); })
            return decoder_->capture_slot_prefix(lane, rows);
        return {};
    }

    bool restore_lane_prefix(std::uint32_t lane, std::uint64_t rows, const CohortPrefixImage& image) override {
        if constexpr (requires(Decoder& decoder) { decoder.restore_slot_prefix(lane, rows, image); }) {
            before_work();
            if (!decoder_->restore_slot_prefix(lane, rows, image)) return false;
            generations_.at(lane) = {};
            return true;
        }
        return false;
    }

    [[nodiscard]] std::uint64_t lane_checkpoint_bytes(std::uint32_t lane, std::uint64_t rows) override {
        if constexpr (kLaneCheckpoint) return decoder_->slot_checkpoint_bytes(lane, rows);
        return 0U;
    }

    [[nodiscard]] std::vector<std::uint8_t> capture_lane_checkpoint(std::uint32_t lane, std::uint64_t rows) override {
        if constexpr (kLaneCheckpoint) return decoder_->capture_slot_checkpoint(lane, rows);
        return {};
    }

    bool restore_lane_checkpoint(std::uint32_t lane, std::uint64_t rows,
                                 std::span<const std::uint8_t> image) override {
        if constexpr (kLaneCheckpoint) {
            before_work();
            if (!decoder_->restore_slot_checkpoint(lane, rows, image)) return false;
            generations_.at(lane) = {};
            return true;
        }
        return false;
    }

    [[nodiscard]] std::uint64_t restore(std::uint32_t lane, std::span<const std::uint32_t> prompt) override {
        if constexpr (kRetains) {
            before_work();
            const std::uint64_t rows = decoder_->restore_slot(lane, prompt);
            if (!prompt.empty() && rows >= prompt.size())
                throw std::logic_error("fixed KV cohort: a restore must leave the last prompt row to a prefill call");
            return rows;
        } else {
            return CohortBackend::restore(lane, prompt);
        }
    }
    void capture(std::uint32_t lane, std::span<const std::uint32_t> committed) override {
        if constexpr (kRetains) {
            before_work();
            decoder_->capture_slot(lane, committed);
        } else {
            CohortBackend::capture(lane, committed);
        }
    }

    // Lane state for the shared KV home (CohortBackend::capture_lane / restore_lane), detected on the decoder.
    [[nodiscard]] bool lane_state_supported() const override {
        if constexpr (kLaneState) return decoder_->slot_state_supported();
        else return false;
    }
    [[nodiscard]] session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows,
                                                  LaneStatePurpose purpose) override {
        if constexpr (kLaneState) {
            // The home captures at the prompt boundary right after the prefill pass, before the decoder reads that
            // pass's first id: a capture resolves a staged window but keeps the readable score rows (a decoder's
            // capture_slot_state is a read of the slot's state and must not disturb them).
            require_prefill_idle();
            discard_staged();
            return decoder_->capture_slot_state(lane, rows, purpose);
        } else {
            return CohortBackend::capture_lane(lane, rows, purpose);
        }
    }
    [[nodiscard]] bool restore_lane(std::uint32_t lane, const session::RankState& state, std::uint64_t rows) override {
        if constexpr (kLaneState) {
            before_work();
            return decoder_->restore_slot_state(lane, state, rows);
        } else {
            return CohortBackend::restore_lane(lane, state, rows);
        }
    }
    [[nodiscard]] bool lane_state_files() const override {
        if constexpr (kLaneFiles) return decoder_->slot_state_supported();
        else return false;
    }
    void save_lane_state(const session::RankState& state, const std::string& file) override {
        if constexpr (kLaneFiles) {
            const auto bytes = decoder_->encode_slot_state(state);
            lane_state_file::write(file, decoder_->slot_state_layout(), bytes);
        } else {
            CohortBackend::save_lane_state(state, file);
        }
    }
    [[nodiscard]] session::RankState load_lane_state(const std::string& file) override {
        if constexpr (kLaneFiles) return decoder_->decode_slot_state(lane_state_file::read(file, decoder_->slot_state_layout()));
        else return CohortBackend::load_lane_state(file);
    }
    [[nodiscard]] std::uint64_t lane_restore_alignment() const override {
        if constexpr (requires(const Decoder& d) { { d.restore_alignment() } -> std::convertible_to<std::uint64_t>; })
            return decoder_->restore_alignment();
        else return CohortBackend::lane_restore_alignment();
    }
    [[nodiscard]] bool decode_rows_reusable() const override {
        if constexpr (kLaneState) return decoder_->decode_rows_reusable();
        else return false;
    }

    [[nodiscard]] bool samples_on_device() const override {
        if constexpr (kSamples) return decoder_->samples_on_device();
        else return false;
    }
    [[nodiscard]] bool samples_policy_on_device(const TokenSamplingPolicy& policy) const override {
        if constexpr (kSamples && requires { decoder_->samples_policy_on_device(policy); })
            return decoder_->samples_policy_on_device(policy);
        return samples_on_device();
    }
    [[nodiscard]] bool reads_window_rows() const override {
        if constexpr (kSelectiveMixedScores) return decoder_->mixed_slot_scores_supported();
        return kWindowLogits || kWindowSamples;
    }
    [[nodiscard]] bool reads_mixed_window_rows() const override {
        if constexpr (kWindowSamples && requires { decoder_->mixed_window_sampling_enabled(); })
            return decoder_->mixed_window_sampling_enabled() && decoder_->mixed_slot_scores_supported();
        if constexpr (kWindowSamples)
            return decoder_->mixed_slot_scores_supported() && max_round_verify_rows() == max_batch_verify_rows();
        return kWindowLogits && kStageWholeRound;
    }
    [[nodiscard]] std::uint32_t max_scored_verify_rows() const override {
        if constexpr (kWindowSamples && requires { decoder_->max_mixed_score_rows(); })
            if (reads_mixed_window_rows()) return std::min(max_round_verify_rows(), decoder_->max_mixed_score_rows());
        return 0U;
    }
    std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t row) override {
        if constexpr (kWindowLogits) {
            require_prefill_idle();
            const auto window = std::ranges::find(windows_, lane, &Window::lane);
            if (window == windows_.end() && row == 0U) return read_final_logits(lane);
            if (window == windows_.end() || row >= window->rows || !window->reads_scores)
                throw std::logic_error("fixed KV cohort: no scored verify row for the lane");
            if constexpr (kReadsLogits) {
                if (co_forward_scores_) return read_row(*co_forward_scores_ + window->offset + row);
            }
            if constexpr (kSelectiveWindowLogits) {
                return decoder_->slot_window_logits(window->slot, row);
            } else {
                logits_.resize(decoder_->logit_width());
                decoder_->read_slot_window_logits(window->slot, row, logits_);
                return logits_;
            }
        }
        return CohortBackend::read_row_logits(lane, row);
    }
    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler,
                             std::uint64_t position) override {
        if constexpr (kWindowSamples) {
            require_prefill_idle();
            const auto window = std::ranges::find(windows_, lane, &Window::lane);
            if (window == windows_.end() && row == 0U) return sample_final(lane, sampler, position);
            if (window == windows_.end() || row >= window->rows || !window->reads_scores)
                throw std::logic_error("fixed KV cohort: no sampled verify row for the lane");
            if constexpr (kSamples) {
                if (co_forward_scores_)
                    return decoder_->sample_slot_row(*co_forward_scores_ + window->offset + row, sampler, position);
            }
            return decoder_->sample_slot_window_row(window->slot, row, sampler, position);
        }
        if constexpr (kWindowLogits) return sampler.decide(read_row_logits(lane, row), position, nullptr).token;
        return CohortBackend::sample_row(lane, row, sampler, position);
    }
    std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) override {
        if constexpr (kSamples) {
            require_prefill_idle();
            return decoder_->sample_slot_row(final_row(lane), sampler, position);
        } else {
            return CohortBackend::sample_final(lane, sampler, position);
        }
    }
    [[nodiscard]] bool samples_windows_in_round() const override {
        if constexpr (kBatchedWindows) return decoder_->samples_windows_in_round();
        return false;
    }
    [[nodiscard]] bool samples_rejection_windows() const override {
        if constexpr (requires { decoder_->samples_rejection_windows(); })
            return decoder_->samples_rejection_windows();
        return false;
    }
    void sample_windows(std::span<CohortSampleWindow> samples) override {
        if constexpr (kBatchedWindows) {
            require_prefill_idle();
            const bool mixed = mixed_scores_ready_ || (staged_ && co_forward_scores_.has_value());
            if (!mixed && (!staged_ || mixed_staged_)) return;
            const auto first_score = co_forward_scores_.value_or(0U);
            CohortSampleWindow* classic = nullptr;
            for (auto& sample : samples) {
                const auto w = std::ranges::find(windows_, sample.lane, &Window::lane);
                if (!mixed && w == windows_.end() && sample.drafts.empty() &&
                    std::ranges::find(window_, sample.lane) != window_.end()) {
                    // The companion decode has its own score image. Its
                    // one-row sampler runs after the window submission.
                    sample.result = {};
                    continue;
                }
                if (w == windows_.end() || !w->reads_scores || sample.drafts.size() >= w->rows)
                    throw std::logic_error("fixed KV cohort: no sampled window rows for the lane");
                sample.lane = mixed ? first_score + w->offset : 0U;
                if (!mixed) {
                    if (classic != nullptr) throw std::logic_error("fixed KV cohort: duplicate sampled window");
                    classic = &sample;
                }
            }
            if (mixed) decoder_->sample_slot_windows(samples, true);
            else if (classic) decoder_->sample_slot_windows(std::span(classic, 1U), false);
        }
    }
    [[nodiscard]] bool samples_in_round() const override {
        if constexpr (kRoundSamples) return decoder_->samples_in_round();
        else return false;
    }
    void sample_round(std::span<CohortSample> lanes) override {
        if constexpr (kRoundSamples) {
            require_prefill_idle();
            round_samples_.assign(lanes.begin(), lanes.end());
            for (auto& s : round_samples_) {
                if (s.generation != 0U && (!generations_.at(s.lane).live ||
                    generations_[s.lane].latest != s.generation))
                    throw std::invalid_argument("fixed KV cohort: stale sampler generation");
                s.lane = final_row(s.lane);
            }
            decoder_->sample_slot_rows(std::span<CohortSample>(round_samples_));
            for (std::size_t i = 0; i < lanes.size(); ++i) lanes[i].token = round_samples_[i].token;
        } else {
            CohortBackend::sample_round(lanes);
        }
    }

    void bind_lane(std::uint32_t lane, std::uint64_t request_id, std::span<const std::uint32_t> traits) override {
        if constexpr (kBinds) {
            before_work();
            decoder_->bind_slot(lane, request_id, traits);
        } else {
            CohortBackend::bind_lane(lane, request_id, traits);
        }
    }
    void control(std::span<const std::uint32_t> words) override {
        if constexpr (kControls) {
            before_work();
            decoder_->control(words);
        } else {
            CohortBackend::control(words);
        }
    }

private:
    static constexpr bool kReadsLogits = requires(Decoder& decoder, std::span<float> out) {
        { decoder.final_logits_supported() } -> std::convertible_to<bool>;
        { decoder.logit_width() } -> std::convertible_to<std::uint32_t>;
        decoder.read_slot_logits(std::uint32_t{}, out);
    };
    static constexpr bool kScoreReads = requires(Decoder& decoder, const std::vector<std::uint32_t>& window,
                                                 std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
        decoder.decode_slots(window, tokens, top, bool{});
    };
    static constexpr bool kWindows = requires(Decoder& decoder, std::span<const std::uint32_t> tokens,
                                              std::span<std::uint32_t> top) {
        decoder.stage_slot_window(std::uint32_t{}, tokens, top);
        decoder.commit_slot_window(std::uint32_t{}, tokens, std::uint32_t{});
        { decoder.max_slot_window() } -> std::convertible_to<std::uint32_t>;
    };
    // Optional: slot_window_alone() const -> bool, true when a window may not share its verify with one-row lanes.
    static constexpr bool kWindowAlone = kWindows && requires(const Decoder& decoder) {
        { decoder.slot_window_alone() } -> std::convertible_to<bool>;
    };
    static constexpr bool kMixed = requires(Decoder& decoder, std::span<const SlotRows> lanes,
                                            std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
                                            std::span<const std::uint32_t> keep) {
        decoder.stage_slot_rows(lanes, tokens, top);
        decoder.commit_slot_rows(lanes, tokens, keep);
        { decoder.max_mixed_rows() } -> std::convertible_to<std::uint32_t>;
        { decoder.max_slot_window() } -> std::convertible_to<std::uint32_t>;
    };
    // A selective score owner stages one transaction for the whole round,
    // including the anchors, and sees exactly which windows need scores.
    static constexpr bool kSelectiveMixedScores = kMixed &&
        requires(Decoder& decoder, const Decoder& view, std::span<const SlotRows> lanes,
                 std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
                 std::span<const CohortGroup> groups) {
            { view.mixed_slot_scores_supported() } -> std::convertible_to<bool>;
            decoder.stage_slot_rows(lanes, tokens, top, groups);
        };
    static constexpr bool kMixedScoreReads = kSelectiveMixedScores || (kMixed &&
        requires(Decoder& decoder, const Decoder& view, std::span<const SlotRows> lanes,
                 std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
            { view.mixed_slot_scores_supported() } -> std::convertible_to<bool>;
            decoder.stage_slot_rows(lanes, tokens, top, bool{});
        });
    static constexpr bool kSelectedCommit = kSelectiveMixedScores &&
        requires(Decoder& decoder, const Decoder& view, std::span<const SlotRows> lanes,
                 std::span<const std::uint32_t> words) {
            { view.selected_commit_pending() } -> std::convertible_to<bool>;
            decoder.commit_slot_rows(lanes, words, words, words);
        };
    // Backends with readable final rows in their staged pass can commit every
    // lane together, including one-row sampled and plain lanes.
    static constexpr bool kStageWholeRound = kMixed && requires {
        requires Decoder::stage_whole_round;
    };
    static constexpr bool kStageScoredWindow = kWindows &&
        requires(Decoder& decoder, std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
            decoder.stage_slot_window(std::uint32_t{}, tokens, top, true);
        };
    static constexpr bool kSelectiveWindowLogits = kSelectiveMixedScores && requires(Decoder& decoder) {
        { decoder.slot_window_logits(std::uint32_t{}, std::uint32_t{}) } -> std::same_as<std::span<const float>>;
    };
    static constexpr bool kWindowLogits = kSelectiveWindowLogits ||
        (kReadsLogits && (kStageScoredWindow || kStageWholeRound) &&
        requires(Decoder& decoder, std::span<float> logits) {
            decoder.read_slot_window_logits(std::uint32_t{}, std::uint32_t{}, logits);
        });
    static constexpr bool kWindowSamples = kMixedScoreReads && requires(Decoder& decoder, TokenSampler& sampler) {
        { decoder.sample_slot_window_row(std::uint32_t{}, std::uint32_t{}, sampler, std::uint64_t{}) }
            -> std::convertible_to<std::uint32_t>;
    };
    // The same value as a run-time call: mixed conditions with lane state stay non-constant (MSVC C4127 under /WX).
    [[nodiscard]] static bool whole_round_staged() noexcept { return kStageWholeRound; }
    static constexpr bool kPieces = requires(const Decoder& decoder) {
        { decoder.prefill_piece_rule() } -> std::convertible_to<PromptPieceRule>;
        { decoder.prefill_call_chunk_rows(std::uint64_t{}) } -> std::convertible_to<std::uint64_t>;
    };

    static constexpr bool kScopedGroups = requires(Decoder& decoder, std::span<const CohortPrompt> members,
                                                   std::span<std::uint32_t> firsts) {
        decoder.prefill_group_first(members, firsts);
    };
    static constexpr bool kGroups = requires(const Decoder& view) {
        { view.prefill_group_capacity() } -> std::convertible_to<PrefillGroupCapacity>;
        { view.prefill_route_class(std::uint64_t{}) } -> std::convertible_to<std::uint32_t>;
    } && (kScopedGroups || requires(Decoder& decoder, std::span<const std::uint32_t> slots,
                                    std::span<const std::span<const std::uint32_t>> prompts,
                                    std::span<std::uint32_t> firsts) {
        decoder.prefill_group_first(slots, prompts, firsts);
    });
    static constexpr bool kEmitsFirst = requires(Decoder& decoder, std::span<const std::uint32_t> tokens) {
        { decoder.prefill_slot_first(std::uint32_t{}, tokens, bool{}) } -> std::convertible_to<std::uint32_t>;
    };
    static constexpr bool kPlainPrefill = requires(Decoder& decoder, std::span<const std::uint32_t> tokens) {
        decoder.prefill_slot(std::uint32_t{}, tokens, bool{});
    };
    static constexpr bool kCoForward = requires(Decoder& decoder, const Decoder& view, const CohortPrefillScope& scope,
                                                 std::span<const CohortForwardMember> members, std::span<std::uint32_t> top) {
        { view.co_forward_limits() } -> std::same_as<ForwardPromptRows>;
        { view.co_forward_prompt_eligible(scope) } -> std::same_as<bool>;
        decoder.forward_slots_with_prompts(members, top, std::size_t{});
    };
    static constexpr bool kPrefillArena = requires(Decoder& decoder, std::size_t tokens) {
        { decoder.prefill_scratch_capacity() } -> std::convertible_to<std::size_t>;
        { decoder.prefill_scratch_rows(tokens) } -> std::convertible_to<std::size_t>;
        { decoder.prefill_scratch_ready() } -> std::convertible_to<bool>;
    };
    static_assert(kEmitsFirst || kPlainPrefill, "fixed KV cohort: the decoder offers no prefill call");
    // Both calls offered and declared: the decoder's run-time identity picks one (prefill_emits_first()); undeclared,
    // the emits-first call serves.
    static constexpr bool kSelectsRoute = kEmitsFirst && kPlainPrefill && requires(const Decoder& decoder) {
        { decoder.prefill_emits_first() } -> std::convertible_to<bool>;
    };
    static constexpr bool kReleases = requires(Decoder& decoder) { decoder.release_slot(std::uint32_t{}); };
    static constexpr bool kProposes = requires(Decoder& decoder, std::vector<std::uint32_t>& tokens,
                                               std::vector<double>& probability) {
        decoder.propose_slot(std::uint32_t{}, std::uint32_t{}, tokens, probability);
    };
    static constexpr bool kLaneCheckpoint = requires(Decoder& decoder, std::span<const std::uint8_t> image) {
        { decoder.slot_checkpoint_bytes(std::uint32_t{}, std::uint64_t{}) } -> std::same_as<std::uint64_t>;
        { decoder.capture_slot_checkpoint(std::uint32_t{}, std::uint64_t{}) } -> std::same_as<std::vector<std::uint8_t>>;
        { decoder.restore_slot_checkpoint(std::uint32_t{}, std::uint64_t{}, image) } -> std::same_as<bool>;
    };
    static constexpr bool kRetains = requires(Decoder& decoder, std::span<const std::uint32_t> tokens) {
        { decoder.restore_slot(std::uint32_t{}, tokens) } -> std::convertible_to<std::uint64_t>;
        decoder.capture_slot(std::uint32_t{}, tokens);
    };
    static constexpr bool kLaneState = requires(Decoder& decoder, const Decoder& view, const session::RankState& state) {
        { view.slot_state_supported() } -> std::convertible_to<bool>;
        { view.decode_rows_reusable() } -> std::convertible_to<bool>;
        { decoder.capture_slot_state(std::uint32_t{}, std::uint64_t{}, LaneStatePurpose{}) } -> std::same_as<session::RankState>;
        { decoder.restore_slot_state(std::uint32_t{}, state, std::uint64_t{}) } -> std::convertible_to<bool>;
    };
    // Lane state files: slot_state_layout() names the share's format (model, rank range, capacity ...),
    // encode_slot_state(state) -> bytes and decode_slot_state(bytes) -> state (the shared file body is lane_state_file).
    static constexpr bool kLaneFiles = kLaneState && requires(Decoder& decoder, const Decoder& view,
                                                              const session::RankState& state, std::vector<std::uint8_t> bytes) {
        { view.slot_state_layout() } -> std::convertible_to<std::string>;
        { view.encode_slot_state(state) } -> std::same_as<std::vector<std::uint8_t>>;
        { decoder.decode_slot_state(std::move(bytes)) } -> std::same_as<session::RankState>;
    };
    static constexpr bool kSlotGroups = requires(Decoder& decoder, const Decoder& view,
                                                 std::span<const CohortPrompt> members) {
        { view.prefill_group_capacity() } -> std::convertible_to<PrefillGroupCapacity>;
        { view.prefill_route_class(std::uint64_t{}) } -> std::convertible_to<std::uint32_t>;
        decoder.prefill_slots(members);
    };
    static constexpr bool kSamples = requires(Decoder& decoder, const Decoder& view, TokenSampler& sampler) {
        { view.samples_on_device() } -> std::convertible_to<bool>;
        { decoder.sample_slot_row(std::uint32_t{}, sampler, std::uint64_t{}) } -> std::convertible_to<std::uint32_t>;
    };
    static constexpr bool kRoundProposes = kProposes && requires(Decoder& decoder, std::span<const CohortProposal> lanes) {
        decoder.propose_slots(lanes);
    };
    static constexpr bool kBatchedWindows = requires(Decoder& decoder, std::span<CohortSampleWindow> windows) {
        { decoder.samples_windows_in_round() } -> std::convertible_to<bool>;
        decoder.sample_slot_windows(windows, true);
    };
    static constexpr bool kRoundSamples = kSamples && requires(Decoder& decoder, const Decoder& view,
                                                               std::span<CohortSample> rows) {
        { view.samples_in_round() } -> std::convertible_to<bool>;
        decoder.sample_slot_rows(rows);
    };
    static constexpr bool kBinds = requires(Decoder& decoder, std::span<const std::uint32_t> traits) {
        decoder.bind_slot(std::uint32_t{}, std::uint64_t{}, traits);
    };
    static constexpr bool kControls = requires(Decoder& decoder, std::span<const std::uint32_t> words) {
        decoder.control(words);
    };
    static constexpr std::uint32_t kNoLane = ~std::uint32_t{0};

    template <std::ranges::forward_range Lanes>
    [[nodiscard]] std::optional<session::PrefillArena::Lease> lease_prefill_rows(Lanes&& lanes, std::size_t rows) {
        auto lease = prefill_arena_->try_acquire(lanes, rows);
        if (!lease) throw std::runtime_error("fixed KV cohort: prefill scratch reservation refused");
        return lease;
    }

    [[nodiscard]] std::optional<session::PrefillArena::Lease> lease_prefill(std::uint32_t lane, std::size_t tokens) {
        if constexpr (kPrefillArena)
            return lease_prefill_rows(std::span{&lane, 1U}, decoder_->prefill_scratch_rows(tokens));
        else return std::nullopt;
    }

    [[nodiscard]] std::optional<session::PrefillArena::Lease> lease_prefill_group(std::span<const CohortPrompt> members) {
        if constexpr (kPrefillArena) {
            // The decoder may split the group over several physical passes.
            // Reserve one full arena and pin every member through the last pass.
            return lease_prefill_rows(members | std::views::transform(&CohortPrompt::lane),
                                      decoder_->prefill_scratch_capacity());
        } else return std::nullopt;
    }

    [[nodiscard]] std::optional<session::PrefillArena::Lease> lease_co_forward(std::size_t rows) {
        if constexpr (kPrefillArena) {
            auto members = std::views::iota(0U, lanes_) | std::views::filter([this](std::uint32_t lane) {
                return active_slots_[lane] != 0U;
            });
            return lease_prefill_rows(members, rows);
        }
        return std::nullopt;
    }

    void require_prefill_idle() {
        if (prefill_arena_ && !prefill_arena_->available())
            throw std::runtime_error("fixed KV cohort: prefill scratch still in flight");
    }

    // Before an optional hook that may touch device state: a staged window is resolved (discarded) and the score rows
    // of the last call stop being readable, as before a prefill.
    void before_work() {
        require_prefill_idle();
        discard_staged();
        withdraw();
    }

    void validate_decode_groups(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                                std::span<std::uint32_t> top) {
        if (tokens.size() != top.size() || tokens.size() > round_rows_)
            throw std::invalid_argument("fixed KV cohort: invalid verify row extent");
        std::ranges::fill(active_slots_, typename decltype(active_slots_)::value_type{0});
        std::size_t row_offset = 0;
        for (const auto& group : groups) {
            if (group.lane >= lanes_ || active_slots_[group.lane] != 0U ||
                group.rows == 0U || group.rows > tokens.size() - row_offset)
                throw std::invalid_argument("fixed KV cohort: invalid verify slot or window");
            active_slots_[group.lane] = 1U;
            if (group.generation != 0U) {
                auto& slot = generations_[group.lane];
                if (group.offset != row_offset || group.position >= context_ ||
                    group.rows > context_ - group.position || group.generation < slot.latest ||
                    (slot.live && slot.latest != group.generation) ||
                    (!slot.live && slot.latest == group.generation))
                    throw std::invalid_argument("fixed KV cohort: stale generation or invalid window metadata");
            }
            row_offset += group.rows;
        }
        if (row_offset != tokens.size())
            throw std::invalid_argument("fixed KV cohort: verify tokens do not match the groups");
        for (const auto& group : groups)
            if (group.generation != 0U) generations_[group.lane] = {group.generation, true};
    }

    // The score row of `lane` that read_slot_logits / sample_slot_row serve: the emits-first prefill's row 0, else the
    // lane's row of the pending one-row window.
    [[nodiscard]] std::uint32_t final_row(std::uint32_t lane) const {
        if (lane != kNoLane && lane == prefill_lane_) return 0U;  // emits-first: the prefill's row 0
        if (const auto row = group_row(lane); row != kNoLane) return group_score_offset_ + row;
        if (verify_pending_ && lane != kNoLane) {
            if (co_forward_scores_) {
                const auto at = std::ranges::find(window_, lane);
                if (at != window_.end()) return *co_forward_scores_ + static_cast<std::uint32_t>(at - window_.begin());
                const auto staged = std::ranges::find(windows_, lane, &Window::lane);
                if (staged != windows_.end()) return *co_forward_scores_ + staged->offset + staged->rows - 1U;
            }
            if constexpr (kStageWholeRound) {
                for (std::size_t group = 0; group < windows_.size(); ++group)
                    if (windows_[group].lane == lane) return static_cast<std::uint32_t>(group);
            } else {
                if constexpr (kMixedScoreReads) {
                    if (mixed_scores_ready_)
                        for (const auto& w : windows_)
                            if (w.lane == lane && w.rows == 1U) return w.offset;
                }
                for (std::size_t row = 0; row < window_.size(); ++row)
                    if (window_[row] == lane) return static_cast<std::uint32_t>(row);
            }
        }
        throw std::logic_error("fixed KV cohort: final logits requested for a lane outside the pending window");
    }

    // Deferred releases (kReleases) reach the decoder once no window is staged.
    void flush_releases() {
        if constexpr (kReleases) {
            if (staged_) return;
            auto lanes = std::move(pending_releases_);
            pending_releases_.clear();
            for (const auto lane : lanes) decoder_->release_slot(lane);
        }
    }

    void decode(std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, bool reads_scores) {
        if constexpr (kScoreReads) decoder_->decode_slots(window_, tokens, top, reads_scores);
        else decoder_->decode_slots(window_, tokens, top);
        if constexpr (requires { { decoder_->decode_slot_work() } -> std::same_as<CohortVerifyWork>; }) {
            const auto work = decoder_->decode_slot_work();
            if (windows_.empty()) {
                verify_work_ = work;
            } else if (mixed_staged_) {
                verify_work_.physical_rows += work.physical_rows;
                verify_work_.passes += work.passes;
                verify_work_.captures += work.captures;
                verify_work_.replays += work.replays;
                verify_work_.eager += work.eager;
                verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, work.max_pass_rows);
                verify_work_.h2d_bytes += work.h2d_bytes;
                verify_work_.d2h_bytes += work.d2h_bytes;
                verify_work_.d2d_bytes += work.d2d_bytes;
            }
        }
    }

    // A window staged by a verify that was never committed: discard it (keep 0) so the decoder restores the slot.
    void discard_decode_advance() {
        if constexpr (requires(Decoder& decoder) { decoder.discard_decode_advance(); })
            decoder_->discard_decode_advance();
    }

    void discard_staged(bool keep_decode_advance = false) {
        if (!keep_decode_advance) discard_decode_advance();
        discard_stage();
        flush_releases();
    }

    void discard_stage() {
        if constexpr (kMixed) {
            if (mixed_staged_) {
                mixed_keep_.assign(mixed_lanes_.size(), 0U);
                decoder_->commit_slot_rows(std::span<const SlotRows>(mixed_lanes_),
                                           std::span<const std::uint32_t>(window_tokens_),
                                           std::span<const std::uint32_t>(mixed_keep_));
                mixed_staged_ = false;
                staged_ = false;
                return;
            }
        }
        if constexpr (kWindows) {
            if (!staged_) return;
            decoder_->commit_slot_window(staged_slot_, std::span<const std::uint32_t>(window_tokens_), 0U);
            staged_ = false;
        }
    }

    // The mixed pass stages all windows and any one-row lanes the decoder can serve.
    // Score consumers use their packed row when it is readable, else a companion decode pass.
    void verify_mixed(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>> stops = {},
                      std::span<std::uint32_t> keep = {}, std::span<std::uint32_t> usable = {},
                      std::span<std::uint32_t> resident_inputs = {}) {
        mixed_lanes_.clear();
        window_tokens_.clear();
        bool packed_scores = false;
        if constexpr (kMixedScoreReads) {
            const auto scored_rows = max_scored_verify_rows();
            const auto score_limit = scored_rows == 0U ? max_batch_verify_rows() : scored_rows;
            packed_scores = tokens.size() <= score_limit && decoder_->mixed_slot_scores_supported();
        }
        const bool stage_scores = whole_round_staged() || packed_scores;
        bool reads_scores = false;
        std::size_t offset = 0, staged_rows = 0;
        for (const auto& group : groups) {
            if (group.rows == 0U || group.rows > max_window(group.lane))
                throw std::logic_error("fixed KV cohort: a verify window of 1..max_slot_window() rows");
            if (offset + group.rows > tokens.size())
                throw std::invalid_argument("fixed KV cohort: verify tokens do not match the groups");
            if (!stage_scores && group.rows == 1U && group.reads_scores) {
                window_.push_back(group.lane);
                window_rows_.push_back(offset);
                groups_.push_back(kOneRow);
            } else {
                if (group.reads_scores && (!stage_scores || (group.rows != 1U && !(kWindowSamples && packed_scores) && !(kWindowLogits && kStageWholeRound))))
                    throw std::logic_error("fixed KV cohort: a verify window is greedy-only (no readable scores)");
                reads_scores = reads_scores || group.reads_scores;
                groups_.push_back(static_cast<std::uint32_t>(windows_.size()));
                windows_.push_back({group.lane, group.lane, static_cast<std::uint32_t>(offset), group.rows, group.reads_scores});
                mixed_lanes_.push_back({group.lane, group.rows});
                const auto rows = tokens.subspan(offset, group.rows);
                window_tokens_.insert(window_tokens_.end(), rows.begin(), rows.end());
                staged_rows += group.rows;
            }
            offset += group.rows;
        }
        if (offset != tokens.size() || top.size() != tokens.size())
            throw std::invalid_argument("fixed KV cohort: verify tokens do not match the groups");
        if (!resident_inputs.empty() && (!packed_scores || !reads_scores || !window_.empty()))
            throw std::logic_error("fixed KV cohort: sampled resident round requires packed score rows");
        auto staged_limit = decoder_->max_mixed_rows();
        if constexpr (requires(const Decoder& decoder) { decoder.max_mixed_round_rows(); })
            staged_limit = max_round_verify_rows();
        if (staged_rows > staged_limit)
            throw std::logic_error("fixed KV cohort: mixed verify exceeds its round budget");
        try {
            if (staged_rows == 0U && !window_.empty()) {
                // Every group is a scored anchor using the decode score image.
                decode(tokens, top, true);
                verify_pending_ = true;
                return;
            }
            // All-greedy mixed rounds already have the target's row order.
            // Only a companion score pass needs scratch and a scatter.
            auto packed_top = top;
            if (!window_.empty()) {
                mixed_top_.resize(staged_rows);
                packed_top = mixed_top_;
            }
            const auto lanes = std::span<const SlotRows>(mixed_lanes_);
            if (!resident_inputs.empty()) {
                if constexpr (requires { decoder_->stage_resident_sampled_slot_rows(lanes,
                        std::span<std::uint32_t>(window_tokens_), top, stops, usable); }) {
                    decoder_->stage_resident_sampled_slot_rows(lanes, window_tokens_, packed_top, stops, usable);
                    std::ranges::copy(window_tokens_, resident_inputs.begin());
                } else {
                    throw std::logic_error("fixed KV cohort: no sampled resident decoder");
                }
            } else if constexpr (requires { decoder_->stage_resident_slot_rows(lanes,
                    std::span<std::uint32_t>(window_tokens_), top, stops, keep, usable); }) {
                if (!usable.empty()) decoder_->stage_resident_slot_rows(lanes, window_tokens_, packed_top, stops, keep, usable);
                else decoder_->stage_slot_rows(lanes, window_tokens_, packed_top, reads_scores, stops, keep);
            } else if constexpr (requires { decoder_->stage_slot_rows(lanes, tokens, top, reads_scores, stops, keep); })
                decoder_->stage_slot_rows(lanes, window_tokens_, packed_top, reads_scores, stops, keep);
            else if constexpr (kSelectiveMixedScores) {
                // Companion anchors own the score reads when they are split out.
                if (window_.empty()) decoder_->stage_slot_rows(mixed_lanes_, window_tokens_, packed_top, groups);
                else decoder_->stage_slot_rows(lanes, window_tokens_, packed_top);
            } else if constexpr (kMixedScoreReads)
                decoder_->stage_slot_rows(lanes, window_tokens_, packed_top, reads_scores);
            else
                decoder_->stage_slot_rows(lanes, window_tokens_, packed_top);
            if constexpr (requires { { decoder_->mixed_slot_work() } -> std::same_as<CohortVerifyWork>; })
                verify_work_ = decoder_->mixed_slot_work();
            mixed_staged_ = true;  // resolved by commit(), else discarded before the next backend work
            staged_ = true;
            mixed_scores_ready_ = packed_scores && reads_scores;
            if (!window_.empty()) {
                std::size_t at = 0;
                for (const auto& w : windows_) {
                    std::copy_n(mixed_top_.begin() + static_cast<std::ptrdiff_t>(at), w.rows,
                                top.begin() + static_cast<std::ptrdiff_t>(w.offset));
                    at += w.rows;
                }
                one_tokens_.resize(window_.size());
                one_top_.resize(window_.size());
                for (std::size_t row = 0; row < window_.size(); ++row) one_tokens_[row] = tokens[window_rows_[row]];
                decode(one_tokens_, one_top_, true);
                for (std::size_t row = 0; row < window_.size(); ++row) top[window_rows_[row]] = one_top_[row];
            }
        } catch (...) {
            try {
                discard_staged();
            } catch (...) {
            }
            withdraw();
            throw;
        }
        verify_pending_ = true;
    }

    void withdraw() noexcept {
        verify_work_ = {};
        co_forward_scores_.reset();
        group_score_offset_ = 0U;
        mixed_scores_ready_ = false;
        window_.clear();
        window_rows_.clear();
        windows_.clear();
        groups_.clear();
        verify_pending_ = false;
        prefill_lane_ = kNoLane;
        group_lanes_.clear();
    }

    // Position of the lane among the last group's members (its score row), or kNoLane.
    [[nodiscard]] std::uint32_t group_row(std::uint32_t lane) const noexcept {
        if (lane == kNoLane) return kNoLane;
        const auto at = std::ranges::find(group_lanes_, lane);
        return at == group_lanes_.end() ? kNoLane : static_cast<std::uint32_t>(at - group_lanes_.begin());
    }

    std::span<const float> read_row(std::uint32_t row) {
        require_prefill_idle();
        logits_.resize(decoder_->logit_width());
        decoder_->read_slot_logits(row, logits_);
        return logits_;
    }

    exec::RouteCounters startup_routes_;
    std::unique_ptr<Decoder> decoder_;
    std::uint64_t paged_prefix_budget_ = 0U;
    std::unique_ptr<session::PrefillArena> prefill_arena_;  // fence borrows decoder_
    std::unique_ptr<FixedKvLaneBinding> lanes_binding_;  // after decoder_: destroyed first
    std::uint32_t context_, rows_, lanes_, round_rows_;
    PrefillPolicy prefill_policy_;
    RequestWeightPolicy request_weight_policy_;
    bool live_decode_weights_ = false;
    bool live_decode_weight_widths_ = false;
    struct SlotGeneration {
        std::uint64_t latest = 0;
        bool live = false;
    };
    std::vector<SlotGeneration> generations_;
    std::vector<std::uint8_t> active_slots_;
    // The last verify window (lane per decode row; kNoLane = released since), readable until commit.
    std::vector<std::uint32_t> window_;
    bool verify_pending_ = false;
    CohortVerifyWork verify_work_{};
    DecodeRoundTrace decode_round_trace_;
    std::optional<std::uint32_t> co_forward_scores_;  // first verify score in a mixed pass
    std::uint32_t group_score_offset_ = 0U;
    std::vector<CohortForwardMember> co_forward_members_;
    std::vector<std::uint32_t> co_forward_top_;
    // The one-lane verify window (kWindows): its lane (kNoLane once released), slot, first token index and rows.
    struct Window {
        std::uint32_t lane, slot, offset, rows;
        bool reads_scores = false;
    };
    static constexpr std::uint32_t kOneRow = ~std::uint32_t{0};
    std::vector<std::size_t> window_rows_;      // token index of each one-row lane of window_
    std::vector<Window> windows_;               // at most one
    std::vector<std::uint32_t> groups_;         // per verify group: kOneRow, or 0 for the window
    std::vector<std::uint32_t> window_tokens_;  // the window's tokens, kept for its commit
    bool staged_ = false;                       // the decoder holds a staged window on staged_slot_
    std::uint32_t staged_slot_ = 0;
    std::vector<std::uint32_t> one_tokens_, one_top_;
    // kMixed: the staged lanes of the last mixed pass (their tokens in window_tokens_), kept for its commit or discard.
    std::vector<SlotRows> mixed_lanes_;
    std::vector<std::uint32_t> mixed_top_, mixed_keep_;
    bool mixed_staged_ = false;
    bool mixed_scores_ready_ = false;
    std::vector<std::uint32_t> pending_releases_;  // kReleases: lanes released while a window was staged
    std::vector<CohortSample> round_samples_;      // kRoundSamples: the round's entries with score rows for lanes
    std::vector<float> logits_;
    // emits-first: the lane of the last prefill call and its first id, valid until the next backend call; kept apart
    // from the verify window, so a commit right after a prefill is refused.
    std::uint32_t prefill_lane_ = kNoLane, prefill_top_ = 0;
    // The last grouped prefill: member lanes in score row order (kNoLane = released since) and their first ids.
    std::vector<std::uint32_t> group_lanes_, group_tops_, group_slots_;
    std::vector<std::span<const std::uint32_t>> group_prompts_;
    bool emits_first_ = kEmitsFirst;  // the served route (kSelectsRoute: the decoder's identity)
};

} // namespace strix::serve
